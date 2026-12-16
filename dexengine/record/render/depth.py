"""Lossless millimetre depth I/O for episode capture and dataset checks.

Only the standard library is loaded before Kit starts. Batch and incremental writes share one
NumPy header, compression command, frame checksum check and atomic publication path.
"""

from __future__ import annotations

import contextlib
import io
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

DEPTH_FILE = "depth_mm.npy.zst"
EXT = ".npy.zst"
LEGACY_EXT = ".npz"
ZSTD_LEVEL = 12  # the level: the CODEC note and the write command read this one value
ZSTD_THREADS_MAX = 8  # shares the machine with the record driver: never all cores (-T0)
ZSTD_NICE = 10  # compression runs in the background (overlaps the next episode): the render loop gets cores first
CODEC = {
    "container": "npy",
    "compression": f"zstd -{ZSTD_LEVEL}",
    "dtype": "uint16",
    "unit": "mm",
    "invalid": 0,
    "lossless": True,
    "owner": "scripts/collect/collect_depth.py",
}  # format tag in info.json (kept)


def zstd_level() -> int:
    """Lossless zstd compression level for depth_mm.npy.zst (V05_DEPTH_ZSTD_LEVEL, default canonical ZSTD_LEVEL=12)."""
    raw = os.environ.get("V05_DEPTH_ZSTD_LEVEL", "").strip()
    if not raw:
        return ZSTD_LEVEL
    try:
        return max(1, min(19, int(raw)))
    except ValueError:
        return ZSTD_LEVEL


def zstd_threads(cores: int | None = None) -> int:
    """zstd -T = half the CPUs this process may use (capacity.cpu_limit: cpuset and cpu.max; the whole machine on a
    workstation), clamped to 1..ZSTD_THREADS_MAX. The output bytes are the same for -T1…-T8 (measured: zstd 1.5.5, depth
    212 MB -> same sha); on a small allocation the compression burst (8 threads) does not take the render loop's
    cores."""
    if cores is None:
        from dexengine.core import capacity  # noqa: PLC0415

        cores = capacity.cpu_limit()[0]
    # Allow capping zstd threads on dual-slot pods (compression level set by zstd_level())
    _ov = int(os.environ.get("V05_ZSTD_THREADS", "0") or "0")
    if _ov > 0:
        return max(1, min(ZSTD_THREADS_MAX, _ov))
    n = int(cores)
    return max(1, min(ZSTD_THREADS_MAX, n // 2))


def _nice_bin() -> str:
    z = shutil.which("nice")
    if z is None:
        raise RuntimeError("[COLLECT_DEPTH] no nice executable: the compression priority cannot be lowered")
    return z


def _zstd_bin() -> str:
    z = shutil.which("zstd")
    if z is None:
        raise RuntimeError("[COLLECT_DEPTH] no zstd executable: depth cannot be written")
    return z


def _npy_header(shape: tuple[int, ...], dtype) -> bytes:
    """Exact .npy v1.0 header bytes matching np.save(..., allow_pickle=False) for streaming compression."""
    import numpy as np
    from numpy.lib import format as npy_fmt

    b = io.BytesIO()
    npy_fmt.write_array_header_1_0(b, {"descr": np.dtype(dtype).str, "fortran_order": False, "shape": shape})
    return b.getvalue()


@dataclass
class StreamZstd:
    """Stream uint16 depth frames directly into ``nice -n 10 zstd -<level> --stream-size=<raw>`` while rendering.
    finish() verifies the output via ``zstd -t`` (xxHash content checksum + exact --stream-size byte count),
    replacing an in-memory round-trip decompress."""

    path: Path
    frames: int
    raw_bytes: int
    tmp: Path
    proc: subprocess.Popen

    def write_frame(self, frame_u16) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(memoryview(frame_u16).cast("B"))

    def finish(self) -> dict:
        try:
            return self._publish()
        except BaseException:
            self.abort()
            raise

    def _publish(self) -> dict:
        if self.proc.stdin is not None and not self.proc.stdin.closed:
            self.proc.stdin.close()
        rc = self.proc.wait()
        if rc != 0:
            raise RuntimeError(f"[COLLECT_DEPTH] zstd stream failed rc={rc}: {self.path}")
        chk = subprocess.run([_zstd_bin(), "-q", "-t", str(self.tmp)], capture_output=True)
        if chk.returncode != 0:
            raise RuntimeError(f"[COLLECT_DEPTH] zstd integrity check failed: {self.path}")
        os.replace(self.tmp, self.path)
        return {"bytes": self.path.stat().st_size, "raw_bytes": self.raw_bytes, "frames": self.frames}

    def abort(self) -> None:
        if self.proc.stdin is not None and not self.proc.stdin.closed:
            with contextlib.suppress(OSError):
                self.proc.stdin.close()
        if self.proc.poll() is None:
            with contextlib.suppress(OSError):
                self.proc.terminate()
            with contextlib.suppress(subprocess.TimeoutExpired):
                self.proc.wait(timeout=5)
            if self.proc.poll() is None:
                with contextlib.suppress(OSError):
                    self.proc.kill()
                self.proc.wait()
        self.tmp.unlink(missing_ok=True)


def open_stream(path: Path, shape: tuple[int, ...], level: int | None = None) -> StreamZstd:
    """Open a streaming ``nice -n 10 zstd`` process and write the exact .npy header."""
    import numpy as np

    lvl = zstd_level() if level is None else int(level)
    p = Path(path)
    if not str(p).endswith(EXT):
        raise ValueError(f"[COLLECT_DEPTH] a depth file must end with {EXT}: {p}")
    if len(shape) != 3:
        raise ValueError(f"[COLLECT_DEPTH] depth must be uint16 [N, H, W]: {shape}")
    hdr = _npy_header(shape, np.uint16)
    raw_bytes = len(hdr) + int(shape[0]) * int(shape[1]) * int(shape[2]) * 2
    tmp = p.with_name(f".depth-{os.urandom(12).hex()}.tmp")
    proc = subprocess.Popen(
        [
            _nice_bin(),
            "-n",
            str(ZSTD_NICE),
            _zstd_bin(),
            "-q",
            "-f",
            f"-{lvl}",
            f"-T{zstd_threads()}",
            f"--stream-size={raw_bytes}",
            "-o",
            str(tmp),
        ],
        stdin=subprocess.PIPE,
    )
    stream = StreamZstd(p, int(shape[0]), raw_bytes, tmp, proc)
    try:
        assert proc.stdin is not None
        proc.stdin.write(hdr)
    except BaseException:
        stream.abort()
        raise
    return stream


def _decompress(p: Path) -> bytes:
    try:
        import zstandard
    except ImportError:
        return subprocess.run([_zstd_bin(), "-q", "-d", "-c", str(p)], capture_output=True, check=True).stdout
    data = Path(p).read_bytes()
    if zstandard.frame_content_size(data) > 0:  # the write records the raw size with --stream-size: one-shot decode
        return zstandard.ZstdDecompressor().decompress(data)
    with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(data)) as r:
        return r.read()


def write(path: Path, depth_mm, level: int | None = None) -> dict:
    """uint16 [N, H, W] -> path (*.npy.zst). Returns {bytes, raw_bytes, frames} after ``zstd -t`` checksum check."""
    import numpy as np

    a = np.ascontiguousarray(depth_mm)
    if a.dtype != np.uint16 or a.ndim != 3:
        raise ValueError(f"[COLLECT_DEPTH] depth must be uint16 [N, H, W]: {a.dtype} {a.shape}")
    stream = open_stream(path, a.shape, level)
    try:
        if a.size:
            stream.write_frame(a)
    except BaseException:
        stream.abort()
        raise
    return stream.finish()


def read(path: Path):
    """Depth file -> uint16 [N, H, W] (new *.npy.zst, old *.npz)."""
    import numpy as np

    path = Path(path)
    if str(path).endswith(EXT):
        return np.load(io.BytesIO(_decompress(path)), allow_pickle=False)
    if path.suffix == LEGACY_EXT:
        with np.load(path, allow_pickle=False) as archive:
            return archive["depth_mm"]
    raise ValueError(f"[COLLECT_DEPTH] unknown depth format: {path}")


def frames(path: Path) -> int:
    """Frame count of a depth file (reads only the npy header)."""
    import zipfile

    path = Path(path)
    if str(path).endswith(EXT):
        try:
            import zstandard
        except ImportError:
            # Close the pipe after the header so validation never buffers a full episode.
            with subprocess.Popen([_zstd_bin(), "-qdc", str(path)], stdout=subprocess.PIPE) as proc:
                assert proc.stdout is not None
                return _header_rows(proc.stdout)
        with open(path, "rb") as f, zstandard.ZstdDecompressor().stream_reader(f) as r:
            return _header_rows(r)
    if path.suffix == LEGACY_EXT:
        with zipfile.ZipFile(path) as z, z.open("depth_mm.npy") as f:
            return _header_rows(f)
    raise ValueError(f"[COLLECT_DEPTH] unknown depth format: {path}")


def _header_rows(f) -> int:
    import numpy as np

    ver = np.lib.format.read_magic(f)
    rd = np.lib.format.read_array_header_1_0 if ver == (1, 0) else np.lib.format.read_array_header_2_0
    return int(rd(f)[0][0])
