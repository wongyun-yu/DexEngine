"""Single owner of the record render output write layer: parallel background threads write an episode's mp4s (egoL,
egoR, exo; H.264 via libx264 or optional V05_NVENC=1 h264_nvenc) and depth (format below). Both render entries
(render.episode.render_selected, render.clip_session.render_clip) use the same path.

  EpisodeWriter(out, n, videos, fps, depth_file): 4 parallel worker threads (3 video + 1 depth) with bounded queues
    (QUEUE_FRAMES frames; RGB is never held for the whole episode). add(cap) = enqueue one frame (main thread; waits
    when full). Threads = append_data to the video writers (MP4_ARGS / NVENC) and stream each uint16 depth frame
    (render.cameras.depth_to_png16) directly into ``nice -n 10 zstd -<zstd_level()> --stream-size=<raw>`` (opened on
    the first frame, producing lossless .npy.zst bytes).
  Frame guard: the constructor and add() call looks.look_guard.require (no frame without the canonical look).
  seal(): end mark -> the thread closes the mp4s, closes the zstd stream, and verifies frame integrity via ``zstd -t``
    (xxHash content checksum + exact --stream-size length check) in the background.
  wait(): join the thread and return its result (depth info, seconds). A failed thread, or one not done within
    STALL_S, gives SystemExit (never passes silently). A frame count != n fails too.
Overlap (depth 1; owner render.episode.render_episode): after its own frame loop an episode finishes the previous one
  (wait -> render_meta, DONE line) and seals its own: at most one episode's write is pending. The last one is finished
  before the session end (DONE line, PK.finish_render). Marker [COLLECT_RENDER] background write … (per episode,
  line()).
Bytes: same frames, same args (MP4_ARGS), same order -> the same mp4s and depth file as a synchronous inline write. The
  x264 thread count is fixed by MP4_ARGS (-threads 4). The default (= cores the process sees) gives different bytes
  per machine, and many workers each start three encoders with as many threads as cores, flooding kernel time (15
  workers: kernel 55 %, ffmpeg stime >> utime).
Frame array ownership: rig.rgb/depth are new host copies of the GPU sensor buffers (.detach().cpu()), so the next
  render does not overwrite a queued frame; a session device other than cuda dies (check_device).
"""

from __future__ import annotations

import contextlib
import io
import os
import queue
import shutil
import subprocess
import threading
import time
from pathlib import Path

from dexengine.record.looks import look_guard as LG  # stdlib only (frame guard)

# numpy and imageio are imported inside functions: the render session (Kit) imports this file at module level, and
# numpy before AppLauncher makes the [PRE_APP] guard kill the session.

MARK = "[COLLECT_RENDER]"
#: head of the render progress line `<FRAME_HEAD><i>/<n> (step <s>)` (every 60 steps): the session progress watch
#: (session.launch.PROGRESS) and the brightness gate count (looks.rev.gate_problems, frame 0 = one drawn episode)
#: read it
FRAME_HEAD = f"{MARK} frame "
#: single owner of the mp4 args (changing them changes the bytes). veryfast vs medium: x264 CPU ≈ -50 %; crf 17 equals
#: medium crf 20 in quality (SSIM difference <= 0.002, measured by re-encoding the three cameras of one episode)
MP4_ARGS = {
    "codec": "libx264",
    "quality": None,
    "bitrate": None,
    "pixelformat": "yuv420p",
    "macro_block_size": 8,
    "ffmpeg_params": [
        "-crf",
        "17",
        "-preset",
        "veryfast",
        "-threads",
        os.environ.get("V05_FFMPEG_THREADS", "4"),
    ],
}
_NVENC_LOCK = threading.Lock()
_NVENC_PROBE_CACHE: tuple[bool, str | None] | None = None
_NVENC_RUNTIME_FAILED = False


def clear_nvenc_cache() -> None:
    """Clear the per-process NVENC probe/runtime-failure cache (mainly for unit tests)."""
    global _NVENC_PROBE_CACHE, _NVENC_RUNTIME_FAILED  # noqa: PLW0603
    with _NVENC_LOCK:
        _NVENC_PROBE_CACHE = None
        _NVENC_RUNTIME_FAILED = False


def _has_cuda_gpu() -> bool:
    """True when a CUDA GPU is visible to this process ([PRE_APP] safe: never imports torch/numpy)."""
    from dexengine.record.render import batched as BR  # noqa: PLC0415

    return BR.gpu_vram_gib() > 0.0


def nvenc_mode() -> str:
    """Normalized V05_NVENC mode: 'auto' (default), 'on', or 'off'."""
    raw = os.environ.get("V05_NVENC", "auto").strip().lower()
    if raw in ("", "auto"):
        return "auto"
    if raw in ("0", "false", "no", "off"):
        return "off"
    if raw in ("1", "true", "yes", "on"):
        return "on"
    raise ValueError(f"V05_NVENC={raw!r}: expected 'auto', '0'/'false'/'no', or '1'/'true'/'yes'")


def nvenc_enabled() -> bool:
    """Hardware H.264 NVENC enablement (V05_NVENC default 'auto': on iff CUDA GPU + h264_nvenc ffmpeg exist)."""
    mode = nvenc_mode()
    if mode == "off" or _NVENC_RUNTIME_FAILED:
        return False
    if mode == "on":
        return True
    return _has_cuda_gpu() and _probe_nvenc_ffmpeg() is not None


def _probe_nvenc_ffmpeg() -> str | None:
    """Return an ffmpeg executable supporting h264_nvenc (system /usr/bin/ffmpeg preferred), or None."""
    global _NVENC_PROBE_CACHE
    with _NVENC_LOCK:
        if _NVENC_PROBE_CACHE is not None:
            return _NVENC_PROBE_CACHE[1]
        cands: list[str] = []
        for c in (os.environ.get("V05_NVENC_FFMPEG"), shutil.which("ffmpeg"), "/usr/bin/ffmpeg"):
            if c and os.path.isfile(c) and os.access(c, os.X_OK) and c not in cands:
                cands.append(c)
        found: str | None = None
        for exe in cands:
            try:
                out = subprocess.run(
                    [exe, "-hide_banner", "-encoders"],
                    capture_output=True,
                    text=True,
                    timeout=5.0,
                    check=False,
                ).stdout
            except (OSError, subprocess.SubprocessError):
                continue
            if "h264_nvenc" in out:
                found = exe
                break
        _NVENC_PROBE_CACHE = (found is not None, found)
        return found


def mp4_args(use_nvenc: bool | None = None) -> tuple[dict, str | None]:
    """Return (imageio_writer_kwargs, ffmpeg_exe_override_or_None). V05_NVENC=0 is bit-identical to MP4_ARGS."""
    want = nvenc_enabled() if use_nvenc is None else bool(use_nvenc)
    if not want or _NVENC_RUNTIME_FAILED:
        return dict(MP4_ARGS), None
    ff_exe = _probe_nvenc_ffmpeg()
    if ff_exe is None:
        return dict(MP4_ARGS), None
    return (
        {
            "codec": "h264_nvenc",
            "quality": None,
            "bitrate": None,
            "pixelformat": "yuv420p",
            "macro_block_size": 8,
            "ffmpeg_params": [
                "-preset",
                os.environ.get("V05_NVENC_PRESET", "p4"),
                "-rc",
                "vbr",
                "-cq",
                os.environ.get("V05_NVENC_CQ", "19"),
                "-b:v",
                "0",
            ],
        },
        ff_exe,
    )


def zstd_level() -> int:
    """Lossless zstd compression level for depth_mm.npy.zst (V05_DEPTH_ZSTD_LEVEL, default canonical ZSTD_LEVEL=12)."""
    raw = os.environ.get("V05_DEPTH_ZSTD_LEVEL", "").strip()
    if not raw:
        return ZSTD_LEVEL
    try:
        return max(1, min(19, int(raw)))
    except ValueError:
        return ZSTD_LEVEL
QUEUE_FRAMES = 4  # cap of queued frames (1280x720 x2 + 1920x1920 RGB ≈ 16.6 MB per frame -> <= 66 MB)
# cap of a queue put or finish wait; beyond it the write counts as stalled (measured ≈ 8 s/episode)
STALL_S = 600.0
_END = object()
_ABORT = object()


def check_device(dev) -> None:
    """Premise that the next render does not overwrite a queued frame: true only when the sensor buffer is on the GPU
    and .cpu() makes a new copy."""
    if not str(dev).startswith("cuda"):
        raise SystemExit(
            f"{MARK} the background write needs the session device cuda (sensor buffer .cpu() = a new "
            f"copy): device {dev}"
        )


class EpisodeWriter:
    """mp4 and depth writing of one episode — 4-way parallel threads (bit-identical bytes, 3x faster flush)."""

    def __init__(self, out: Path, n: int, videos: tuple, fps: int, depth_file: str):
        LG.require(f"render.writer.EpisodeWriter({Path(out).name})")
        self.out, self.n, self.videos, self.fps, self.depth_file = Path(out), int(n), tuple(videos), fps, depth_file
        self.out.mkdir(parents=True, exist_ok=True)
        self._vqs: dict[str, queue.Queue] = {v: queue.Queue(maxsize=QUEUE_FRAMES) for v in self.videos}
        self._dq: queue.Queue = queue.Queue(maxsize=QUEUE_FRAMES)
        self.err: BaseException | None = None
        self._err_lock = threading.Lock()
        self.depth_info: dict | None = None
        self.frames = 0
        self._vframes: dict[str, int] = dict.fromkeys(self.videos, 0)
        self._vcodec: dict[str, str] = dict.fromkeys(self.videos, "libx264")
        self._dframes = 0
        self._vwork: dict[str, float] = dict.fromkeys(self.videos, 0.0)
        self._vclose: dict[str, float] = dict.fromkeys(self.videos, 0.0)
        self._dwork = 0.0
        self._zwork = 0.0
        self._zlevel = zstd_level()
        self.work = {"mp4": 0.0, "depth": 0.0, "close": 0.0, "zstd": 0.0}
        self.wait_frames, self.wait_end, self.qmax, self.added = 0.0, 0.0, 0, 0
        self.nice, self.aborted = os.getpriority(os.PRIO_PROCESS, 0), False
        self._ths: list[threading.Thread] = []
        for v in self.videos:
            th = threading.Thread(
                target=self._run_video, args=(v,), name=f"collect_wr_{v}:{self.out.name}", daemon=True
            )
            th.start()
            self._ths.append(th)
        dth = threading.Thread(target=self._run_depth, name=f"collect_wr_depth:{self.out.name}", daemon=True)
        dth.start()
        self._ths.append(dth)

    def _set_err(self, e: BaseException) -> None:
        with self._err_lock:
            if self.err is None:
                self.err = e

    def _put_q(self, q: queue.Queue, item) -> None:
        c = time.perf_counter()
        try:
            q.put(item, timeout=STALL_S)
        except queue.Full:
            raise SystemExit(f"{MARK} write stalled: queue did not drain for {STALL_S:.0f} s · {self.out}") from None
        self.wait_frames += time.perf_counter() - c
        self.qmax = max(self.qmax, q.qsize())

    def _put(self, item) -> None:
        if item is _END or item is _ABORT:
            for v in self.videos:
                self._put_q(self._vqs[v], item)
            self._put_q(self._dq, item)
            return
        for v in self.videos:
            self._put_q(self._vqs[v], item[v])
        self._put_q(self._dq, item["depth_m"])

    # ── main thread ──────────────────────────────────────────────────────────
    def add(self, cap: dict) -> None:
        LG.require("render.writer.EpisodeWriter.add")
        self._raise_if_failed()
        self._put(cap)
        self.added += 1

    def seal(self) -> None:
        self._raise_if_failed()
        self._put(_END)

    def abort(self) -> None:
        """Stop early (e.g. brightness-gate early abort), closing partial mp4s and skipping zstd compression."""
        self._raise_if_failed()
        self.aborted = True
        self._put(_ABORT)

    def wait(self) -> dict:
        c = time.perf_counter()
        deadline = c + STALL_S
        for th in self._ths:
            rem = max(0.01, deadline - time.perf_counter())
            th.join(rem)
            if th.is_alive():
                raise SystemExit(f"{MARK} write stalled: not done within {STALL_S:.0f} s · {self.out}")
        self.wait_end = time.perf_counter() - c
        self._raise_if_failed()
        self.frames = self._dframes
        if not self.aborted:
            for v in self.videos:
                if self._vframes[v] != self.n:
                    raise SystemExit(
                        f"{MARK} write failed ({v}): frames {self._vframes[v]} != plan {self.n} · {self.out}"
                    )
            if self._dframes != self.n:
                raise SystemExit(f"{MARK} write failed (depth): frames {self._dframes} != plan {self.n} · {self.out}")
        self.work["mp4"] = sum(self._vwork.values())
        self.work["close"] = sum(self._vclose.values())
        self.work["depth"] = self._dwork
        self.work["zstd"] = self._zwork
        busy = sum(self.work.values())
        return {
            "depth": self.depth_info,
            "frames": self.frames,
            "aborted": self.aborted,
            "work": {k: round(v, 2) for k, v in self.work.items()},
            "busy_s": round(busy, 2),
            "wait_frames_s": round(self.wait_frames, 2),
            "wait_end_s": round(self.wait_end, 2),
            "overlap_s": round(busy - self.wait_frames - self.wait_end, 2),
            "qmax": self.qmax,
            "queue_frames": QUEUE_FRAMES,
            "nice": self.nice,
            "video_codec": dict(self._vcodec),
            "zstd_level": self._zlevel,
        }

    def _raise_if_failed(self) -> None:
        if self.err is not None:
            raise SystemExit(
                f"{MARK} write failed (background): {type(self.err).__name__}: {self.err} · {self.out}"
            ) from self.err

    # ── per-camera background video thread ───────────────────────────────────
    def _run_video(self, v: str) -> None:
        global _NVENC_RUNTIME_FAILED
        import imageio

        q = self._vqs[v]
        clk = time.perf_counter
        out_mp4 = self.out / f"{v}.mp4"
        w = None
        ended = False
        aborted = False
        try:
            args, ff_exe = mp4_args()
            if ff_exe is not None:
                with _NVENC_LOCK:
                    if not os.environ.get("IMAGEIO_FFMPEG_EXE"):
                        os.environ["IMAGEIO_FFMPEG_EXE"] = ff_exe
            using_nvenc = args.get("codec") == "h264_nvenc"
            self._vcodec[v] = str(args.get("codec", "libx264"))
            w = imageio.get_writer(str(out_mp4), fps=self.fps, **args)
            while True:
                item = q.get()
                if item is _END:
                    ended = True
                    break
                if item is _ABORT:
                    ended = True
                    aborted = True
                    break
                c = clk()
                if using_nvenc and self._vframes[v] == 0:
                    try:
                        w.append_data(item)
                    except Exception:  # noqa: BLE001 — fallback cleanly to libx264 on NVENC init/session cap error
                        with contextlib.suppress(Exception):
                            w.close()
                        out_mp4.unlink(missing_ok=True)
                        with _NVENC_LOCK:
                            _NVENC_RUNTIME_FAILED = True
                        using_nvenc = False
                        self._vcodec[v] = "libx264"
                        w = imageio.get_writer(str(out_mp4), fps=self.fps, **MP4_ARGS)
                        w.append_data(item)
                else:
                    w.append_data(item)
                self._vwork[v] += clk() - c
                self._vframes[v] += 1
            c = clk()
            w.close()
            w = None
            self._vclose[v] = clk() - c
            if aborted:
                out_mp4.unlink(missing_ok=True)
            elif self._vframes[v] != self.n:
                raise RuntimeError(f"{v} frames {self._vframes[v]} != plan {self.n}")
        except BaseException as e:  # noqa: BLE001
            self._set_err(e)
            if w is not None:
                with contextlib.suppress(Exception):
                    w.close()
            while not ended:
                ended = q.get() in (_END, _ABORT)

    # ── background depth + zstd thread ───────────────────────────────────────
    def _run_depth(self) -> None:
        import numpy as np

        from dexengine.record.render import cameras as CC

        q = self._dq
        clk = time.perf_counter
        zs = None
        ended = False
        aborted = False
        frame_shape: tuple[int, ...] | None = None
        try:
            while True:
                item = q.get()
                if item is _END:
                    ended = True
                    break
                if item is _ABORT:
                    ended = True
                    aborted = True
                    break
                c = clk()
                d = np.ascontiguousarray(CC.depth_to_png16(item), dtype=np.uint16)
                if self._dframes >= self.n:
                    raise IndexError(f"frame {self._dframes} >= plan {self.n}")
                if frame_shape is None:
                    frame_shape = d.shape
                    zs = _open_zstd_stream(self.out / self.depth_file, (self.n, *frame_shape))
                elif d.shape != frame_shape:
                    raise ValueError(f"depth frame shape {d.shape} != expected {frame_shape}")
                c2 = clk()
                self._dwork += c2 - c
                assert zs is not None
                zs.write_frame(d)
                self._zwork += clk() - c2
                self._dframes += 1
            if aborted:
                if zs is not None:
                    zs.abort()
                    zs = None
                self.depth_info = {"frames": 0, "bytes": 0, "raw_bytes": 0}
                return
            if self._dframes != self.n:
                raise RuntimeError(f"depth frames {self._dframes} != plan {self.n}")
            if zs is None:
                raise RuntimeError(f"depth stream never started ({self._dframes}/{self.n} frames)")
            c = clk()
            self.depth_info = zs.finish()
            zs = None
            self._zwork += clk() - c
        except BaseException as e:  # noqa: BLE001
            self._set_err(e)
            if zs is not None:
                with contextlib.suppress(Exception):
                    zs.abort()
            while not ended:
                ended = q.get() in (_END, _ABORT)


def line(r: dict, out: Path, mode: str) -> str:
    """One marker line: proof the write ran in the background · wait = seconds the main thread was blocked · overlap =
    background work - wait."""
    import resource

    w = r["work"]
    return (
        f"{MARK} background write ({mode}) · background work {r['busy_s']:.1f} s (mp4 {w['mp4']:.1f} · depth "
        f"conversion {w['depth']:.1f} · close {w['close']:.1f} · compression {w['zstd']:.1f}) · wait "
        f"{r['wait_frames_s'] + r['wait_end_s']:.1f} s (during frames {r['wait_frames_s']:.1f} · end "
        f"{r['wait_end_s']:.1f}) · overlap {r['overlap_s']:.1f} s · "
        f"queue max {r['qmax']}/{r['queue_frames']} · nice {r['nice']} · max RSS "
        f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.2f} GB · {out}"
    )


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


def _npy_bytes(arr) -> bytes:
    import numpy as np

    b = io.BytesIO()
    np.save(b, arr, allow_pickle=False)
    return b.getvalue()


def _npy_header(shape: tuple[int, ...], dtype) -> bytes:
    """Exact .npy v1.0 header bytes matching np.save(..., allow_pickle=False) for streaming compression."""
    import numpy as np
    from numpy.lib import format as npy_fmt

    b = io.BytesIO()
    npy_fmt.write_array_header_1_0(b, {"descr": np.dtype(dtype).str, "fortran_order": False, "shape": shape})
    return b.getvalue()


class _StreamZstd:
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
        if self.proc.stdin is not None and not self.proc.stdin.closed:
            self.proc.stdin.close()
        rc = self.proc.wait()
        if rc != 0:
            self.tmp.unlink(missing_ok=True)
            raise RuntimeError(f"[COLLECT_DEPTH] zstd stream failed rc={rc}: {self.path}")
        chk = subprocess.run([_zstd_bin(), "-q", "-t", str(self.tmp)], capture_output=True)
        if chk.returncode != 0:
            self.tmp.unlink(missing_ok=True)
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


def _open_zstd_stream(path: Path, shape: tuple[int, ...], level: int | None = None) -> _StreamZstd:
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
    tmp = p.with_name(f".{p.name}.tmp{os.getpid()}")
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
    assert proc.stdin is not None
    proc.stdin.write(hdr)
    zs = _StreamZstd()
    zs.path, zs.frames, zs.raw_bytes, zs.tmp, zs.proc = p, int(shape[0]), raw_bytes, tmp, proc
    return zs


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

    lvl = zstd_level() if level is None else int(level)
    path = Path(path)
    if not str(path).endswith(EXT):
        raise ValueError(f"[COLLECT_DEPTH] a depth file must end with {EXT}: {path}")
    a = np.ascontiguousarray(depth_mm)
    if a.dtype != np.uint16 or a.ndim != 3:
        raise ValueError(f"[COLLECT_DEPTH] depth must be uint16 [N, H, W]: {a.dtype} {a.shape}")
    raw = _npy_bytes(a)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    subprocess.run(
        [
            _nice_bin(),
            "-n",
            str(ZSTD_NICE),
            _zstd_bin(),
            "-q",
            "-f",
            f"-{lvl}",
            f"-T{zstd_threads()}",
            f"--stream-size={len(raw)}",
            "-o",
            str(tmp),
        ],
        input=raw,
        check=True,
    )
    # Verify compressed frame integrity via zstd's xxHash content checksum without piping 212 MB back to Python.
    chk = subprocess.run([_zstd_bin(), "-q", "-t", str(tmp)], capture_output=True)
    if chk.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"[COLLECT_DEPTH] zstd integrity check failed: {path}")
    os.replace(tmp, path)
    return {"bytes": path.stat().st_size, "raw_bytes": len(raw), "frames": int(a.shape[0])}


def read(path: Path):
    """Depth file -> uint16 [N, H, W] (new *.npy.zst, old *.npz)."""
    import numpy as np

    path = Path(path)
    if str(path).endswith(EXT):
        return np.load(io.BytesIO(_decompress(path)), allow_pickle=False)
    if path.suffix == LEGACY_EXT:
        return np.load(path)["depth_mm"]
    raise ValueError(f"[COLLECT_DEPTH] unknown depth format: {path}")


def frames(path: Path) -> int:
    """Frame count of a depth file (reads only the npy header)."""
    import zipfile

    path = Path(path)
    if str(path).endswith(EXT):
        try:
            import zstandard
        except ImportError:
            return int(read(path).shape[0])
        with open(path, "rb") as f, zstandard.ZstdDecompressor().stream_reader(f) as r:
            return _header_rows(io.BytesIO(r.read(4096)))
    if path.suffix == LEGACY_EXT:
        with zipfile.ZipFile(path) as z, z.open("depth_mm.npy") as f:
            return _header_rows(f)
    raise ValueError(f"[COLLECT_DEPTH] unknown depth format: {path}")


def _header_rows(f) -> int:
    import numpy as np

    ver = np.lib.format.read_magic(f)
    rd = np.lib.format.read_array_header_1_0 if ver == (1, 0) else np.lib.format.read_array_header_2_0
    return int(rd(f)[0][0])


_PLACE_SHA_IDX: dict = {}  # str(dir) -> {(size, sha256): Path}


def _file_sha256(p: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def place(src: Path, dst: Path) -> str | None:
    """Put depth file src at the dataset place dst: O(1) SHA-256 hardlink dedup + same-FS hardlink."""
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dkey = str(dst.parent.resolve())
    idx = _PLACE_SHA_IDX.get(dkey)
    if idx is None:
        idx = {}
        for q in sorted(dst.parent.glob(f"*{EXT}")):
            if q.name != dst.name:
                qs = q.stat().st_size
                idx.setdefault((qs, _file_sha256(q)), q)
        if len(_PLACE_SHA_IDX) > 32:
            _PLACE_SHA_IDX.clear()
        _PLACE_SHA_IDX[dkey] = idx
    size = src.stat().st_size
    sig = (size, _file_sha256(src))
    same = idx.get(sig)
    if same is not None and (not same.exists() or same.name == dst.name):
        same = None
    if same is not None and dst.exists() and os.path.samefile(same, dst):
        return same.name
    tmp = dst.with_name(dst.name + ".tmp")
    if tmp.exists():
        tmp.unlink()
    if same is not None:
        os.link(same, tmp)
    else:
        try:
            os.link(src, tmp)
        except OSError:
            shutil.copy2(src, tmp)
    os.replace(tmp, dst)
    if tmp.exists():
        tmp.unlink()
    if same is None:
        idx.setdefault(sig, dst)
    return same.name if same is not None else None
