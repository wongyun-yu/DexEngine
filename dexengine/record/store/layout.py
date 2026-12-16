"""LeRobot episode paths shared by writers, metadata, verification and dataset readers."""

from __future__ import annotations

from pathlib import Path

from dexengine.record.render.depth import EXT

CHUNKS_SIZE = 1000
DATA_PATH = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
VIDEO_PATH = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
DEPTH_KEY = "observation.depth.ego_left"
DEPTH_PATH = "depth/chunk-{episode_chunk:03d}/" + DEPTH_KEY + "/episode_{episode_index:06d}" + EXT
FORCE_PATH = "forces/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.npz"
HEAD_VIEW_PATH = "head_view/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.npz"


def episode_path(tmpl: str, i: int, *, chunks_size: int = CHUNKS_SIZE, **kw) -> str:
    """Use the global episode number within each LeRobot chunk."""
    return tmpl.format(episode_chunk=int(i) // int(chunks_size), episode_index=int(i), **kw)


def episode_file(ds: Path, info: dict, tmpl: str, i: int, **kw) -> Path:
    """Read the chunk size from a dataset that may have been merged or repartitioned."""
    return ds / episode_path(tmpl, i, chunks_size=info["chunks_size"], **kw)
