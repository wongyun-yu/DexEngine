"""Render independent clips from a single bundle with one persistent Kit queue per lane."""

from __future__ import annotations

import contextlib
import copy
import os
from argparse import Namespace
from functools import partial
from queue import SimpleQueue

from dexengine.record.pipeline import render_lanes
from dexengine.record.session import launch, persist


def _lane_args(args, env, stack):
    """Scope the worker to the render pass. Keep the parent environment and all non-render sessions unchanged."""
    queue = stack.enter_context(persist.worker_queue(env["TMPDIR"]))
    runner = partial(
        persist.run,
        queue=queue,
        env=env,
        stall_s=launch.persist_stall_s(),
        timeout_s=launch.SESSION_TIMEOUT_S["render_clip"],
    )
    lane = copy.copy(args)
    lane.render_session = partial(launch.session, runner=runner)
    return lane


@contextlib.contextmanager
def clip_results(args, clips, draw):
    """Yield results in plan order, even if a later clip finishes first. Only the caller updates store metadata."""
    if not clips or not getattr(args, "lane_root", None):
        yield (draw(args, item) for item in clips)
        return

    budget = Namespace(
        render_lanes=args.render_lanes,
        gpu=args.gpu,
        max_items=len(clips),
        max_stage_conc=0,
        batch_envs=os.environ.get("V05_BATCH_ENVS", "auto"),
        need_ram_gb=0,
        ram_margin_gb=5,
        need_vram_mib=0,
        cap_vram_mib=0,
    )
    count = render_lanes.admitted_count(budget)
    print(f"[RENDER_LANES] bundle clips={len(clips)} lanes={count}", flush=True)
    with render_lanes.lane_environments(args.lane_root, count, args.kit_cache_seed) as environments:
        with contextlib.ExitStack() as stack:
            slots = SimpleQueue()
            for env in environments:
                slots.put(_lane_args(args, env, stack))

            def render(item):
                lane = slots.get()
                try:
                    return draw(lane, item)
                finally:
                    slots.put(lane)

            pool = render_lanes.lane_pool(count, "bundle-render")
            try:
                yield pool.map(render, clips)
            finally:
                pool.shutdown(wait=True, cancel_futures=True)
