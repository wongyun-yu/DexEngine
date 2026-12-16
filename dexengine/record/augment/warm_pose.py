"""Build the pose judge's two arm contexts on CPU before reserving a GPU.

Use the same robot assets, Python environment and HH_MESH_CACHE directory as the judge.
The collision code owns the keys and the arrays. There is no separate "ready" file.
"""

from __future__ import annotations

import argparse
import fcntl
import os
import time


def warm_pose(arm: str, hand: str) -> None:
    from dexengine.placement.collision import core as collision
    from dexengine.placement.collision import link_shapes
    from dexengine.robots import urdf_load

    cache = link_shapes.MESH_CACHE
    cache.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    print(f"[WARM_POSE] {arm}/{hand} cache={cache}", flush=True)
    # A whole fleet can share the same torso. Serialize cold builders per cache directory.
    with (cache / ".warm-pose.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        urdf_load.install()
        # Match judge.boot_pools even for a single-handed clip. The idle arm is still present.
        search = [collision.build_arm_ctx(arm, hand, side) for side in ("right", "left")]
        with collision.AP.mesh_ruler():
            for ctx in search:
                if collision.guard_ctx(ctx)["proxy"] != collision.AP.GUARD_KIND:
                    raise RuntimeError("[WARM_POSE] guard did not build the deciding mesh")
    print(f"[WARM_POSE] done {arm}/{hand} {time.monotonic() - start:.2f} s", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--hand", required=True)
    args = parser.parse_args(argv)
    os.environ.update(DEXENGINE_ARM=args.arm, DEXENGINE_HAND=args.hand, CUDA_VISIBLE_DEVICES="")
    warm_pose(args.arm, args.hand)


if __name__ == "__main__":
    main()
