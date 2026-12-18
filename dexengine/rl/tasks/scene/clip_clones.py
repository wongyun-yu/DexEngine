"""Keep every cloned asset aligned with its motion clip under the Lab 3.1 cloner."""

from __future__ import annotations


def cyclic(weights, num_clones):
    import numpy as np

    return np.arange(num_clones, dtype=np.int64) % len(weights)


def zipped_worlds(slots):
    """Slot i owns a range of indices in the flattened prototype list.

    A static prop is shared across clips. Every varying slot must use the
    same ordered roster. Materializing their Cartesian product would make
    a 61-clip scene with 27 slots intractable and mix unrelated objects.
    """
    sizes = {len(s) for s in slots if len(s) != 1}
    if len(sizes) > 1 or 0 in sizes:
        raise ValueError(f"Scene variants disagree on clip count: {sorted(sizes)}")
    return tuple(tuple(s[i % len(s)] for s in slots) for i in range(next(iter(sizes), 1)))


def clip_plan(scene, cfgs):
    from isaaclab import cloner

    slots = []
    offset = 0
    for cfg in cfgs:
        spawn = getattr(cfg, "spawn", None)
        count = cloner.num_spawn_variants(spawn)
        if hasattr(cfg, "cloning_contexts"):
            # Kit still makes complete USD copies. PhysX must parse the final
            # per-env collision edits instead of replicating a physics template.
            cfg.cloning_contexts = ()
        if spawn is not None and cloner.path.match(cfg.prim_path, scene.cloner_cfg.clone_template) is not None:
            slots.append(range(offset, offset + count))
        offset += count
    scene.cloner_cfg.clone_strategy = cyclic
    scene.cfg.replicate_physics = False
    worlds = zipped_worlds(slots)
    print(f"[CLIP_CLONES] {len(worlds)} worlds, {len(slots)} slots, cyclic, USD copies", flush=True)
    return cfgs, worlds, None
