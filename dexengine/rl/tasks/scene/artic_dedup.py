"""Deduplicate aliased articulations in InteractiveScene.{write_data_to_sim,update,reset}."""

from __future__ import annotations

from dexengine.rl import lab_api as _lab


def install_scene_artic_dedup(scene) -> None:
    """Iterate unique articulation objects in InteractiveScene hot loops while preserving lookup aliases.

    ``EvalEnv.load_managers`` injects ``right_hand``/``left_hand`` aliases into ``scene._articulations`` so MDP terms
    can resolve them via ``scene[...]``. Without deduplication, ``InteractiveScene`` calls ``write_data_to_sim()``,
    ``update(dt)`` and ``reset()`` twice per substep on every aliased articulation.
    """
    if getattr(scene, "_dex_artic_dedup_installed", False):
        return
    if _lab.LAB3:
        # Extras participate in scene[name] lookup without being stepped.
        # Keep Lab's native sensor batching, rendering and masked resets.
        aliases = {
            "right_hand": scene["robot"],
            "left_hand": scene._articulations.get("robot_left", scene["robot"]),
        }
        if aliases.keys() & scene._extras.keys():
            raise ValueError("Hand alias conflicts with an existing scene extra")
        scene._extras.update(aliases)
        scene._dex_hand_aliases = aliases
        scene._dex_artic_dedup_installed = True
        return
    _install_legacy_hooks(scene)


def _install_legacy_hooks(scene):
    cache = [-1, ()]

    def _unique_artics():
        arts = scene._articulations
        if len(arts) != cache[0]:
            cache[0] = len(arts)
            cache[1] = tuple({id(a): a for a in arts.values()}.values())
        return cache[1]

    def _write_data_to_sim():
        for a in _unique_artics():
            a.write_data_to_sim()
        for o in scene._deformable_objects.values():
            o.write_data_to_sim()
        for o in scene._rigid_objects.values():
            o.write_data_to_sim()
        for o in scene._surface_grippers.values():
            o.write_data_to_sim()
        for o in scene._rigid_object_collections.values():
            o.write_data_to_sim()

    def _update(dt: float) -> None:
        for a in _unique_artics():
            a.update(dt)
        for o in scene._deformable_objects.values():
            o.update(dt)
        for o in scene._rigid_objects.values():
            o.update(dt)
        for o in scene._rigid_object_collections.values():
            o.update(dt)
        for o in scene._surface_grippers.values():
            o.update(dt)
        force = not scene.cfg.lazy_sensor_update
        for s in scene._sensors.values():
            s.update(dt, force_recompute=force)

    def _reset(env_ids=None):
        for a in _unique_artics():
            a.reset(env_ids)
        for o in scene._deformable_objects.values():
            o.reset(env_ids)
        for o in scene._rigid_objects.values():
            o.reset(env_ids)
        for o in scene._surface_grippers.values():
            o.reset(env_ids)
        for o in scene._rigid_object_collections.values():
            o.reset(env_ids)
        for s in scene._sensors.values():
            s.reset(env_ids)

    scene.write_data_to_sim = _write_data_to_sim
    scene.update = _update
    scene.reset = _reset
    scene._dex_artic_dedup_installed = True
