"""The look of every scene: look D (dexengine.record.looks.look_d) is part of the scene definition — the one builder.

Training, judging, the stage-1 trajectory record, the record render (stage 2, the camera reference render, E5) and
the pose still build their env through one class, dexengine.rl.tasks.env_base.EvalEnv (every gym id of
dexengine.rl.tasks.registry). Isaac Lab's ManagerBasedEnv.__init__ builds and clones the scene, stores the event
manager, then starts physics (sim.reset parses the stage). Isaac Lab's own hook in that gap ("prestartup" events)
refuses replicated scenes, so EvalEnv calls apply() where the event manager is stored: the scene exists, physics has
not seen the stage. The look's prims are therefore in the stage PhysX parses, and they carry no physics (look_d.build
strips the props' physics schemas before physics starts; tests/record/test_scene_look.py checks the layer).

Mode — the switch look_train_lite (DEXENGINE_LOOK_TRAIN_LITE, dexengine.rl.tasks.switches, default off); who may turn
it on is dexengine.rl.app.look_lite (checked before Kit by dexengine/rl/cli.py and again here):
  full        every process: look D complete; sets the frame-guard token (dexengine.record.looks.look_guard)
  train-lite  training and judge processes only (not the stage-1 trajectory record): the parts of
              look_d.TRAIN_LITE_DROP are not built; physics identical; no token, so a frame write dies
The launcher sets the switch off for replay, record and render processes (dexengine.rl.launch.modes.FULL_LOOK).
Marker: ``[SCENE_LOOK] mode=<full|train-lite> · dropped=<parts|-> · entry=<entry> · stage=<root layer>``.
"""

from __future__ import annotations

import os

_ATTR = "_scene_look"  # the env attribute apply() writes and require() reads


def apply(env) -> str:
    """Apply the look to the env's built stage (called once by EvalEnv, before physics starts). -> marker line."""
    from dexengine.record.looks import look_d as LD
    from dexengine.record.looks import look_guard as LG
    from dexengine.rl import app as TK

    if getattr(env, _ATTR, None) is not None:
        raise SystemExit(f"{TK.LOOK_MARK} the look was already applied to this env — the scene build applies it once")
    try:
        lite = TK.look_lite(os.environ)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    stage = env.scene.stage
    LD.apply(stage, lite=lite)
    if not lite and int(getattr(env, "num_envs", 1)) > 1:
        from dexengine.record.render import batched as BR

        if BR.batch_envs() > 1:
            BR.clone_room_prims(stage, env.scene.env_origins, lite=False)
    rec = {"lite": lite, "stage": LG.stage_key(stage)}
    setattr(env, _ATTR, rec)
    line = (
        f"{TK.LOOK_MARK} mode={'train-lite' if lite else 'full'} · "
        f"dropped={','.join(LD.TRAIN_LITE_DROP) if lite else '-'} · entry={TK.entry_of(os.environ)} · "
        f"stage={rec['stage']}"
    )
    print(line, flush=True)
    return line


def require(env) -> None:
    """Proof that the scene build applied the look to this env's stage (EvalEnv, before its managers load)."""
    from dexengine.record.looks import look_guard as LG
    from dexengine.rl import app as TK

    rec = getattr(env, _ATTR, None)
    key = LG.stage_key(env.scene.stage)
    if rec is None or rec["stage"] != key:
        raise SystemExit(
            f"{TK.LOOK_MARK} the env's stage {key} was built without the scene look (record: {rec}) — every env "
            "applies it in dexengine.rl.tasks.env_base.EvalEnv before physics starts"
        )
