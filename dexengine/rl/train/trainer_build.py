"""Resume weights, the skrl sequential trainer with iteration-preserving resume, and the curriculum-clock offset."""

import os

import torch
from skrl.trainers.torch import SequentialTrainer

from dexengine.core.arms import active_arm_name
from dexengine.core.errors import InputMissingError
from dexengine.rl.agents.models import assert_checkpoint_obs_dim
from dexengine.rl.train.agent_build import ensure_fused_adam_after_load, sync_lr_scheduler_after_load
from dexengine.rl.train.warm_start_guard import check_donor


def _sanitize_sp(
    _rm, _rv, _cur_sp, _bi_sp, sp_mode: str, sp_count: float, sp_min_var: float, sp_dead_thr: float
) -> int:
    _dead_mask = _rv < sp_dead_thr
    _n_dead = int(_dead_mask.sum().item())
    if _n_dead > 0 and sp_min_var > 0:
        _rv = _rv.clone()
        _rv[_dead_mask] = sp_min_var
    _cur_sp["running_mean"] = _rm
    _cur_sp["running_variance"] = _rv
    if "current_count" in _cur_sp:
        if sp_mode == "adapt" and sp_count > 0:
            _orig_c = float(_bi_sp.get("current_count", sp_count))
            _cur_sp["current_count"] = torch.tensor(
                min(_orig_c, sp_count),
                device=_cur_sp["current_count"].device,
                dtype=_cur_sp["current_count"].dtype,
            )
        elif "current_count" in _bi_sp:
            _cur_sp["current_count"] = _bi_sp["current_count"].to(device=_cur_sp["current_count"].device)
    return _n_dead


def _warm_start_same_emb(
    agent, _ws_path: str, _ws_ck: dict, _live_obs: int, sp_cfg: tuple, load_val: bool
) -> None:
    sp_mode, sp_count, sp_min_var, sp_dead_thr = sp_cfg
    assert_checkpoint_obs_dim(_ws_path, _live_obs, "warm_start")
    agent.policy.load_state_dict(_ws_ck["policy"], strict=True)
    _val_tag = "fresh"
    if load_val and "value" in _ws_ck and getattr(agent, "value", None) is not None:
        agent.value.load_state_dict(_ws_ck["value"], strict=True)
        _val_tag = "loaded"
    _sp_tag = "fresh"
    _has_sp = sp_mode != "fresh" and "state_preprocessor" in _ws_ck
    if _has_sp and getattr(agent, "_state_preprocessor", None) is not None:
        try:
            _bi_sp = _ws_ck["state_preprocessor"]
            _cur_sp = agent._state_preprocessor.state_dict()
            _rm = _bi_sp["running_mean"].to(
                device=_cur_sp["running_mean"].device, dtype=_cur_sp["running_mean"].dtype
            )
            _rv = _bi_sp["running_variance"].to(
                device=_cur_sp["running_variance"].device, dtype=_cur_sp["running_variance"].dtype
            )
            _n_dead = _sanitize_sp(_rm, _rv, _cur_sp, _bi_sp, sp_mode, sp_count, sp_min_var, sp_dead_thr)
            agent._state_preprocessor.load_state_dict(_cur_sp)
            _c_eff = float(_cur_sp["current_count"].item()) if "current_count" in _cur_sp else -1.0
            _sp_tag = f"{sp_mode}(cnt={_c_eff:.0e},clamped_dead={_n_dead})"
        except (KeyError, RuntimeError, TypeError, ValueError) as _e:
            _sp_tag = f"skip({_e})"
    print(
        f"[WARM_START] same-emb ({_live_obs}d) policy=loaded value={_val_tag} sp={_sp_tag} from {_ws_path}",
        flush=True,
    )


def _warm_start_bi2uni(
    agent, _ws_path: str, _ws_ck: dict, _donor_obs: int, _live_obs: int, args_cli, sp_cfg: tuple
) -> None:
    sp_mode, sp_count, sp_min_var, sp_dead_thr = sp_cfg
    _ws_side = str(getattr(args_cli, "side", os.environ.get("SIDE", "right"))).lower()
    _pfx = "trunk_l." if _ws_side == "left" else "trunk_r."
    _hpfx = "head_l." if _ws_side == "left" else "head_r."
    _bi_pol = _ws_ck["policy"]
    _cur_pol = agent.policy.state_dict()
    _mapped_n = 0
    for _k in list(_cur_pol.keys()):
        if "._idx_" in _k or "log_std" in _k:
            continue
        if _k.startswith("trunk."):
            _src_k = _k.replace("trunk.", _pfx, 1)
        elif _k.startswith("mu_head."):
            _src_k = _k.replace("mu_head.", _hpfx, 1)
        else:
            _src_k = None
        if _src_k is not None and _src_k in _bi_pol and tuple(_bi_pol[_src_k].shape) == tuple(_cur_pol[_k].shape):
            _cur_pol[_k] = _bi_pol[_src_k].to(device=_cur_pol[_k].device, dtype=_cur_pol[_k].dtype)
            _mapped_n += 1
    agent.policy.load_state_dict(_cur_pol, strict=True)
    _sp_tag = "fresh"
    _has_sp = sp_mode != "fresh" and "state_preprocessor" in _ws_ck
    if _has_sp and getattr(agent, "_state_preprocessor", None) is not None:
        try:
            _bi_sp = _ws_ck["state_preprocessor"]
            _cur_sp = agent._state_preprocessor.state_dict()
            _new_rm = _cur_sp["running_mean"].clone()
            _new_rv = _cur_sp["running_variance"].clone()
            _seen = set()
            _idx_keys = sorted(
                (_x for _x in _cur_pol if _x.startswith("trunk._idx_")),
                key=lambda _s: int(_s.split("_")[-1]),
            )
            for _ik in _idx_keys:
                _bik = _ik.replace("trunk.", _pfx, 1)
                if _bik in _bi_pol:
                    _ui = _cur_pol[_ik].long().cpu()
                    _bi_i = _bi_pol[_bik].long().cpu()
                    _new_rm[_ui] = _bi_sp["running_mean"][_bi_i].to(device=_new_rm.device, dtype=_new_rm.dtype)
                    _new_rv[_ui] = _bi_sp["running_variance"][_bi_i].to(device=_new_rv.device, dtype=_new_rv.dtype)
                    _seen.update(_ui.tolist())
            _n_dead = _sanitize_sp(_new_rm, _new_rv, _cur_sp, _bi_sp, sp_mode, sp_count, sp_min_var, sp_dead_thr)
            agent._state_preprocessor.load_state_dict(_cur_sp)
            _c_eff = float(_cur_sp["current_count"].item()) if "current_count" in _cur_sp else -1.0
            _sp_tag = f"{sp_mode}({len(_seen)}/{_live_obs},cnt={_c_eff:.0e},clamped_dead={_n_dead})"
        except (KeyError, RuntimeError, TypeError, ValueError) as _e:
            _sp_tag = f"skip({_e})"
    print(
        f"[WARM_START] bi2uni side={_ws_side} ({_donor_obs}->{_live_obs}) policy={_mapped_n} "
        f"value=fresh sp={_sp_tag} from {_ws_path}",
        flush=True,
    )


def _apply_warm_start(agent, wrapped, args_cli) -> None:
    _ws_env_ckpt = os.environ.get("DEXENGINE_WARM_START_CKPT", "")
    if not _ws_env_ckpt or args_cli.resume_from:
        return
    print(check_donor(_ws_path := os.path.abspath(_ws_env_ckpt), active_arm_name()), flush=True)  # per embodiment
    _ws_ck = torch.load(_ws_path, map_location=agent.device, weights_only=False)
    _live_obs = int(wrapped.observation_space.shape[0])
    _donor_rm = _ws_ck.get("state_preprocessor", {}).get("running_mean", None)
    _donor_obs = int(_donor_rm.shape[0]) if _donor_rm is not None else _live_obs
    _ws_load_val = os.environ.get("DEXENGINE_WARM_START_LOAD_VALUE", "0").strip() not in ("0", "false", "False", "")
    sp_cfg = (
        os.environ.get("DEXENGINE_WARM_START_SP_MODE", "adapt").strip().lower(),
        float(os.environ.get("DEXENGINE_WARM_START_SP_COUNT", "100000")),
        float(os.environ.get("DEXENGINE_WARM_START_SP_MIN_VAR", "0.01")),
        float(os.environ.get("DEXENGINE_WARM_START_SP_DEAD_THR", "1e-4")),
    )
    _has_bi_trunk = hasattr(agent.policy, "trunk") and any(k.startswith("trunk_r.") for k in _ws_ck["policy"])
    if _donor_obs == _live_obs:
        _warm_start_same_emb(agent, _ws_path, _ws_ck, _live_obs, sp_cfg, _ws_load_val)
    elif _donor_obs > _live_obs and _has_bi_trunk:
        _warm_start_bi2uni(agent, _ws_path, _ws_ck, _donor_obs, _live_obs, args_cli, sp_cfg)
    else:
        raise RuntimeError(f"[WARM_START] Incompatible obs dims: donor={_donor_obs} live={_live_obs} ({_ws_path})")
    _ws_std = float(os.environ.get("DEXENGINE_WARM_START_LOG_STD", "-1.0"))
    _reset_names = []
    with torch.no_grad():
        for _pn, _p in agent.policy.named_parameters():
            if "log_std" in _pn:
                _p.fill_(_ws_std)
                _reset_names.append(_pn)
    if _reset_names:
        print(
            f"[WARM_START] reset log_std ({', '.join(_reset_names)}) -> {_ws_std:.2f} "
            "(fresh Adam + Cosine LR + curriculum=0)",
            flush=True,
        )


def build_trainer(*, agent, env, rollouts, timesteps, wrapped, args_cli):
    """Load resume weights, build the sequential trainer (with iteration-preserving resume) and wrap it."""
    # DIAGNOSTIC: optionally resume from a checkpoint BEFORE training.
    # Use this to verify a trained policy inside the training code path
    # (bypasses run_eval and isolates eval-path bugs).
    _apply_warm_start(agent, wrapped, args_cli)

    if args_cli.resume_from:
        resume_path = os.path.abspath(args_cli.resume_from)
        print(f"[run_train] RESUMING weights from: {resume_path}")
        assert_checkpoint_obs_dim(resume_path, int(wrapped.observation_space.shape[0]), "resume_from")
        agent.load(resume_path)
        ensure_fused_adam_after_load(agent)
        sync_lr_scheduler_after_load(agent)
        print(f"[run_train] Resume OK. Running {args_cli.max_iterations} iterations...")

    # Trainer config: environment_info="" skips skrl's per-step Tensor.item() logging over infos["log"]
    # (1,600-2,080 blocking CUDA syncs/iter and an unbounded tracking_data leak on rank > 0; DexEngine reads
    # raw_env.extras["log"] directly at eval_interval in snapshot_wandb).
    from skrl import config as _skrl_cfg

    _is_worker_rank = bool(_skrl_cfg.torch.is_distributed and int(_skrl_cfg.torch.rank) != 0)
    trainer_cfg = {
        "timesteps": timesteps,
        "environment_info": "",
        "disable_progressbar": _is_worker_rank,
        "close_environment_at_exit": False,
    }

    # Create trainer (replaces the SKRL Runner)
    class _TrainRunner:
        """Thin wrapper matching Runner interface for monkey-patching compatibility."""

        def __init__(self, trainer, agent):
            self.trainer = trainer
            self.agent = agent

        def run(self):
            self.trainer.train()

    trainer = SequentialTrainer(cfg=trainer_cfg, env=wrapped, agents=agent)
    return _install_iteration_resume(agent, env, rollouts, timesteps, wrapped, args_cli, _TrainRunner, trainer)


def _install_iteration_resume(agent, env, rollouts, timesteps, wrapped, args_cli, _TrainRunner, trainer):
    """Iteration-preserving resume: the skrl trainer loops over range(initial_timestep, timesteps) and the Isaac Lab
    curricula (threshold_tightening, ...) measure progress with env.common_step_counter — set both.
    """
    _ri = int(getattr(args_cli, "resume_iteration", 0) or 0)
    if _ri > 0:
        if not args_cli.resume_from:
            raise SystemExit("--resume_iteration needs --resume_from.")
        _rs = _ri * int(rollouts)
        if _rs >= timesteps:
            raise InputMissingError(
                f"--resume_iteration {_ri} ≥ max_iterations({timesteps // int(rollouts)}) — nothing left to train."
            )
        trainer.initial_timestep = _rs
        _uenv = getattr(wrapped, "unwrapped", None) or env
        _uenv.common_step_counter = _rs
        print(
            f"[RESUME] continuing from iteration {_ri}: trainer.initial_timestep={_rs} "
            f"env.common_step_counter={_rs} (remaining {timesteps - _rs} steps = "
            f"{(timesteps - _rs) // int(rollouts)} iters; curriculum progress kept)",
            flush=True,
        )
        if getattr(agent, "optimizer", None) is not None and isinstance(
            getattr(agent, "scheduler", None), torch.optim.lr_scheduler.LambdaLR
        ):
            print(
                f"[RESUME] lr_scheduler synced: lr={agent.optimizer.param_groups[0]['lr']:.6e} "
                f"(base={agent.scheduler.base_lrs[0]:.6e})",
                flush=True,
            )

    # Resume from a checkpoint if provided
    if args_cli.resume:
        resume_path = os.path.abspath(args_cli.resume)
        # Bimanual DIM-GUARD: a bimanual run is from-scratch (24-dim
        # action, larger obs); the right-only ckpt (12-dim) is NOT a valid
        # warm-start. the learner's load() does a state_dict load that would
        # shape-mismatch or (worse) silently skip mismatched keys, leaving half
        # the policy random. Hard-error (NOT strict=False) on any encoder/mu/
        # value dim mismatch. Gated by --bimanual (off by default).
        if args_cli.bimanual:
            _live_obs = int(wrapped.observation_space.shape[0])
            _live_act = int(wrapped.action_space.shape[0])
            _ck = torch.load(resume_path, map_location="cpu", weights_only=False)
            _pol = _ck.get("policy", {}) if isinstance(_ck, dict) else {}

            def _shape_of(d, *keys):
                for k in keys:
                    if k in d:
                        return tuple(d[k].shape)
                return None

            _enc_in = _shape_of(_pol, "encoder.0.weight", "net_container.0.weight")
            _mu_out = _shape_of(_pol, "mu_head.weight", "policy_layer.weight")
            _ck_obs = _enc_in[1] if _enc_in else None
            _ck_act = _mu_out[0] if _mu_out else None
            print(f"  [RESUME DIM-GUARD] live obs={_live_obs} act={_live_act} | ckpt obs={_ck_obs} act={_ck_act}")
            if (_ck_obs is not None and _ck_obs != _live_obs) or (_ck_act is not None and _ck_act != _live_act):
                raise RuntimeError(
                    f"--resume dim mismatch (bimanual): checkpoint policy obs/act "
                    f"({_ck_obs}/{_ck_act}) != live spaces ({_live_obs}/{_live_act}). "
                    f"A right-only checkpoint CANNOT warm-start the bimanual "
                    f"policy — the bimanual agent must train from scratch (do NOT "
                    f"strict=False around this)."
                )
        print(f"  [RESUME] Loading checkpoint: {resume_path}")
        assert_checkpoint_obs_dim(resume_path, int(wrapped.observation_space.shape[0]), "resume")
        agent.load(resume_path)
        ensure_fused_adam_after_load(agent)
        sync_lr_scheduler_after_load(agent)
        print("  [RESUME] agent weights loaded successfully")

    runner = _TrainRunner(trainer, agent)
    return runner


def _resolve_curriculum_step_offset(args_cli, rollouts: int) -> int:
    """Where a continued training resumes the schedule clock (``common_step_counter`` units).

    ``--curriculum_step_offset`` wins when given. Otherwise the offset is derived from the checkpoint:

      * ``agent_<N>.pt``  -> N (the total steps when that file was saved)
      * ``best_agent.pt`` -> no number; the run folder's ``TRAIN_DONE`` sentinel records ``MI=<iterations>``, so the
        offset is ``MI x rollouts``. The sentinel is written only by a run that finished; without it the run did not
        reach its final schedule, so this returns 0 with a warning.

    0 when the launch is not a resume.
    """
    if args_cli.curriculum_step_offset is not None:
        return max(int(args_cli.curriculum_step_offset), 0)
    ck = args_cli.resume or args_cli.resume_from
    if not ck:
        return 0
    import re as _re_cso

    p = os.path.abspath(ck)
    m = _re_cso.search(r"agent_(\d+)\.pt$", os.path.basename(p))
    if m:
        n = int(m.group(1))
        print(f"[CURRICULUM CONTINUE] step {n} taken from the checkpoint name (= {n // rollouts} iter).")
        return n
    sentinel = os.path.join(os.path.dirname(os.path.dirname(p)), "TRAIN_DONE")
    try:
        with open(sentinel) as fh:
            txt = fh.read()
    except OSError:
        print(
            f"[CURRICULUM CONTINUE] WARN: {os.path.basename(p)} carries no step number and there is no "
            f"TRAIN_DONE ({sentinel}) — continuing with offset 0. The curriculum tightens again from "
            f"the start, so this is not a continued training."
        )
        return 0
    mi = _re_cso.search(r"MI=(\d+)", txt)
    if not mi:
        print("[CURRICULUM CONTINUE] WARN: TRAIN_DONE has no MI= — offset 0.")
        return 0
    n = int(mi.group(1)) * rollouts
    print(f"[CURRICULUM CONTINUE] TRAIN_DONE MI={mi.group(1)} x rollouts {rollouts} = step {n} used as the offset.")
    return n
