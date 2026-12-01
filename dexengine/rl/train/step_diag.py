"""Per-step episode and termination counters, accumulated on the GPU without a per-step sync."""

import torch


def install_step_diag(*, num_envs, raw_env, runner):
    """Per-step episode/termination counters accumulated on the GPU (patched ``record_transition``)."""
    # snapshot_metrics reads body positions of this side (fixed to "right", also for left-uni runs).
    side = "right"
    raw_env.scene["right_hand"]  # unused lookup, kept: it raises KeyError on a scene without a right_hand entity
    traj_mgr = raw_env.trajectory_manager

    diag = {
        "total_episodes": 0,
        "early_terminations": 0,
        "timeouts": 0,
        "ep_lengths_sum": 0.0,
        "chunk_episodes": 0,
        "chunk_early": 0,
        "chunk_timeouts": 0,
        "chunk_ep_len_sum": 0.0,
        "chunk_progress_sum": 0.0,  # sum of (start+ep_len)/clip_length per terminated episode
        "chunk_f0_episodes": 0,
        "chunk_f0_early": 0,
        "chunk_rsi_episodes": 0,
        "chunk_rsi_early": 0,
    }
    history = []
    from skrl import config as _skrl_cfg

    if _skrl_cfg.torch.is_distributed and int(_skrl_cfg.torch.rank) != 0:
        return (lambda: None), diag, history, side, traj_mgr
    ep_len_tracker = torch.zeros(num_envs, device=raw_env.device, dtype=torch.long)
    ep_start_frame = torch.zeros(num_envs, device=raw_env.device, dtype=torch.long)

    original_record = runner.agent.record_transition

    return _install_step_counters(
        raw_env, runner, diag, ep_len_tracker, ep_start_frame, history, original_record, side, traj_mgr
    )


def _install_step_counters(
    raw_env, runner, diag, ep_len_tracker, ep_start_frame, history, original_record, side, traj_mgr
):
    """Step diagnostics accumulate in GPU tensors without a sync (int64 counts + float32 progress; no FP64 kernels).
    A consumer (the periodic eval block, the end-of-training summary) collects them right before reading (one sync).
    """
    _tm_fd = raw_env.termination_manager
    _fd_nt_idx = [i for i, c in enumerate(_tm_fd._term_cfgs) if not c.time_out]
    _fd_nt_names = [_tm_fd._term_names[i] for i in _fd_nt_idx]
    for _n in _fd_nt_names:
        diag.setdefault(f"chunk_term_{_n}", 0)
    diag.setdefault("chunk_term_object_tracking_pos", 0)
    diag.setdefault("chunk_term_object_tracking_rot", 0)
    _fd_idx_t = torch.tensor(_fd_nt_idx, device=raw_env.device, dtype=torch.long)
    _fd_acc = {
        # [done, early, timeout, ep_len_sum, f0_eps, f0_early, rsi_eps, rsi_early]
        "ints": torch.zeros(8, device=raw_env.device, dtype=torch.int64),
        "prog": torch.zeros(1, device=raw_env.device, dtype=torch.float32),
        "term": torch.zeros(len(_fd_nt_idx), device=raw_env.device, dtype=torch.int64),
        "objtrack": torch.zeros(2, device=raw_env.device, dtype=torch.int64),
    }

    def _fast_diag_flush():
        """Move the GPU accumulators into ``diag`` (one sync); call right before reading ``diag``."""
        iv = _fd_acc["ints"].cpu().tolist()
        prog = float(_fd_acc["prog"].item())
        termv = _fd_acc["term"].cpu().tolist()
        objv = _fd_acc["objtrack"].cpu().tolist()
        _fd_acc["ints"].zero_()
        _fd_acc["prog"].zero_()
        _fd_acc["term"].zero_()
        _fd_acc["objtrack"].zero_()
        nd, ne, nt = int(iv[0]), int(iv[1]), int(iv[2])
        diag["total_episodes"] += nd
        diag["early_terminations"] += ne
        diag["timeouts"] += nt
        diag["chunk_episodes"] += nd
        diag["chunk_early"] += ne
        diag["chunk_timeouts"] += nt
        diag["ep_lengths_sum"] += float(iv[3])
        diag["chunk_ep_len_sum"] += float(iv[3])
        diag["chunk_progress_sum"] += prog
        diag["chunk_f0_episodes"] += int(iv[4])
        diag["chunk_f0_early"] += int(iv[5])
        diag["chunk_rsi_episodes"] += int(iv[6])
        diag["chunk_rsi_early"] += int(iv[7])
        for _n, _v in zip(_fd_nt_names, termv, strict=True):
            if _v:
                diag[f"chunk_term_{_n}"] += int(_v)
        diag["chunk_term_object_tracking_pos"] += int(objv[0])
        diag["chunk_term_object_tracking_rot"] += int(objv[1])

    return _install_record_hook(
        raw_env,
        runner,
        _fast_diag_flush,
        _fd_acc,
        _fd_idx_t,
        _tm_fd,
        diag,
        ep_len_tracker,
        ep_start_frame,
        history,
        original_record,
        side,
        traj_mgr,
    )


def _install_record_hook(
    raw_env,
    runner,
    _fast_diag_flush,
    _fd_acc,
    _fd_idx_t,
    _tm_fd,
    diag,
    ep_len_tracker,
    ep_start_frame,
    history,
    original_record,
    side,
    traj_mgr,
):
    """Wrap record_transition with the per-step episode/termination counters."""

    def patched_record(states, actions, rewards, next_states, terminated, truncated, infos, timestep, timesteps):
        result = original_record(
            states, actions, rewards, next_states, terminated, truncated, infos, timestep, timesteps
        )
        ep_len_tracker.add_(1)
        term = terminated.squeeze(-1).bool()
        trunc = truncated.squeeze(-1).bool()
        done = term | trunc
        early_mask = term & ~trunc  # early ⊂ done
        done_i = done.to(torch.int64)
        clip_len = traj_mgr.clip_lengths.float().clamp(min=1.0)
        progress = ((ep_start_frame.float() + ep_len_tracker.float()) / clip_len).clamp(max=1.0)
        f0_mask = ep_start_frame == 0
        _fd_acc["ints"] += torch.stack(
            [
                done_i.sum(),
                early_mask.sum(),
                trunc.sum(),
                (ep_len_tracker * done_i).sum(),
                (f0_mask & done).sum(),
                (f0_mask & early_mask).sum(),
                (~f0_mask & done).sum(),
                (~f0_mask & early_mask).sum(),
            ]
        )
        _fd_acc["prog"] += (progress * done.float()).sum()
        _fd_acc["term"] += (_tm_fd._term_dones[:, _fd_idx_t] & early_mask.unsqueeze(-1)).sum(0)
        _pf = getattr(raw_env, "_objtrack_pos_fired", None)
        _rf = getattr(raw_env, "_objtrack_rot_fired", None)
        if _pf is not None and _rf is not None:
            _fd_acc["objtrack"] += torch.stack([(_pf & early_mask).sum(), (_rf & early_mask).sum()])
        ep_len_tracker.masked_fill_(done, 0)
        ep_start_frame.copy_(torch.where(done, traj_mgr.start_frames.to(ep_start_frame.dtype), ep_start_frame))
        return result

    runner.agent.record_transition = patched_record
    return _fast_diag_flush, diag, history, side, traj_mgr
