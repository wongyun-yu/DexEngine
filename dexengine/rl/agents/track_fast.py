"""Zero-sync GPU reward/timestep tracker replacing skrl.Agent.record_transition's per-step CUDA syncs.

Upstream skrl's Agent.record_transition calls ``nonzero()`` + two ``.tolist()`` + three ``.item()`` on EVERY rollout
step (192 blocking GPU->CPU syncs per 32-step iteration on rank 0). Here we accumulate cumulative episode rewards,
timesteps, done flags, and step min/max/mean on GPU with zero syncs during rollout and flush once per rollout
(or on-demand before ``write_tracking_data`` / ``snapshot_metrics``), preserving exact ``_track_rewards`` /
``_track_timesteps`` (last-100 finished episodes) and ``tracking_data`` semantics.
"""

from __future__ import annotations

import copy

import numpy as np
import torch


def record_transition_fast(
    agent,
    rewards: torch.Tensor,
    terminated: torch.Tensor,
    truncated: torch.Tensor,
    timestep: int = 0,
) -> None:
    """Zero-sync GPU replacement for ``skrl.agents.torch.Agent.record_transition``."""
    if getattr(agent, "write_interval", 0) <= 0:
        return
    if agent._cumulative_rewards is None:
        agent._cumulative_rewards = torch.zeros_like(rewards, dtype=torch.float32)
        agent._cumulative_timesteps = torch.zeros_like(rewards, dtype=torch.int32)
    n_envs = rewards.shape[0]
    dev = rewards.device
    buf = getattr(agent, "_rt_buf", None)
    if buf is None or buf["done"].shape[1] != n_envs or buf["done"].device != dev:
        cap = max(1, int(getattr(agent, "_rollouts", 32) or 32))
        buf = agent._rt_buf = {
            "done": torch.zeros((cap, n_envs), dtype=torch.bool, device=dev),
            "rew": torch.empty((cap, n_envs), dtype=torch.float32, device=dev),
            "ts": torch.empty((cap, n_envs), dtype=torch.int32, device=dev),
            "inst": torch.empty((cap, 3), dtype=torch.float32, device=dev),
            "count": 0,
            "last_ts": 0,
        }
    agent._cumulative_rewards.add_(rewards)
    agent._cumulative_timesteps.add_(1)
    done = terminated.bool() | truncated.bool()
    slot = buf["count"]
    buf["done"][slot].copy_(done.view(-1))
    buf["rew"][slot].copy_(agent._cumulative_rewards.view(-1))
    buf["ts"][slot].copy_(agent._cumulative_timesteps.view(-1))
    buf["inst"][slot, 0] = rewards.max()
    buf["inst"][slot, 1] = rewards.min()
    buf["inst"][slot, 2] = rewards.mean()
    buf["count"] = slot + 1
    buf["last_ts"] = int(timestep)
    agent._cumulative_rewards.masked_fill_(done, 0.0)
    agent._cumulative_timesteps.masked_fill_(done, 0)
    if buf["count"] >= buf["done"].shape[0]:
        flush_reward_tracker(agent)


def flush_reward_tracker(agent) -> None:
    """Drain buffered GPU episode rewards/timesteps into skrl's ``_track_rewards`` / ``tracking_data`` (1 sync)."""
    buf = getattr(agent, "_rt_buf", None)
    if buf is None or buf["count"] == 0:
        return
    n = buf["count"]
    buf["count"] = 0
    inst = buf["inst"][:n].cpu().tolist()
    td = agent.tracking_data
    td_max = td["Reward / Instantaneous reward (max)"]
    td_min = td["Reward / Instantaneous reward (min)"]
    td_mean = td["Reward / Instantaneous reward (mean)"]
    for mx, mn, av in inst:
        td_max.append(mx)
        td_min.append(mn)
        td_mean.append(av)

    done_flat = buf["done"][:n].reshape(-1)
    idx = done_flat.nonzero(as_tuple=False).squeeze(-1)
    if idx.numel() > 0:
        maxlen = getattr(agent._track_rewards, "maxlen", None) or 100
        if idx.numel() > maxlen:
            idx = idx[-maxlen:]
        r_done = buf["rew"][:n].reshape(-1).index_select(0, idx).cpu().tolist()
        t_done = buf["ts"][:n].reshape(-1).index_select(0, idx).cpu().tolist()
        agent._track_rewards.extend(r_done)
        agent._track_timesteps.extend(t_done)

    if len(agent._track_rewards):
        tr = np.asarray(agent._track_rewards, dtype=np.float32)
        tt = np.asarray(agent._track_timesteps, dtype=np.float32)
        mean_r = float(tr.mean())
        td["Reward / Total reward (max)"].append(float(tr.max()))
        td["Reward / Total reward (min)"].append(float(tr.min()))
        td["Reward / Total reward (mean)"].append(mean_r)
        td["Episode / Total timesteps (max)"].append(float(tt.max()))
        td["Episode / Total timesteps (min)"].append(float(tt.min()))
        td["Episode / Total timesteps (mean)"].append(float(tt.mean()))
        best = getattr(agent, "checkpoint_best_modules", None)
        if isinstance(best, dict) and getattr(agent, "checkpoint_interval", 0) > 0:
            if mean_r > best.get("reward", float("inf")):
                best["timestep"] = buf.get("last_ts", 0)
                best["reward"] = mean_r
                best["saved"] = False
                best["modules"] = {
                    k: copy.deepcopy(agent._get_internal_value(m)) for k, m in agent.checkpoint_modules.items()
                }
