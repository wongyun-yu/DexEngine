"""Compiled PPO loss, GAE, analytical Gaussian sampling, and chunked critic evaluation helpers.

All helpers preserve exact mathematical parity with skrl PPO / PerSidePPO while removing wasted
``Normal.rsample()`` / duplicate ``log_prob()`` calls, (B, A) entropy allocations, per-step critic
launches during rollout, and unnecessary CPU-GPU syncs.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)
_ENTROPY_CONST = 0.5 + _HALF_LOG_2PI


def _clamp_log_std(policy, log_std: torch.Tensor) -> torch.Tensor:
    if getattr(policy, "_g_clip_log_std", False):
        return torch.clamp(log_std, policy._g_log_std_min, policy._g_log_std_max)
    return log_std


def policy_log_std_1d(policy, log_std: torch.Tensor) -> torch.Tensor:
    """Return compact 1D clamped log_std when state-independent (avoids (B, A) entropy reduction)."""
    raw = getattr(policy, "log_std_parameter", None)
    if raw is not None and raw.ndim == 1:
        return _clamp_log_std(policy, raw)
    return log_std


def current_policy_stddev(policy) -> float:
    """Live policy action stddev without relying on a cached ``Normal`` distribution object."""
    raw = getattr(policy, "log_std_parameter", None)
    if raw is not None:
        return float(_clamp_log_std(policy, raw.detach()).exp().mean().item())
    return float(policy.distribution(role="policy").stddev.mean().item())


def fast_act_gaussian(policy, states: torch.Tensor, *, split_dim: int | None = None):
    """Analytical Gaussian rollout action + log_prob (and optional per-side split) without double log_prob."""
    mu, log_std, outputs = policy.compute({"states": states}, role="policy")
    log_std = _clamp_log_std(policy, log_std)
    std = log_std.exp()
    actions = mu + std * torch.randn_like(mu)
    if getattr(policy, "_g_clip_actions", False):
        actions = torch.clamp(actions, min=policy._g_clip_actions_min, max=policy._g_clip_actions_max)
    var = std * std
    lp = -((actions - mu) ** 2) / (2.0 * var) - log_std - _HALF_LOG_2PI
    outputs["mean_actions"] = mu
    if split_dim is not None:
        lp_r = lp[..., :split_dim].sum(-1, keepdim=True)
        lp_l = lp[..., split_dim:].sum(-1, keepdim=True)
        return actions, lp_r + lp_l, lp_r, lp_l, outputs
    return actions, lp.sum(-1, keepdim=True), outputs


def _per_side_policy_fn(
    mu: torch.Tensor,
    log_std: torch.Tensor,
    log_std_ent: torch.Tensor,
    actions: torch.Tensor,
    old_lp_r: torch.Tensor,
    old_lp_l: torch.Tensor,
    adv_r: torch.Tensor,
    adv_l: torch.Tensor,
    d_r: int,
    ratio_clip: float,
    ent_scale: float,
):
    std = log_std.exp()
    var = std * std
    lp = -((actions - mu) ** 2) / (2.0 * var) - log_std - _HALF_LOG_2PI
    next_lp_r = lp[..., :d_r].sum(-1, keepdim=True)
    next_lp_l = lp[..., d_r:].sum(-1, keepdim=True)

    diff_r = next_lp_r - old_lp_r
    diff_l = next_lp_l - old_lp_l
    ratio_r = torch.exp(diff_r)
    ratio_l = torch.exp(diff_l)
    kl = ((ratio_r.detach() - 1.0) - diff_r.detach()).mean() + ((ratio_l.detach() - 1.0) - diff_l.detach()).mean()

    surr_r = adv_r * ratio_r
    surr_r_clip = adv_r * torch.clamp(ratio_r, 1.0 - ratio_clip, 1.0 + ratio_clip)
    pol_r = -torch.minimum(surr_r, surr_r_clip).mean()

    surr_l = adv_l * ratio_l
    surr_l_clip = adv_l * torch.clamp(ratio_l, 1.0 - ratio_clip, 1.0 + ratio_clip)
    pol_l = -torch.minimum(surr_l, surr_l_clip).mean()
    pol_loss = pol_r + pol_l
    ent_loss = -ent_scale * (_ENTROPY_CONST + log_std_ent.mean()) if ent_scale else pol_loss.new_zeros(())
    return kl, ent_loss, pol_loss, pol_l, pol_r


def _per_side_value_fn(
    pred_v: torch.Tensor,
    old_v: torch.Tensor,
    returns_two: torch.Tensor,
    value_clip: float,
    clip_pred_v: bool,
    val_scale: float,
):
    if clip_pred_v:
        pred_v = old_v + torch.clamp(pred_v - old_v, -value_clip, value_clip)
    return val_scale * (
        F.mse_loss(returns_two[:, 0:1], pred_v[:, 0:1]) + F.mse_loss(returns_two[:, 1:2], pred_v[:, 1:2])
    )


def _stock_policy_fn(
    mu: torch.Tensor,
    log_std: torch.Tensor,
    log_std_ent: torch.Tensor,
    actions: torch.Tensor,
    old_lp: torch.Tensor,
    adv: torch.Tensor,
    ratio_clip: float,
    ent_scale: float,
):
    std = log_std.exp()
    var = std * std
    lp = -((actions - mu) ** 2) / (2.0 * var) - log_std - _HALF_LOG_2PI
    next_lp = lp.sum(-1, keepdim=True)
    diff = next_lp - old_lp
    ratio = torch.exp(diff)
    kl = ((ratio.detach() - 1.0) - diff.detach()).mean()

    surr = adv * ratio
    surr_clip = adv * torch.clamp(ratio, 1.0 - ratio_clip, 1.0 + ratio_clip)
    pol_loss = -torch.minimum(surr, surr_clip).mean()
    ent_loss = -ent_scale * (_ENTROPY_CONST + log_std_ent.mean()) if ent_scale else pol_loss.new_zeros(())
    return kl, ent_loss, pol_loss


def _stock_value_fn(
    pred_v: torch.Tensor,
    old_v: torch.Tensor,
    returns: torch.Tensor,
    value_clip: float,
    clip_pred_v: bool,
    val_scale: float,
):
    if clip_pred_v:
        pred_v = old_v + torch.clamp(pred_v - old_v, -value_clip, value_clip)
    return val_scale * F.mse_loss(returns, pred_v)


def _gae_both_fn(
    rewards: torch.Tensor,
    dones: torch.Tensor,
    values: torch.Tensor,
    last_values: torch.Tensor,
    discount_factor: float,
    lambda_coefficient: float,
):
    advantage = torch.zeros_like(last_values)
    advantages = torch.zeros_like(rewards)
    not_dones = dones.logical_not()
    memory_size = rewards.shape[0]
    for i in range(memory_size - 1, -1, -1):
        next_values = values[i + 1] if i < memory_size - 1 else last_values
        advantage = (
            rewards[i] - values[i] + discount_factor * not_dones[i] * (next_values + lambda_coefficient * advantage)
        )
        advantages[i] = advantage
    returns = advantages + values
    adv_r = advantages[..., 0:1]
    adv_l = advantages[..., 1:2]
    adv_r = (adv_r - adv_r.mean()) / (adv_r.std() + 1e-8)
    adv_l = (adv_l - adv_l.mean()) / (adv_l.std() + 1e-8)
    return returns, adv_r, adv_l


def _gae_single_fn(
    rewards: torch.Tensor,
    dones: torch.Tensor,
    values: torch.Tensor,
    last_values: torch.Tensor,
    discount_factor: float,
    lambda_coefficient: float,
):
    advantage = torch.zeros_like(last_values)
    advantages = torch.zeros_like(rewards)
    not_dones = dones.logical_not()
    memory_size = rewards.shape[0]
    for i in range(memory_size - 1, -1, -1):
        next_values = values[i + 1] if i < memory_size - 1 else last_values
        advantage = (
            rewards[i] - values[i] + discount_factor * not_dones[i] * (next_values + lambda_coefficient * advantage)
        )
        advantages[i] = advantage
    returns = advantages + values
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    return returns, advantages


_compiled_per_side_policy = torch.compile(_per_side_policy_fn, mode="default")
_compiled_per_side_value = torch.compile(_per_side_value_fn, mode="default")
_compiled_stock_policy = torch.compile(_stock_policy_fn, mode="default")
_compiled_stock_value = torch.compile(_stock_value_fn, mode="default")
_compiled_gae_both = torch.compile(_gae_both_fn, mode="default")
_compiled_gae_single = torch.compile(_gae_single_fn, mode="default")


def per_side_policy_loss_fast(policy, states, actions, old_lp_r, old_lp_l, adv_r, adv_l, **kw):
    """Evaluate policy head and fused compiled per-side PPO policy/entropy/KL terms."""
    mu, log_std, _ = policy.compute({"states": states}, role="policy")
    log_std = _clamp_log_std(policy, log_std)
    log_std_ent = policy_log_std_1d(policy, log_std)
    fn = _compiled_per_side_policy if states.is_cuda and states.shape[0] >= 64 else _per_side_policy_fn
    return fn(mu, log_std, log_std_ent, actions, old_lp_r, old_lp_l, adv_r, adv_l, kw["d_r"], kw["ratio_clip"], kw["ent_scale"])


def per_side_value_loss_fast(value, states, old_v, returns_two, **kw):
    """Evaluate critic head and fused compiled two-head value loss."""
    pred_v, _ = value.compute({"states": states}, role="value")
    if getattr(value, "_d_clip_actions", False):
        pred_v = torch.clamp(pred_v, min=value._d_clip_actions_min, max=value._d_clip_actions_max)
    fn = _compiled_per_side_value if states.is_cuda and states.shape[0] >= 64 else _per_side_value_fn
    return fn(pred_v, old_v, returns_two, kw["value_clip"], kw["clip_pred_v"], kw["val_scale"])


def stock_policy_loss_fast(policy, states, actions, old_lp, adv, **kw):
    """Evaluate policy head and fused compiled stock PPO policy/entropy/KL terms."""
    mu, log_std, _ = policy.compute({"states": states}, role="policy")
    log_std = _clamp_log_std(policy, log_std)
    log_std_ent = policy_log_std_1d(policy, log_std)
    fn = _compiled_stock_policy if states.is_cuda and states.shape[0] >= 64 else _stock_policy_fn
    return fn(mu, log_std, log_std_ent, actions, old_lp, adv, kw["ratio_clip"], kw["ent_scale"])


def stock_value_loss_fast(value, states, old_v, returns, **kw):
    """Evaluate critic head and fused compiled stock value loss."""
    pred_v, _ = value.compute({"states": states}, role="value")
    if getattr(value, "_d_clip_actions", False):
        pred_v = torch.clamp(pred_v, min=value._d_clip_actions_min, max=value._d_clip_actions_max)
    fn = _compiled_stock_value if states.is_cuda and states.shape[0] >= 64 else _stock_value_fn
    return fn(pred_v, old_v, returns, kw["value_clip"], kw["clip_pred_v"], kw["val_scale"])


def compute_gae_both_fast(rewards, dones, values, last_values, discount_factor, lambda_coefficient):
    fn = _compiled_gae_both if rewards.is_cuda and rewards.shape[0] * rewards.shape[1] >= 1024 else _gae_both_fn
    return fn(rewards, dones, values, last_values, float(discount_factor), float(lambda_coefficient))


def compute_gae_single_fast(rewards, dones, values, last_values, discount_factor, lambda_coefficient):
    fn = _compiled_gae_single if rewards.is_cuda and rewards.shape[0] * rewards.shape[1] >= 1024 else _gae_single_fn
    return fn(rewards, dones, values, last_values, float(discount_factor), float(lambda_coefficient))


def eval_value_chunked(
    value,
    state_pre,
    value_pre,
    states: torch.Tensor,
    next_states: torch.Tensor,
    *,
    chunk_size: int = 8192,
    device_type: str = "cuda",
    mixed_precision: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batch-evaluate critic on ``states (T, N, D)`` + ``next_states (N, D)`` in large chunks (no cat copy)."""
    t_len, n_envs, obs_dim = states.shape
    flat = states.reshape(t_len * n_envs, obs_dim)
    total = flat.shape[0]
    with torch.no_grad(), torch.autocast(device_type=device_type, enabled=mixed_precision):
        was_train = value.training
        value.train(False)
        try:
            chunks = []
            for start in range(0, total, chunk_size):
                s = state_pre(flat[start : start + chunk_size])
                v, _ = value.compute({"states": s}, role="value")
                if getattr(value, "_d_clip_actions", False):
                    v = torch.clamp(v, min=value._d_clip_actions_min, max=value._d_clip_actions_max)
                chunks.append(value_pre(v, inverse=True))
            values = torch.cat(chunks, dim=0).view(t_len, n_envs, -1)
            s_last = state_pre(next_states.float())
            v_last, _ = value.compute({"states": s_last}, role="value")
            if getattr(value, "_d_clip_actions", False):
                v_last = torch.clamp(v_last, min=value._d_clip_actions_min, max=value._d_clip_actions_max)
            last_values = value_pre(v_last, inverse=True)
        finally:
            value.train(was_train)
    return values, last_values


def can_use_gpu_kl_skip(optimizer, *, distributed: bool, mixed_precision: bool) -> bool:
    """True when fused CUDA Adam can execute a zero-sync GPU no-op via ``optimizer.found_inf``."""
    return (
        not distributed
        and not mixed_precision
        and isinstance(optimizer, torch.optim.Adam)
        and bool(optimizer.param_groups)
        and all(bool(g.get("fused", False)) for g in optimizer.param_groups)
    )
