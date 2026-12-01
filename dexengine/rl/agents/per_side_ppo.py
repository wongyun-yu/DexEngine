"""PER-SIDE ADVANTAGE PPO (factored credit) for bimanual two-tower policies.

Subclass of skrl PPO used ONLY under --per_side_advantage 1 --bimanual 1 (the trainer builds it; every other run
uses stock PPO).

Requirements this PPO learner assumes:
  1. env extras expose per-step ``reward_right`` / ``reward_left`` tensors
     (ArmResidualTrainEnv with cfg.per_side_reward=True) with r_R + r_L == total.
  2. the value model is TWO-HEAD: returns (N, 2) = [V_right, V_left]
     (TokenBimanualValueTwoHead / SmallBimanualValueTwoHead).
  3. the policy is a diagonal Gaussian whose mu layout is [right | left]
     (TokenPerHandResidualPolicy / SmallPerHandResidualPolicy) — per-dim
     log-probs are separable, so per-side log-probs are exact partial sums.

Checkpoint format: module names unchanged (policy/value/optimizer/state_preprocessor/value_preprocessor)
with 2-dim value + value_preprocessor.
"""

# Portions follow skrl (MIT; Copyright (c) 2021 Toni-SM). The licence text is in THIRD_PARTY.md.

from typing import Any

import torch
import torch.nn as nn
from skrl import config
from skrl.agents.torch.ppo import PPO
from skrl.resources.schedulers.torch import KLAdaptiveLR

from dexengine.rl.agents.loss_sums import LossSums
from dexengine.rl.agents.ppo_fast import (
    can_use_gpu_kl_skip,
    compute_gae_both_fast,
    current_policy_stddev,
    eval_value_chunked,
    fast_act_gaussian,
    per_side_policy_loss_fast,
    per_side_value_loss_fast,
)
from dexengine.rl.agents.track_fast import flush_reward_tracker, record_transition_fast


class PerSidePPO(PPO):
    """PPO with per-side reward streams, per-side GAE, and factored policy loss."""

    _IPC_TENSORS = (
        "states",
        "actions",
        "terminated",
        "truncated",
        "rewards_right",
        "rewards_left",
        "values_two",
        "log_prob_r",
        "log_prob_l",
        "dones_right",
        "dones_left",
    )

    def __init__(self, models, memory=None, observation_space=None, action_space=None, device=None, cfg=None):
        cfg = dict(cfg or {})
        self._per_side_dims = tuple(cfg.pop("per_side_dims", (12, 12)))
        super().__init__(
            models=models,
            memory=memory,
            observation_space=observation_space,
            action_space=action_space,
            device=device,
            cfg=cfg,
        )
        self._current_log_prob_r = None
        self._current_log_prob_l = None
        self._values_deferred = False
        self._kl_tripped_epochs: set[int] = set()
        self._all_params: list[nn.Parameter] = []

    def init(self, trainer_cfg=None) -> None:
        """Create per-side memory tensors, cache parameter list, and bind zero-copy MPS IPC bridge if active."""
        from dexengine.rl.train import mps_ipc_ppo  # noqa: PLC0415

        super().init(trainer_cfg=trainer_cfg)
        self._all_params = (
            list(self.policy.parameters())
            if self.policy is self.value
            else list(self.policy.parameters()) + list(self.value.parameters())
        )
        if self.memory is not None:
            self.memory.create_tensor(name="rewards_right", size=1, dtype=torch.float32)
            self.memory.create_tensor(name="rewards_left", size=1, dtype=torch.float32)
            self.memory.create_tensor(name="values_two", size=2, dtype=torch.float32)
            self.memory.create_tensor(name="returns_two", size=2, dtype=torch.float32)
            self.memory.create_tensor(name="advantages_right", size=1, dtype=torch.float32)
            self.memory.create_tensor(name="advantages_left", size=1, dtype=torch.float32)
            self.memory.create_tensor(name="log_prob_r", size=1, dtype=torch.float32)
            self.memory.create_tensor(name="log_prob_l", size=1, dtype=torch.float32)
            self.memory.create_tensor(name="dones_right", size=1, dtype=torch.bool)
            self.memory.create_tensor(name="dones_left", size=1, dtype=torch.bool)
            self._tensors_names = [
                "states",
                "actions",
                "log_prob_r",
                "log_prob_l",
                "values_two",
                "returns_two",
                "advantages_right",
                "advantages_left",
            ]
            if mps_ipc_ppo.enabled(self.device):
                self._mps_bridge = mps_ipc_ppo.MPSRank0Bridge(self, self._IPC_TENSORS)

    def act(self, states: torch.Tensor, timestep: int, timesteps: int):
        if timestep < self._random_timesteps:
            return super().act(states, timestep, timesteps)
        with torch.no_grad(), torch.autocast(device_type=self._device_type, enabled=self._mixed_precision):
            s = self._state_preprocessor(states)
            actions, log_prob, lp_r, lp_l, outputs = fast_act_gaussian(
                self.policy, s, split_dim=self._per_side_dims[0]
            )
            self._current_log_prob = log_prob
            self._current_log_prob_r = lp_r
            self._current_log_prob_l = lp_l
        return actions, log_prob, outputs

    def write_tracking_data(self, timestep: int, timesteps: int) -> None:
        """Flush buffered GPU episode rewards/timesteps before skrl's TensorBoard write."""
        flush_reward_tracker(self)
        super().write_tracking_data(timestep, timesteps)

    def record_transition(
        self, states, actions, rewards, next_states, terminated, truncated, infos: Any, timestep: int, timesteps: int
    ) -> None:
        record_transition_fast(self, rewards, terminated, truncated, timestep)
        if self.memory is None:
            return
        self._current_next_states = next_states
        try:
            r_r = infos["reward_right"].detach().to(self.device, dtype=torch.float32).view(-1, 1)
            r_l = infos["reward_left"].detach().to(self.device, dtype=torch.float32).view(-1, 1)
        except (KeyError, TypeError) as e:
            raise RuntimeError(
                "[PerSidePPO] env extras missing reward_right/reward_left — the env must be "
                "built with cfg.per_side_reward=True (--per_side_advantage 1)"
            ) from e
        _d_r = infos.get("done_right") if hasattr(infos, "get") else None
        _d_l = infos.get("done_left") if hasattr(infos, "get") else None
        d_r = (
            _d_r.detach().to(self.device, dtype=torch.bool).view(-1, 1)
            if _d_r is not None
            else torch.zeros_like(terminated, dtype=torch.bool)
        )
        d_l = (
            _d_l.detach().to(self.device, dtype=torch.bool).view(-1, 1)
            if _d_l is not None
            else torch.zeros_like(terminated, dtype=torch.bool)
        )
        if self._rewards_shaper is not None:
            rewards = self._rewards_shaper(rewards, timestep, timesteps)
            r_r = self._rewards_shaper(r_r, timestep, timesteps)
            r_l = self._rewards_shaper(r_l, timestep, timesteps)

        samples = {
            "states": states,
            "actions": actions,
            "rewards": rewards,
            "terminated": terminated,
            "truncated": truncated,
            "log_prob": self._current_log_prob,
            "rewards_right": r_r,
            "rewards_left": r_l,
            "log_prob_r": self._current_log_prob_r,
            "log_prob_l": self._current_log_prob_l,
            "dones_right": d_r,
            "dones_left": d_l,
        }
        if not self.secondary_memories:
            # Hoist critic forward + time-limit bootstrap to batched _update (saves 32 critic launches/worker).
            self._values_deferred = True
            self.memory.add_samples(**samples)
            return

        with torch.autocast(device_type=self._device_type, enabled=self._mixed_precision):
            values_two, _, _ = self.value.act({"states": self._state_preprocessor(states)}, role="value")
            values_two = self._value_preprocessor(values_two, inverse=True)
        values_total = values_two.sum(-1, keepdim=True)
        if self._time_limit_bootstrap:
            samples["rewards"] = rewards + self._discount_factor * values_total * truncated
            samples["rewards_right"] = r_r + self._discount_factor * values_two[:, 0:1] * truncated
            samples["rewards_left"] = r_l + self._discount_factor * values_two[:, 1:2] * truncated
        samples["values"] = values_total
        samples["values_two"] = values_two
        self.memory.add_samples(**samples)
        for memory in self.secondary_memories:
            memory.add_samples(**samples)

    def _update(self, timestep: int, timesteps: int) -> None:
        """Per-side GAE + factored PPO update (routes through Rank-0 CUDA IPC bridge under intra-GPU MPS)."""
        from dexengine.rl.train import mps_ipc_ppo  # noqa: PLC0415

        if mps_ipc_ppo.enabled(self.device):
            self._update_mps_rank0()
            return
        sampled_batches, sums = self._advantages_and_minibatches()
        self._run_update_epochs(sampled_batches, sums, distributed=config.torch.is_distributed)
        self._record_transition_data(sums)

    def _resolve_values_and_rewards(
        self, states, next_states, r_r, r_l, truncated, existing_values_two
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate hoisted critic values + time-limit bootstrap, or reuse pre-filled values_two."""
        if self._values_deferred:
            values_two, last_values_two = eval_value_chunked(
                self.value,
                self._state_preprocessor,
                self._value_preprocessor,
                states,
                next_states,
                device_type=self._device_type,
                mixed_precision=self._mixed_precision,
            )
            self._values_deferred = False
            rewards_two = torch.cat([r_r, r_l], dim=-1)
            if self._time_limit_bootstrap:
                rewards_two = rewards_two + self._discount_factor * values_two * truncated
            return values_two, last_values_two, rewards_two
        rewards_two = torch.cat([r_r, r_l], dim=-1)
        last_values_two = self._eval_last_values(next_states)
        return existing_values_two, last_values_two, rewards_two

    def _update_mps_rank0(self) -> None:
        """Intra-GPU MPS Rank-0 merged update: zero-copy IPC rollout merge, single-process PPO, 1 weight sync."""
        from dexengine.rl.train import dist_mps, mps_ipc_ppo  # noqa: PLC0415

        bridge = getattr(self, "_mps_bridge", None)
        if bridge is None:
            bridge = self._mps_bridge = mps_ipc_ppo.MPSRank0Bridge(self, self._IPC_TENSORS)
        merged, merged_next = bridge.gather_and_merge(self._current_next_states.float())
        if bridge.is_rank0:
            with dist_mps.local_scaler_updates():
                values_two, merged_last, rewards_two = self._resolve_values_and_rewards(
                    merged["states"],
                    merged_next,
                    merged["rewards_right"],
                    merged["rewards_left"],
                    merged["truncated"],
                    merged["values_two"],
                )
                dones = merged["terminated"] | merged["truncated"]
                dones_two = torch.cat([dones | merged["dones_right"], dones | merged["dones_left"]], dim=-1)
                returns_two, adv_r, adv_l = self._compute_gae_both(
                    rewards_two, dones_two, values_two, merged_last, self._discount_factor, self._lambda
                )
                merged["values_two"] = self._value_preprocessor(values_two, train=True)
                merged["returns_two"] = self._value_preprocessor(returns_two, train=True)
                merged["advantages_right"] = adv_r
                merged["advantages_left"] = adv_l
                sampled_batches = mps_ipc_ppo.sample_merged_minibatches(merged, self._tensors_names, self._mini_batches)
                merged.clear()
                sums = LossSums(("policy", "policy_r", "policy_l", "value", "entropy"), self.device)
                self._run_update_epochs(sampled_batches, sums, distributed=False)
                self._record_transition_data(sums)
        else:
            self._values_deferred = False
        bridge.broadcast_weights()

    def _run_update_epochs(self, sampled_batches, sums, *, distributed: bool) -> None:
        """Run PPO learning epochs over sampled mini-batches (compiled losses + sequential backward + GPU KL skip)."""
        gpu_kl_ok = bool(self._kl_threshold) and can_use_gpu_kl_skip(
            self.optimizer, distributed=distributed, mixed_precision=self._mixed_precision
        )
        loss_kw = {
            "d_r": self._per_side_dims[0],
            "ratio_clip": float(self._ratio_clip),
            "value_clip": float(self._value_clip),
            "clip_pred_v": bool(self._clip_predicted_values),
            "ent_scale": float(self._entropy_loss_scale),
            "val_scale": float(self._value_loss_scale),
        }
        for epoch in range(self._learning_epochs):
            kl_divergences = []
            use_gpu_skip = gpu_kl_ok and epoch >= 1
            alive = torch.ones((), dtype=torch.bool, device=self.device) if use_gpu_skip else None
            kl_sum = torch.zeros((), device=self.device) if use_gpu_skip else None
            kl_cnt = torch.zeros((), device=self.device) if use_gpu_skip else None
            mb_idx = 0
            for (
                sampled_states,
                sampled_actions,
                sampled_log_prob_r,
                sampled_log_prob_l,
                sampled_values_two,
                sampled_returns_two,
                sampled_advantages_r,
                sampled_advantages_l,
            ) in sampled_batches:
                with torch.autocast(device_type=self._device_type, enabled=self._mixed_precision):
                    st = self._state_preprocessor(sampled_states, train=not epoch)
                    kl_div, entropy_loss, policy_loss, policy_loss_l, policy_loss_r = per_side_policy_loss_fast(
                        self.policy, st, sampled_actions, sampled_log_prob_r, sampled_log_prob_l,
                        sampled_advantages_r, sampled_advantages_l, **loss_kw,
                    )
                    if distributed:
                        torch.distributed.all_reduce(kl_div, op=torch.distributed.ReduceOp.SUM)
                        kl_div = kl_div / config.torch.world_size
                    if use_gpu_skip:
                        kl_sum = kl_sum + torch.where(alive, kl_div, kl_div.new_zeros(()))
                        kl_cnt = kl_cnt + alive.to(kl_div.dtype)
                        alive = alive & (kl_div <= self._kl_threshold)
                        found_inf = (~alive).to(torch.float32)
                    else:
                        kl_divergences.append(kl_div)
                        found_inf = None
                        if self._kl_threshold and kl_div > self._kl_threshold:
                            break
                value_loss = self._backward_and_step(
                    st, sampled_values_two, sampled_returns_two, loss_kw,
                    entropy_loss, policy_loss, distributed=distributed, found_inf=found_inf,
                )
                self._accum_losses(sums, policy_loss, policy_loss_r, policy_loss_l, value_loss, entropy_loss, alive)
                if use_gpu_skip and (mb_idx & 3) == 3 and not alive:
                    break
                mb_idx += 1
            if use_gpu_skip:
                if not bool(alive):
                    self._kl_tripped_epochs.add(epoch)
                else:
                    self._kl_tripped_epochs.discard(epoch)
                kl_divergences = [kl_sum / kl_cnt.clamp_min(1.0)]
            self._step_learning_rate(kl_divergences, distributed=distributed)

    def _accum_losses(self, sums, pol, pol_r, pol_l, val, ent, alive: torch.Tensor | None) -> None:
        if alive is not None:
            z = pol.new_zeros(())
            pol, pol_r, pol_l = torch.where(alive, pol, z), torch.where(alive, pol_r, z), torch.where(alive, pol_l, z)
            val, ent = torch.where(alive, val, z), torch.where(alive, ent, z)
        sums.add("policy", pol)
        sums.add("policy_r", pol_r)
        sums.add("policy_l", pol_l)
        sums.add("value", val)
        if self._entropy_loss_scale:
            sums.add("entropy", ent)

    def _backward_and_step(
        self, st, old_v, returns_two, loss_kw, entropy_loss, policy_loss, *, distributed: bool, found_inf=None
    ) -> torch.Tensor:
        """Sequential policy/value backward (halves peak activation VRAM when trunks are separate) + optimizer step."""
        self.optimizer.zero_grad(set_to_none=True)
        if self.policy is self.value:
            with torch.autocast(device_type=self._device_type, enabled=self._mixed_precision):
                value_loss = per_side_value_loss_fast(self.value, st, old_v, returns_two, **loss_kw)
            self.scaler.scale(policy_loss + entropy_loss + value_loss).backward()
        else:
            self.scaler.scale(policy_loss + entropy_loss).backward()
            with torch.autocast(device_type=self._device_type, enabled=self._mixed_precision):
                value_loss = per_side_value_loss_fast(self.value, st, old_v, returns_two, **loss_kw)
            self.scaler.scale(value_loss).backward()
        self._finish_optimizer_step(distributed=distributed, found_inf=found_inf)
        return value_loss

    def _finish_optimizer_step(self, *, distributed: bool, found_inf=None) -> None:
        if distributed:
            from dexengine.rl.train.dist_mps import reduce_models  # noqa: PLC0415

            reduce_models(self.policy, self.value)
        if self._grad_norm_clip > 0:
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self._all_params, self._grad_norm_clip)
        if found_inf is not None:
            self.optimizer.found_inf = found_inf
        try:
            self.scaler.step(self.optimizer)
        finally:
            if found_inf is not None:
                self.optimizer.found_inf = None
        self.scaler.update()

    def _step_learning_rate(self, kl_divergences, *, distributed: bool | None = None):
        """Scheduler step after an epoch; the KL-adaptive scheduler reads the mean (rank-averaged) total KL."""
        is_dist = config.torch.is_distributed if distributed is None else distributed
        if self._learning_rate_scheduler:
            if isinstance(self.scheduler, KLAdaptiveLR):
                kl = torch.stack(kl_divergences).mean() if kl_divergences else torch.zeros((), device=self.device)
                if is_dist:
                    torch.distributed.all_reduce(kl, op=torch.distributed.ReduceOp.SUM)
                    kl /= config.torch.world_size
                self.scheduler.step(kl.item())
            else:
                self.scheduler.step()

    @staticmethod
    def _compute_gae_both(rewards, dones, values, last_values, discount_factor, lambda_coefficient):
        """Compiled vectorized GAE over (T, N, 2) streams; normalizes each side independently."""
        return compute_gae_both_fast(rewards, dones, values, last_values, discount_factor, lambda_coefficient)

    def _eval_last_values(self, next_states: torch.Tensor | None = None) -> torch.Tensor:
        """Bootstrap values for the final transition (two heads, raw scale)."""
        ns = self._current_next_states if next_states is None else next_states
        with torch.no_grad(), torch.autocast(device_type=self._device_type, enabled=self._mixed_precision):
            self.value.train(False)
            v_last, _ = self.value.compute({"states": self._state_preprocessor(ns.float())}, role="value")
            if getattr(self.value, "_d_clip_actions", False):
                v_last = torch.clamp(v_last, min=self.value._d_clip_actions_min, max=self.value._d_clip_actions_max)
            self.value.train(True)
            return self._value_preprocessor(v_last, inverse=True)

    def _advantages_and_minibatches(self):
        """Vectorized two-side GAE returns and advantages, then sampled mini-batches and loss sums."""
        return self._bootstrap_final_values(self._compute_gae_both)

    def _record_transition_data(self, sums):
        """Record training diagnostics (stock keys + per-side)."""
        mean = sums.means(self._learning_epochs * self._mini_batches)
        self.track_data("Loss / Policy loss", mean["policy"])
        self.track_data("Loss / Value loss", mean["value"])
        self.track_data("PerSide / Policy loss right", mean["policy_r"])
        self.track_data("PerSide / Policy loss left", mean["policy_l"])
        if self._entropy_loss_scale:
            self.track_data("Loss / Entropy loss", mean["entropy"])
        self.track_data("Policy / Standard deviation", current_policy_stddev(self.policy))
        if self._learning_rate_scheduler:
            self.track_data("Learning / Learning rate", self.scheduler.get_last_lr()[0])

    def _bootstrap_final_values(self, compute_gae_both):
        """Evaluate deferred critic values (if needed), run per-side GAE, and sample mini-batches."""
        states = self.memory.get_tensor_by_name("states")
        truncated = self.memory.get_tensor_by_name("truncated")
        values_two, last_values_two, rewards_two = self._resolve_values_and_rewards(
            states,
            self._current_next_states,
            self.memory.get_tensor_by_name("rewards_right"),
            self.memory.get_tensor_by_name("rewards_left"),
            truncated,
            self.memory.get_tensor_by_name("values_two"),
        )
        dones = self.memory.get_tensor_by_name("terminated") | truncated
        dones_two = torch.cat(
            [
                dones | self.memory.get_tensor_by_name("dones_right"),
                dones | self.memory.get_tensor_by_name("dones_left"),
            ],
            dim=-1,
        )
        returns_two, advantages_r, advantages_l = compute_gae_both(
            rewards=rewards_two,
            dones=dones_two,
            values=values_two,
            last_values=last_values_two,
            discount_factor=self._discount_factor,
            lambda_coefficient=self._lambda,
        )
        self.memory.set_tensor_by_name("values_two", self._value_preprocessor(values_two, train=True))
        self.memory.set_tensor_by_name("returns_two", self._value_preprocessor(returns_two, train=True))
        self.memory.set_tensor_by_name("advantages_right", advantages_r)
        self.memory.set_tensor_by_name("advantages_left", advantages_l)
        sampled_batches = self.memory.sample_all(names=self._tensors_names, mini_batches=self._mini_batches)
        sums = LossSums(("policy", "policy_r", "policy_l", "value", "entropy"), self.device)
        return sampled_batches, sums
