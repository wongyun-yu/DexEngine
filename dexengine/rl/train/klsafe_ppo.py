"""KL-safe stock PPO for MULTI-GPU / intra-GPU MPS runs.

Upstream skrl 1.4.3 PPO breaks the minibatch loop on the LOCAL (per-rank) KL divergence when ``kl_threshold > 0``.
Under torch.distributed ranks can take different numbers of optimizer steps, desyncing ``reduce_parameters()``.
This class keeps KL early-stop rank-synchronized and routes intra-GPU MPS runs through Rank-0 zero-copy CUDA IPC.
"""

# Portions follow skrl (MIT; Copyright (c) 2021 Toni-SM). The licence text is in THIRD_PARTY.md.

import torch
import torch.nn as nn
from skrl import config
from skrl.agents.torch.ppo import PPO
from skrl.resources.schedulers.torch import KLAdaptiveLR

from dexengine.rl.agents.loss_sums import LossSums
from dexengine.rl.agents.ppo_fast import (
    can_use_gpu_kl_skip,
    compute_gae_single_fast,
    current_policy_stddev,
    eval_value_chunked,
    fast_act_gaussian,
    stock_policy_loss_fast,
    stock_value_loss_fast,
)
from dexengine.rl.agents.track_fast import flush_reward_tracker, record_transition_fast


class KLSafePPO(PPO):
    """Stock PPO + rank-synchronized KL early-stop (and Rank-0 CUDA IPC merge under intra-GPU MPS)."""

    _IPC_TENSORS = ("states", "actions", "terminated", "truncated", "rewards", "values", "log_prob")

    def __init__(self, models, memory=None, observation_space=None, action_space=None, device=None, cfg=None):
        super().__init__(
            models=models,
            memory=memory,
            observation_space=observation_space,
            action_space=action_space,
            device=device,
            cfg=cfg,
        )
        self._values_deferred = False
        self._kl_tripped_epochs: set[int] = set()
        self._all_params: list[nn.Parameter] = []

    def init(self, trainer_cfg=None) -> None:
        """Initialize memory, cache parameters, and bind zero-copy MPS IPC bridge if active."""
        from dexengine.rl.train import mps_ipc_ppo  # noqa: PLC0415

        super().init(trainer_cfg=trainer_cfg)
        self._all_params = (
            list(self.policy.parameters())
            if self.policy is self.value
            else list(self.policy.parameters()) + list(self.value.parameters())
        )
        if self.memory is not None and mps_ipc_ppo.enabled(self.device):
            self._mps_bridge = mps_ipc_ppo.MPSRank0Bridge(self, self._IPC_TENSORS)

    def act(self, states: torch.Tensor, timestep: int, timesteps: int):
        if timestep < self._random_timesteps:
            return super().act(states, timestep, timesteps)
        with torch.no_grad(), torch.autocast(device_type=self._device_type, enabled=self._mixed_precision):
            s = self._state_preprocessor(states)
            actions, log_prob, outputs = fast_act_gaussian(self.policy, s)
            self._current_log_prob = log_prob
        return actions, log_prob, outputs

    def write_tracking_data(self, timestep: int, timesteps: int) -> None:
        """Flush buffered GPU episode rewards/timesteps before skrl's TensorBoard write."""
        flush_reward_tracker(self)
        super().write_tracking_data(timestep, timesteps)

    def record_transition(
        self, states, actions, rewards, next_states, terminated, truncated, infos, timestep: int, timesteps: int
    ) -> None:
        record_transition_fast(self, rewards, terminated, truncated, timestep)
        if self.memory is None:
            return
        self._current_next_states = next_states
        if self._rewards_shaper is not None:
            rewards = self._rewards_shaper(rewards, timestep, timesteps)
        samples = {
            "states": states,
            "actions": actions,
            "rewards": rewards,
            "terminated": terminated,
            "truncated": truncated,
            "log_prob": self._current_log_prob,
        }
        if not self.secondary_memories:
            self._values_deferred = True
            self.memory.add_samples(**samples)
            return
        with torch.autocast(device_type=self._device_type, enabled=self._mixed_precision):
            values, _, _ = self.value.act({"states": self._state_preprocessor(states)}, role="value")
            values = self._value_preprocessor(values, inverse=True)
        if self._time_limit_bootstrap:
            samples["rewards"] = rewards + self._discount_factor * values * truncated
        samples["values"] = values
        self.memory.add_samples(**samples)
        for memory in self.secondary_memories:
            memory.add_samples(**samples)

    def _update(self, timestep: int, timesteps: int) -> None:
        """Algorithm's main update step (routes through Rank-0 CUDA IPC bridge under intra-GPU MPS)."""
        from dexengine.rl.train import mps_ipc_ppo  # noqa: PLC0415

        if mps_ipc_ppo.enabled(self.device):
            self._update_mps_rank0()
            return
        self._store_returns_and_advantages()
        sampled_batches = self.memory.sample_all(names=self._tensors_names, mini_batches=self._mini_batches)
        sums = LossSums(("policy", "value", "entropy"), self.device)
        self._run_update_epochs(sampled_batches, sums, distributed=config.torch.is_distributed)
        self._record_data(sums)

    def _resolve_values_and_rewards(self, states, next_states, rewards, truncated, existing_values):
        if self._values_deferred:
            values, last_values = eval_value_chunked(
                self.value,
                self._state_preprocessor,
                self._value_preprocessor,
                states,
                next_states,
                device_type=self._device_type,
                mixed_precision=self._mixed_precision,
            )
            self._values_deferred = False
            if self._time_limit_bootstrap:
                rewards = rewards + self._discount_factor * values * truncated
            return values, last_values, rewards
        return existing_values, self._eval_last_values(next_states), rewards

    def _update_mps_rank0(self) -> None:
        """Intra-GPU MPS Rank-0 merged update: zero-copy IPC rollout merge, single-process PPO, 1 weight sync."""
        from dexengine.rl.train import dist_mps, mps_ipc_ppo  # noqa: PLC0415

        bridge = getattr(self, "_mps_bridge", None)
        if bridge is None:
            bridge = self._mps_bridge = mps_ipc_ppo.MPSRank0Bridge(self, self._IPC_TENSORS)
        merged, merged_next = bridge.gather_and_merge(self._current_next_states.float())
        if bridge.is_rank0:
            with dist_mps.local_scaler_updates():
                values, merged_last, rewards = self._resolve_values_and_rewards(
                    merged["states"], merged_next, merged["rewards"], merged["truncated"], merged["values"]
                )
                dones = merged["terminated"] | merged["truncated"]
                returns, advantages = self._compute_gae(
                    rewards, dones, values, merged_last, self._discount_factor, self._lambda
                )
                merged["values"] = self._value_preprocessor(values, train=True)
                merged["returns"] = self._value_preprocessor(returns, train=True)
                merged["advantages"] = advantages
                sampled_batches = mps_ipc_ppo.sample_merged_minibatches(merged, self._tensors_names, self._mini_batches)
                merged.clear()
                sums = LossSums(("policy", "value", "entropy"), self.device)
                self._run_update_epochs(sampled_batches, sums, distributed=False)
                self._record_data(sums)
        else:
            self._values_deferred = False
        bridge.broadcast_weights()

    def _run_update_epochs(self, sampled_batches, sums, *, distributed: bool) -> None:
        """Run PPO learning epochs over sampled mini-batches (compiled losses + sequential backward + GPU KL skip)."""
        gpu_kl_ok = bool(self._kl_threshold) and can_use_gpu_kl_skip(
            self.optimizer, distributed=distributed, mixed_precision=self._mixed_precision
        )
        loss_kw = {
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
                sampled_log_prob,
                sampled_values,
                sampled_returns,
                sampled_advantages,
            ) in sampled_batches:
                with torch.autocast(device_type=self._device_type, enabled=self._mixed_precision):
                    st = self._state_preprocessor(sampled_states, train=not epoch)
                    kl_div, entropy_loss, policy_loss = stock_policy_loss_fast(
                        self.policy, st, sampled_actions, sampled_log_prob, sampled_advantages, **loss_kw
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
                    st, sampled_values, sampled_returns, loss_kw,
                    entropy_loss, policy_loss, distributed=distributed, found_inf=found_inf,
                )
                self._accum_losses(sums, policy_loss, value_loss, entropy_loss, alive)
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

    def _accum_losses(self, sums, pol, val, ent, alive: torch.Tensor | None) -> None:
        if alive is not None:
            z = pol.new_zeros(())
            pol, val, ent = torch.where(alive, pol, z), torch.where(alive, val, z), torch.where(alive, ent, z)
        sums.add("policy", pol)
        sums.add("value", val)
        if self._entropy_loss_scale:
            sums.add("entropy", ent)

    def _step_learning_rate(self, kl_divergences, *, distributed: bool | None = None):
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

    def _backward_and_step(
        self, st, old_v, returns, loss_kw, entropy_loss, policy_loss, *, distributed: bool, found_inf=None
    ) -> torch.Tensor:
        self.optimizer.zero_grad(set_to_none=True)
        if self.policy is self.value:
            with torch.autocast(device_type=self._device_type, enabled=self._mixed_precision):
                value_loss = stock_value_loss_fast(self.value, st, old_v, returns, **loss_kw)
            self.scaler.scale(policy_loss + entropy_loss + value_loss).backward()
        else:
            self.scaler.scale(policy_loss + entropy_loss).backward()
            with torch.autocast(device_type=self._device_type, enabled=self._mixed_precision):
                value_loss = stock_value_loss_fast(self.value, st, old_v, returns, **loss_kw)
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

    def _record_data(self, sums):
        mean = sums.means(self._learning_epochs * self._mini_batches)
        self.track_data("Loss / Policy loss", mean["policy"])
        self.track_data("Loss / Value loss", mean["value"])
        if self._entropy_loss_scale:
            self.track_data("Loss / Entropy loss", mean["entropy"])
        self.track_data("Policy / Standard deviation", current_policy_stddev(self.policy))
        if self._learning_rate_scheduler:
            self.track_data("Learning / Learning rate", self.scheduler.get_last_lr()[0])

    @staticmethod
    def _compute_gae(rewards, dones, values, last_values, discount_factor=0.99, lambda_coefficient=0.95):
        return compute_gae_single_fast(rewards, dones, values, last_values, discount_factor, lambda_coefficient)

    def _eval_last_values(self, next_states: torch.Tensor | None = None) -> torch.Tensor:
        ns = self._current_next_states if next_states is None else next_states
        with torch.no_grad(), torch.autocast(device_type=self._device_type, enabled=self._mixed_precision):
            self.value.train(False)
            v_last, _ = self.value.compute({"states": self._state_preprocessor(ns.float())}, role="value")
            if getattr(self.value, "_d_clip_actions", False):
                v_last = torch.clamp(v_last, min=self.value._d_clip_actions_min, max=self.value._d_clip_actions_max)
            self.value.train(True)
            return self._value_preprocessor(v_last, inverse=True)

    def _store_returns_and_advantages(self) -> None:
        states = self.memory.get_tensor_by_name("states")
        truncated = self.memory.get_tensor_by_name("truncated")
        values, last_values, rewards = self._resolve_values_and_rewards(
            states,
            self._current_next_states,
            self.memory.get_tensor_by_name("rewards"),
            truncated,
            self.memory.get_tensor_by_name("values"),
        )
        dones = self.memory.get_tensor_by_name("terminated") | truncated
        returns, advantages = self._compute_gae(
            rewards, dones, values, last_values, self._discount_factor, self._lambda
        )
        self.memory.set_tensor_by_name("values", self._value_preprocessor(values, train=True))
        self.memory.set_tensor_by_name("returns", self._value_preprocessor(returns, train=True))
        self.memory.set_tensor_by_name("advantages", advantages)
