"""Contact-aware control of the free fingers on Wuji 2 at 50 Hz."""

from __future__ import annotations

import math

import torch

from dexengine.core.hands import HAND_REGISTRY, finger_column


def _link_groups(names, side, spec):
    """Match all phalanges of this hand to the five canonical digits."""
    field, tokens = finger_column(spec.tip_body_names_right, spec.name)
    groups = [[] for _ in tokens]
    for i, name in enumerate(names):
        prefix, _, local = name.partition("_")
        if prefix != side:
            continue
        parts = local.split("_")
        if field < len(parts) and parts[field] in tokens:
            groups[tokens.index(parts[field])].append(i)
    if not all(groups):
        raise ValueError(f"Missing {side} finger contact links for {tokens}: {groups}")
    return groups


class FreeFingerControl:
    """Moderate isolated motion of ring and little fingers during manipulation.

    The input is the final, normalized reference plus policy command. A returning
    digit catches up at a bounded rate before resuming direct control. The thumb, index
    and middle finger always retain full control. State is per environment and per hand.
    """

    def __init__(self, env, side, inner, *, coupled=True):
        spec = HAND_REGISTRY["wuji2"]
        names = spec.finger_joint_names_right if side == "right" else spec.left()
        if side not in ("right", "left") or tuple(inner._finger_joint_names) != tuple(names):
            raise ValueError("free_finger_control requires Wuji 2 in canonical finger action order")
        if not math.isclose(float(env.step_dt), 0.02, abs_tol=1e-7):
            raise ValueError("free_finger_control requires 50 Hz actions")
        self.side = side
        self._spec = spec
        self._lower = inner._finger_lower
        self._span = inner._finger_range
        self._digit = torch.tensor(spec.finger_joint_group_idx, device=self._span.device)
        self._eligible = self._digit >= 3
        self._last = self._span.new_zeros((env.num_envs, len(names)))
        self._age = self._span.new_full((env.num_envs, 5), 8, dtype=torch.int32)
        self._valid = self._span.new_zeros((env.num_envs, 1), dtype=torch.bool)
        self._pending = torch.zeros_like(self._last, dtype=torch.bool)
        self._flexion = (torch.arange(4, device=self._span.device) != 1) if coupled else None
        self._objects = None

    def reset(self, ids=None):
        # First action seeds the target. Ignore stale forces from the terminated episode.
        if ids is None or isinstance(ids, slice):
            rows = slice(None) if ids is None else ids
            self._valid[rows].fill_(False)
            self._age[rows].fill_(8)
            return
        rows = torch.as_tensor(ids, device=self._age.device)
        if rows.dtype == torch.bool:
            if rows.shape != self._valid.shape[:1]:
                raise IndexError("Expected one reset mask entry per environment")
            self._valid.masked_fill_(rows[:, None], False)
            self._age.masked_fill_(rows[:, None], 8)
        else:
            self._valid.index_fill_(0, rows.long(), False)
            self._age.index_fill_(0, rows.long(), 8)

    def _contact(self, env):
        if self._objects is None:
            from dexengine.rl.tasks.mdp.hand_object_contact import instance

            self._meter = instance(env)
            names = self._meter.link_names()
            groups = _link_groups(names, self.side, self._spec)
            self._force_shape = (env.num_envs, len(names), 3)
            self._links = [torch.tensor(group, device=self._last.device) for group in groups]
            self._objects = tuple({id(o): o for _, o in env.held_object_assets()}.values())
            if not self._objects:
                raise RuntimeError("free_finger_control requires a task object")
        forces = []
        for obj in self._objects:
            force = self._meter.link_forces(obj)
            if force.shape != self._force_shape:
                raise ValueError(f"Expected hand-object forces {self._force_shape}, got {force.shape}")
            forces.append(force.norm(dim=-1))
        peaks = torch.stack(forces).amax(dim=0)
        torch._assert_async(torch.isfinite(peaks).all(), "Non-finite hand-object force")
        return torch.stack([peaks.index_select(1, ix).amax(dim=1) for ix in self._links], dim=1) > 0.05

    def __call__(self, env, action):
        return self.step(action, self._contact(env))

    def step(self, action, contact):
        """Read the previous physics step. Ignore contact gaps up to 80 ms on a supporting finger."""
        if action.shape != self._last.shape or contact.shape != self._age.shape or contact.dtype != torch.bool:
            raise ValueError(
                f"Invalid finger action or contact shape/dtype: {action.shape}, {contact.shape}, {contact.dtype}"
            )
        self._age = torch.where(contact & self._valid, 0, (self._age + 1).clamp_max(8))
        recent = self._age < 8
        other = recent.sum(dim=1, keepdim=True) > recent.int()
        mask = (other & (self._age >= 4)).index_select(1, self._digit) & self._eligible
        target = self._lower + (action + 1.0) * 0.5 * self._span
        # Up to 1.5 rad/s per free joint. Never change a physical joint or drive limit.
        gap = target - self._last
        increment = (gap * 0.14).clamp(-0.03, 0.03)
        if self._flexion is not None:
            # For two free fingers, share some flexion velocity while preserving the
            # pair's mean motion. Abduction and the eventual targets stay independent.
            ring, little = increment[:, 12:16], increment[:, 16:20]
            both = mask[:, 12:16] & mask[:, 16:20] & self._flexion
            blend = torch.where(both, 0.35 * (little - ring), 0.0)
            increment = torch.cat((increment[:, :12], ring + blend, little - blend), dim=1)
        # An immediate handoff can output the entire accumulated gap on re-contact.
        # Only catch up joints that were moderated since the last reset.
        returning = self._pending & self._valid & (gap.abs() > 0.08)
        self._pending = mask | returning
        step = torch.where(mask, increment, gap.clamp(-0.08, 0.08))
        self._last = torch.where(
            self._pending, (self._last + step).clamp(self._lower, self._lower + self._span), target
        )
        self._valid.fill_(True)
        normalized = ((self._last - self._lower) * 2.0 / self._span - 1.0).clamp(-1.0, 1.0)
        return torch.where(self._pending, normalized, action)
