"""Parity and behavioral tests for Tier A (Rank-0 CUDA IPC PPO) and Tier B (env hotpath) optimizations."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import types

import pytest

torch = pytest.importorskip("torch")


def test_ref_table_cache_and_frame_offset_parity():
    pytest.importorskip("isaaclab.utils")
    from dexengine.rl.tasks.mdp.trajectory.manager_cfg import _REF_STASH
    from dexengine.rl.tasks.mdp.trajectory.reference import ReferenceStateMixin

    class _DummyTM(ReferenceStateMixin):
        def __init__(self):
            self.clip_ids = torch.tensor([0, 1, 0, 1], dtype=torch.long)
            self.start_frames = torch.tensor([1, 2, 0, 3], dtype=torch.long)
            self.clip_lengths = torch.tensor([20, 20, 20, 20], dtype=torch.long)
            self._slowdown_factor = 1.0
            self.per_side_clock = False
            self.gather_calls = 0
            T = 20
            C = 2
            vals = torch.arange(C * T * 3, dtype=torch.float32).view(C * T, 3)
            self._ref_table = {
                "T": T,
                "state": {"right_obj_pos": vals, "left_obj_pos": vals + 100.0},
                "stash_abs": {k: vals + (i + 1) * 10.0 for i, k in enumerate(_REF_STASH)},
                "stash_envs": dict.fromkeys(_REF_STASH, vals),
            }

        def _abs_frames(self, frame_ids):
            return (frame_ids + self.start_frames).clamp(min=0, max=19)

        def _ref_table_read(self, clip_ids, frames, variant):
            self.gather_calls += 1
            return super()._ref_table_read(clip_ids, frames, variant)

    tm = _DummyTM()
    elen = torch.tensor([2, 3, 4, 5], dtype=torch.long)
    out0 = tm.get_reference_state(elen)
    stash0 = {k: getattr(tm, k).clone() for k in _REF_STASH}
    assert tm.gather_calls == 1

    # Repeated call with identical elen hits cache (0 gathers).
    out0_b = tm.get_reference_state(elen)
    assert tm.gather_calls == 1 and torch.equal(out0["right_obj_pos"], out0_b["right_obj_pos"])

    # Interleaved offset calls (+1, +3, -3) cache under same base vkey without evicting offset 0.
    out_p1 = tm.get_reference_state(elen, frame_offset=1)
    out_p1_b = tm.get_reference_state(elen, frame_offset=1)
    out_m3 = tm.get_reference_state(elen, frame_offset=-3)
    out_m3_b = tm.get_reference_state(elen, frame_offset=-3)
    assert tm.gather_calls == 3
    assert torch.equal(out_p1["right_obj_pos"], out_p1_b["right_obj_pos"])
    assert torch.equal(out_m3["right_obj_pos"], out_m3_b["right_obj_pos"])

    # Calling offset=0 again hits cache AND restores offset=0 stash attributes!
    out0_c = tm.get_reference_state(elen)
    assert tm.gather_calls == 3 and torch.equal(out0_c["right_obj_pos"], out0["right_obj_pos"])
    for k in _REF_STASH:
        assert torch.equal(getattr(tm, k), stash0[k])

    # In-place elen mutation invalidates cache automatically.
    elen += 1
    out_next = tm.get_reference_state(elen)
    assert tm.gather_calls == 4
    assert torch.equal(out_next["right_obj_pos"], out_p1["right_obj_pos"])


def test_scene_artic_dedup_calls_unique_once():
    from dexengine.rl.tasks.scene.artic_dedup import install_scene_artic_dedup as _install_scene_artic_dedup

    class _Counter:
        def __init__(self):
            self.w = self.u = self.r = 0

        def write_data_to_sim(self):
            self.w += 1

        def update(self, dt, force_recompute=False):
            self.u += 1

        def reset(self, env_ids=None):
            self.r += 1

    robot, robot_left, obj, sens = _Counter(), _Counter(), _Counter(), _Counter()
    scene = types.SimpleNamespace(
        _articulations={"robot": robot, "robot_left": robot_left, "right_hand": robot, "left_hand": robot_left},
        _deformable_objects={},
        _rigid_objects={"obj": obj},
        _surface_grippers={},
        _rigid_object_collections={},
        _sensors={"s": sens},
        cfg=types.SimpleNamespace(lazy_sensor_update=False),
    )
    _install_scene_artic_dedup(scene)
    scene.write_data_to_sim()
    scene.update(0.01)
    scene.reset(None)
    assert (robot.w, robot.u, robot.r) == (1, 1, 1)
    assert (robot_left.w, robot_left.u, robot_left.r) == (1, 1, 1)
    assert (obj.w, obj.u, obj.r) == (1, 1, 1)
    assert (sens.u, sens.r) == (1, 1)
    assert set(scene._articulations.keys()) == {"robot", "robot_left", "right_hand", "left_hand"}


def test_friction_restitution_coalesced_write_parity(monkeypatch):
    pytest.importorskip("isaaclab.utils")
    from dexengine.rl.tasks.mdp import physx_props
    from dexengine.rl.tasks.mdp.events import randomization as rz

    writes = []
    state = {"material": torch.tensor([[[2.0, 2.0, 0.1]], [[2.0, 2.0, 0.1]], [[2.0, 2.0, 0.1]]])}

    def fake_read(env, name, kind):
        return state[kind].clone()

    def fake_write(env, name, kind, values, env_ids_cpu, *, env_ids_dev=None):
        writes.append((name, kind, env_ids_cpu.clone()))
        state[kind][env_ids_cpu] = values[env_ids_cpu]

    monkeypatch.setattr(physx_props, "read", fake_read)
    monkeypatch.setattr(physx_props, "read_buf", fake_read)
    monkeypatch.setattr(physx_props, "write", fake_write)

    em = types.SimpleNamespace(
        _mode_term_cfgs={
            "reset": [
                types.SimpleNamespace(func=rz.randomize_object_friction_at_reset, params={"object_name": "obj_r"}),
                types.SimpleNamespace(func=rz.randomize_object_restitution_at_reset, params={"object_name": "obj_r"}),
            ]
        }
    )
    env = types.SimpleNamespace(event_manager=em, _friction_base={"obj_r": 2.0})
    ids = torch.tensor([0, 2], dtype=torch.long)

    torch.manual_seed(123)
    rz.randomize_object_friction_at_reset(env, ids, object_name="obj_r")
    assert len(writes) == 0  # deferred until paired restitution runs
    rz.randomize_object_restitution_at_reset(env, ids, object_name="obj_r")
    assert len(writes) == 1  # single coalesced material write
    assert not torch.equal(state["material"][0, 0, :2], torch.tensor([2.0, 2.0]))
    assert state["material"][0, 0, 2].item() != pytest.approx(0.1)
    assert torch.equal(state["material"][1, 0], torch.tensor([2.0, 2.0, 0.1]))

    # Standalone friction without paired restitution writes immediately.
    writes.clear()
    env_solo = types.SimpleNamespace(event_manager=None, _friction_base={"obj_r": 2.0})
    rz.randomize_object_friction_at_reset(env_solo, ids, object_name="obj_r")
    assert len(writes) == 1


_IPC_WORKER_SCRIPT = """
import os, sys, torch
import torch.nn as nn
import torch.distributed as dist
import gymnasium as gym
from dexengine.rl.train import dist_mps
dist_mps.configure_before_skrl()

from skrl import config as skrl_cfg
from skrl.memories.torch import RandomMemory
from skrl.models.torch import DeterministicMixin, GaussianMixin, Model
from skrl.resources.preprocessors.torch import RunningStandardScaler
from dexengine.rl.agents.per_side_ppo import PerSidePPO

class Pol(GaussianMixin, Model):
    def __init__(self, os_, as_, dev):
        Model.__init__(self, os_, as_, dev)
        GaussianMixin.__init__(self, clip_actions=False, clip_log_std=True, min_log_std=-20.0, max_log_std=2.0)
        self.net = nn.Sequential(nn.Linear(os_.shape[0], 32), nn.ReLU(), nn.Linear(32, as_.shape[0]))
        self.log_std_parameter = nn.Parameter(torch.zeros(as_.shape[0]))
    def compute(self, inputs, role=""):
        return self.net(inputs["states"]), self.log_std_parameter, {}

class Val(DeterministicMixin, Model):
    def __init__(self, os_, as_, dev):
        Model.__init__(self, os_, as_, dev)
        DeterministicMixin.__init__(self, clip_actions=False)
        self.net = nn.Sequential(nn.Linear(os_.shape[0], 32), nn.ReLU(), nn.Linear(32, 2))
    def compute(self, inputs, role=""):
        return self.net(inputs["states"]), {}

def build_agent(num_envs, dev, seed=7):
    torch.manual_seed(seed)
    os_ = gym.spaces.Box(-1.0, 1.0, shape=(12,))
    as_ = gym.spaces.Box(-1.0, 1.0, shape=(6,))
    models = {"policy": Pol(os_, as_, dev).to(dev), "value": Val(os_, as_, dev).to(dev)}
    mem = RandomMemory(memory_size=8, num_envs=num_envs, device=dev)
    cfg = {
        "rollouts": 8, "learning_epochs": 2, "mini_batches": 2, "discount_factor": 0.99, "lambda": 0.95,
        "learning_rate": 1e-3, "learning_rate_scheduler": None, "random_timesteps": 0, "learning_starts": 0,
        "grad_norm_clip": 1.0, "ratio_clip": 0.2, "value_clip": 0.2, "clip_predicted_values": True,
        "entropy_loss_scale": 0.01, "value_loss_scale": 1.0, "kl_threshold": 0.0,
        "state_preprocessor": RunningStandardScaler, "state_preprocessor_kwargs": {"size": os_, "device": dev},
        "value_preprocessor": RunningStandardScaler, "value_preprocessor_kwargs": {"size": 2, "device": dev},
        "per_side_dims": (3, 3), "experiment": {"write_interval": 0, "checkpoint_interval": 0},
    }
    ag = PerSidePPO(models=models, memory=mem, observation_space=os_, action_space=as_, device=dev, cfg=cfg)
    ag.init()
    return ag

rank = int(os.environ["RANK"])
ws = int(os.environ["WORLD_SIZE"])
assert dist.is_initialized() and dist.get_backend() == "gloo"
dist_mps.install_scaler_sync()

dev = torch.device("cuda:0")
torch.cuda.set_device(dev)
ag = build_agent(num_envs=8, dev=dev, seed=7)

g = torch.Generator(device=dev).manual_seed(99)
T, N_tot = 8, 16
sl = slice(rank * 8, (rank + 1) * 8)
roll = {
    "states": torch.randn(T, N_tot, 12, device=dev, generator=g),
    "actions": torch.randn(T, N_tot, 6, device=dev, generator=g),
    "terminated": torch.zeros(T, N_tot, 1, dtype=torch.bool, device=dev),
    "truncated": torch.zeros(T, N_tot, 1, dtype=torch.bool, device=dev),
    "rewards_right": torch.randn(T, N_tot, 1, device=dev, generator=g),
    "rewards_left": torch.randn(T, N_tot, 1, device=dev, generator=g),
    "values_two": torch.randn(T, N_tot, 2, device=dev, generator=g),
    "log_prob_r": torch.randn(T, N_tot, 1, device=dev, generator=g),
    "log_prob_l": torch.randn(T, N_tot, 1, device=dev, generator=g),
    "dones_right": torch.zeros(T, N_tot, 1, dtype=torch.bool, device=dev),
    "dones_left": torch.zeros(T, N_tot, 1, dtype=torch.bool, device=dev),
}
next_states_all = torch.randn(N_tot, 12, device=dev, generator=g)
for k, v in roll.items():
    ag.memory.tensors[k].copy_(v[:, sl])
ag._current_next_states = next_states_all[sl]

torch.manual_seed(42)
ag._update(timestep=8, timesteps=16)

flat = torch.cat([p.detach().reshape(-1) for p in (*ag.policy.parameters(), *ag.value.parameters())])
sbuf = torch.cat([
    ag._state_preprocessor.running_mean.reshape(-1),
    ag._state_preprocessor.running_variance.reshape(-1),
    ag._state_preprocessor.current_count.reshape(-1),
    ag._value_preprocessor.running_mean.reshape(-1),
    ag._value_preprocessor.running_variance.reshape(-1),
    ag._value_preprocessor.current_count.reshape(-1),
])
gathered_p = [torch.empty_like(flat) for _ in range(ws)]
gathered_s = [torch.empty_like(sbuf) for _ in range(ws)]
dist.all_gather(gathered_p, flat)
dist.all_gather(gathered_s, sbuf)
assert torch.equal(gathered_p[0], gathered_p[1]), f"param diff={(gathered_p[0]-gathered_p[1]).abs().max()}"
assert torch.equal(gathered_s[0], gathered_s[1]), f"scaler diff={(gathered_s[0]-gathered_s[1]).abs().max()}"
assert float(ag._state_preprocessor.current_count.item()) == float(T * N_tot + 1)
assert float(ag._value_preprocessor.current_count.item()) == float(2 * T * N_tot + 1)

if rank == 0:
    torch.save(
        {
            "flat": flat.cpu(),
            "sm": ag._state_preprocessor.running_mean.cpu(),
            "sv": ag._state_preprocessor.running_variance.cpu(),
            "sc": ag._state_preprocessor.current_count.cpu(),
            "vm": ag._value_preprocessor.running_mean.cpu(),
            "vv": ag._value_preprocessor.running_variance.cpu(),
            "vc": ag._value_preprocessor.current_count.cpu(),
        },
        os.environ["IPC_OUT_PT"],
    )

dist_mps.destroy_if_initialized()
print(f"RANK{rank}_OK", flush=True)
"""

_SINGLE_REF_SCRIPT = """
import os, torch
import torch.nn as nn
import gymnasium as gym
from skrl.memories.torch import RandomMemory
from skrl.models.torch import DeterministicMixin, GaussianMixin, Model
from skrl.resources.preprocessors.torch import RunningStandardScaler
from dexengine.rl.agents.per_side_ppo import PerSidePPO

class Pol(GaussianMixin, Model):
    def __init__(self, os_, as_, dev):
        Model.__init__(self, os_, as_, dev)
        GaussianMixin.__init__(self, clip_actions=False, clip_log_std=True, min_log_std=-20.0, max_log_std=2.0)
        self.net = nn.Sequential(nn.Linear(os_.shape[0], 32), nn.ReLU(), nn.Linear(32, as_.shape[0]))
        self.log_std_parameter = nn.Parameter(torch.zeros(as_.shape[0]))
    def compute(self, inputs, role=""):
        return self.net(inputs["states"]), self.log_std_parameter, {}

class Val(DeterministicMixin, Model):
    def __init__(self, os_, as_, dev):
        Model.__init__(self, os_, as_, dev)
        DeterministicMixin.__init__(self, clip_actions=False)
        self.net = nn.Sequential(nn.Linear(os_.shape[0], 32), nn.ReLU(), nn.Linear(32, 2))
    def compute(self, inputs, role=""):
        return self.net(inputs["states"]), {}

dev = torch.device("cuda:0")
torch.manual_seed(7)
os_ = gym.spaces.Box(-1.0, 1.0, shape=(12,))
as_ = gym.spaces.Box(-1.0, 1.0, shape=(6,))
models = {"policy": Pol(os_, as_, dev).to(dev), "value": Val(os_, as_, dev).to(dev)}
mem = RandomMemory(memory_size=8, num_envs=16, device=dev)
cfg = {
    "rollouts": 8, "learning_epochs": 2, "mini_batches": 2, "discount_factor": 0.99, "lambda": 0.95,
    "learning_rate": 1e-3, "learning_rate_scheduler": None, "random_timesteps": 0, "learning_starts": 0,
    "grad_norm_clip": 1.0, "ratio_clip": 0.2, "value_clip": 0.2, "clip_predicted_values": True,
    "entropy_loss_scale": 0.01, "value_loss_scale": 1.0, "kl_threshold": 0.0,
    "state_preprocessor": RunningStandardScaler, "state_preprocessor_kwargs": {"size": os_, "device": dev},
    "value_preprocessor": RunningStandardScaler, "value_preprocessor_kwargs": {"size": 2, "device": dev},
    "per_side_dims": (3, 3), "experiment": {"write_interval": 0, "checkpoint_interval": 0},
}
ref = PerSidePPO(models=models, memory=mem, observation_space=os_, action_space=as_, device=dev, cfg=cfg)
ref.init()
g = torch.Generator(device=dev).manual_seed(99)
T, N_tot = 8, 16
for k, shape, dt in (
    ("states", (T, N_tot, 12), None), ("actions", (T, N_tot, 6), None),
    ("terminated", (T, N_tot, 1), torch.bool), ("truncated", (T, N_tot, 1), torch.bool),
    ("rewards_right", (T, N_tot, 1), None), ("rewards_left", (T, N_tot, 1), None),
    ("values_two", (T, N_tot, 2), None), ("log_prob_r", (T, N_tot, 1), None),
    ("log_prob_l", (T, N_tot, 1), None), ("dones_right", (T, N_tot, 1), torch.bool),
    ("dones_left", (T, N_tot, 1), torch.bool),
):
    val = (
        torch.zeros(shape, dtype=torch.bool, device=dev)
        if dt is torch.bool
        else torch.randn(shape, device=dev, generator=g)
    )
    ref.memory.tensors[k].copy_(val)
ref._current_next_states = torch.randn(N_tot, 12, device=dev, generator=g)
torch.manual_seed(42)
ref._update(timestep=8, timesteps=16)

got = torch.load(os.environ["IPC_OUT_PT"], weights_only=True)
ref_flat = torch.cat([p.detach().reshape(-1) for p in (*ref.policy.parameters(), *ref.value.parameters())]).cpu()
max_p = float((got["flat"] - ref_flat).abs().max())
max_sm = float((got["sm"] - ref._state_preprocessor.running_mean.cpu()).abs().max())
max_sv = float((got["sv"] - ref._state_preprocessor.running_variance.cpu()).abs().max())
max_vm = float((got["vm"] - ref._value_preprocessor.running_mean.cpu()).abs().max())
print(f"PARITY_VS_SINGLE: max_p={max_p:.2e} max_sm={max_sm:.2e} max_sv={max_sv:.2e} max_vm={max_vm:.2e}", flush=True)
assert max_p < 1e-6, f"param drift {max_p}"
assert max_sm < 1e-12 and max_sv < 1e-12 and max_vm < 1e-12
"""


@pytest.mark.skipif(
    not torch.cuda.is_available() or shutil.which("nvidia-cuda-mps-control") is None,
    reason="requires CUDA GPU and nvidia-cuda-mps-control",
)
def test_mps_rank0_ipc_ppo_matches_single_process():
    """Live 2-rank CUDA MPS PerSidePPO update matches 1-process NE=2N update and syncs rank 1 bit-for-bit."""
    pytest.importorskip("skrl")
    with tempfile.TemporaryDirectory(prefix="dex_ipcppo_") as td:
        pdir, ldir = os.path.join(td, "p"), os.path.join(td, "l")
        out_pt = os.path.join(td, "ipc_out.pt")
        os.makedirs(pdir)
        os.makedirs(ldir)
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES="0",
            CUDA_MPS_PIPE_DIRECTORY=pdir,
            CUDA_MPS_LOG_DIRECTORY=ldir,
            DEXENGINE_INTRA_GPU_MPS="1",
            IPC_OUT_PT=out_pt,
            MASTER_ADDR="127.0.0.1",
            MASTER_PORT="29597",
            WORLD_SIZE="2",
            PYTHONPATH=os.getcwd(),
        )
        subprocess.run(["nvidia-cuda-mps-control", "-d"], env=env, check=True)
        try:
            p0 = subprocess.Popen([sys.executable, "-c", _IPC_WORKER_SCRIPT], env=dict(env, RANK="0", LOCAL_RANK="0"))
            p1 = subprocess.Popen([sys.executable, "-c", _IPC_WORKER_SCRIPT], env=dict(env, RANK="1", LOCAL_RANK="0"))
            rc0, rc1 = p0.wait(timeout=60), p1.wait(timeout=60)
            assert (rc0, rc1) == (0, 0), f"ranks exited {(rc0, rc1)}"
        finally:
            subprocess.run(["nvidia-cuda-mps-control"], input="quit\n", text=True, env=env, check=False)
        env_single = {
            k: v
            for k, v in os.environ.items()
            if k not in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "DEXENGINE_INTRA_GPU_MPS")
        }
        env_single.update(CUDA_VISIBLE_DEVICES="0", IPC_OUT_PT=out_pt, PYTHONPATH=os.getcwd())
        res = subprocess.run([sys.executable, "-c", _SINGLE_REF_SCRIPT], env=env_single, check=False)
        assert res.returncode == 0


def test_track_fast_matches_skrl_tracker():
    """Zero-sync GPU cumulative reward/timestep tracker matches stock skrl deque values bit-for-bit."""
    from collections import defaultdict, deque

    from dexengine.rl.agents.track_fast import flush_reward_tracker, record_transition_fast

    class _FakeAgent:
        def __init__(self):
            self.device = torch.device("cpu")
            self.write_interval = 10
            self._rollouts = 32
            self._cumulative_rewards = None
            self._cumulative_timesteps = None
            self._track_rewards = deque(maxlen=100)
            self._track_timesteps = deque(maxlen=100)
            self.tracking_data = defaultdict(list)

    ref, fast = _FakeAgent(), _FakeAgent()
    g = torch.Generator().manual_seed(11)
    for _ in range(40):
        r = torch.randn(16, 1, generator=g)
        term = torch.rand(16, 1, generator=g) < 0.12
        trunc = torch.rand(16, 1, generator=g) < 0.08
        if ref._cumulative_rewards is None:
            ref._cumulative_rewards = torch.zeros_like(r)
            ref._cumulative_timesteps = torch.zeros_like(r, dtype=torch.int32)
        ref._cumulative_rewards.add_(r)
        ref._cumulative_timesteps.add_(1)
        idx = (term | trunc).nonzero(as_tuple=False)[:, 0]
        if idx.numel():
            ref._track_rewards.extend(ref._cumulative_rewards[idx, 0].tolist())
            ref._track_timesteps.extend(ref._cumulative_timesteps[idx, 0].tolist())
            ref._cumulative_rewards[idx] = 0
            ref._cumulative_timesteps[idx] = 0
        record_transition_fast(fast, r, term, trunc)
    flush_reward_tracker(fast)
    assert list(fast._track_rewards) == pytest.approx(list(ref._track_rewards), abs=1e-6)
    assert list(fast._track_timesteps) == list(ref._track_timesteps)


def test_async_ckpt_and_nonfinite_discard(tmp_path):
    """Deferred async checkpoint writes atomically on submit and discards cleanly on non-finite update."""
    from dexengine.rl.train.async_ckpt import (
        discard_pending_checkpoint,
        install_async_checkpoint,
        submit_pending_checkpoint,
        wait_pending_checkpoint,
    )

    class _FakeAg:
        def __init__(self, d):
            self.experiment_dir = str(d)
            self.checkpoint_interval = 32
            self.checkpoint_modules = {"w": torch.nn.Linear(4, 2)}

        def _get_internal_value(self, mod):
            return mod.state_dict()

        def write_checkpoint(self, timestep, timesteps):
            raise AssertionError("original synchronous write_checkpoint should be replaced")

    ag = _FakeAg(tmp_path)
    assert install_async_checkpoint(ag)
    ag.write_checkpoint(32, 64)
    discard_pending_checkpoint(ag)
    assert not submit_pending_checkpoint(ag, 1)
    wait_pending_checkpoint(ag, shutdown=False)
    assert not (tmp_path / "checkpoints" / "agent_32.pt").exists()

    ag.write_checkpoint(64, 128)
    assert submit_pending_checkpoint(ag, 2)
    wait_pending_checkpoint(ag, shutdown=True)
    p = tmp_path / "checkpoints" / "agent_64.pt"
    assert p.exists()
    loaded = torch.load(p, map_location="cpu", weights_only=False)
    assert torch.equal(loaded["w"]["weight"], ag.checkpoint_modules["w"].weight.detach().cpu())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_token_trunk_packed_grad_parity():
    """Differentiable packed bmm update tokenizer matches eager per-token Linear forward and backward."""
    pytest.importorskip("skrl")
    from dexengine.rl.agents.token_policies import _TokenTrunk

    torch.manual_seed(3)
    slices = {f"t{i}": list(range(i * 5, i * 5 + (3 + (i % 4)))) for i in range(8)}
    obs_dim = max(max(v) for v in slices.values()) + 1
    tr_ref = _TokenTrunk(slices, d_model=32, n_layers=1, n_heads=4).cuda()
    tr_fast = _TokenTrunk(slices, d_model=32, n_layers=1, n_heads=4).cuda()
    tr_fast.load_state_dict(tr_ref.state_dict())

    obs = torch.randn(32, obs_dim, device="cuda")
    out_ref = tr_ref._trunk(obs)
    w_pad, b_tot = tr_fast._packed_embed_grad()
    out_fast = tr_fast._trunk_fast(obs, w_pad, b_tot)
    assert (out_ref - out_fast).abs().max().item() < 1e-5

    out_ref.sum().backward()
    out_fast.sum().backward()
    for (n1, p1), (_n2, p2) in zip(tr_ref.named_parameters(), tr_fast.named_parameters(), strict=True):
        assert (p1.grad - p2.grad).abs().max().item() < 1e-4, f"grad mismatch on {n1}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_warp_dls_ik_matches_isaaclab_controller():
    """Zero-copy indexed Warp 6x6 Cholesky DLS IK matches Isaac Lab DifferentialIKController with strided commands."""
    pytest.importorskip("isaaclab.utils")
    import isaaclab.utils.math as math_utils
    from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg

    from dexengine.rl.tasks.mdp.actions.ik_warp import solve_dls_ik_7dof_indexed

    torch.manual_seed(5)
    n, nb, nd, lam = 128, 20, 18, 0.05
    body_pos = torch.randn(n, nb, 3, device="cuda")
    body_quat = torch.nn.functional.normalize(torch.randn(n, nb, 4, device="cuda"), dim=-1)
    root_pos = torch.randn(n, 3, device="cuda")
    root_quat = torch.nn.functional.normalize(torch.randn(n, 4, device="cuda"), dim=-1)
    cmd = torch.randn(n, 7, device="cuda")
    cmd[:, 3:7] = torch.nn.functional.normalize(cmd[:, 3:7], dim=-1)
    jac_all = torch.randn(n, nb, 6, nd, device="cuda")
    q_all = torch.randn(n, nd, device="cuda")
    arm_ids = [2, 3, 4, 5, 6, 7, 8]
    lead = torch.randn(n, 7, device="cuda") * 0.02

    ik = DifferentialIKController(
        DifferentialIKControllerCfg(
            command_type="pose", use_relative_mode=False, ik_method="dls", ik_params={"lambda_val": lam}
        ),
        num_envs=n,
        device="cuda",
    )
    ik.set_command(cmd)
    ep, eq = math_utils.subtract_frame_transforms(root_pos, root_quat, body_pos[:, 7], body_quat[:, 7])
    jw = jac_all[:, 6, :, arm_ids]
    R = math_utils.matrix_from_quat(math_utils.quat_inv(root_quat))
    jb = torch.cat([torch.bmm(R, jw[:, :3, :]), torch.bmm(R, jw[:, 3:, :])], dim=1)
    q_ref = ik.compute(ep, eq, jb, q_all[:, arm_ids]) + lead
    q_wp = solve_dls_ik_7dof_indexed(
        body_pos,
        body_quat,
        7,
        root_pos,
        root_quat,
        ik.ee_pos_des,
        ik.ee_quat_des,
        jac_all,
        6,
        q_all,
        torch.tensor(arm_ids, dtype=torch.int32, device="cuda"),
        lam,
        lead_dq=lead,
    )
    assert (q_ref - q_wp).abs().mean().item() < 5e-5


def test_physx_buffer_scaling_and_split_off_groups():
    """PhysX buffers scale proportionally below NE=4096, and split-off groups compose with CG/DG/OG."""
    from dexengine.rl.tasks.scene.physx_buffers import scale_physx_buffers

    cfg = types.SimpleNamespace(
        gpu_max_rigid_contact_count=2**25,
        gpu_max_rigid_patch_count=2**21,
        gpu_found_lost_pairs_capacity=2**24,
        gpu_found_lost_aggregate_pairs_capacity=2**24,
        gpu_total_aggregate_pairs_capacity=2**24,
    )
    assert scale_physx_buffers(cfg, 4096) == {}
    scale_physx_buffers(cfg, 1024, skip_contact=True)
    assert cfg.gpu_max_rigid_contact_count == 2**25  # explicit override preserved
    assert cfg.gpu_max_rigid_patch_count == 2**19
    assert cfg.gpu_found_lost_pairs_capacity == 2**22

    pytest.importorskip("pxr")
    from pxr import Sdf, Usd, UsdPhysics

    from dexengine.rl.tasks.scene import collision_dyn_pairs as DG
    from dexengine.rl.tasks.scene import collision_groups as CG
    from dexengine.rl.tasks.scene import collision_obj_off as OG
    from dexengine.rl.tasks.scene import collision_split_off as SG

    stage = Usd.Stage.CreateInMemory()
    ps = stage.DefinePrim("/physicsScene", "PhysicsScene")
    ps.CreateAttribute("physxScene:invertCollisionGroupFilter", Sdf.ValueTypeNames.Bool).Set(True)
    stage.DefinePrim(CG.ROOT, "Scope")
    for leaf in (
        "Robot/r_arm",
        "Robot/torso",
        "RobotL/l_arm",
        "ObjectRight/b",
        "ObjectLeft/b",
        "Desk",
        "Disc/d",
        "Extra0/e",
    ):
        p = stage.DefinePrim(f"/World/envs/env_0/{leaf}", "Xform")
        UsdPhysics.RigidBodyAPI.Apply(p)
    lay = stage.GetRootLayer()
    CG._group_spec(lay, f"{CG.ROOT}/group0", ["/World/envs/env_0"], [f"{CG.ROOT}/group0"])
    CG.author(stage, [("/World/envs/env_0", ["/World/envs/env_0/Disc"])])
    DG.author(stage, [("/World/envs/env_0", "/World/envs/env_0/ObjectRight", "/World/envs/env_0/ObjectLeft")])
    OG.author(
        stage,
        [
            (
                "/World/envs/env_0",
                ["/World/envs/env_0/Extra0"],
                ["/World/envs/env_0/ObjectRight", "/World/envs/env_0/ObjectLeft"],
            )
        ],
    )
    SG.author(stage, ["/World/envs/env_0"])

    ix = CG.GroupIndex(stage)
    assert ix.blocked("/World/envs/env_0/Robot/r_arm", "/World/envs/env_0/RobotL/l_arm")
    assert ix.blocked("/World/envs/env_0/Robot/torso", "/World/envs/env_0/RobotL/l_arm")
    assert ix.blocked("/World/envs/env_0/Robot/r_arm", "/World/envs/env_0/Disc/d")
    assert ix.blocked("/World/envs/env_0/RobotL/l_arm", "/World/envs/env_0/Disc/d")
    assert not ix.blocked("/World/envs/env_0/Robot/r_arm", "/World/envs/env_0/ObjectRight/b")
    assert not ix.blocked("/World/envs/env_0/RobotL/l_arm", "/World/envs/env_0/ObjectLeft/b")
    assert not ix.blocked("/World/envs/env_0/Robot/r_arm", "/World/envs/env_0/Desk")
    assert ix.blocked("/World/envs/env_0/ObjectRight/b", "/World/envs/env_0/ObjectLeft/b")
    assert ix.blocked("/World/envs/env_0/Extra0/e", "/World/envs/env_0/ObjectRight/b")
    cls = {
        "/World/envs/env_0/Robot/r_arm": "RA",
        "/World/envs/env_0/Robot/torso": "OTHER",
        "/World/envs/env_0/RobotL/l_arm": "LA",
    }
    assert SG.cut(stage, cls, set(cls)) == (1, 1)


def test_strip_power_reward_strips_power_left():
    """--strip_power_reward 1 strips BOTH power and power_left."""
    from dexengine.rl.train.overrides_wrist_pose import human_pose_and_obs_overrides

    r = types.SimpleNamespace(power=object(), power_left=object(), other=object())
    cfg = types.SimpleNamespace(rewards=r)
    args = types.SimpleNamespace(strip_power_reward=1, disable_human_pose_rewards=0, human_pose_weight_scale=1.0)
    human_pose_and_obs_overrides(args, cfg)
    assert r.power is None and r.power_left is None and r.other is not None


def _make_parity_ppo(fused: bool):
    gym = pytest.importorskip("gymnasium")
    pytest.importorskip("skrl")
    from skrl.memories.torch import RandomMemory
    from skrl.models.torch import DeterministicMixin, GaussianMixin, Model
    from skrl.resources.preprocessors.torch import RunningStandardScaler

    from dexengine.rl.agents.per_side_ppo import PerSidePPO

    class _P(GaussianMixin, Model):
        def __init__(self, os_, as_, dev):
            Model.__init__(self, os_, as_, dev)
            GaussianMixin.__init__(self, clip_actions=False, clip_log_std=True, min_log_std=-20.0, max_log_std=2.0)
            self.net = torch.nn.Sequential(
                torch.nn.Linear(os_.shape[0], 32), torch.nn.ReLU(), torch.nn.Linear(32, as_.shape[0])
            )
            self.log_std_parameter = torch.nn.Parameter(torch.zeros(as_.shape[0]))

        def compute(self, inputs, role=""):
            return self.net(inputs["states"]), self.log_std_parameter.expand_as(self.net(inputs["states"])), {}

    class _V(DeterministicMixin, Model):
        def __init__(self, os_, as_, dev):
            Model.__init__(self, os_, as_, dev)
            DeterministicMixin.__init__(self, clip_actions=False)
            self.net = torch.nn.Sequential(torch.nn.Linear(os_.shape[0], 32), torch.nn.ReLU(), torch.nn.Linear(32, 2))

        def compute(self, inputs, role=""):
            return self.net(inputs["states"]), {}

    torch.manual_seed(17)
    dev = torch.device("cuda:0")
    os_, as_ = gym.spaces.Box(-1, 1, (16,)), gym.spaces.Box(-1, 1, (6,))
    models = {"policy": _P(os_, as_, dev).to(dev), "value": _V(os_, as_, dev).to(dev)}
    cfg = {
        "rollouts": 8,
        "learning_epochs": 4,
        "mini_batches": 4,
        "discount_factor": 0.99,
        "lambda": 0.95,
        "learning_rate": 5e-2,
        "learning_rate_scheduler": None,
        "random_timesteps": 0,
        "learning_starts": 0,
        "grad_norm_clip": 1.0,
        "ratio_clip": 0.2,
        "value_clip": 0.2,
        "clip_predicted_values": True,
        "entropy_loss_scale": 0.01,
        "value_loss_scale": 1.0,
        "kl_threshold": 0.01,
        "time_limit_bootstrap": True,
        "state_preprocessor": RunningStandardScaler,
        "state_preprocessor_kwargs": {"size": os_, "device": dev},
        "value_preprocessor": RunningStandardScaler,
        "value_preprocessor_kwargs": {"size": 2, "device": dev},
        "per_side_dims": (3, 3),
        "experiment": {"write_interval": 0, "checkpoint_interval": 0},
    }
    ag = PerSidePPO(
        models=models, memory=RandomMemory(8, 16, dev), observation_space=os_, action_space=as_, device=dev, cfg=cfg
    )
    if fused:
        ag.optimizer = torch.optim.Adam(
            list(models["policy"].parameters()) + list(models["value"].parameters()), lr=5e-2, fused=True
        )
    ag.init()
    return ag


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_fused_adam_kl_early_stop_and_hoisted_critic_parity():
    """PerSidePPO with fused CUDA Adam + GPU KL early-stop + hoisted critic matches unfused eager PPO."""
    _mk = _make_parity_ppo

    ag_ref, ag_fused = _mk(False), _mk(True)
    g = torch.Generator(device="cuda:0").manual_seed(23)
    for t in range(8):
        st = torch.randn(16, 16, device="cuda:0", generator=g)
        ns = torch.randn(16, 16, device="cuda:0", generator=g)
        rr = torch.randn(16, 1, device="cuda:0", generator=g)
        rl = torch.randn(16, 1, device="cuda:0", generator=g)
        term = torch.zeros(16, 1, dtype=torch.bool, device="cuda:0")
        trunc = torch.rand(16, 1, device="cuda:0", generator=g) < 0.25
        for ag in (ag_ref, ag_fused):
            torch.manual_seed(100 + t)
            act, _, _ = ag.act(st, t, 8)
            ag.record_transition(st, act, rr + rl, ns, term, trunc, {"reward_right": rr, "reward_left": rl}, t, 8)
    ag_ref._update(8, 8)
    ag_fused._update(8, 8)
    for p1, p2 in zip(ag_ref._all_params, ag_fused._all_params, strict=True):
        assert (p1 - p2).abs().max().item() < 1e-5
    assert bool(ag_fused._kl_tripped_epochs)  # confirms KL early-stop actually fired and matched!


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_legacy_unfused_adam_resume_and_live_scaler_nonfinite_guard(tmp_path):
    """Audit4A regressions: legacy unfused Adam checkpoint resumes cleanly into fused Adam + GPU KL skip, and
    agent_nonfinite() detects NaNs in rebound RunningStandardScaler stats on iter >= 2."""
    pytest.importorskip("skrl")
    from dexengine.rl.agents.ppo_fast import can_use_gpu_kl_skip
    from dexengine.rl.train.agent_build import ensure_fused_adam_after_load
    from dexengine.rl.train.nonfinite_guard import agent_nonfinite

    dev = torch.device("cuda:0")
    p_old = torch.nn.Linear(4, 2, device=dev)
    opt_old = torch.optim.Adam(p_old.parameters(), lr=1e-3, fused=False)
    p_old(torch.randn(3, 4, device=dev)).sum().backward()
    opt_old.step()
    sd = opt_old.state_dict()
    assert sd["param_groups"][0].get("fused", False) is False

    p_new = torch.nn.Linear(4, 2, device=dev)
    opt_new = torch.optim.Adam(p_new.parameters(), lr=1e-3, fused=True)
    opt_new.load_state_dict(sd)
    assert not can_use_gpu_kl_skip(opt_new, distributed=False, mixed_precision=False)

    pre = types.SimpleNamespace(running_mean=torch.zeros(4, device=dev), running_variance=torch.ones(4, device=dev))
    fake_ag = types.SimpleNamespace(
        policy=p_new, value=p_new, optimizer=opt_new, _state_preprocessor=pre, _value_preprocessor=None
    )
    ensure_fused_adam_after_load(fake_ag)
    assert can_use_gpu_kl_skip(opt_new, distributed=False, mixed_precision=False)
    p_new(torch.randn(3, 4, device=dev)).sum().backward()
    opt_new.found_inf = torch.tensor(1.0, device=dev)
    opt_new.step()
    opt_new.found_inf = None

    assert agent_nonfinite(fake_ag) == []
    # Simulate RunningStandardScaler._parallel_variance rebinding running_mean to a brand-new NaN tensor on iter 2.
    pre.running_mean = torch.tensor([0.0, float("nan"), 0.0, 0.0], device=dev)
    bad = agent_nonfinite(fake_ag)
    assert any(k == "state_preprocessor.running_mean" for k, _, _ in bad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_token_trunk_no_grad_tracks_fused_adam_and_rebuilds_flat_idx():
    """Regressions: no-grad CUDA forward must reflect live params after fused Adam steps
    (no stale _version cache) and load_state_dict with reordered _idx_<i> must refresh _flat_idx."""
    pytest.importorskip("skrl")
    from dexengine.rl.agents.token_policies import _TokenTrunk

    dev = torch.device("cuda:0")
    torch.manual_seed(11)
    slices = {"a": [0, 1, 2], "b": [3, 4, 5, 6, 7], "c": [8, 9]}
    tr = _TokenTrunk(slices, d_model=32, n_layers=1, n_heads=4).to(dev)
    x = torch.randn(32, 10, device=dev)
    with torch.no_grad():
        y_init = tr(x).clone()
    opt = torch.optim.Adam(tr.parameters(), lr=5e-2, fused=True)
    for _ in range(5):
        opt.zero_grad()
        (tr(x) ** 2).sum().backward()
        opt.step()
    with torch.no_grad():
        y_fast = tr(x)
        y_ref = tr._trunk(x)
    assert (y_fast - y_init).abs().max().item() > 0.05
    assert (y_fast - y_ref).abs().max().item() < 1e-2

    # D8: load_state_dict with swapped _idx_0 / _idx_2 updates _flat_idx automatically.
    sd = {k: v.clone() for k, v in tr.state_dict().items()}
    sd["_idx_0"] = torch.tensor([2, 1, 0], dtype=torch.long, device=dev)
    tr.load_state_dict(sd, strict=True)
    with torch.no_grad():
        assert (tr(x) - tr._trunk(x)).abs().max().item() < 1e-2


def test_physx_overflow_regex_and_worker_log_auto_resume(tmp_path):
    """Regressions: PxGpuDynamicsMemoryConfig overflow lines are caught, and
    _find_memory_failure / _archive_segment_logs cover worker logs."""
    from dexengine.rl.launch import process as P
    from dexengine.rl.launch import training as T

    log0 = tmp_path / "RUN_train.log"
    log1 = tmp_path / "RUN_train_rank1.log"
    log0.write_text(
        "[CKPT_SAVED] agent_800.pt iter=25\n"
        "The application needs to increase PxGpuDynamicsMemoryConfig::foundLostPairsCapacity "
        "to 524288, otherwise, the simulation will miss interactions\n"
        "PhysX error: contact buffer overflow detected\n"
    )
    ov = P.physx_overflow(log0)
    assert ov["foundLostPairsCapacity"] == 1 and ov["contact"] == 1

    log0.write_text("[CKPT_SAVED] agent_800.pt iter=25\ngloo barrier error\n")
    log1.write_text("RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB\n")
    hit = T._find_memory_failure(tmp_path, "RUN", log0)
    assert hit is not None and "[CKPT_SAVED] agent_800.pt iter=25" in hit[0] and "CUDA out of memory" in hit[1]
    T._archive_segment_logs(tmp_path, "RUN", log0, 1)
    assert (tmp_path / "RUN_train_seg1.log").is_file()
    assert (tmp_path / "RUN_train_rank1_seg1.log").is_file()
    assert not log0.exists() and not log1.exists()
