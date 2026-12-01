"""Intra-GPU CUDA MPS split-and-merge launcher & distributed PPO math parity tests (CPU)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from dexengine.rl import launch
from dexengine.rl.launch import mps
from dexengine.rl.launch.recipe import RecipeError


def _base_env(**extra):
    env = {
        "SIDE": "both",
        "GPU": "1",
        "SEQ_DIR": "/x",
        "DEXENGINE_ARM": "rby1",
        "DEXENGINE_HAND": "xhand_pro",
        "DEXENGINE_DATASET": "taco",
        "DEXENGINE_EMBODIMENT": "bimanual",
    }
    env.update(extra)
    return env


def test_request_mps_workers_validation():
    # Single-GPU training defaults to 2 (1-bundle Split & Merge); non-train and multi-GPU default to 1.
    r_def = launch.from_env("r", _base_env())
    assert r_def.mps_workers == 2 and not r_def.mps_workers_explicit
    r_optout = launch.from_env("r", _base_env(MPS_WORKERS="1"))
    assert r_optout.mps_workers == 1 and r_optout.mps_workers_explicit
    r_exp = launch.from_env("r", _base_env(MPS_WORKERS="2"))
    assert r_exp.mps_workers == 2 and r_exp.mps_workers_explicit
    assert launch.from_env("r", _base_env(SMOKE="1")).mps_workers == 1
    assert launch.from_env("r", _base_env(FROZEN_REPLAY_CKPT="/ck.pt")).mps_workers == 1
    assert launch.from_env("r", _base_env(GPU="0,1")).mps_workers == 1
    for bad in (
        {"MPS_WORKERS": "0"},
        {"MPS_WORKERS": "two"},
        {"MPS_WORKERS": "2", "SMOKE": "1"},
        {"MPS_WORKERS": "2", "FROZEN_REPLAY_CKPT": "/ck.pt"},
        {"MPS_WORKERS": "2", "GPU": "0,1"},
    ):
        with pytest.raises(RecipeError):
            launch.from_env("r", _base_env(**bad))


def test_default_mps_odd_ne_fallback_vs_explicit_error(monkeypatch, tmp_path):
    from dexengine.rl.launch import preflight

    monkeypatch.setattr(preflight, "check_bimanual", lambda *a, **k: "")
    # Default MPS_WORKERS=2 gracefully falls back to 1 when NE is not divisible by 2.
    (p_auto,) = launch.resolve(launch.from_env("r", _base_env(NE="1"), root=tmp_path))
    assert p_auto.mps_workers == 1
    # Explicit MPS_WORKERS=2 still fails loudly on odd NE.
    with pytest.raises(RecipeError, match="evenly divisible"):
        launch.resolve(launch.from_env("r", _base_env(NE="1", MPS_WORKERS="2"), root=tmp_path))


def test_worker_argv_and_rank_log():
    argv = ["dexengine/rl/cli.py", "--num_envs", "4096", "--seed", "42", "--mini_batches", "16"]
    a0 = mps.worker_argv(argv, 2, 0)
    a1 = mps.worker_argv(argv, 2, 1)
    assert a0 == ["dexengine/rl/cli.py", "--num_envs", "2048", "--seed", "42", "--mini_batches", "16"]
    assert a1 == ["dexengine/rl/cli.py", "--num_envs", "2048", "--seed", "43", "--mini_batches", "16"]
    assert "--distributed" not in a0 and "--distributed" not in a1
    with pytest.raises(RecipeError, match="evenly divisible"):
        mps.worker_argv(["dexengine/rl/cli.py", "--num_envs", "1001"], 2, 0)
    base = Path("/tmp/RUN_train.log")
    assert mps.rank_log(base, 0) == base
    assert mps.rank_log(base, 1) == Path("/tmp/RUN_train_rank1.log")


def test_auto_workers_for_gpu(monkeypatch, tmp_path):
    from dexengine.rl.launch import dispatch, preflight
    from dexengine.rl.launch import plan as PL
    from dexengine.rl.launch.process import Launch

    argv4096 = ["dexengine/rl/cli.py", "--num_envs", "4096"]
    argv1024 = ["dexengine/rl/cli.py", "--num_envs", "1024"]
    argv4098 = ["dexengine/rl/cli.py", "--num_envs", "4098"]
    monkeypatch.setattr(mps, "_gpu_vram_mib", lambda _g: (49152, 48000))  # 48 GiB idle -> W=4
    assert mps.auto_workers_for_gpu("0", argv4096, 2) == 4
    assert mps.auto_workers_for_gpu("0", argv1024, 2) == 2  # NE < 2048 stays 2
    assert mps.auto_workers_for_gpu("0", argv4098, 2) == 2  # not divisible by 4 stays 2
    assert mps.auto_workers_for_gpu("0", argv4096, 1) == 1
    monkeypatch.setattr(mps, "_gpu_vram_mib", lambda _g: (49152, 24000))  # 48 GiB crowded -> W=2
    assert mps.auto_workers_for_gpu("0", argv4096, 2) == 2
    monkeypatch.setattr(mps, "_gpu_vram_mib", lambda _g: (32607, 31000))  # 32 GiB GPU -> W=4
    assert mps.auto_workers_for_gpu("0", argv4096, 2) == 4
    monkeypatch.setattr(mps, "_gpu_vram_mib", lambda _g: (24564, 24000))  # 24 GiB GPU -> W=2
    assert mps.auto_workers_for_gpu("0", argv4096, 2) == 2
    monkeypatch.setattr(mps, "_gpu_vram_mib", lambda _g: None)
    assert mps.auto_workers_for_gpu("0", argv4096, 2) == 2

    # Passed gpu_vram (from wait_gpu) bypasses _gpu_vram_mib completely (0 extra subprocess calls).
    def _boom(_g):
        raise AssertionError("should not invoke nvidia-smi when gpu_vram is already supplied")

    monkeypatch.setattr(mps, "_gpu_vram_mib", _boom)
    assert mps.auto_workers_for_gpu("0", argv4096, 2, gpu_vram=(49152, 46000)) == 4
    assert mps.auto_workers_for_gpu("0", argv4096, 2, gpu_vram=(32607, 32000)) == 4
    assert mps.auto_workers_for_gpu("0", argv4096, 2, gpu_vram=(24564, 24000)) == 2
    ln = Launch(argv=argv4096, env={}, process_env={"CUDA_VISIBLE_DEVICES": "0"}, log=Path("/tmp/x.log"), mps_workers=2)
    assert mps.resolve_auto_workers(ln, gpu_vram=(49152, 46000)) == 4
    assert ln.mps_workers == 4 and ln.mps_workers_resolved
    assert mps.resolve_auto_workers(ln) == 4  # idempotent: does not re-query _gpu_vram_mib
    ln_exp = Launch(
        argv=argv4096,
        env={},
        process_env={"CUDA_VISIBLE_DEVICES": "0"},
        log=Path("/tmp/x.log"),
        mps_workers=2,
        mps_workers_explicit=True,
    )
    assert mps.resolve_auto_workers(ln_exp, gpu_vram=(49152, 48000)) == 2  # explicit caller wins

    # R3-1: manifest records RECIPE::MPS_WORKERS=<w> and a retry reuses it without re-querying VRAM.
    monkeypatch.setattr(preflight, "check_bimanual", lambda *a, **k: "")
    p1 = PL.prepare(launch.from_env("r_lock", _base_env(), root=tmp_path))
    cmd_path = tmp_path / "r_lock_cmd.txt"
    assert mps.resolve_request_workers(p1, cmd_path, gpu_vram=(49152, 46000)) == 4
    assert p1.req.mps_workers == 4 and p1.req.mps_workers_resolved
    man_text = dispatch.manifest(p1, "r_lock")
    assert "RECIPE::MPS_WORKERS=4\n" in man_text
    cmd_path.write_text(man_text)
    p2 = PL.prepare(launch.from_env("r_lock", _base_env(), root=tmp_path))
    assert mps.resolve_request_workers(p2, cmd_path, gpu_vram=(32607, 20000)) == 4  # retry locks recorded W=4
    assert p2.req.mps_workers == 4 and p2.req.mps_workers_resolved


def test_plan_gpu_concurrency_and_slot_aware_workers(monkeypatch, tmp_path):
    from dexengine.rl.launch import process as proc_mod

    # 24 GiB -> 1 bundle x W=2; 32 GiB -> 1 bundle x W=4
    p24 = mps.plan_gpu_concurrency(24564, 24000, host_ram_gib=64.0)
    assert (p24.slots, p24.workers, p24.mode) == (1, 2, "throughput")
    p32 = mps.plan_gpu_concurrency(32607, 32000, host_ram_gib=128.0)
    assert (p32.slots, p32.workers, p32.mode) == (1, 4, "throughput")
    # 48 GiB GPU with 90 GiB of host memory -> throughput mode packs 2 bundles x W=2
    p48 = mps.plan_gpu_concurrency(46068, 45900, host_ram_gib=90.0)
    assert (p48.slots, p48.workers, p48.mode) == (2, 2, "throughput")
    p48_full = mps.plan_gpu_concurrency(49140, 48800, host_ram_gib=128.0)
    assert (p48_full.slots, p48_full.workers, p48_full.mode) == (2, 2, "throughput")
    # Explicit single mode dedicates 1 bundle/GPU for lowest latency (1xW=4 >= 32 GiB, 1xW=2 on 24 GiB or tight host)
    assert (
        mps.plan_gpu_concurrency(46068, 45900, mode="single", host_ram_gib=90.0, usable_cpus=12).slots,
        mps.plan_gpu_concurrency(46068, 45900, mode="single", host_ram_gib=90.0, usable_cpus=12).workers,
    ) == (1, 4)
    assert (
        mps.plan_gpu_concurrency(81920, 81000, mode="single", host_ram_gib=160.0, usable_cpus=24).slots,
        mps.plan_gpu_concurrency(81920, 81000, mode="single", host_ram_gib=160.0, usable_cpus=24).workers,
    ) == (1, 4)
    assert mps.plan_gpu_concurrency(24564, 24000, mode="single", host_ram_gib=64.0).workers == 2
    assert mps.plan_gpu_concurrency(46068, 45900, mode="single", host_ram_gib=24.0).workers == 2
    assert mps.plan_gpu_concurrency(46068, 45900, mode="single", host_ram_gib=90.0, usable_cpus=2).workers == 2
    with pytest.raises(ValueError, match="mode"):
        mps.plan_gpu_concurrency(46068, 45900, mode="fast")
    with pytest.raises(RecipeError, match="DEXENGINE_GPU_MODE"):
        launch.from_env("r", _base_env(DEXENGINE_GPU_MODE="bogus"))
    # 48 GiB with tight host RAM (48 GiB) or heavy oakink2 bundle (30,500 MiB) -> falls back to 1 bundle x W=4
    p_ram = mps.plan_gpu_concurrency(46068, 45900, host_ram_gib=48.0)
    assert (p_ram.slots, p_ram.workers) == (1, 4)
    p_oak = mps.plan_gpu_concurrency(46068, 45900, host_ram_gib=90.0, slot_vram_mib=30500)
    assert (p_oak.slots, p_oak.workers) == (1, 4)
    # 80 / 96 / 141 GiB GPUs keep the same conservative 2 bundles x W=2 default as 48 GiB until empirically tuned
    p80 = mps.plan_gpu_concurrency(81920, 81000, host_ram_gib=160.0)
    assert (p80.slots, p80.workers) == (2, 2)
    p96 = mps.plan_gpu_concurrency(98304, 97500, host_ram_gib=192.0)
    assert (p96.slots, p96.workers) == (2, 2)
    p141 = mps.plan_gpu_concurrency(143771, 143000, host_ram_gib=220.0)
    assert (p141.slots, p141.workers) == (2, 2)

    # Slot-aware auto_workers_for_gpu: slots>=2 locks lanes to W=2 across 48/80+ GiB; slots=1 picks W=4 on >=32 GiB.
    argv = ["dexengine/rl/cli.py", "--num_envs", "4096"]
    monkeypatch.setenv("DEXENGINE_GPU_SLOTS", "2")
    assert mps.auto_workers_for_gpu("0", argv, 2, gpu_vram=(46068, 45900)) == 2
    assert mps.auto_workers_for_gpu("0", argv, 2, gpu_vram=(81920, 81000)) == 2
    monkeypatch.delenv("DEXENGINE_GPU_SLOTS", raising=False)
    assert mps.auto_workers_for_gpu("0", argv, 2, gpu_vram=(46068, 45900)) == 4
    assert mps.auto_workers_for_gpu("0", argv, 2, gpu_vram=(32607, 32000)) == 4
    assert mps.auto_workers_for_gpu("0", argv, 2, gpu_vram=(24564, 24000)) == 2

    # Default TORCHINDUCTOR_COMPILE_THREADS=1 + glibc malloc tuning in worker env and child_environ (override wins).
    monkeypatch.setattr(mps, "_available_cpus", lambda: 12)
    test_port = 29500
    wenv = mps._worker_env(
        {"DEXENGINE_GPU_SLOTS": "2", "DEXENGINE_JIT_CACHE_DIR": str(tmp_path / "jit")},
        workers=2,
        rank=1,
        gpu="0",
        port=test_port,
        pipe_dir="/tmp/p",
        log_dir="/tmp/l",
        tmp=tmp_path / "t",
    )
    assert wenv["TORCHINDUCTOR_COMPILE_THREADS"] == "1"
    assert wenv["PXR_WORK_THREAD_LIMIT"] == "3"  # 12 // (2 workers * 2 slots)
    lab = tmp_path / "IsaacLab"
    (lab / "env_isaaclab" / "bin").mkdir(parents=True)
    monkeypatch.setenv("ISAACLAB_DIR", str(lab))
    for k in ("TORCHINDUCTOR_COMPILE_THREADS", "MALLOC_ARENA_MAX", "MALLOC_MMAP_THRESHOLD_"):
        monkeypatch.delenv(k, raising=False)
    ln = proc_mod.Launch(argv=argv, env={}, process_env={"CUDA_VISIBLE_DEVICES": "0"}, log=tmp_path / "a.log")
    ce = proc_mod.child_environ(ln, tmp_path)
    assert ce["TORCHINDUCTOR_COMPILE_THREADS"] == "1"
    assert ce["MALLOC_ARENA_MAX"] == "2"
    assert ce["MALLOC_MMAP_THRESHOLD_"] == "131072"
    monkeypatch.setenv("TORCHINDUCTOR_COMPILE_THREADS", "4")
    assert proc_mod.child_environ(ln, tmp_path)["TORCHINDUCTOR_COMPILE_THREADS"] == "4"


def _gloo_worker(rank: int, world: int, port: int, queue) -> None:
    import torch

    from dexengine.rl.train import dist_mps

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["WORLD_SIZE"] = str(world)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = "0"
    os.environ["DEXENGINE_INTRA_GPU_MPS"] = "1"
    torch.cuda.set_device = lambda _d: None  # CPU-only unit test: avoid CUDA context init
    dist_mps.configure_before_skrl()
    import skrl  # noqa: F401 — triggers skrl._Config().PyTorch -> routed nccl->gloo
    from skrl.resources.preprocessors.torch import RunningStandardScaler

    dist_mps.install_scaler_sync()

    # 1. RunningStandardScaler cross-rank sync vs single concatenated batch (2D & 3D)
    torch.manual_seed(7)
    x2 = torch.randn(1024, 32) * 4.5 + 15.0
    x3 = torch.randn(16, 256, 2) * 2.1 - 3.0
    sc2 = RunningStandardScaler(size=32, device="cpu")
    sc3 = RunningStandardScaler(size=2, device="cpu")
    sc2(x2[rank * 512 : (rank + 1) * 512], train=True)
    sc3(x3[:, rank * 128 : (rank + 1) * 128, :], train=True)
    ref2 = RunningStandardScaler(size=32, device="cpu")
    ref3 = RunningStandardScaler(size=2, device="cpu")
    ref2._parallel_variance(x2.double().mean(0), x2.double().var(0, unbiased=True), x2.shape[0])
    ref3._parallel_variance(x3.double().mean((0, 1)), x3.double().var((0, 1), unbiased=True), x3.shape[0] * x3.shape[1])
    e2_m = (sc2.running_mean - ref2.running_mean).abs().max().item()
    e2_v = (sc2.running_variance - ref2.running_variance).abs().max().item()
    e3_m = (sc3.running_mean - ref3.running_mean).abs().max().item()
    e3_v = (sc3.running_variance - ref3.running_variance).abs().max().item()
    n2, n3 = int(sc2.current_count.item()), int(sc3.current_count.item())

    # 2. fused reduce_models across policy & value
    pol = torch.nn.Linear(4, 2)
    val = torch.nn.Linear(4, 1)
    for p in pol.parameters():
        p.grad = torch.full_like(p, float(rank + 1))
    for p in val.parameters():
        p.grad = torch.full_like(p, float(10 * (rank + 1)))
    dist_mps.reduce_models(pol, val)
    pol_g = pol.weight.grad.mean().item()
    val_g = val.weight.grad.mean().item()

    # 3. sync_stop_flag: rank 0 True, rank 1 False -> both True
    stop = dist_mps.sync_stop_flag(rank == 0, torch.device("cpu"))
    queue.put((rank, n2, n3, e2_m, e2_v, e3_m, e3_v, pol_g, val_g, stop))
    dist_mps.destroy_if_initialized()


def test_clients_of_a_pinned_shared_daemon_ask_for_device_0(monkeypatch, tmp_path, capsys):
    """A daemon pinned to one physical GPU shows it as device 0. The cluster runner's per-GPU daemon is one; on a host
    where that GPU is not device 0 a client asking for the physical id found no GPU (two-bundle launch on GPU 2 of an
    eight-GPU host, 2026-12-01)."""
    from dexengine.rl.launch import process

    pipe = {mps.PIPE_ENV: "/tmp/p2"}
    assert mps.client_visible_devices("2", environ={}) == "2"  # no daemon, or a host-wide one: the host's numbering
    assert mps.client_visible_devices("2", environ=pipe) == "2"
    assert mps.client_visible_devices("2", owned=True, environ={}) == "0"  # the launch's own private daemon
    assert mps.client_visible_devices("2", environ={**pipe, mps.PINNED_GPU_ENV: "2"}) == "0"
    assert "pins GPU2 as its device 0" in capsys.readouterr().out
    with pytest.raises(RecipeError, match="serves another GPU"):
        mps.client_visible_devices("3", environ={**pipe, mps.PINNED_GPU_ENV: "2"})
    with pytest.raises(RecipeError, match="without CUDA_MPS_PIPE_DIRECTORY"):
        mps.client_visible_devices("2", environ={mps.PINNED_GPU_ENV: "2"})

    ln = process.Launch(argv=["x.py"], env={}, process_env={"CUDA_VISIBLE_DEVICES": "2"}, log=tmp_path / "x.log")
    root = Path(__file__).resolve().parents[2]
    isaac = tmp_path / "isaac"
    (isaac / "env_isaaclab/bin").mkdir(parents=True)
    (isaac / "env_isaaclab/bin/python").symlink_to(sys.executable)
    monkeypatch.setenv("ISAACLAB_DIR", str(isaac))
    monkeypatch.delenv(mps.PINNED_GPU_ENV, raising=False)
    assert process.child_environ(ln, root)["CUDA_VISIBLE_DEVICES"] == "2"
    monkeypatch.setenv(mps.PIPE_ENV, "/tmp/p2")
    monkeypatch.setenv(mps.PINNED_GPU_ENV, "2")
    child = process.child_environ(ln, root)
    assert child["CUDA_VISIBLE_DEVICES"] == "0" and mps.PINNED_GPU_ENV not in child
    assert ln.process_env["CUDA_VISIBLE_DEVICES"] == "2"  # the launcher's own statement of the GPU stays physical


def test_gloo_parallel_moments_reduce_and_stop_sync():
    pytest.importorskip("skrl")
    import torch.multiprocessing as mp

    port = mps._free_port()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    mp.spawn(_gloo_worker, args=(2, port, q), nprocs=2, join=True)
    res = [q.get(), q.get()]
    for _rank, n2, n3, e2_m, e2_v, e3_m, e3_v, pol_g, val_g, stop in res:
        assert n2 == 1025 and n3 == 4097
        assert e2_m < 1e-12 and e2_v < 1e-12
        assert e3_m < 1e-12 and e3_v < 1e-12
        assert pol_g == pytest.approx(1.5) and val_g == pytest.approx(15.0)
        assert stop is True
