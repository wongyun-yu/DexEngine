<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/dexengine_wordmark_dark.png">
    <img alt="DexEngine" src="docs/assets/dexengine_wordmark_light.png" width="440">
  </picture>
</p>

<h3 align="center">Scaling Human Demonstrations into Physically Executable Whole-Robot Data</h3>

<p align="center">
  <a href="https://arxiv.org/abs/2611.33579"><img alt="Paper on arXiv" src="https://img.shields.io/badge/Paper-arXiv-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white"></a>
  <a href="https://wongyun-yu.github.io/dexengine/"><img alt="Project page" src="https://img.shields.io/badge/Project-Page-2B6CB0?style=for-the-badge"></a>
  <a href="https://huggingface.co/datasets/Wongyun/DexEngine"><img alt="Dataset on Hugging Face" src="https://img.shields.io/badge/Dataset-Hugging%20Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black"></a>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: Apache 2.0" src="https://img.shields.io/badge/License-Apache%202.0-blue"></a>
  <img alt="Isaac Lab 2.2, Isaac Sim 5.1" src="https://img.shields.io/badge/Isaac%20Lab-2.2%20%C2%B7%20Isaac%20Sim%205.1-76B900?logo=nvidia&logoColor=white">
  <img alt="Python 3.11 and 3.12" src="https://img.shields.io/badge/Python-3.11%20%C2%B7%203.12-3776AB?logo=python&logoColor=white">
</p>

<p align="center">
  <img alt="Human demonstration clips in, physics-verified robot episodes out" src="docs/assets/teaser.jpg" width="92%">
</p>

DexEngine turns public human hand–object captures into train-ready LeRobot datasets for a bimanual robot with
dexterous hands. The input is a capture with the MANO pose of each human hand, object meshes, and the 6-DoF pose of
each object; the output is one LeRobot dataset per robot hand and source dataset. Every episode is recorded from a
physics rollout on the robot. The method is described in Sec. 3 of the paper.

- **Whole robot.** The human hands are retargeted to the robot's hands; a scene placement, arm IK and retiming then put
  the motion on both arms.
- **Physically executable.** A residual RL policy in Isaac Lab corrects each bundle of clips under realistic arm/hand
  plants, and a judge in a fresh process decides which clips are accepted.
- **Ready to train on.** Each episode holds joint states, policy actions, object poses, contact forces, ego stereo,
  exocentric and depth images, and a language instruction.

## Pipeline

| | Stage | What it does | Entry point |
|---|---|---|---|
| 1 | Retargeting | raw capture → MANO layer → floating robot hands | `python -m dexengine.data.read_raw` |
| 2 | IK grounding | placement search, arm IK and retiming for both arms | `bash scripts/stage2_ground.sh` |
| 3 | RL in Isaac Lab | residual PPO per bundle of clips, then the judge | `python scripts/stage3_rl.py` |
| 4 | Recording | accepted clips with pose and visual augmentation | `python scripts/stage4_record.py` |

A full pass for one hand and one dataset: [docs/pipeline.md](docs/pipeline.md#a-full-pass-for-one-hand-and-one-dataset).

## Robots, hands and datasets

| | |
|---|---|
| Arm | Rainbow Robotics RB-Y1 (`rby1`) |
| Hands | Sharpa Wave (`sharpa_wave`) · Wuji Hand 2 (`wuji2`) · ROBOTERA XHand Pro (`xhand_pro`) · Tesollo DG-5F-S (`dg5f_s`) |
| Datasets | ARCTIC · DexCanvas · GRAB · H2O · HOCAP · HOT3D · HRDexDB · OakInk2 · TACO |

The registries print the ids: `python -m dexengine.core.paths --what combo-ids` and `--what datasets`. Per-dataset
and per-hand notes: [docs/datasets.md](docs/datasets.md) · [docs/hands.md](docs/hands.md).

## Getting started

```bash
git lfs install && git lfs pull
# the retargeting environment
python -m venv .venv && .venv/bin/pip install -e ".[retarget]"
# the robot and hand files
python -m dexengine.robots.vendor fetch --data-root <data root>
python -m dexengine.robots.vendor build --data-root <data root>
```

Stages 2–4 also need Isaac Lab; the MANO models and four shipped inputs are downloaded separately. Every step:
[docs/installation.md](docs/installation.md).

## Documentation

| Topic | Contents |
|---|---|
| [Installation](docs/installation.md) | environments, robot and hand assets |
| [Pipeline](docs/pipeline.md) | a full pass, stage contracts, clip acceptance |
| [Datasets](docs/datasets.md) | readers, per-dataset notes, shipped inputs |
| [Hands](docs/hands.md) | hand assets, adding a hand |
| [Robot & hand plants](docs/sysid.md) | RB-Y1 impedance arm plant, 4-hand finger drives, switches |
| [Configuration](docs/configuration.md) | configuration files, data root, data layout, environment variables |
| [Cluster](docs/cluster.md) | local GPUs, Slurm, Kubernetes |
| [Acceleration](docs/acceleration.md) | Stage 1–4 acceleration engineering and per-VRAM-tier fastest recipes |
| [Changelog](CHANGELOG.md) | every behaviour change, per version |

## What changed in v0.4

`v0.4` updates DexEngine from `v0.2.1` across all four stages ([full changelog](CHANGELOG.md)):

- **Realistic 4-hand robot/hand physics:** RB-Y1 impedance arm plant using Rainbow Robotics' official
  `rby1-sim-isaac` (Apache-2.0) motor profiles in fused float32 Warp kernels + open-loop clamped kinematic IK,
  `dt = 0.01 s`-stable finger drives for all four hands (`wuji2`, `xhand_pro`, `dg5f_s`, `sharpa_wave`), and flat
  realistic contact friction (`μ = 1.0`).
- **Higher Stage 1–2 kinematic yield & speed:** +10.7% Stage 1 clips, +30.6% Stage 2 ADOPTED across all 9/9 datasets
  with zero physical threshold relaxation, 18.3× faster Stage 1 HOT3D IK, 203.7× faster Step 2e, 1.85× faster Stage 2
  Judge, and `uni_layout` templates for all four hands.
- **Stronger Stage 3 RL convergence & multi-GPU throughput:** `arm_plant_obs=1` and cosine LR decay after 50% hold,
  `2×W=2` Warp packing, local `SLOT_SCRATCH`, NUMA CPU affinity & worker thread caps, and clean `SIGTERM` MPS teardown.
- **Stage 4 & pure-pipeline packaging:** single-clip per-env collision groups (`collision_groups.require_env_groups`),
  SharpA Wave spacer USD pin refresh, and a clean pure-pipeline repository layout.

## Citation

```bibtex
@article{yu2026dexengine,
  title   = {DexEngine: Scaling Human Demonstrations into
             Physically Executable Whole-Robot Data},
  author  = {Yu, Wongyun and Kim, Honggeun and Lee, Donguk and
             Kim, Minchan and Choe, Kyoung Whan and Cho, Minsu},
  journal = {arXiv preprint arXiv:2611.33579},
  year    = {2026}
}
```

## License

Apache License 2.0 ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)); third-party code and assets are listed in
[`THIRD_PARTY.md`](THIRD_PARTY.md). Source datasets are not distributed: download each under its own terms
([docs/datasets.md](docs/datasets.md)).
