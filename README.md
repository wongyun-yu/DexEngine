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
  <img alt="Isaac Lab 2.3 and 3.1" src="https://img.shields.io/badge/Isaac%20Lab-2.3%20%2F%203.1-76B900?logo=nvidia&logoColor=white">
  <img alt="Python 3.11 and 3.12" src="https://img.shields.io/badge/Python-3.11%20%C2%B7%203.12-3776AB?logo=python&logoColor=white">
</p>

<p align="center">
  <img alt="Human demonstration clips in, physics-verified robot episodes out" src="docs/assets/teaser.jpg" width="92%">
</p>

DexEngine turns public human hand–object captures into train-ready LeRobot datasets for bimanual robots with
dexterous hands (or built-in floating hands via `DEXENGINE_ARM=floating`). The input is a capture with the MANO pose
of each human hand, object meshes, and the 6-DoF pose of each object; the output is one LeRobot dataset per robot hand
and source dataset. Every episode is recorded from a physics rollout on the robot. The method is described in Sec. 3
of the paper.

- **Multi-robot or floating hands.** Human hands are retargeted to robot hands; Stage 2 grounds them onto RB-Y1
  (`rby1`), AGIBOT Genie G2 CRS-B (`g2_crsb`), or a floating-hand anchor (`DEXENGINE_ARM=floating`).
- **Physically executable.** A residual RL policy in Isaac Lab corrects each bundle of clips under realistic arm/hand
  plants, and a judge in a fresh process decides which clips are accepted.
- **Ready to train on.** Each episode holds joint states, policy actions, object poses, contact forces, ego stereo,
  exocentric and depth images, and a language instruction.

## Pipeline

| | Stage | What it does | Entry point |
|---|---|---|---|
| 1 | Retargeting | raw capture → MANO layer → floating robot hands | `python -m dexengine.data.read_raw` |
| 2 | IK grounding | placement search, arm IK and retiming (or `--arm floating`) | `bash scripts/stage2_ground.sh` |
| 3 | RL in Isaac Lab | residual PPO per bundle of clips, then the judge | `python scripts/stage3_rl.py` |
| 4 | Recording | accepted clips with pose and visual augmentation | `python scripts/stage4_record.py` |

A full pass for one hand and one dataset: [docs/pipeline.md](docs/pipeline.md#a-full-pass-for-one-hand-and-one-dataset).

## Robots, hands and datasets

| | |
|---|---|
| Embodiments | Rainbow Robotics RB-Y1 (`rby1`) · AGIBOT Genie G2 CRS-B (`g2_crsb`) · Floating hands (`floating`) |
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
| [Robot & hand plants](docs/sysid.md) | RB-Y1, AGIBOT G2 CRS-B & 4-hand realistic/vendor drives, switches |
| [Configuration](docs/configuration.md) | configuration files, data root, data layout, environment variables |
| [Cluster](docs/cluster.md) | local GPUs, Slurm, Kubernetes |
| [Acceleration](docs/acceleration.md) | Stage 1–4 acceleration engineering, CPU preflight, and two-lane rendering |
| [Changelog](CHANGELOG.md) | every behaviour change, per version |

## What changed in v0.8

Stages 3 and 4 can use Isaac Lab 3.1 with Isaac Sim 6.2 on PhysX. The original Lab 2.3 path
remains available. See the [separate environment setup](docs/installation.md#stage-3-and-stage-4-on-isaac-lab-31).
Track development on `main` and check out a version tag such as `v0.8` for a fixed revision.

`v0.8` updates DexEngine from `v0.6` across Stage-4 throughput and reliability, multi-robot embodiment support, and
real-world deployment scene augmentation ([full changelog](CHANGELOG.md)):

- **Stage-4 two-lane `K=4` rendering & CPU preflight:** opt-in two-lane rendering (`--render-lanes 2` +
  `--kit-cache-seed`, lifting paired HOT3D `K=4` throughput `10.20 → 13.26` video timesteps/s on a dedicated 48 GiB GPU),
  pipelined RGB grading, `slots check` 4-worker CPU preflight (`6,434.5 → 846.9 s`, cached `8.8 s`), `warm-pose`
  geometry-grid prebuild (`632.5 → 6.7 s` reuse), bounded parallel ordered frame checks (`105.7 → 28.6 s`), and
  zero-silent-drop production safeguards (`24 GiB` persist RSS cap, strict `ffprobe`/stats/hold checks).
- **AGIBOT Genie G2 CRS-B (`g2_crsb`) & vendor drive plants:** full ROKAE 7-DoF dual-arm embodiment for `sharpa_wave`
  and `wuji2` with deterministic wrist adapters (`16.0 mm` / `5.6 mm`), AgiBot passive arm sysid, official Sharpa
  MIT-mode finger calibration, and opt-in `--set plant_profile=vendor` Wuji Hand 2 Isaac Lab drive calibration.
- **40 real-world deployment scenes & photometric jitter:** 40 architectural environments across 6 domains with
  deterministic procedural textures (zero external downloads), configurable RTX lighting, and fast post-render
  photometric color jitter.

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
