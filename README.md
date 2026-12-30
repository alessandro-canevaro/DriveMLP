# DriveMLP: When Training Strategy Outperforms Model Complexity in Autonomous Driving

Official code for **DriveMLP**

[Project page](https://alessandro-canevaro.github.io/DriveMLP/) · [Paper](https://arxiv.org/abs/2610.29676)

### Abstract

Learning motion planning policies that remain reliable under closed loop execution is a central challenge in Autonomous Driving (AD). Imitation Learning (IL) scales well to large AD datasets but suffers from distribution shift, causal confusion, and compounding errors under closed-loop execution. In contrast, Reinforcement Learning (RL) typically requires handcrafted rule-based rewards and massive simulation. We study a simple closed-loop IL framework that uses RL purely as an optimization tool, guided by a trajectory-distance reward derived from logged expert data. We refer to this training strategy as Expert-Guided RL(EGRL). Through a controlled empirical study we find evidence that the training procedure, rather than model size and complexity, accounts for a substantial part of the performance gains. We then introduce DriveMLP, a lightweight MLP policy trained with EGRL, as a simple instantiation of these findings. It achieves a score of 86.51 on the nuPlan Val14 Reactive benchmark, a +3.2 point improvement over the previous best IL planner (Flow Planner), with > 15× faster inference.

## Repository Structure

```
drivemlp/
├── model/                     # Architecture (paper Fig. 2)
│   ├── encoder.py             # FastMLPEncoder + PPO catalog
│   └── layers.py              # MLP, SetEncoder, PointEncoder (Deep Sets)
├── nuplan_env/                # Training environment
│   ├── constants.py           # Obs dimensions, vehicle params, ego box
│   ├── sim.py                 # Log-replay sim with bicycle model
│   ├── registry.py            # Gymnasium env factory for Ray
│   ├── wrappers.py            # Sim-to-model obs format conversion
│   └── scenario_sampler.py    # Fast .lz4 scenario loader
├── eval/                      # nuPlan evaluation
│   ├── planner.py             # DriveMLPPlanner (nuPlan AbstractPlanner)
│   ├── data_processor.py      # nuPlan obs adapter + clearance computation
│   ├── controller.py          # One-stage ego controller
│   └── trajectory_builder.py  # Action → trajectory conversion
├── training/                  # PPO training
│   ├── train.py               # Entry point (Ray RLlib PPO)
│   ├── ppo_learner.py         # Custom learner (chunked GAE, fused Adam)
│   └── lr_scheduler.py        # Cosine annealing with warm restarts
├── data/                      # Data preprocessing
│   ├── build_map_packs.py     # nuPlan HD maps → map packs
│   ├── build_scenarios.py     # CaRL cache → fast numpy scenarios
│   ├── convert_scenarios.py   # .zst → .lz4 with precomputed maps
│   ├── map_pack.py            # MapPack data structure
│   └── scenario_data.py       # GymScenarioData deserialization
└── config/                    # Hydra YAMLs + obs space config
checkpoints/DriveMLP/          # Pre-trained checkpoint
scripts/
├── train.sh                   # Training launcher
├── eval.sh                    # Evaluation launcher
└── prepare_data.sh            # Data conversion pipeline
```

## Installation

```bash
conda create -n drivemlp python=3.9
conda activate drivemlp

# Install DriveMLP
pip install -e .

# For evaluation: install the extras and a local copy of nuplan-devkit
git clone https://github.com/motional/nuplan-devkit.git
pip install -e ".[eval]" -e ./nuplan-devkit
```


## Data Preparation

### Training data

DriveMLP trains on preprocessed nuPlan scenarios from the [CaRL](https://github.com/autonomousvision/CaRL) framework. CaRL provides both a [pre-built download](https://github.com/autonomousvision/CaRL#data) of the processed nuPlan train split and scripts to generate it yourself from the raw nuPlan dataset.

The CaRL cache is then converted into an optimized LZ4 format:

```bash
# Step 1: Build map packs from nuPlan HD maps (one-time, ~2 min)
export NUPLAN_MAPS_ROOT=/path/to/nuplan-v1.1/maps
python -m drivemlp.data.build_map_packs --output_folder ./data/map_packs/

# Step 2: Convert CaRL cache → fast numpy scenarios
python -m drivemlp.data.build_scenarios \
    --prefix /path/to/carl/cache/ \
    --output-dir ./data/scenarios_zst/

# Step 3: Convert to LZ4 format (adds precomputed map data per scenario)
python -m drivemlp.data.convert_scenarios \
    --input-prefix ./data/scenarios_zst/ \
    --input-csv ./data/scenarios_zst_index.csv \
    --output-prefix ./data/scenarios_lz4/ \
    --map-pack-folder ./data/map_packs/
```

Step 2 auto-discovers all `.gz`/`.zst` scenario files under `--prefix`. If you have a CSV index file, you can pass it with `--csv-path` instead.

The final `--n-scenarios` count (needed for training) is printed at the end of Step 3. The paper uses all **269,073 scenarios** from the CaRL cache.

### Evaluation data

Evaluation requires the original nuPlan dataset (not the CaRL cache).

## Training

```bash
# Full training (paper config: 4x L4 GPUs, ~30h, ~112 GPU-hours)
bash ./scripts/train.sh \
    --prefix ./data/scenarios_lz4/ \
    --n-scenarios 269073 \
    --map-pack-folder ./data/map_packs/ \
    --num-env-runners 46 \
    --num-learners 4 \
    --total-steps 100000000

# Quick debug run (single GPU, ~30s)
bash ./scripts/train.sh \
    --prefix ./data/scenarios_lz4/ \
    --n-scenarios 84 \
    --map-pack-folder ./data/map_packs/ \
    --num-env-runners 2 --num-learners 0 \
    --train-batch-size 512 --total-steps 5000 --no-wandb
```

See `drivemlp/training/train.py` for the full config.

## Evaluation

Run from the repository root after the [evaluation installation](#installation). Set `NUPLAN_DATA_ROOT` to the directory containing `nuplan-v1.1/` and adjust the maps path if your maps are stored separately.

```bash
export NUPLAN_DEVKIT_ROOT="$PWD/nuplan-devkit"
export NUPLAN_DATA_ROOT="/path/to/nuplan"  # contains nuplan-v1.1/
export NUPLAN_MAPS_ROOT="$NUPLAN_DATA_ROOT/nuplan-v1.1/maps"
export NUPLAN_EXP_ROOT="$PWD/eval_output"

# Val14 Reactive (main benchmark)
bash ./scripts/eval.sh ./checkpoints/DriveMLP val14 closed_loop_reactive_agents
```

## Pre-trained Model

The pre-trained checkpoint is included in `checkpoints/DriveMLP/`.


## Citation

```bibtex
@inproceedings{canevaro2026drivemlp,
title={Drive{MLP}: When Training Strategy Outperforms Model Complexity in Autonomous Driving},
author={Alessandro Canevaro and Julian Schmidt and Hang Yu and Ye Jin and Sajad Marvi and Georg Martius and Julian Jordan},
booktitle={10th Annual Conference on Robot Learning},
year={2026},
url={https://openreview.net/forum?id=9ccdcInkM9}
}
```

## License

This project is licensed under the Civil-M License — see [LICENSE](LICENSE) for details.
