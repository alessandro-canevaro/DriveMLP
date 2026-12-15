#!/bin/bash
# Adapted from Diffusion-Planner (https://github.com/ZhengYinan-AIR/Diffusion-Planner)
# Copyright 2025 Yinan Zheng, Ruiming Liang, Kexin ZHENG, Jinliang Zheng, Liyuan Mao,
# Jianxiong Li, Weihao Gu, Rui Ai, Shengbo Eben Li, Xianyuan Zhan and Jingjing Liu
# Licensed under the CC BY 4.0 License (see LICENSE).
set -e

# ─── Usage ──────────────────────────────────────────────────────────────────
# ./scripts/eval.sh <checkpoint_path> [split] [challenge]
#
# Examples:
#   ./scripts/eval.sh ./checkpoints/DriveMLP val14 closed_loop_reactive_agents
#   ./scripts/eval.sh ./checkpoints/DriveMLP test14-hard closed_loop_nonreactive_agents

if [ -z "$1" ]; then
    echo "Usage: $0 <checkpoint_path> [split] [challenge]"
    echo "  split:     val14 (default), test14-hard, test14-random"
    echo "  challenge: closed_loop_reactive_agents (default), closed_loop_nonreactive_agents"
    exit 1
fi

CKPT_PATH="$(realpath "$1")"
SPLIT="${2:-val14}"
CHALLENGE="${3:-closed_loop_reactive_agents}"

# ─── Environment (set these for your local setup) ──────────────────────────
export NUPLAN_DEVKIT_ROOT="${NUPLAN_DEVKIT_ROOT:?Set NUPLAN_DEVKIT_ROOT to your nuplan-devkit path}"
export NUPLAN_DATA_ROOT="${NUPLAN_DATA_ROOT:?Set NUPLAN_DATA_ROOT to your nuPlan data root}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:?Set NUPLAN_MAPS_ROOT to the nuPlan maps directory}"
export NUPLAN_EXP_ROOT="${NUPLAN_EXP_ROOT:-./eval_output}"

export HYDRA_FULL_ERROR=1
export NUPLAN_SIMULATION_ALLOW_ANY_BUILDER=1

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ARGS_FILE="${REPO_ROOT}/drivemlp/config/args_rl.json"

# ─── Determine scenario builder ────────────────────────────────────────────
if [ "$SPLIT" == "val14" ] || [ "$SPLIT" == "my_split" ]; then
    SCENARIO_BUILDER="nuplan"
else
    SCENARIO_BUILDER="nuplan_challenge"
fi

EXPERIMENT_UID="${SPLIT}/$(date "+%Y-%m-%d-%H-%M-%S")"

echo "=== DriveMLP Evaluation ==="
echo "Split:      $SPLIT"
echo "Challenge:  $CHALLENGE"
echo "Checkpoint: $CKPT_PATH"
echo ""

SEARCHPATH="${REPO_ROOT}/drivemlp/config"
SEARCHPATH_SF="${REPO_ROOT}/drivemlp/config/scenario_filter"
SEARCHPATH_SIM="${REPO_ROOT}/drivemlp/config"

python "$NUPLAN_DEVKIT_ROOT/nuplan/planning/script/run_simulation.py" \
    +simulation="$CHALLENGE" \
    planner=my_planner \
    "planner.my_planner.config.args_file=$ARGS_FILE" \
    "planner.my_planner.ckpt_path=$CKPT_PATH" \
    ego_controller=one_stage_controller \
    "scenario_builder=$SCENARIO_BUILDER" \
    "scenario_filter=$SPLIT" \
    "experiment_uid=$EXPERIMENT_UID" \
    verbose=true \
    worker=ray_distributed \
    worker.threads_per_node=8 \
    distributed_mode=SINGLE_NODE \
    number_of_gpus_allocated_per_simulation=0 \
    enable_simulation_progress_bar=true \
    "hydra.searchpath=[$SEARCHPATH, $SEARCHPATH_SF, $SEARCHPATH_SIM, pkg://nuplan.planning.script.config.common, pkg://nuplan.planning.script.experiments]"

echo ""
echo "=== Evaluation complete ==="
echo "Results at: $NUPLAN_EXP_ROOT/exp/simulation/$CHALLENGE/$EXPERIMENT_UID"
