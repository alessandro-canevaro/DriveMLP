#!/bin/bash
set -e

# ─── Usage ──────────────────────────────────────────────────────────────────
# ./scripts/train.sh --prefix <lz4_dir> --n-scenarios <N> --map-pack-folder <dir> [options]
#
# Examples:
#   # Full training (4x GPU, paper config)
#   ./scripts/train.sh \
#       --prefix ./data/scenarios_lz4/ \
#       --n-scenarios 269073 \
#       --map-pack-folder ./data/map_packs/ \
#       --num-env-runners 46 --num-learners 4
#
#   # Quick debug run (1 GPU, small batch)
#   ./scripts/train.sh \
#       --prefix ./data/scenarios_lz4/ \
#       --n-scenarios 84 \
#       --map-pack-folder ./data/map_packs/ \
#       --num-env-runners 2 --num-learners 0 \
#       --train-batch-size 512 --total-steps 5000 --no-wandb

python -m drivemlp.training.train "$@"
