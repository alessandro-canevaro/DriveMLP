#!/bin/bash
set -e

# ─── Usage ──────────────────────────────────────────────────────────────────
# ./scripts/prepare_data.sh --carl-cache <dir> --carl-index <csv> --output <dir>
#
# Converts CaRL-preprocessed nuPlan scenarios into the LZ4 format used for
# DriveMLP training. Requires pre-built map packs.
#
# Prerequisites:
#   1. nuPlan dataset downloaded (https://www.nuscenes.org/nuplan)
#   2. CaRL preprocessing completed (https://github.com/autonomousvision/CaRL)
#      This produces a cache of .zst scenario files + a CSV index
#   3. Map packs built (see Step 1 below)
#
# Example (full pipeline):
#   # Step 1: Build map packs (one-time, needs NUPLAN_MAPS_ROOT set)
#   python -m drivemlp.data.build_map_packs --output_folder ./data/map_packs/
#
#   # Step 2: Convert CaRL cache → fast scenarios (.zst)
#   python -m drivemlp.data.build_scenarios \
#       --csv-path ./carl_index.csv \
#       --prefix /path/to/carl/cache/ \
#       --output-dir ./data/scenarios_zst/
#
#   # Step 3: Convert fast scenarios → LZ4 (adds map data)
#   python -m drivemlp.data.convert_scenarios \
#       --input-prefix ./data/scenarios_zst/ \
#       --input-csv ./data/scenarios_zst_index.csv \
#       --output-prefix ./data/scenarios_lz4/ \
#       --map-pack-folder ./data/map_packs/

echo "=== DriveMLP Data Preparation ==="
echo ""
echo "This is a reference script — edit the paths below for your setup."
echo ""

# ─── Paths (edit these) ─────────────────────────────────────────────────────
CARL_CACHE="${CARL_CACHE:?Set CARL_CACHE to your CaRL preprocessed scenario directory}"
CARL_INDEX="${CARL_INDEX:-}"  # Optional: if unset, .gz/.zst files are auto-discovered under CARL_CACHE
MAP_PACK_DIR="${MAP_PACK_DIR:-./data/map_packs}"
OUTPUT_ZST="${OUTPUT_ZST:-./data/scenarios_zst}"
OUTPUT_LZ4="${OUTPUT_LZ4:-./data/scenarios_lz4}"
WORKERS="${WORKERS:-8}"

# ─── Step 1: Build map packs ───────────────────────────────────────────────
if [ ! -d "$MAP_PACK_DIR" ] || [ -z "$(ls -A "$MAP_PACK_DIR" 2>/dev/null)" ]; then
    echo "Step 1: Building map packs..."
    python -m drivemlp.data.build_map_packs --output_folder "$MAP_PACK_DIR"
else
    echo "Step 1: Map packs already exist at $MAP_PACK_DIR, skipping."
fi

# ─── Step 2: Build fast scenarios (.zst) ────────────────────────────────────
if [ ! -d "$OUTPUT_ZST" ] || [ -z "$(ls -A "$OUTPUT_ZST" 2>/dev/null)" ]; then
    echo "Step 2: Building fast scenarios from CaRL cache..."
    CSV_ARGS=""
    if [ -n "$CARL_INDEX" ]; then
        CSV_ARGS="--csv-path $CARL_INDEX"
    fi
    python -m drivemlp.data.build_scenarios \
        $CSV_ARGS \
        --prefix "$CARL_CACHE" \
        --output-dir "$OUTPUT_ZST" \
        --workers "$WORKERS"
    ZST_INDEX="${OUTPUT_ZST}_index.csv"
else
    echo "Step 2: Fast scenarios already exist at $OUTPUT_ZST, skipping."
    ZST_INDEX="${OUTPUT_ZST}_index.csv"
fi

# ─── Step 3: Convert to LZ4 ────────────────────────────────────────────────
echo "Step 3: Converting to LZ4 format..."
python -m drivemlp.data.convert_scenarios \
    --input-prefix "$OUTPUT_ZST/" \
    --input-csv "$ZST_INDEX" \
    --output-prefix "$OUTPUT_LZ4/" \
    --map-pack-folder "$MAP_PACK_DIR/" \
    --workers "$WORKERS"

echo ""
echo "=== Done ==="
echo "LZ4 scenarios: $OUTPUT_LZ4/"
echo "Use with training:"
echo "  ./scripts/train.sh --prefix $OUTPUT_LZ4/ --n-scenarios <N> --map-pack-folder $MAP_PACK_DIR/"
