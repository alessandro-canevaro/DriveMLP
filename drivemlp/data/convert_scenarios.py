"""Convert existing .zst scenario files to optimized .lz4 format.

Output files are named scenario_{idx}.lz4 (zero-indexed by position in the
input CSV). The env takes prefix + n_scenarios instead of a CSV file.

Changes from the old .zst format:
  - LZ4 compression (2.6x faster decompression vs zstd)
  - Remove dead keys: coll_token_ids, unique_tokens, time_points
  - Pre-pad collision states to (N, max_coll, 5) — eliminates Python loop in reset
  - Pre-cache reset observation (iteration-0 obs) — eliminates _build_observation on reset

Usage (local):
    python convert_scenarios.py \\
        --input-prefix /path/to/old_fast_scenarios \\
        --input-csv /path/to/old_index.csv \\
        --output-prefix /path/to/new_fast_scenarios \\
        --map-pack-folder /path/to/map_packs

Usage (GCP, parallel):
    python convert_scenarios.py \\
        --input-prefix /data/bucket/fast_scenarios_v1 \\
        --input-csv /data/bucket/fast_scenarios_v1/index.csv \\
        --output-prefix /data/bucket/fast_scenarios_lz4 \\
        --map-pack-folder /data/bucket/map_packs \\
        --workers 32

The output folder will contain scenario_0.lz4 ... scenario_{N-1}.lz4.
Pass --output-prefix and --n-scenarios (printed at end) to the env.
"""

from __future__ import annotations

import argparse
import csv
import multiprocessing
import os
import pickle
import sys
import time
from pathlib import Path

import lz4.frame
import numpy as np
import zstandard

# Add project root so imports work
_PROJECT_ROOT = str(Path(__file__).resolve().parents[3])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from drivemlp.data.map_pack import MapPack, get_map_pack
from drivemlp.nuplan_env.sim import (
    _build_agent_obs,
    _build_map_obs,
    _MapObsScratch,
    _se2_inv_transform,
)

_MAP_FULLNAMES = {
    0: "sg-one-north",
    1: "us-ma-boston",
    2: "us-nv-las-vegas-strip",
    3: "us-pa-pittsburgh-hazelwood",
}

# AgentInternalIndex layout
_AI_DIM = 8


def _split_flat(flat_arr, counts, empty):
    result = []
    offset = 0
    for c_raw in counts:
        c = int(c_raw)
        if c == 0:
            result.append(empty)
        else:
            result.append(flat_arr[offset : offset + c])
        offset += c
    return result


def _compute_reset_obs(
    pack: dict,
    map_pack: MapPack,
    scratch: _MapObsScratch,
) -> dict[str, np.ndarray]:
    """Compute the observation at iteration 0 (reset) for caching."""
    ego_states = pack["ego_states"]
    es0 = ego_states[0]

    # Ego state at reset
    ego = np.zeros(7, dtype=np.float64)
    ego[0] = es0[0]  # x
    ego[1] = es0[1]  # y
    ego[2] = es0[2]  # heading
    ego[3] = es0[3]  # vx
    ego[4] = 0.0  # steering
    ego[5] = es0[5]  # accel_x
    ego[6] = 0.0  # angular_vel
    ego_vy = es0[4]
    ego_ay = es0[6]

    anchor = np.array([ego[0], ego[1], ego[2]], dtype=np.float64)
    inv_tf = _se2_inv_transform(anchor)

    vx = ego[3]
    ego_current_state = np.array(
        [0.0, 0.0, 1.0, 0.0, vx, ego_vy, ego[5], ego_ay, ego[4], ego[6]],
        dtype=np.float32,
    )

    # Dynamic/static at iteration 0
    dyn_counts = pack["dyn_counts"]
    dyn_states_flat = pack["dyn_states"]
    dyn_types_flat = pack["dyn_types"]
    stat_counts = pack["stat_counts"]
    stat_states_flat = pack["stat_states"]
    stat_types_flat = pack["stat_types"]

    empty_dyn = np.zeros((0, _AI_DIM), dtype=np.float64)
    empty_stat = np.zeros((0, 5), dtype=np.float64)

    # Extract iteration-0 slices
    dyn_n = int(dyn_counts[0])
    dyn_0 = dyn_states_flat[:dyn_n] if dyn_n > 0 else empty_dyn
    dyn_types_0 = dyn_types_flat[:dyn_n].astype(np.int32) if dyn_n > 0 else np.zeros(0, dtype=np.int32)

    stat_n = int(stat_counts[0])
    stat_0 = stat_states_flat[:stat_n] if stat_n > 0 else empty_stat
    stat_types_0 = stat_types_flat[:stat_n].astype(np.int32) if stat_n > 0 else np.zeros(0, dtype=np.int32)

    agents_obs, statics_obs, n_agents, n_static = _build_agent_obs(
        dyn_0,
        dyn_types_0,
        stat_0,
        stat_types_0,
        anchor,
    )

    # Traffic lights at iteration 0
    tl_counts = pack["tl_counts"]
    tl_states_flat = pack["tl_states"].astype(np.int32)
    tl_connectors_flat = pack["tl_connectors"].astype(np.int32)
    tl_n = int(tl_counts[0])
    tl_s_0 = tl_states_flat[:tl_n] if tl_n > 0 else np.zeros(0, dtype=np.int32)
    tl_c_0 = tl_connectors_flat[:tl_n] if tl_n > 0 else np.zeros(0, dtype=np.int32)

    route_ids = pack["route_roadblock_ids"].astype(np.int64)

    map_obs = _build_map_obs(
        map_pack,
        ego[0],
        ego[1],
        inv_tf,
        tl_s_0,
        tl_c_0,
        route_ids,
        scratch,
    )

    obs = {
        "ego_current_state": ego_current_state,
        "neighbor_agents_past": agents_obs,
        "static_objects": statics_obs,
        "n_agents_valid": np.array([n_agents], dtype=np.float32),
        "n_static_valid": np.array([n_static], dtype=np.float32),
    }
    obs.update(map_obs)
    return obs


def _convert_single(
    input_path: str,
    output_path: str,
    decompressor: zstandard.ZstdDecompressor,
    map_pack_folder: str,
    map_packs: dict,  # lazily populated per-worker cache
    scratches: dict,  # map_name -> _MapObsScratch, per-worker cache
) -> tuple[int, int]:
    """Convert one scenario file in place. Returns (old_size, new_size)."""
    with open(input_path, "rb") as f:
        raw = f.read()
    old_size = len(raw)
    pack = pickle.loads(decompressor.decompress(raw))

    map_int = int(pack["map_int"])
    map_name = _MAP_FULLNAMES[map_int]

    # Lazy-load map pack and scratch per worker
    if map_name not in map_packs:
        map_packs[map_name] = get_map_pack(map_name, map_pack_folder)
    if map_name not in scratches:
        scratches[map_name] = _MapObsScratch(map_packs[map_name].max_points)

    map_pack = map_packs[map_name]
    scratch = scratches[map_name]

    # Pre-compute reset observation
    reset_obs = _compute_reset_obs(pack, map_pack, scratch)

    # Pre-pad collision states
    coll_counts = pack["coll_counts"]
    coll_states_flat = pack["coll_states"]
    num_iter = len(coll_counts)
    max_coll = int(coll_counts.max()) if len(coll_counts) > 0 else 0

    if max_coll == 0:
        coll_padded = np.zeros((num_iter, 1, 5), dtype=np.float64)
    else:
        coll_padded = np.zeros((num_iter, max_coll, 5), dtype=np.float64)
        offset = 0
        for i, c_raw in enumerate(coll_counts):
            c = int(c_raw)
            if c > 0:
                coll_padded[i, :c] = coll_states_flat[offset : offset + c]
            offset += c

    # Build new pack (no dead keys)
    new_pack = {
        "map_int": pack["map_int"],
        "ego_states": pack["ego_states"],
        "dt_per_iter": pack["dt_per_iter"],
        "route_roadblock_ids": pack["route_roadblock_ids"],
        "dyn_states": pack["dyn_states"],
        "dyn_counts": pack["dyn_counts"],
        "dyn_types": pack["dyn_types"],
        "stat_states": pack["stat_states"],
        "stat_counts": pack["stat_counts"],
        "stat_types": pack["stat_types"],
        "tl_states": pack["tl_states"],
        "tl_connectors": pack["tl_connectors"],
        "tl_counts": pack["tl_counts"],
        "coll_padded": coll_padded,
        "coll_counts": coll_counts,
        "reset_obs": reset_obs,
    }

    pickled = pickle.dumps(new_pack, protocol=pickle.HIGHEST_PROTOCOL)
    compressed = lz4.frame.compress(pickled, compression_level=0)
    new_size = len(compressed)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(compressed)

    return old_size, new_size


def _worker_main(args: tuple) -> list[tuple[int, str, int, int]]:
    """Multiprocessing worker. Returns list of (original_idx, new_rel, old_sz, new_sz)."""
    worker_id, indices, all_rel_paths, input_prefix, output_prefix, map_pack_folder = args

    decompressor = zstandard.ZstdDecompressor()
    map_packs: dict = {}
    scratches: dict = {}
    results: list[tuple[int, str, int, int]] = []

    t_start = time.perf_counter()
    n = len(indices)

    for pos, idx in enumerate(indices):
        rel_path = all_rel_paths[idx]
        output_path = os.path.join(output_prefix, f"scenario_{idx}.lz4")
        input_path = os.path.join(input_prefix, rel_path)

        if os.path.exists(output_path):
            # Already converted — skip
            results.append((idx, 0, 0))
        else:
            old_sz, new_sz = _convert_single(
                input_path,
                output_path,
                decompressor,
                map_pack_folder,
                map_packs,
                scratches,
            )
            results.append((idx, old_sz, new_sz))

        done = pos + 1
        if done % 1000 == 0 or done == n:
            elapsed = time.perf_counter() - t_start
            rate = done / elapsed
            eta = (n - done) / rate if rate > 0 else float("inf")
            skipped = sum(1 for r in results if r[1] == 0 and r[2] == 0)
            msg = (
                f"  [worker {worker_id:2d}] {done}/{n}"
                f" ({done - skipped} converted, {skipped} skipped)"
                f" — {rate:.1f} scen/s, ETA {eta / 60:.1f} min\n"
            )
            sys.stderr.write(msg)
            sys.stderr.flush()

    return results


def main():
    parser = argparse.ArgumentParser(description="Convert .zst scenarios to .lz4 format")
    parser.add_argument("--input-prefix", required=True, help="Directory containing .zst scenario files")
    parser.add_argument("--input-csv", required=True, help="CSV index of scenarios to convert")
    parser.add_argument("--output-prefix", required=True, help="Output directory for .lz4 files")
    parser.add_argument("--map-pack-folder", required=True, help="Directory with precomputed map packs")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    # Read input CSV
    all_rel_paths: list[str] = []
    with open(args.input_csv, newline="") as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            all_rel_paths.append(list(row.values())[0])

    n = len(all_rel_paths)
    os.makedirs(args.output_prefix, exist_ok=True)

    print(f"Converting {n} scenarios  (workers={args.workers})")
    print(f"  Input:  {args.input_prefix}")
    print(f"  Output: {args.output_prefix}")

    t_start = time.perf_counter()

    if args.workers <= 1:
        worker_args = (0, list(range(n)), all_rel_paths, args.input_prefix, args.output_prefix, args.map_pack_folder)
        all_results = _worker_main(worker_args)
    else:
        chunk_size = (n + args.workers - 1) // args.workers
        chunks = [list(range(i, min(i + chunk_size, n))) for i in range(0, n, chunk_size)]
        worker_args_list = [
            (wid, chunk, all_rel_paths, args.input_prefix, args.output_prefix, args.map_pack_folder)
            for wid, chunk in enumerate(chunks)
        ]
        with multiprocessing.Pool(processes=args.workers) as pool:
            per_worker = pool.map(_worker_main, worker_args_list)
        all_results = [item for sub in per_worker for item in sub]

    total_old = sum(r[1] for r in all_results)
    total_new = sum(r[2] for r in all_results)
    n_converted = sum(1 for r in all_results if r[1] > 0)
    n_skipped = n - n_converted

    elapsed = time.perf_counter() - t_start
    print(f"\nDone in {elapsed:.1f}s  ({n_converted} converted, {n_skipped} skipped)")
    if total_old > 0:
        print(f"  Old total: {total_old / 1024 / 1024:.1f} MB")
        print(f"  New total: {total_new / 1024 / 1024:.1f} MB")
        print(f"  Ratio:     {total_new / total_old:.2f}x")
    print(f"  Output:      {args.output_prefix}")
    print(f"  n_scenarios: {n}")
    print(f"  (pass --prefix {args.output_prefix} --n-scenarios {n} to the env)")


if __name__ == "__main__":
    main()
