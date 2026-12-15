"""
One-time offline converter from CaRL GymScenarioData files to a fast
numpy-based format (.zst) used by the training environment.

Usage:
    # With a CaRL-generated CSV index:
    python -m drivemlp.data.build_scenarios \
        --csv-path /path/to/index.csv \
        --prefix /path/to/raw/cache \
        --output-dir /path/to/fast_scenario_cache

    # Auto-discover all .gz/.zst files under the cache directory:
    python -m drivemlp.data.build_scenarios \
        --prefix /path/to/raw/cache \
        --output-dir /path/to/fast_scenario_cache

The output directory will contain scenario_<idx>_fast.zst files (pickle+zstd
compressed dicts of numpy arrays) that store pre-extracted tracked objects,
traffic lights, ego states, and timing data.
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

import numpy as np
import zstandard

# ---------------------------------------------------------------------------
# Extend sys.path so CaRL / nuPlan imports work when running standalone.
# ---------------------------------------------------------------------------
os.environ.setdefault("CARL_DEVKIT_ROOT", os.getenv("CARL_DEVKIT_ROOT", ""))

# Add CaRL to path if needed
carl_root = os.getenv("CARL_DEVKIT_ROOT")
if carl_root and carl_root not in sys.path:
    sys.path.insert(0, carl_root)

# Register shim so pickled CaRL GymScenarioData objects can be deserialized
# without the carl_nuplan package installed.
import types

from drivemlp.data.scenario_data import GymScenarioData, GymTrackedObjects, GymTrafficLights

_carl_mod = types.ModuleType("carl_nuplan.planning.gym.cache.gym_scenario_data")
_carl_mod.GymScenarioData = GymScenarioData
_carl_mod.GymTrackedObjects = GymTrackedObjects
_carl_mod.GymTrafficLights = GymTrafficLights
for _name in [
    "carl_nuplan",
    "carl_nuplan.planning",
    "carl_nuplan.planning.gym",
    "carl_nuplan.planning.gym.cache",
    "carl_nuplan.planning.gym.cache.gym_scenario_data",
]:
    sys.modules.setdefault(_name, types.ModuleType(_name))
sys.modules["carl_nuplan.planning.gym.cache.gym_scenario_data"] = _carl_mod

# ---------------------------------------------------------------------------
# Object type classification sets (same as lightweight_env.py)
# ---------------------------------------------------------------------------
_DYNAMIC_TYPE_SET = {0, 1, 2}  # VEHICLE, PEDESTRIAN, BICYCLE
_STATIC_TYPE_SET = {5, 4, 3, 6}  # CZONE_SIGN, BARRIER, TRAFFIC_CONE, GENERIC_OBJECT


def _convert_scenario(data) -> dict:
    """Convert a GymScenarioData object into a dict of numpy arrays.

    Option B format: precomputes per-iteration collision, dynamic, and static
    arrays so that load_fast_scenario does minimal work (just splitting flat
    arrays and converting int->enum/string).
    """
    n_iters = len(data.tracked_objects)

    # ── Ego states (keep float64 for parity) ──────────────────────────
    ego_states = np.array(data.ego_states, dtype=np.float64)  # (N, 7)

    # ── dt per iteration ──────────────────────────────────────────────
    dt_per_iter = np.full(n_iters, 0.1, dtype=np.float64)
    if len(data.time_points) >= n_iters:
        for i in range(n_iters - 1):
            dt_per_iter[i] = (data.time_points[i + 1] - data.time_points[i]) * 1e-6

    # ── Tracked objects → precomputed flat arrays ─────────────────────
    token_to_id: dict[str, int] = {}

    coll_states_list: list[np.ndarray] = []
    coll_token_ids_list: list[int] = []
    coll_counts = np.zeros(n_iters, dtype=np.int32)

    dyn_states_list: list[np.ndarray] = []
    dyn_types_list: list[np.ndarray] = []
    dyn_counts = np.zeros(n_iters, dtype=np.int32)

    stat_states_list: list[np.ndarray] = []
    stat_types_list: list[np.ndarray] = []
    stat_counts = np.zeros(n_iters, dtype=np.int32)

    for i in range(n_iters):
        raw = data.tracked_objects[i]
        states = raw.states
        tokens = raw.track_tokens
        types = raw.tracked_object_types
        n_objs = len(states)

        if n_objs == 0:
            continue

        states_arr = np.array(states, dtype=np.float64)  # (n_objs, 7)
        types_arr = np.array(types, dtype=np.int8)

        # Build token IDs for this iteration
        iter_token_ids = np.empty(n_objs, dtype=np.int32)
        for j, tk in enumerate(tokens):
            if tk not in token_to_id:
                token_to_id[tk] = len(token_to_id)
            iter_token_ids[j] = token_to_id[tk]

        # ── Collision (all objects): x, y, heading, length, width ──
        coll_states_list.append(states_arr[:, :5])
        coll_token_ids_list.extend(iter_token_ids.tolist())
        coll_counts[i] = n_objs

        # ── Dynamic agents ──
        dyn_mask = np.zeros(n_objs, dtype=np.bool_)
        for t_val in _DYNAMIC_TYPE_SET:
            dyn_mask |= types_arr == t_val

        dyn_count = int(dyn_mask.sum())
        if dyn_count > 0:
            dyn_raw = states_arr[dyn_mask]
            dyn_tids = iter_token_ids[dyn_mask]

            dyn_out = np.empty((dyn_count, 8), dtype=np.float64)
            # Per-iteration sequential track IDs (mirrors _preextract_from_numpy)
            seen: dict[int, float] = {}
            for k in range(dyn_count):
                tid = int(dyn_tids[k])
                if tid not in seen:
                    seen[tid] = float(len(seen))
                dyn_out[k, 0] = seen[tid]  # track_token
            dyn_out[:, 1] = dyn_raw[:, 5]  # vx
            dyn_out[:, 2] = dyn_raw[:, 6]  # vy
            dyn_out[:, 3] = dyn_raw[:, 2]  # heading
            dyn_out[:, 4] = dyn_raw[:, 4]  # width
            dyn_out[:, 5] = dyn_raw[:, 3]  # length
            dyn_out[:, 6] = dyn_raw[:, 0]  # x
            dyn_out[:, 7] = dyn_raw[:, 1]  # y

            dyn_states_list.append(dyn_out)
            dyn_types_list.append(types_arr[dyn_mask])
            dyn_counts[i] = dyn_count

        # ── Static objects ──
        stat_mask = np.zeros(n_objs, dtype=np.bool_)
        for t_val in _STATIC_TYPE_SET:
            stat_mask |= types_arr == t_val

        stat_count = int(stat_mask.sum())
        if stat_count > 0:
            stat_raw = states_arr[stat_mask]
            stat_out = np.empty((stat_count, 5), dtype=np.float64)
            stat_out[:, 0] = stat_raw[:, 0]  # x
            stat_out[:, 1] = stat_raw[:, 1]  # y
            stat_out[:, 2] = stat_raw[:, 2]  # heading
            stat_out[:, 3] = stat_raw[:, 4]  # width
            stat_out[:, 4] = stat_raw[:, 3]  # length

            stat_states_list.append(stat_out)
            stat_types_list.append(types_arr[stat_mask])
            stat_counts[i] = stat_count

    # ── Concatenate flat arrays ───────────────────────────────────────
    coll_states = np.concatenate(coll_states_list) if coll_states_list else np.zeros((0, 5), dtype=np.float64)
    coll_token_ids = (
        np.array(coll_token_ids_list, dtype=np.int32) if coll_token_ids_list else np.zeros(0, dtype=np.int32)
    )

    dyn_states = np.concatenate(dyn_states_list) if dyn_states_list else np.zeros((0, 8), dtype=np.float64)
    dyn_types = np.concatenate(dyn_types_list) if dyn_types_list else np.zeros(0, dtype=np.int8)

    stat_states = np.concatenate(stat_states_list) if stat_states_list else np.zeros((0, 5), dtype=np.float64)
    stat_types = np.concatenate(stat_types_list) if stat_types_list else np.zeros(0, dtype=np.int8)

    # Unique tokens: id → string (needed by collision checking for prev_collided)
    unique_tokens = [""] * len(token_to_id)
    for tk, tid in token_to_id.items():
        unique_tokens[tid] = tk

    # ── Traffic lights → numpy ────────────────────────────────────────
    tl_states_list: list[int] = []
    tl_connectors_list: list[int] = []
    tl_counts = np.zeros(n_iters, dtype=np.int32)
    for i in range(n_iters):
        tl = data.traffic_lights[i]
        n_tl = len(tl.states)
        tl_counts[i] = n_tl
        tl_states_list.extend(tl.states)
        tl_connectors_list.extend(tl.lane_connector_ids)
    tl_states = np.array(tl_states_list, dtype=np.int8) if tl_states_list else np.zeros(0, dtype=np.int8)
    tl_connectors = np.array(tl_connectors_list, dtype=np.int64) if tl_connectors_list else np.zeros(0, dtype=np.int64)

    # ── Time points ───────────────────────────────────────────────────
    time_points = np.array(data.time_points, dtype=np.int64)

    # ── Pack into dict ────────────────────────────────────────────────
    return {
        "ego_states": ego_states,
        "dt_per_iter": dt_per_iter,
        "coll_states": coll_states,
        "coll_counts": coll_counts,
        "coll_token_ids": coll_token_ids,
        "dyn_states": dyn_states,
        "dyn_counts": dyn_counts,
        "dyn_types": dyn_types,
        "stat_states": stat_states,
        "stat_counts": stat_counts,
        "stat_types": stat_types,
        "tl_states": tl_states,
        "tl_connectors": tl_connectors,
        "tl_counts": tl_counts,
        "time_points": time_points,
        "map_int": np.array(data.map, dtype=np.int32),
        "route_roadblock_ids": np.array([int(x) for x in data.route_roadblock_ids], dtype=np.int64),
        "unique_tokens": np.array(unique_tokens, dtype="U"),
    }


def _convert_range(
    sample_paths: list,
    indices: list,
    output_dir: str,
    worker_id: int = 0,
) -> None:
    """Convert a list of scenario indices to fast format. Designed to be called
    from a single process or as a multiprocessing worker (no shared state)."""
    compressor = zstandard.ZstdCompressor(level=3)
    n_total = len(indices)
    converted = 0
    skipped = 0
    t_start = time.monotonic()
    t_last_report = t_start

    import gzip

    from drivemlp.data.scenario_data import GymScenarioData

    for pos, idx in enumerate(indices):
        out_path = os.path.join(output_dir, f"scenario_{idx}_fast.zst")
        if os.path.exists(out_path):
            skipped += 1
        else:
            file_path = sample_paths[idx]
            with open(file_path, "rb") as f:
                magic = f.read(2)
                f.seek(0)
                if magic == b"\x1f\x8b":  # gzip
                    obj = pickle.load(gzip.open(f, "rb"))
                else:  # zstd
                    obj = pickle.load(zstandard.ZstdDecompressor().stream_reader(f))
            if isinstance(obj, dict):
                data = GymScenarioData.deserialize(obj)
            else:
                data = obj
            pack = _convert_scenario(data)
            blob = pickle.dumps(pack, protocol=pickle.HIGHEST_PROTOCOL)
            compressed = compressor.compress(blob)

            with open(out_path, "wb") as f:
                f.write(compressed)
            converted += 1

        done = converted + skipped
        t_now = time.monotonic()
        # Print every 10 000 scenarios processed by this worker, or at the end.
        if done % 10_000 == 0 or done == n_total:
            elapsed = t_now - t_start
            rate = done / elapsed if elapsed > 0 else 0
            eta = (n_total - done) / rate if rate > 0 else float("inf")
            print(
                f"  [worker {worker_id}] {done}/{n_total}"
                f" ({converted} converted, {skipped} skipped)"
                f" — {rate:.1f} scen/s, ETA {eta / 60:.1f} min"
            )
            t_last_report = t_now


def _discover_scenarios(prefix: str) -> list[str]:
    """Recursively find all .gz and .zst scenario files under *prefix*, sorted for reproducibility."""
    from pathlib import Path

    extensions = {".gz", ".zst"}
    root = Path(prefix)
    paths = sorted(str(p) for p in root.rglob("*") if p.is_file() and p.suffix in extensions)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert scenario .zst files to fast numpy format.",
    )
    parser.add_argument(
        "--csv-path",
        default=None,
        help="CSV index of scenarios. If omitted, all .gz/.zst files under --prefix are discovered automatically.",
    )
    parser.add_argument("--prefix", required=True, help="Prefix prepended to CSV paths (or root dir for auto-discovery).")
    parser.add_argument("--output-dir", required=True, help="Folder where fast .npz files will be written.")
    parser.add_argument(
        "--output-csv", default=None, help="Path for the output CSV index file. Defaults to <output-dir>_index.csv."
    )
    parser.add_argument("--workers", type=int, default=8, help="Number of parallel worker processes (default: 1).")
    args = parser.parse_args()

    if args.csv_path is not None:
        sample_paths = []
        with open(args.csv_path, newline="") as csvfile:
            reader = csv.DictReader(csvfile)
            for row in reader:
                path = list(row.values())[0]
                sample_paths.append(args.prefix.rstrip("/") + "/" + path)
    else:
        print(f"No --csv-path given, discovering scenarios under {args.prefix} ...")
        sample_paths = _discover_scenarios(args.prefix)
        print(f"  Found {len(sample_paths)} scenario files")

    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    n_scenarios = len(sample_paths)
    print(f"Converting {n_scenarios} scenarios → {output_dir} (workers={args.workers})")

    if args.workers <= 1:
        _convert_range(sample_paths, list(range(n_scenarios)), output_dir, worker_id=0)
    else:
        # Split indices into contiguous chunks, one per worker.
        chunk_size = (n_scenarios + args.workers - 1) // args.workers
        chunks = [list(range(i, min(i + chunk_size, n_scenarios))) for i in range(0, n_scenarios, chunk_size)]
        worker_args = [(sample_paths, chunk, output_dir, wid) for wid, chunk in enumerate(chunks)]
        with multiprocessing.Pool(processes=args.workers) as pool:
            pool.starmap(_convert_range, worker_args)

    converted = sum(1 for i in range(n_scenarios) if os.path.exists(os.path.join(output_dir, f"scenario_{i}_fast.zst")))
    skipped = n_scenarios - converted
    print(f"Done. Present={converted}, Missing={skipped}, Total={n_scenarios}")

    # Write output CSV index
    output_csv_path = os.path.abspath(args.output_csv if args.output_csv is not None else output_dir + "_index.csv")
    with open(output_csv_path, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["path"])
        for idx in range(n_scenarios):
            writer.writerow([f"scenario_{idx}_fast.zst"])
    print(f"Index CSV:  {output_csv_path}")
    print(f"New prefix: {output_dir}")


if __name__ == "__main__":
    main()
