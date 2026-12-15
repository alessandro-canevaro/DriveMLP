"""
build_map_pack.py — Offline builder that creates one MapPack .zst file per map.

Requires nuPlan map data (NUPLAN_MAPS_ROOT) and the CaRL/nuPlan devkit.

Usage:
    python projects/drivemlp/build_map_pack.py --output_folder /path/to/map_packs [--lane_len 20]
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
import tempfile
import time
from typing import Dict, List, Set

import numpy as np
import pandas as pd
import shapely
import zstandard
from shapely import LineString

if "NUPLAN_MAPS_ROOT" not in os.environ:
    raise RuntimeError("Set NUPLAN_MAPS_ROOT before running this script")

carl_root = os.getenv("CARL_DEVKIT_ROOT", "")
if carl_root not in sys.path:
    sys.path.insert(0, carl_root)

from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from nuplan.common.maps.nuplan_map.map_factory import get_maps_api

MAP_NAMES = [
    "sg-one-north",
    "us-ma-boston",
    "us-nv-las-vegas-strip",
    "us-pa-pittsburgh-hazelwood",
]


def _sample_polyline(points: np.ndarray, num_points: int) -> np.ndarray:
    """Linear interpolation resampling (same as map_cache_utils._sample_polyline)."""
    line = LineString(points)
    sampled = np.concatenate([line.interpolate(d).coords._coords for d in np.linspace(0, line.length, num_points)])
    return sampled.astype(np.float64, copy=False)


def _build_drivable_wkb(map_api) -> np.ndarray:
    """Extract drivable area polygons and serialize to WKB array.

    Includes: lane_groups_polygons, lane_group_connectors, carpark_areas, intersections.
    This matches V1's drivable area which uses ROADBLOCK + ROADBLOCK_CONNECTOR + CARPARK_AREA
    plus intersection polygons from roadblock_connector.intersection.
    """
    roadblocks = map_api._load_vector_map_layer("lane_groups_polygons")
    connectors = map_api._load_vector_map_layer("lane_group_connectors")
    car_parks = map_api._load_vector_map_layer("carpark_areas")
    intersections = map_api._load_vector_map_layer("intersections")
    geoms = list(pd.concat([roadblocks, connectors, car_parks, intersections]).dropna(axis=1, how="any")["geometry"])
    return shapely.to_wkb(np.array(geoms, dtype=object))


def _build_lane_data(map_api, lane_len: int):
    """Extract all lanes and lane connectors, sample geometry, return arrays."""
    import shapely as shp

    layer_specs = [
        (SemanticMapLayer.LANE, ("fid", "lane_fid")),
        (SemanticMapLayer.LANE_CONNECTOR, ("fid", "lane_connector_fid")),
    ]

    centers: List[np.ndarray] = []
    lefts: List[np.ndarray] = []
    rights: List[np.ndarray] = []
    lane_ids: List[str] = []
    roadblock_ids: List[str] = []
    has_speed_limit_list: List[bool] = []
    speed_limit_list: List[float] = []
    raw_centers: List[np.ndarray] = []
    is_connector: List[bool] = []

    # For STRtree serialization: need to capture query_geom and polygon per lane,
    # in the same order as they appear in the layer_df, matching to pack index.
    # V6 builds one STRtree per layer from layer_df["geometry"], so we replicate that.
    all_query_geoms = []  # shapely geoms from layer_df["geometry"] column
    all_query_polygons = []  # shapely polygons from lane_object.polygon
    all_query_pack_idx = []  # which pack index each entry maps to

    for layer_name, candidate_columns in layer_specs:
        layer_df = map_api._get_vector_map_layer(layer_name)
        id_column = next((c for c in candidate_columns if c in layer_df.columns), None)
        if id_column is None:
            raise RuntimeError(f"Unable to find id column for {layer_name.name}")

        # Build a mapping from fid → (geometry, row_index) for the layer_df
        layer_fids = layer_df[id_column].tolist()
        layer_geoms = layer_df["geometry"].tolist()

        seen: Set[str] = set()
        for row_idx, raw_id in enumerate(layer_fids):
            lid = str(raw_id)
            if lid in seen:
                continue
            seen.add(lid)
            lane_obj = map_api.get_map_object(lid, layer_name)
            if lane_obj is None:
                continue

            pack_idx = len(lane_ids)  # index into pack arrays

            center = np.array([[n.x, n.y] for n in lane_obj.baseline_path.discrete_path], dtype=np.float64)
            left = np.array([[n.x, n.y] for n in lane_obj.left_boundary.discrete_path], dtype=np.float64)
            right = np.array([[n.x, n.y] for n in lane_obj.right_boundary.discrete_path], dtype=np.float64)

            centers.append(_sample_polyline(center, lane_len))
            lefts.append(_sample_polyline(left, lane_len))
            rights.append(_sample_polyline(right, lane_len))
            lane_ids.append(lid)
            roadblock_ids.append(lane_obj.get_roadblock_id())
            sl = lane_obj.speed_limit_mps
            has_speed_limit_list.append(sl is not None)
            speed_limit_list.append(0.0 if sl is None else float(sl))
            raw_centers.append(center)
            is_connector.append(layer_name == SemanticMapLayer.LANE_CONNECTOR)

            # Capture query data for STRtree (same as V6 _ensure_query_index)
            all_query_geoms.append(layer_geoms[row_idx])
            all_query_polygons.append(lane_obj.polygon)
            all_query_pack_idx.append(pack_idx)

    n = len(lane_ids)
    P = lane_len

    # Build connector→lane index mapping (int keys)
    connector_to_lane_indices: Dict[int, List[int]] = {}
    for i, (lid, is_conn) in enumerate(zip(lane_ids, is_connector)):
        if is_conn:
            connector_to_lane_indices.setdefault(int(lid), []).append(i)

    # Flatten connector mapping
    conn_keys = np.array(list(connector_to_lane_indices.keys()), dtype=np.int64)
    conn_all_indices: List[int] = []
    conn_offsets = [0]
    for key in conn_keys:
        conn_all_indices.extend(connector_to_lane_indices[int(key)])
        conn_offsets.append(len(conn_all_indices))
    conn_offsets = np.array(conn_offsets, dtype=np.int32)
    conn_indices = np.array(conn_all_indices, dtype=np.int32)

    # Serialize STRtree data
    query_geoms_arr = np.array(all_query_geoms, dtype=object)
    query_polygons_arr = np.array(all_query_polygons, dtype=object)

    return {
        "n_lanes": n,
        "max_points": P,
        "sampled_center": np.array(centers).reshape(n, P, 2),
        "sampled_left": np.array(lefts).reshape(n, P, 2),
        "sampled_right": np.array(rights).reshape(n, P, 2),
        "lane_ids": np.array([int(x) for x in lane_ids], dtype=np.int64),
        "roadblock_ids": np.array([int(x) for x in roadblock_ids], dtype=np.int64),
        "has_speed_limit": np.array(has_speed_limit_list, dtype=np.bool_),
        "speed_limit_mps": np.array(speed_limit_list, dtype=np.float32),
        "raw_center_flat": np.concatenate(raw_centers, axis=0) if raw_centers else np.zeros((0, 2), dtype=np.float64),
        "raw_center_offsets": np.array(
            [0] + [sum(len(c) for c in raw_centers[: i + 1]) for i in range(len(raw_centers))], dtype=np.int32
        ),
        "lane_query_geoms_wkb": shp.to_wkb(query_geoms_arr),
        "lane_query_polygons_wkb": shp.to_wkb(query_polygons_arr),
        "lane_query_idx_to_pack_idx": np.array(all_query_pack_idx, dtype=np.int32),
        "connector_keys": conn_keys,
        "connector_offsets": conn_offsets,
        "connector_indices": conn_indices,
    }


def build_map_pack(map_name: str, output_folder: str, lane_len: int = 20) -> str:
    """Build and save a MapPack for one map. Returns output path."""
    maps_root = os.environ.get("NUPLAN_MAPS_ROOT")
    map_version = os.environ.get("NUPLAN_MAP_VERSION", "nuplan-maps-v1.0")
    map_api = get_maps_api(map_root=maps_root, map_version=map_version, map_name=map_name)

    print(f"  Building lane data for {map_name}...")
    t0 = time.perf_counter()
    lane_data = _build_lane_data(map_api, lane_len)
    print(f"    {lane_data['n_lanes']} lanes in {time.perf_counter() - t0:.1f}s")

    print(f"  Building drivable area for {map_name}...")
    t0 = time.perf_counter()
    drivable_wkb = _build_drivable_wkb(map_api)
    print(f"    {len(drivable_wkb)} polygons in {time.perf_counter() - t0:.1f}s")

    print(f"  Building drivable union for {map_name}...")
    t0 = time.perf_counter()
    drivable_geoms = shapely.from_wkb(drivable_wkb)
    drivable_union = shapely.union_all(drivable_geoms)
    drivable_union_wkb = shapely.to_wkb(drivable_union)
    print(f"    union built in {time.perf_counter() - t0:.1f}s")

    pack = {
        "map_name": map_name,
        "drivable_wkb": drivable_wkb,
        "drivable_union_wkb": drivable_union_wkb,
        **lane_data,
    }

    os.makedirs(output_folder, exist_ok=True)
    out_path = os.path.join(output_folder, f"map_pack_{map_name}.zst")
    payload = pickle.dumps(pack, protocol=pickle.HIGHEST_PROTOCOL)
    compressor = zstandard.ZstdCompressor(level=3)
    compressed = compressor.compress(payload)

    fd, tmp = tempfile.mkstemp(dir=output_folder, suffix=".zst")
    os.close(fd)
    with open(tmp, "wb") as f:
        f.write(compressed)
    os.replace(tmp, out_path)

    size_mb = len(compressed) / (1024 * 1024)
    print(f"  Wrote {out_path} ({size_mb:.1f} MB)")
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Build MapPack files for all maps")
    parser.add_argument("--output_folder", required=True, help="Directory to write map pack files")
    parser.add_argument("--lane_len", type=int, default=20, help="Number of sample points per lane")
    parser.add_argument("--maps", nargs="*", default=None, help="Specific map names (default: all)")
    args = parser.parse_args()

    maps = args.maps if args.maps else MAP_NAMES
    for map_name in maps:
        print(f"\n=== Building MapPack for {map_name} ===")
        build_map_pack(map_name, args.output_folder, lane_len=args.lane_len)

    print("\nDone.")


if __name__ == "__main__":
    main()
