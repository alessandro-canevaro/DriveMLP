"""
MapPack: shared per-map artifact containing all lane geometry, drivable area,
and lookup tables needed by the lightweight env. Built once offline per map,
loaded at env init and shared across all scenarios on the same map.
"""

from __future__ import annotations

import os
import pickle
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import zstandard
from shapely.strtree import STRtree


@dataclass
class MapPack:
    """All map data needed at runtime, in contiguous array form."""

    map_name: str
    n_lanes: int
    max_points: int  # P = lane_len (e.g. 20)

    # Lane geometry — (N, P, 2) float64
    sampled_center: np.ndarray
    sampled_left: np.ndarray
    sampled_right: np.ndarray

    # Per-lane metadata — (N,) each
    lane_ids: np.ndarray  # int64
    roadblock_ids: np.ndarray  # int64
    has_speed_limit: np.ndarray  # bool
    speed_limit_mps: np.ndarray  # float32

    # Raw centerline points for exact distance computation (variable length per lane)
    raw_center_flat: np.ndarray  # (total_pts, 2) float64
    raw_center_offsets: np.ndarray  # (N+1,) int32

    # Lane query STRtree (same as V6: built from layer_df["geometry"])
    lane_query_tree: STRtree  # query with box intersect
    lane_query_geoms: list  # keep alive for STRtree
    lane_query_polygons: np.ndarray  # (N,) object — shapely polygons for distance sort
    # Mapping from query_tree index → MapPack lane index
    lane_query_idx_to_pack_idx: np.ndarray  # (M,) int32, M = total entries in both trees

    # Drivable area — prepared union for off-road check (contains_xy)
    drivable_union: object  # prepared shapely geometry

    # connector_id (int) → list of indices into lane arrays
    connector_to_lane_indices: Dict[int, List[int]]


def load_map_pack(path: str) -> MapPack:
    """Load a MapPack from a .zst file."""
    import shapely

    decompressor = zstandard.ZstdDecompressor()
    with open(path, "rb") as f:
        raw = f.read()
    pack = pickle.loads(decompressor.decompress(raw))

    # Rebuild drivable union (prepared for fast contains_xy)
    if "drivable_union_wkb" in pack:
        drivable_union = shapely.from_wkb(pack["drivable_union_wkb"])
    else:
        drivable_geoms = shapely.from_wkb(pack["drivable_wkb"])
        drivable_union = shapely.union_all(drivable_geoms)
    shapely.prepare(drivable_union)

    # Rebuild lane query STRtree + polygons
    lane_query_geoms = list(shapely.from_wkb(pack["lane_query_geoms_wkb"]))
    lane_query_tree = STRtree(lane_query_geoms)
    lane_query_polygons = shapely.from_wkb(pack["lane_query_polygons_wkb"])

    # Rebuild connector→lane index mapping (int keys)
    conn_keys = pack["connector_keys"]
    conn_offsets = pack["connector_offsets"]
    conn_indices = pack["connector_indices"]
    connector_to_lane_indices: Dict[int, List[int]] = {}
    for i, key in enumerate(conn_keys):
        connector_to_lane_indices[int(key)] = conn_indices[conn_offsets[i] : conn_offsets[i + 1]].tolist()

    lane_ids = pack["lane_ids"]
    roadblock_ids = pack["roadblock_ids"]

    return MapPack(
        map_name=str(pack["map_name"]),
        n_lanes=int(pack["n_lanes"]),
        max_points=int(pack["max_points"]),
        sampled_center=pack["sampled_center"],
        sampled_left=pack["sampled_left"],
        sampled_right=pack["sampled_right"],
        lane_ids=lane_ids,
        roadblock_ids=roadblock_ids,
        has_speed_limit=pack["has_speed_limit"],
        speed_limit_mps=pack["speed_limit_mps"],
        raw_center_flat=pack["raw_center_flat"],
        raw_center_offsets=pack["raw_center_offsets"],
        lane_query_tree=lane_query_tree,
        lane_query_geoms=lane_query_geoms,
        lane_query_polygons=lane_query_polygons,
        lane_query_idx_to_pack_idx=pack["lane_query_idx_to_pack_idx"],
        drivable_union=drivable_union,
        connector_to_lane_indices=connector_to_lane_indices,
    )


# Module-level cache: map_name → MapPack
_map_pack_cache: Dict[str, MapPack] = {}


def get_map_pack(map_name: str, map_pack_folder: str) -> MapPack:
    """Get or load a cached MapPack for the given map name."""
    if map_name not in _map_pack_cache:
        path = os.path.join(map_pack_folder, f"map_pack_{map_name}.zst")
        if not os.path.exists(path):
            raise FileNotFoundError(f"MapPack not found: {path}")
        _map_pack_cache[map_name] = load_map_pack(path)
    return _map_pack_cache[map_name]
