from __future__ import annotations

import math
import os
from typing import Dict, List, Optional, Set, Tuple

import gymnasium as gym
import numba
import numpy as np
import shapely

from drivemlp.data.map_pack import MapPack, get_map_pack

# ── Vehicle constants (Pacifica) ─────────────────────────────────────────────
WHEEL_BASE = 3.089
FRONT_LENGTH = 4.049
REAR_LENGTH = 1.127
VEHICLE_LENGTH = FRONT_LENGTH + REAR_LENGTH  # 5.176
VEHICLE_WIDTH = 1.1485 * 2.0  # 2.297
HALF_LENGTH = VEHICLE_LENGTH / 2.0
HALF_WIDTH = VEHICLE_WIDTH / 2.0
REAR_AXLE_TO_CENTER = HALF_LENGTH - REAR_LENGTH  # 1.461

# ── Bicycle model constants ──────────────────────────────────────────────────
DT = 0.1
MAX_STEERING_ANGLE = np.pi / 3.0
ACCEL_TAU = 0.2
STEERING_TAU = 0.05

# ── Action scaling constants ─────────────────────────────────────────────────
SCALE_MAX_ACCEL = 2.4
SCALE_MAX_DECEL = 3.2
SCALE_MAX_STEER = 0.83775804096

# ── Observation shape constants ──────────────────────────────────────────────
LANE_NUM = 30
LANE_LEN = 20
NUM_AGENTS = 22
AGENTS_STATE_DIM = 11  # raw per-agent features (no clearance)
AGENTS_STATE_DIM_OUT = 12  # output dim: AGENTS_STATE_DIM + clearance
NUM_STATIC = 5
MAX_PED_BIKE = 10
STATIC_OBJECTS_STATE_DIM = 10
STATIC_OBJECTS_STATE_DIM_OUT = 11  # STATIC_OBJECTS_STATE_DIM + clearance
EGO_STATE_DIM = 6
EGO_STATE_HISTORY_LEN = 1

# TrackedObjectType enum values (from nuplan)
_VEHICLE_VAL = 0
_PEDESTRIAN_VAL = 1
_BICYCLE_VAL = 2
_TRAFFIC_CONE_VAL = 3
_BARRIER_VAL = 4
_CZONE_SIGN_VAL = 5
_GENERIC_OBJECT_VAL = 6

# AgentInternalIndex layout: [track_token, vx, vy, heading, width, length, x, y]
_AI_X = 6
_AI_Y = 7
_AI_HEADING = 3
_AI_VX = 1
_AI_VY = 2
_AI_WIDTH = 4
_AI_LENGTH = 5

# TrafficLightStatusType values (from nuplan: GREEN=0, YELLOW=1, RED=2, UNKNOWN=3)
_TL_GREEN = 0
_TL_RED = 2

# ── Ego box constants for clearance computation (ego frame) ──────────────────
_EGO_CX = REAR_AXLE_TO_CENTER  # 1.461
_EGO_HX = HALF_LENGTH  # 2.588
_EGO_HY = HALF_WIDTH  # 1.1485
_EGO_CORNERS = np.array(
    [
        [_EGO_CX + HALF_LENGTH, HALF_WIDTH],
        [_EGO_CX + HALF_LENGTH, -HALF_WIDTH],
        [_EGO_CX - HALF_LENGTH, -HALF_WIDTH],
        [_EGO_CX - HALF_LENGTH, HALF_WIDTH],
    ],
    dtype=np.float64,
)


# Observation Space

OBS_SPACE = gym.spaces.Dict(
    {
        "ego_current_state": gym.spaces.Box(
            -np.inf, np.inf, (EGO_STATE_DIM * EGO_STATE_HISTORY_LEN,), dtype=np.float32
        ),
        "lanes": gym.spaces.Box(
            -np.inf,
            np.inf,
            (LANE_NUM, LANE_LEN, 8),
            dtype=np.float32,
        ),
        "lanes_meta": gym.spaces.Box(-np.inf, np.inf, (LANE_NUM, 6), dtype=np.float32),
        "neighbor_agents_past": gym.spaces.Box(
            -np.inf,
            np.inf,
            (NUM_AGENTS, AGENTS_STATE_DIM_OUT),
            dtype=np.float32,
        ),
        "static_objects": gym.spaces.Box(
            -np.inf,
            np.inf,
            (NUM_STATIC, STATIC_OBJECTS_STATE_DIM_OUT),
            dtype=np.float32,
        ),
        "n_lanes_valid": gym.spaces.Box(0, LANE_NUM, (1,), dtype=np.float32),
        "n_agents_valid": gym.spaces.Box(0, NUM_AGENTS, (1,), dtype=np.float32),
        "n_static_valid": gym.spaces.Box(0, NUM_STATIC, (1,), dtype=np.float32),
    }
)


# ═════════════════════════════════════════════════════════════════════════════
# Pure functions — no nuPlan dependencies
# ═════════════════════════════════════════════════════════════════════════════


@numba.njit
def propagate_bicycle(ego: np.ndarray, ideal_accel: float, ideal_steering_rate: float, dt: float) -> None:
    """In-place forward Euler bicycle model. ego: [x, y, heading, vx, steering, accel, angular_vel]."""
    x = ego[0]
    y = ego[1]
    heading = ego[2]
    vx = ego[3]
    steering = ego[4]
    accel = ego[5]

    alpha_a = dt / (dt + ACCEL_TAU)
    alpha_s = dt / (dt + STEERING_TAU)
    ideal_steering_angle = dt * ideal_steering_rate + steering
    updated_accel = alpha_a * (ideal_accel - accel) + accel
    updated_steering_angle = alpha_s * (ideal_steering_angle - steering) + steering
    updated_steering_rate = (updated_steering_angle - steering) / dt

    x_dot = vx * math.cos(heading)
    y_dot = vx * math.sin(heading)
    yaw_dot = vx * math.tan(steering) / WHEEL_BASE
    vx_dot = updated_accel

    next_x = x + x_dot * dt
    next_y = y + y_dot * dt
    raw_heading = heading + yaw_dot * dt
    next_heading = (raw_heading + math.pi) % (2.0 * math.pi) - math.pi
    next_vx = vx + vx_dot * dt
    raw_steering = steering + updated_steering_rate * dt
    next_steering = min(max(raw_steering, -MAX_STEERING_ANGLE), MAX_STEERING_ANGLE)
    next_angular_vel = next_vx * math.tan(next_steering) / WHEEL_BASE

    ego[0] = next_x
    ego[1] = next_y
    ego[2] = next_heading
    ego[3] = next_vx
    ego[4] = next_steering
    ego[5] = vx_dot
    ego[6] = next_angular_vel


@numba.njit
def denormalize_action(
    action: np.ndarray, current_steering: float, current_accel: float, current_vx: float
) -> Tuple[float, float]:
    accel_norm, steer_norm = float(action[0]), float(action[1])
    if accel_norm >= 0:
        target_accel = SCALE_MAX_ACCEL * accel_norm
    else:
        target_accel = SCALE_MAX_DECEL * accel_norm
    target_steering_angle = SCALE_MAX_STEER * steer_norm
    steering_rate = (target_steering_angle - current_steering) / DT

    updated_speed = current_vx + target_accel * DT
    if updated_speed < 0.0:
        target_accel = 1.0 * (-current_vx) + 0.75 * (-current_accel)
    if target_accel < -SCALE_MAX_DECEL:
        target_accel = -SCALE_MAX_DECEL
    elif target_accel > SCALE_MAX_ACCEL:
        target_accel = SCALE_MAX_ACCEL
    return target_accel, steering_rate


# ═════════════════════════════════════════════════════════════════════════════
# Reward helpers (unchanged from V6)
# ═════════════════════════════════════════════════════════════════════════════


@numba.njit
def _substeps_physics(ego, action, dt_arr, start_iter, d, out_poses):
    """A1: run d substeps of physics in one JIT call; capture intermediate ego states."""
    for i in range(d):
        accel, sr = denormalize_action(action, ego[4], ego[5], ego[3])
        propagate_bicycle(ego, accel, sr, dt_arr[start_iter + i])
        for j in range(7):
            out_poses[i, j] = ego[j]


@numba.njit
def _batch_ego_corners(poses, d, out):
    """A3: compute ego box corners for d substep poses into out (d*4, 2)."""
    for i in range(d):
        x = poses[i, 0]
        y = poses[i, 1]
        h = poses[i, 2]
        cx = x + REAR_AXLE_TO_CENTER * math.cos(h)
        cy = y + REAR_AXLE_TO_CENTER * math.sin(h)
        ch = math.cos(h)
        sh = math.sin(h)
        base = i * 4
        out[base, 0] = cx + HALF_LENGTH * ch - HALF_WIDTH * sh
        out[base, 1] = cy + HALF_LENGTH * sh + HALF_WIDTH * ch
        out[base + 1, 0] = cx + HALF_LENGTH * ch + HALF_WIDTH * sh
        out[base + 1, 1] = cy + HALF_LENGTH * sh - HALF_WIDTH * ch
        out[base + 2, 0] = cx - HALF_LENGTH * ch + HALF_WIDTH * sh
        out[base + 2, 1] = cy - HALF_LENGTH * sh - HALF_WIDTH * ch
        out[base + 3, 0] = cx - HALF_LENGTH * ch - HALF_WIDTH * sh
        out[base + 3, 1] = cy - HALF_LENGTH * sh + HALF_WIDTH * ch


@numba.njit
def _batch_collision_numba(ego_poses, d, coll_buf, counts):
    """Check d substeps for OBB collisions. Returns first colliding substep index, or -1."""
    ego_r = math.hypot(VEHICLE_WIDTH, VEHICLE_LENGTH) * 0.5
    a0 = VEHICLE_LENGTH * 0.5
    a1 = VEHICLE_WIDTH * 0.5
    eps = 1e-9
    for i in range(d):
        h = ego_poses[i, 2]
        cx = ego_poses[i, 0] + REAR_AXLE_TO_CENTER * math.cos(h)
        cy = ego_poses[i, 1] + REAR_AXLE_TO_CENTER * math.sin(h)
        ce = math.cos(h)
        se = math.sin(h)
        n_objs = counts[i]
        for k in range(n_objs):
            ddxk = coll_buf[i, k, 0] - cx
            ddyk = coll_buf[i, k, 1] - cy
            blk = coll_buf[i, k, 3]
            bwk = coll_buf[i, k, 4]
            obj_r = math.sqrt(bwk * bwk + blk * blk) * 0.5
            max_d = ego_r + obj_r
            if ddxk * ddxk + ddyk * ddyk >= max_d * max_d:
                continue
            bhk = coll_buf[i, k, 2]
            b0 = blk * 0.5
            b1 = bwk * 0.5
            co = math.cos(bhk)
            so = math.sin(bhk)
            t0 = ddxk * ce + ddyk * se
            t1 = -ddxk * se + ddyk * ce
            r00 = ce * co + se * so
            r01 = -ce * so + se * co
            r10 = -se * co + ce * so
            r11 = se * so + ce * co
            ar00 = abs(r00) + eps
            ar01 = abs(r01) + eps
            ar10 = abs(r10) + eps
            ar11 = abs(r11) + eps
            if abs(t0) > a0 + b0 * ar00 + b1 * ar01:
                continue
            if abs(t1) > a1 + b0 * ar10 + b1 * ar11:
                continue
            if abs(t0 * r00 + t1 * r10) > b0 + a0 * ar00 + a1 * ar10:
                continue
            if abs(t0 * r01 + t1 * r11) > b1 + a0 * ar01 + a1 * ar11:
                continue
            return i
    return -1


# ═════════════════════════════════════════════════════════════════════════════
# Compact observation builder — replaces ObservationAdapter + agent_past_process
# ═════════════════════════════════════════════════════════════════════════════


def _se2_inv_transform(anchor: np.ndarray) -> np.ndarray:
    """Compute inverse SE2 transform matrix from [x, y, heading]."""
    x, y, h = float(anchor[0]), float(anchor[1]), float(anchor[2])
    c, s = np.cos(h), np.sin(h)
    return np.linalg.inv(np.array([[c, -s, x], [s, c, y], [0.0, 0.0, 1.0]]))


def _transform_points_to_ego(points: np.ndarray, inv_tf: np.ndarray) -> np.ndarray:
    """Transform (M, 2) points from global to ego frame. Returns (M, 2) float64."""
    if points.shape[0] == 0:
        return points
    padded = np.ones((points.shape[0], 3), dtype=np.float64)
    padded[:, :2] = points
    return (inv_tf @ padded.T).T[:, :2]


@numba.njit
def _compute_clearances(
    feat: np.ndarray,  # (N, D) float32 — per-object features in ego frame
    ego_corners: np.ndarray,  # (4, 2) float64 — precomputed ego corners
    ego_cx: float,
    ego_hx: float,
    ego_hy: float,
    w_idx: int,
    l_idx: int,
) -> np.ndarray:
    """Compute ego-to-object minimum border-to-border clearance.
    Returns (N,) float32; overlapping or padded objects get 0.
    Feature layout: [x, y, cos_h, sin_h, ..., width@w_idx, length@l_idx, ...]
    """
    n = feat.shape[0]
    result = np.zeros(n, dtype=np.float32)
    for i in range(n):
        w = float(feat[i, w_idx])
        l_val = float(feat[i, l_idx])
        if w < 1e-6 and l_val < 1e-6:
            continue
        x = float(feat[i, 0])
        y = float(feat[i, 1])
        ch = float(feat[i, 2])
        sh = float(feat[i, 3])
        hl = l_val * 0.5
        hw = w * 0.5

        # SAT overlap check (4 separating axes)
        dx = x - ego_cx
        dy = y
        ach = abs(ch)
        ash = abs(sh)
        if (
            abs(dx) <= ego_hx + hl * ach + hw * ash
            and abs(dy) <= ego_hy + hl * ash + hw * ach
            and abs(dx * ch + dy * sh) <= hl + ego_hx * ach + ego_hy * ash
            and abs(-dx * sh + dy * ch) <= hw + ego_hx * ash + ego_hy * ach
        ):
            continue  # overlap → clearance stays 0

        min_sq = 1e30
        # 4 object corners → point-to-AABB distance against ego box
        for sl_idx in range(2):
            s_l = 1.0 if sl_idx == 0 else -1.0
            for sw_idx in range(2):
                s_w = 1.0 if sw_idx == 0 else -1.0
                ocx = x + s_l * hl * ch - s_w * hw * sh
                ocy = y + s_l * hl * sh + s_w * hw * ch
                ddx = abs(ocx - ego_cx) - ego_hx
                if ddx < 0.0:
                    ddx = 0.0
                ddy = abs(ocy) - ego_hy
                if ddy < 0.0:
                    ddy = 0.0
                sq = ddx * ddx + ddy * ddy
                if sq < min_sq:
                    min_sq = sq
        # 4 ego corners → point-to-OBB distance against object box
        for j in range(4):
            ex = ego_corners[j, 0]
            ey = ego_corners[j, 1]
            dpx = ex - x
            dpy = ey - y
            qx = dpx * ch + dpy * sh
            qy = -dpx * sh + dpy * ch
            ddx = abs(qx) - hl
            if ddx < 0.0:
                ddx = 0.0
            ddy = abs(qy) - hw
            if ddy < 0.0:
                ddy = 0.0
            sq = ddx * ddx + ddy * ddy
            if sq < min_sq:
                min_sq = sq

        result[i] = math.sqrt(min_sq)
    return result


def _build_agent_obs(
    dyn_states: np.ndarray,  # (N_dyn, 8) in AgentInternalIndex layout
    dyn_types: np.ndarray,  # (N_dyn,) int TrackedObjectType values
    stat_states: np.ndarray,  # (N_stat, 5) [x, y, heading, width, length]
    stat_types: np.ndarray,  # (N_stat,) int TrackedObjectType values
    anchor: np.ndarray,  # (3,) [x, y, heading]
) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """
    Build agent and static object observation tensors directly from numpy arrays.
    Returns:
        agents: (NUM_AGENTS, 12) float32  — 11 features + ego-to-agent clearance
        statics: (NUM_STATIC, 11) float32 — 10 features + ego-to-static clearance
        n_agents_valid: int
        n_static_valid: int
    """
    inv_tf = _se2_inv_transform(anchor)
    heading_anchor = float(anchor[2])
    cos_a, sin_a = np.cos(heading_anchor), np.sin(heading_anchor)

    # ── Dynamic agents ────────────────────────────────────────────────────
    agents_out = np.zeros((NUM_AGENTS, AGENTS_STATE_DIM_OUT), dtype=np.float32)  # B3: no time dim
    n_dyn = dyn_states.shape[0]
    if n_dyn > 0:
        # Transform positions to ego frame
        global_xy = dyn_states[:, [_AI_X, _AI_Y]]
        local_xy = _transform_points_to_ego(global_xy, inv_tf)

        # Transform heading to ego frame
        local_heading = dyn_states[:, _AI_HEADING] - heading_anchor

        # Transform velocities to ego frame
        raw_vx = dyn_states[:, _AI_VX]
        raw_vy = dyn_states[:, _AI_VY]
        local_vx = raw_vx * cos_a + raw_vy * sin_a
        local_vy = raw_vy * cos_a - raw_vx * sin_a

        # Build per-agent 8-dim feature: [x, y, cos_h, sin_h, vx, vy, width, length]
        agent_feats = np.zeros((n_dyn, 8), dtype=np.float64)
        agent_feats[:, 0] = local_xy[:, 0]
        agent_feats[:, 1] = local_xy[:, 1]
        agent_feats[:, 2] = np.cos(local_heading)
        agent_feats[:, 3] = np.sin(local_heading)
        agent_feats[:, 4] = local_vx
        agent_feats[:, 5] = local_vy
        agent_feats[:, 6] = dyn_states[:, _AI_WIDTH]
        agent_feats[:, 7] = dyn_states[:, _AI_LENGTH]

        # Sort by distance to ego
        dist = np.sqrt(local_xy[:, 0] ** 2 + local_xy[:, 1] ** 2)
        sorted_idx = np.argsort(dist)

        # Respect ped/bike cap
        ped_bike_mask = (dyn_types == _PEDESTRIAN_VAL) | (dyn_types == _BICYCLE_VAL)
        vehicle_mask = dyn_types == _VEHICLE_VAL

        pb_indices = [i for i in sorted_idx if ped_bike_mask[i]]
        veh_indices = [i for i in sorted_idx if vehicle_mask[i]]

        if len(pb_indices) + len(veh_indices) <= NUM_AGENTS:
            selected = list(sorted_idx[:NUM_AGENTS])
        else:
            selected_pb = pb_indices[:MAX_PED_BIKE]
            remaining_pb = pb_indices[MAX_PED_BIKE:]
            selected = selected_pb + veh_indices
            remaining_slots = NUM_AGENTS - len(selected)
            if remaining_slots > 0:
                selected += remaining_pb[:remaining_slots]
            selected = sorted(selected, key=lambda i: dist[i])[:NUM_AGENTS]

        # One-hot type encoding
        type_onehot = np.zeros((n_dyn, 3), dtype=np.float32)
        type_onehot[dyn_types == _VEHICLE_VAL, 0] = 1.0
        type_onehot[dyn_types == _PEDESTRIAN_VAL, 1] = 1.0
        type_onehot[dyn_types == _BICYCLE_VAL, 2] = 1.0

        for out_i, src_i in enumerate(selected):
            agents_out[out_i, :8] = agent_feats[src_i]
            agents_out[out_i, 8:11] = type_onehot[src_i]

        # Clearance (dim 11): ego-to-agent minimum border-to-border distance
        clearance = _compute_clearances(
            agents_out[:, :],
            _EGO_CORNERS,
            _EGO_CX,
            _EGO_HX,
            _EGO_HY,
            6,
            7,
        )
        agents_out[:, AGENTS_STATE_DIM] = clearance

    # ── Static objects ────────────────────────────────────────────────────
    statics_out = np.zeros((NUM_STATIC, STATIC_OBJECTS_STATE_DIM_OUT), dtype=np.float32)
    n_stat = stat_states.shape[0]
    if n_stat > 0:
        global_xy_s = stat_states[:, :2]
        local_xy_s = _transform_points_to_ego(global_xy_s, inv_tf)
        local_heading_s = stat_states[:, 2] - heading_anchor

        stat_feats = np.zeros((n_stat, 6), dtype=np.float64)
        stat_feats[:, 0] = local_xy_s[:, 0]
        stat_feats[:, 1] = local_xy_s[:, 1]
        stat_feats[:, 2] = np.cos(local_heading_s)
        stat_feats[:, 3] = np.sin(local_heading_s)
        stat_feats[:, 4] = stat_states[:, 3]  # width
        stat_feats[:, 5] = stat_states[:, 4]  # length

        dist_s = np.sqrt(local_xy_s[:, 0] ** 2 + local_xy_s[:, 1] ** 2)
        sorted_s = np.argsort(dist_s)[:NUM_STATIC]

        # One-hot type encoding (4 static types)
        type_onehot_s = np.zeros((n_stat, 4), dtype=np.float32)
        type_onehot_s[stat_types == _CZONE_SIGN_VAL, 0] = 1.0
        type_onehot_s[stat_types == _BARRIER_VAL, 1] = 1.0
        type_onehot_s[stat_types == _TRAFFIC_CONE_VAL, 2] = 1.0
        type_onehot_s[stat_types == _GENERIC_OBJECT_VAL, 3] = 1.0

        for out_i, src_i in enumerate(sorted_s):
            statics_out[out_i, :6] = stat_feats[src_i]
            statics_out[out_i, 6:10] = type_onehot_s[src_i]

        # Clearance (dim 10): ego-to-static minimum border-to-border distance
        static_clearance = _compute_clearances(
            statics_out[:, :],
            _EGO_CORNERS,
            _EGO_CX,
            _EGO_HX,
            _EGO_HY,
            4,
            5,
        )
        statics_out[:, STATIC_OBJECTS_STATE_DIM] = static_clearance

    n_agents_valid = min(len(selected), NUM_AGENTS) if n_dyn > 0 else 0
    n_static_valid = min(len(sorted_s), NUM_STATIC) if n_stat > 0 else 0
    return agents_out, statics_out, n_agents_valid, n_static_valid


class _MapObsScratch:
    """Pre-allocated intermediate buffers for _build_map_obs, reused across calls."""

    __slots__ = ("global_coords", "local_coords", "traffic_light", "padded", "tf_result")

    def __init__(self, P: int):
        N = LANE_NUM
        total = N * 3 * P
        self.global_coords = np.zeros((N * 3, P, 2), dtype=np.float64)
        self.local_coords = np.zeros((N * 3, P, 2), dtype=np.float32)
        self.traffic_light = np.zeros((N, P, 4), dtype=np.float32)
        self.padded = np.ones((total, 3), dtype=np.float64)  # col 2 stays 1.0
        self.tf_result = np.zeros((3, total), dtype=np.float64)


def _query_candidate_lanes(mp: MapPack, ego_x: float, ego_y: float) -> np.ndarray:
    """STRtree box query. Returns candidate pack indices (int32)."""
    _QUERY_RADIUS = 100.0
    box = shapely.box(
        ego_x - _QUERY_RADIUS,
        ego_y - _QUERY_RADIUS,
        ego_x + _QUERY_RADIUS,
        ego_y + _QUERY_RADIUS,
    )
    query_indices = mp.lane_query_tree.query(box, predicate="intersects")
    if query_indices.size == 0:
        return np.array([], dtype=np.int32)
    # 1:1 mapping between query tree index and pack index
    return query_indices.astype(np.int32)


@numba.njit
def _min_sq_distances_numba(
    flat: np.ndarray,
    offsets: np.ndarray,
    candidates: np.ndarray,
    ego_x: float,
    ego_y: float,
) -> np.ndarray:
    """Compute min squared distance from (ego_x, ego_y) to each candidate lane's raw centerline."""
    n = len(candidates)
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        ci = candidates[i]
        start = offsets[ci]
        end = offsets[ci + 1]
        min_sq = np.inf
        for j in range(start, end):
            dx = flat[j, 0] - ego_x
            dy = flat[j, 1] - ego_y
            sq = dx * dx + dy * dy
            if sq < min_sq:
                min_sq = sq
        out[i] = min_sq
    return out


def _rank_lanes_by_distance(
    mp: MapPack,
    candidate_pack_idx: np.ndarray,
    ego_x: float,
    ego_y: float,
) -> Tuple[np.ndarray, int]:
    """Sort candidates by raw-center min-distance, return top LANE_NUM.

    Uses numba for bulk distance on all candidates, then polygon distance
    only when ties exist to provide exact tie-breaking that matches V1.
    """
    n = len(candidate_pack_idx)
    if n == 0:
        return np.array([], dtype=np.int32), 0

    min_sq = _min_sq_distances_numba(
        mp.raw_center_flat,
        mp.raw_center_offsets,
        candidate_pack_idx,
        ego_x,
        ego_y,
    )

    if n <= LANE_NUM:
        # All candidates selected — check for ties before computing polygon dists
        order = np.argsort(min_sq, kind="mergesort")
        sorted_sq = min_sq[order]
        has_ties = np.any(sorted_sq[1:] == sorted_sq[:-1])
        if has_ties:
            ego_point = shapely.points(ego_x, ego_y)
            poly_dists = shapely.distance(
                mp.lane_query_polygons[candidate_pack_idx],
                ego_point,
            ).astype(np.float64, copy=False)
            order = np.lexsort((candidate_pack_idx, poly_dists, min_sq))
        else:
            # No ties — pack_index tiebreaker suffices for determinism
            order = np.lexsort((candidate_pack_idx, min_sq))
        return candidate_pack_idx[order], n

    # Find threshold: the LANE_NUM-th smallest min_sq value
    threshold = np.partition(min_sq, LANE_NUM - 1)[LANE_NUM - 1]

    # Expand to include all candidates at or below threshold (captures ties)
    within_mask = min_sq <= threshold
    within_indices = np.where(within_mask)[0]
    expanded_packs = candidate_pack_idx[within_indices]
    expanded_min_sq = min_sq[within_indices]

    # Check for ties in the expanded set
    sorted_exp = np.sort(expanded_min_sq)
    has_ties = np.any(sorted_exp[1:] == sorted_exp[:-1])

    if has_ties:
        # Compute polygon distances only for this subset (~30 elements)
        ego_point = shapely.points(ego_x, ego_y)
        poly_dists = shapely.distance(
            mp.lane_query_polygons[expanded_packs],
            ego_point,
        ).astype(np.float64, copy=False)
        lex_order = np.lexsort((expanded_packs, poly_dists, expanded_min_sq))
    else:
        lex_order = np.lexsort((expanded_packs, expanded_min_sq))

    selected = expanded_packs[lex_order[:LANE_NUM]]
    return selected, LANE_NUM


def _assemble_lane_features(
    local_3d: np.ndarray,
    traffic_light: np.ndarray,
    lanes: np.ndarray,
    lanes_meta: np.ndarray,
    lane_count: int,
    N: int,
) -> None:
    """Direction computation, boundary flip, and feature assembly (vectorised).

    lanes: (N, P, 8) — positional features only
    lanes_meta: (N, 6) — [tl_green, tl_yellow, tl_red, tl_unknown, speed_limit, is_route]
    traffic_light: (N*3, P, 4) scratch — TL values per point (constant across points)
    """
    if lane_count == 0:
        return
    lc = lane_count
    center = local_3d[:lc]  # (lc, P, 2)
    left = local_3d[N : N + lc]  # (lc, P, 2)
    right = local_3d[2 * N : 2 * N + lc]  # (lc, P, 2)

    # Centerline + direction
    lanes[:lc, :, 0:2] = center
    lanes[:lc, :-1, 2:4] = center[:, 1:] - center[:, :-1]
    # lanes[:lc, -1, 2:4] stays zero

    # Vectorised boundary flip check
    poly_start = center[:, 0]  # (lc, 2)
    dl0 = left[:, 0] - poly_start
    dl1 = left[:, -1] - poly_start
    flip_l = (dl0[:, 0] * dl0[:, 0] + dl0[:, 1] * dl0[:, 1]) > (dl1[:, 0] * dl1[:, 0] + dl1[:, 1] * dl1[:, 1])
    if np.any(flip_l):
        left[flip_l] = left[flip_l, ::-1]

    dr0 = right[:, 0] - poly_start
    dr1 = right[:, -1] - poly_start
    flip_r = (dr0[:, 0] * dr0[:, 0] + dr0[:, 1] * dr0[:, 1]) > (dr1[:, 0] * dr1[:, 0] + dr1[:, 1] * dr1[:, 1])
    if np.any(flip_r):
        right[flip_r] = right[flip_r, ::-1]

    # Boundary offsets
    lanes[:lc, :, 4:6] = left - center
    lanes[:lc, :, 6:8] = right - center

    # Per-lane metadata: TL from first point (constant across points)
    lanes_meta[:lc, :4] = traffic_light[:lc, 0, :]


def _build_map_obs(
    mp: MapPack,
    ego_x: float,
    ego_y: float,
    inv_tf: np.ndarray,
    tl_states: np.ndarray,  # (N_tl,) int — TrafficLightStatusType values
    tl_connectors: np.ndarray,  # (N_tl,) int — lane_connector_id
    route_roadblock_ids: np.ndarray,  # (R,) int64
    scratch: _MapObsScratch,
) -> Dict[str, np.ndarray]:
    """Build map observation tensors from MapPack + raw TL arrays."""
    N = LANE_NUM
    P = mp.max_points

    # ── 1. Query + rank candidate lanes ───────────────────────────────────
    candidate_pack_idx = _query_candidate_lanes(mp, ego_x, ego_y)
    selected, lane_count = _rank_lanes_by_distance(mp, candidate_pack_idx, ego_x, ego_y)

    # ── Output arrays ─────────────────────────────────────────────────────
    lanes = np.zeros((N, P, 8), dtype=np.float32)  # positional only
    lanes_meta = np.zeros((N, 6), dtype=np.float32)  # [tl×4, speed_limit, is_route]

    if lane_count == 0:
        return {
            "lanes": lanes,
            "lanes_meta": lanes_meta,
            "n_lanes_valid": np.array([0], dtype=np.float32),
        }

    lc = lane_count

    # ── 2. Vectorised gather into scratch ──────────────────────────────────
    coords = scratch.global_coords
    coords[:lc] = mp.sampled_center[selected]
    coords[N : N + lc] = mp.sampled_left[selected]
    coords[2 * N : 2 * N + lc] = mp.sampled_right[selected]
    lanes_meta[:lc, 4] = mp.speed_limit_mps[selected]  # speed_limit
    sel_lane_ids = mp.lane_ids[selected]  # (lc,) int64
    sel_roadblock_ids = mp.roadblock_ids[selected]  # (lc,) int64

    # ── 3. Traffic light encoding ─────────────────────────────────────────
    tl = scratch.traffic_light
    tl[:lc] = 0
    tl[:lc, :, 3] = 1.0  # default unknown
    if tl_states is not None and len(tl_states) > 0:
        green_connectors: Set[int] = set()
        red_connectors: Set[int] = set()
        for tl_s, tl_c in zip(tl_states, tl_connectors):
            s = int(tl_s)
            c_int = int(tl_c)
            if s == _TL_GREEN:
                green_connectors.add(c_int)
            elif s == _TL_RED:
                red_connectors.add(c_int)
        for i in range(lc):
            lid = int(sel_lane_ids[i])
            if lid in green_connectors:
                tl[i, :] = [1, 0, 0, 0]
            elif lid in red_connectors:
                tl[i, :] = [0, 0, 1, 0]

    # ── 4. Batch SE2 transform to ego frame (pre-allocated matmul) ──────
    scratch.padded[:, :2] = coords.reshape(-1, 2)
    np.matmul(inv_tf, scratch.padded.T, out=scratch.tf_result)
    local_flat = scratch.local_coords.reshape(-1, 2)
    local_flat[:, 0] = scratch.tf_result[0]
    local_flat[:, 1] = scratch.tf_result[1]
    local_3d = scratch.local_coords
    # Zero inactive slots (stale data from previous call transforms to non-zero)
    if lc < N:
        local_3d[lc:N] = 0
        local_3d[N + lc : 2 * N] = 0
        local_3d[2 * N + lc :] = 0

    # ── 5. Assemble lane features ─────────────────────────────────────────
    _assemble_lane_features(local_3d, tl, lanes, lanes_meta, lc, N)

    # ── 6. Mark route lanes (is_route flag in lanes_meta[:, 5]) ───────────
    if len(sel_roadblock_ids) > 0 and len(route_roadblock_ids) > 0:
        selected_roadblock_set = set(int(r) for r in sel_roadblock_ids)
        pruned_route: List[int] = []
        route_start = False
        for rid in route_roadblock_ids:
            rid_int = int(rid)
            if rid_int in selected_roadblock_set:
                pruned_route.append(rid_int)
                route_start = True
            elif route_start:
                break
        pruned_set = set(pruned_route)
        for i in range(lc):
            if int(sel_roadblock_ids[i]) in pruned_set:
                lanes_meta[i, 5] = 1.0  # is_route

    return {
        "lanes": lanes,
        "lanes_meta": lanes_meta,
        "n_lanes_valid": np.array([lane_count], dtype=np.float32),
    }


# ═════════════════════════════════════════════════════════════════════════════
# Map name enum (same as V6)
# ═════════════════════════════════════════════════════════════════════════════

_MAP_FULLNAMES = {
    0: "sg-one-north",
    1: "us-ma-boston",
    2: "us-nv-las-vegas-strip",
    3: "us-pa-pittsburgh-hazelwood",
}


# ═════════════════════════════════════════════════════════════════════════════
# Env
# ═════════════════════════════════════════════════════════════════════════════


class LightweightSimEnv(gym.Env):
    """
    Fast gym environment using MapPack + pre-converted numpy scenarios.
    No map_api, no ObservationAdapter, no agent_past_process at runtime.
    """

    def __init__(
        self,
        prefix: str = "",
        n_scenarios: int = 0,
        local_cache_folder: str | None = None,
        map_pack_folder: str = "",
        max_n_substeps: int = 10,
        max_episode_steps: int = 150,
    ):
        super().__init__()
        from drivemlp.nuplan_env.scenario_sampler import FastScenarioSampler

        self._scenario_sampler = FastScenarioSampler(
            prefix=prefix,
            n_scenarios=n_scenarios,
            local_cache_folder=local_cache_folder,
        )
        self._map_pack_folder = map_pack_folder

        self.observation_space = OBS_SPACE
        # Compound action: (continuous_action, duration_idx) where duration_idx k → k+1 substeps
        self.action_space = gym.spaces.Tuple(
            (
                gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32),
                gym.spaces.Discrete(max_n_substeps),
            )
        )

        self._max_n_substeps = max_n_substeps
        self._max_episode_steps = max_episode_steps

        self._fdata = None
        self._map_pack: Optional[MapPack] = None
        self._ego = np.zeros(7, dtype=np.float64)
        self._ego_vy = 0.0
        self._ego_ay = 0.0
        self._expert_states: Optional[np.ndarray] = None
        self._dt_per_iter: Optional[np.ndarray] = None
        self._iteration = 0
        self._num_iterations = 0
        self._poses_buf = np.empty((max_n_substeps, 7), dtype=np.float64)
        self._corners_buf = np.empty((max_n_substeps * 4, 2), dtype=np.float64)
        # Pre-padded collision data (allocated per episode in reset)
        self._coll_states_all: Optional[np.ndarray] = None  # (num_iter, max_n, 5)
        self._coll_counts_all: Optional[np.ndarray] = None  # (num_iter,)
        self._route_roadblock_ids: np.ndarray = np.array([], dtype=np.int64)
        self._map_obs_scratch: Optional[_MapObsScratch] = None

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)

        fdata = self._scenario_sampler.sample(seed)
        self._fdata = fdata

        # Shared MapPack (cached per map name)
        map_name = _MAP_FULLNAMES[fdata.map_int]
        self._map_pack = get_map_pack(map_name, self._map_pack_folder)

        # Initial ego state
        es0 = fdata.ego_states[0]
        self._ego[0] = es0[0]  # x
        self._ego[1] = es0[1]  # y
        self._ego[2] = es0[2]  # heading
        self._ego[3] = es0[3]  # vx
        self._ego[4] = 0.0  # steering
        self._ego[5] = es0[5]  # accel_x
        self._ego[6] = 0.0  # angular_vel
        self._ego_vy = es0[4]  # vy from expert
        self._ego_ay = es0[6]  # ay from expert

        self._iteration = 0
        self._num_iterations = len(fdata.ego_states)
        self._coll_states_all = fdata.coll_states_padded
        self._coll_counts_all = fdata.coll_counts
        self._dt_per_iter = fdata.dt_per_iter
        self._expert_states = fdata.ego_states
        self._route_roadblock_ids = fdata.route_roadblock_ids

        # Use cached reset obs
        obs = {k: v.copy() for k, v in fdata.reset_obs.items()}
        # Strip first 4 hardcoded elements from ego_current_state (10→6)
        ego_cs = obs["ego_current_state"]
        if ego_cs.shape[0] > EGO_STATE_DIM:
            obs["ego_current_state"] = ego_cs[4:]
        # Add static clearance if cached obs lacks it (10→11)
        statics = obs["static_objects"]
        if statics.shape[-1] == STATIC_OBJECTS_STATE_DIM:
            sc = _compute_clearances(
                statics,
                _EGO_CORNERS,
                _EGO_CX,
                _EGO_HX,
                _EGO_HY,
                4,
                5,
            )
            new_static = np.empty((NUM_STATIC, STATIC_OBJECTS_STATE_DIM_OUT), dtype=np.float32)
            new_static[:, :STATIC_OBJECTS_STATE_DIM] = statics
            new_static[:, STATIC_OBJECTS_STATE_DIM] = sc
            obs["static_objects"] = new_static
        return obs, {}

    def step(self, action):
        continuous_action = np.asarray(action[0], dtype=np.float32)
        d = int(action[1]) + 1
        d_safe = max(1, min(d, self._num_iterations - 1 - self._iteration))
        start = self._iteration + 1  # first new iteration index

        # A1: batch physics
        _substeps_physics(self._ego, continuous_action, self._dt_per_iter, self._iteration, d_safe, self._poses_buf)

        # A3: batch off-road (one shapely call)
        _batch_ego_corners(self._poses_buf, d_safe, self._corners_buf)
        contained = shapely.contains_xy(
            self._map_pack.drivable_union,
            self._corners_buf[: d_safe * 4, 0],
            self._corners_buf[: d_safe * 4, 1],
        )
        off_roads = ~np.asarray(contained, dtype=bool).reshape(d_safe, 4).all(axis=1)

        # Collision check: single numba call on pre-padded data (no Python loop)
        first_coll = _batch_collision_numba(
            self._poses_buf,
            d_safe,
            self._coll_states_all[start : start + d_safe],
            self._coll_counts_all[start : start + d_safe],
        )

        # Stall check (vectorized)
        expert_vxs = self._expert_states[start : start + d_safe, 3]
        ego_vxs = self._poses_buf[:d_safe, 3]
        stalls = ((ego_vxs < 0.05 * expert_vxs) & (expert_vxs > 1.0)) | (
            (ego_vxs > 1.95 * expert_vxs) & (expert_vxs > 1.0)
        )

        # Find first physics-terminating substep (collision, off-road, stall)
        phys_stop = d_safe  # sentinel = no physics termination
        if first_coll >= 0:
            phys_stop = min(phys_stop, first_coll)
        if off_roads.any():
            phys_stop = min(phys_stop, int(np.argmax(off_roads)))
        if stalls.any():
            phys_stop = min(phys_stop, int(np.argmax(stalls)))

        # First substep that triggers iter/episode boundary
        iter_stop = d_safe
        iter_i = self._num_iterations - 2 - start  # substep where iteration limit hits
        if 0 <= iter_i < d_safe:
            iter_stop = min(iter_stop, iter_i)
        ep_i = self._max_episode_steps - start  # substep where episode limit hits
        if 0 <= ep_i < d_safe:
            iter_stop = min(iter_stop, ep_i)

        stop_idx = min(phys_stop, iter_stop)
        if stop_idx == d_safe:
            stop_idx = d_safe - 1  # no termination → last substep

        # Update ego and iteration
        self._ego[:] = self._poses_buf[stop_idx]
        self._ego_vy = 0.0
        self._ego_ay = 0.0
        self._iteration = start + stop_idx

        # Termination: physics events only; truncation: data/time limits
        terminated = phys_stop <= stop_idx
        truncated = (not terminated) and (
            self._iteration >= self._num_iterations - 2 or self._iteration >= self._max_episode_steps
        )

        # Reward: -1 on physics termination (collision/off_road/stall), else tracking reward
        if phys_stop <= stop_idx:
            reward = -1.0
        else:
            ex = self._expert_states[self._iteration]
            ex_old = self._expert_states[max(0, self._iteration - 10)]
            vx, vx_orig, vy_orig = self._ego[3], ex[3], ex[4]
            speed = abs(vx)
            speed_orig = np.sqrt(vx_orig**2 + vy_orig**2)
            speed_reward = np.exp(-abs(speed - speed_orig) * (1.0 / 4.0))
            x_orig, y_orig = ex[0], ex[1]
            x_old, y_old = ex_old[0], ex_old[1]
            tau_gt = np.sqrt((x_orig - x_old) ** 2 + (y_orig - y_old) ** 2)
            delta_pos = np.sqrt((self._ego[0] - x_orig) ** 2 + (self._ego[1] - y_orig) ** 2)
            reward = np.exp(-((1.0 / 3.0) * delta_pos) / max(tau_gt, 1.0)) * 0.7 + speed_reward * (1 - 0.7)

        obs = self._build_observation()
        return obs, reward, terminated, truncated, {}

    def _build_observation(self) -> Dict[str, np.ndarray]:
        ego = self._ego
        fdata = self._fdata
        mp = self._map_pack

        anchor = np.array([ego[0], ego[1], ego[2]], dtype=np.float64)
        inv_tf = _se2_inv_transform(anchor)

        vx = ego[3]
        vy = self._ego_vy
        ax = ego[5]
        ay = self._ego_ay
        steering = ego[4]
        yaw_rate = ego[6]
        ego_current_state = np.array(
            [vx, vy, ax, ay, steering, yaw_rate],
            dtype=np.float32,
        )

        # ── Agents + statics (inline, no agent_past_process) ──────────────
        agents_obs, statics_obs, n_agents, n_static = _build_agent_obs(
            fdata.pre_dynamic[self._iteration],
            fdata.pre_dynamic_types_int[self._iteration],
            fdata.pre_static[self._iteration],
            fdata.pre_static_types_int[self._iteration],
            anchor,
        )

        # ── Map (from MapPack, no map_api) ────────────────────────────────
        # Get raw TL arrays for current iteration
        tl_s, tl_c = fdata.tl_states_per_iter[self._iteration], fdata.tl_connectors_per_iter[self._iteration]

        if self._map_obs_scratch is None:
            self._map_obs_scratch = _MapObsScratch(mp.max_points)
        map_obs = _build_map_obs(
            mp,
            ego[0],
            ego[1],
            inv_tf,
            tl_s,
            tl_c,
            self._route_roadblock_ids,
            self._map_obs_scratch,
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

    def close(self):
        pass


# ═════════════════════════════════════════════════════════════════════════════
# Fixed-duration wrapper
# ═════════════════════════════════════════════════════════════════════════════


class FixedDurationWrapper(gym.Wrapper):
    """Wraps LightweightSimEnv with a fixed number of substeps d.

    Simplifies the action space to Box(-1,1,(2,)) and internally calls the
    underlying variable env with (action, d-1) so that d substeps are run.
    """

    def __init__(self, env: LightweightSimEnv, d: int):
        super().__init__(env)
        if not (1 <= d <= env._max_n_substeps):
            raise ValueError(f"d={d} must be in [1, {env._max_n_substeps}]")
        self._d = d
        self._duration_idx = d - 1  # Discrete(k) → k+1 substeps
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)

    def step(self, action: np.ndarray):
        return self.env.step((action, self._duration_idx))
