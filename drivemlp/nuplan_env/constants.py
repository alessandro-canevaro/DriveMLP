"""
Shared observation-space and vehicle constants for DriveMLP.

These constants define the model's input contract. They are imported by
the encoder, the training environment wrapper, and the evaluation planner.
"""

import gymnasium as gym
import numpy as np

# ── Vehicle (Pacifica) ──────────────────────────────────────────────────────
WHEEL_BASE = 3.089
FRONT_LENGTH = 4.049
REAR_LENGTH = 1.127
VEHICLE_LENGTH = FRONT_LENGTH + REAR_LENGTH  # 5.176
VEHICLE_WIDTH = 1.1485 * 2.0  # 2.297
HALF_LENGTH = VEHICLE_LENGTH / 2.0
HALF_WIDTH = VEHICLE_WIDTH / 2.0
REAR_AXLE_TO_CENTER = HALF_LENGTH - REAR_LENGTH  # 1.461

# ── Action scaling ──────────────────────────────────────────────────────────
SCALE_MAX_ACCEL = 2.4
SCALE_MAX_DECEL = 3.2
SCALE_MAX_STEER = 0.83775804096

# ── Observation dimensions (model-facing format) ───────────────────
TIME_LEN = 1
LANE_NUM = 30
LANE_LEN = 20
LANE_STATE_DIM = 12
ROUTE_NUM = 25
ROUTE_LEN = 20
ROUTE_STATE_DIM = 12
NUM_AGENTS = 22
AGENTS_STATE_DIM = 11
AGENTS_STATE_DIM_WITH_CLEARANCE = 12
NUM_STATIC = 5
MAX_PED_BIKE = 10
STATIC_OBJECTS_STATE_DIM = 10
EGO_STATE_DIM = 10
EGO_STATE_HISTORY_LEN = 1

# ── Ego bounding-box in ego frame (for clearance computation) ───────────────
EGO_CX = REAR_AXLE_TO_CENTER  # 1.461
EGO_HX = HALF_LENGTH  # 2.588
EGO_HY = HALF_WIDTH  # 1.1485
EGO_CORNERS = np.array(
    [
        [EGO_CX + HALF_LENGTH, HALF_WIDTH],
        [EGO_CX + HALF_LENGTH, -HALF_WIDTH],
        [EGO_CX - HALF_LENGTH, -HALF_WIDTH],
        [EGO_CX - HALF_LENGTH, HALF_WIDTH],
    ],
    dtype=np.float64,
)

# Agent feature column indices for clearance: width=6, length=7
AGENT_WIDTH_IDX = 6
AGENT_LENGTH_IDX = 7

# ── Observation space (model-facing, with agent clearance, no static clearance)
OBS_SPACE = gym.spaces.Dict(
    {
        "ego_current_state": gym.spaces.Box(
            -np.inf, np.inf, (EGO_STATE_DIM * EGO_STATE_HISTORY_LEN,), dtype=np.float32
        ),
        "lanes": gym.spaces.Box(-np.inf, np.inf, (LANE_NUM, LANE_LEN, LANE_STATE_DIM), dtype=np.float32),
        "lanes_has_speed_limit": gym.spaces.Box(0, 1, (LANE_NUM, 1), dtype=np.bool_),
        "lanes_speed_limit": gym.spaces.Box(-np.inf, np.inf, (LANE_NUM, 1), dtype=np.float32),
        "neighbor_agents_past": gym.spaces.Box(
            -np.inf, np.inf, (NUM_AGENTS, TIME_LEN, AGENTS_STATE_DIM_WITH_CLEARANCE), dtype=np.float32
        ),
        "route_lanes": gym.spaces.Box(-np.inf, np.inf, (ROUTE_NUM, ROUTE_LEN, ROUTE_STATE_DIM), dtype=np.float32),
        "route_lanes_has_speed_limit": gym.spaces.Box(0, 1, (ROUTE_NUM, 1), dtype=np.bool_),
        "route_lanes_speed_limit": gym.spaces.Box(-np.inf, np.inf, (ROUTE_NUM, 1), dtype=np.float32),
        "static_objects": gym.spaces.Box(-np.inf, np.inf, (NUM_STATIC, STATIC_OBJECTS_STATE_DIM), dtype=np.float32),
    }
)
