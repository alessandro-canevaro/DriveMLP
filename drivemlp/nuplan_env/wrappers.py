"""
SimToModelWrapper — Gym observation wrapper that converts the compact
simulation observation format into the model-facing format expected by
FastMLPEncoder.

Transformations:
  - ego_current_state (6,) → (10,): prepends [0, 0, 1, 0]
  - neighbor_agents_past (N, D) → (N, 1, D): adds back time dim
  - lanes (30, 20, 8) + lanes_meta (30, 6) → lanes (30, 20, 12),
    route_lanes (25, 20, 12), speed_limit fields
  - Strips count keys (n_lanes_valid, n_agents_valid, n_static_valid)
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np

from drivemlp.nuplan_env.constants import (
    AGENTS_STATE_DIM_WITH_CLEARANCE,
    EGO_STATE_HISTORY_LEN,
    LANE_NUM,
    NUM_AGENTS,
    NUM_STATIC,
    ROUTE_NUM,
    STATIC_OBJECTS_STATE_DIM,
    TIME_LEN,
)
from drivemlp.nuplan_env.constants import (
    EGO_STATE_DIM as LEGACY_EGO_STATE_DIM,
)

# Hardcoded ego prefix that was removed in V2
_EGO_PREFIX = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)


class SimToModelWrapper(gym.ObservationWrapper):
    """Converts V2 compact obs to out format for FastMLPEncoder compatibility."""

    def __init__(self, env: gym.Env):
        super().__init__(env)

        P = env.observation_space["lanes"].shape[1]  # 20

        self.observation_space = gym.spaces.Dict(
            {
                "ego_current_state": gym.spaces.Box(
                    -np.inf,
                    np.inf,
                    (LEGACY_EGO_STATE_DIM * EGO_STATE_HISTORY_LEN,),
                    dtype=np.float32,
                ),
                "lanes": gym.spaces.Box(
                    -np.inf,
                    np.inf,
                    (LANE_NUM, P, 12),
                    dtype=np.float32,
                ),
                "lanes_has_speed_limit": gym.spaces.Box(
                    0,
                    1,
                    (LANE_NUM, 1),
                    dtype=np.bool_,
                ),
                "lanes_speed_limit": gym.spaces.Box(
                    -np.inf,
                    np.inf,
                    (LANE_NUM, 1),
                    dtype=np.float32,
                ),
                "route_lanes": gym.spaces.Box(
                    -np.inf,
                    np.inf,
                    (ROUTE_NUM, P, 12),
                    dtype=np.float32,
                ),
                "route_lanes_has_speed_limit": gym.spaces.Box(
                    0,
                    1,
                    (ROUTE_NUM, 1),
                    dtype=np.bool_,
                ),
                "route_lanes_speed_limit": gym.spaces.Box(
                    -np.inf,
                    np.inf,
                    (ROUTE_NUM, 1),
                    dtype=np.float32,
                ),
                "neighbor_agents_past": gym.spaces.Box(
                    -np.inf,
                    np.inf,
                    (NUM_AGENTS, TIME_LEN, AGENTS_STATE_DIM_WITH_CLEARANCE),
                    dtype=np.float32,
                ),
                "static_objects": gym.spaces.Box(
                    -np.inf,
                    np.inf,
                    (NUM_STATIC, STATIC_OBJECTS_STATE_DIM),
                    dtype=np.float32,
                ),
            }
        )

        # Pre-cache P for observation()
        self._P = P

    def observation(self, obs: dict) -> dict:
        P = self._P
        out = {}

        # Ego: prepend [0, 0, 1, 0]
        out["ego_current_state"] = np.concatenate([_EGO_PREFIX, obs["ego_current_state"]])

        # Static objects: drop clearance column — checkpoint trained without static clearance
        out["static_objects"] = obs["static_objects"][:, :STATIC_OBJECTS_STATE_DIM]

        # Agents: add back time dim (N, D) → (N, 1, D)
        out["neighbor_agents_past"] = obs["neighbor_agents_past"][:, np.newaxis, :]

        # Reconstruct full lanes (30, 20, 12) from positional (30,20,8) + meta (30,6)
        lanes_pos = obs["lanes"]  # (30, 20, 8)
        lanes_meta = obs["lanes_meta"]  # (30, 6) [tl×4, speed_limit, is_route]
        N = lanes_pos.shape[0]

        lanes_full = np.zeros((N, P, 12), dtype=np.float32)
        lanes_full[:, :, :8] = lanes_pos
        lanes_full[:, :, 8:12] = lanes_meta[:, np.newaxis, :4]
        out["lanes"] = lanes_full

        # Speed limit
        sl = lanes_meta[:, 4:5]  # (30, 1)
        out["lanes_has_speed_limit"] = (sl != 0.0).astype(np.bool_)
        out["lanes_speed_limit"] = sl

        # Route lanes: extract subset where is_route == 1
        is_route = lanes_meta[:, 5]  # (30,)
        route_idx = np.where(is_route > 0.5)[0]
        route_lanes = np.zeros((ROUTE_NUM, P, 12), dtype=np.float32)
        route_sl = np.zeros((ROUTE_NUM, 1), dtype=np.float32)
        for loc, i in enumerate(route_idx[:ROUTE_NUM]):
            route_lanes[loc] = lanes_full[i]
            route_sl[loc] = sl[i]
        out["route_lanes"] = route_lanes
        out["route_lanes_has_speed_limit"] = (route_sl != 0.0).astype(np.bool_)
        out["route_lanes_speed_limit"] = route_sl

        return out
