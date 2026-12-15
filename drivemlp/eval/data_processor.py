# Adapted from Diffusion-Planner (https://github.com/ZhengYinan-AIR/Diffusion-Planner)
# Copyright 2025 Yinan Zheng, Ruiming Liang, Kexin ZHENG, Jinliang Zheng, Liyuan Mao, 
# Jianxiong Li, Weihao Gu, Rui Ai, Shengbo Eben Li, Xianyuan Zhan and Jingjing Liu
# Licensed under the CC BY 4.0 License (see LICENSE).

import numpy as np
from nuplan.common.actor_state.state_representation import Point2D

from drivemlp.eval.agent_process import (
    agent_past_process,
    sampled_static_objects_to_array_list,
    sampled_tracked_objects_to_array_list,
)
from drivemlp.eval.map_process import get_neighbor_vector_set_map, map_process
from drivemlp.eval.obs_utils import convert_to_model_inputs
from drivemlp.eval.roadblock_utils import route_roadblock_correction
from drivemlp.nuplan_env.constants import (
    AGENT_LENGTH_IDX,
    AGENT_WIDTH_IDX,
    AGENTS_STATE_DIM,
    AGENTS_STATE_DIM_WITH_CLEARANCE,
    EGO_CORNERS,
    EGO_CX,
    EGO_HX,
    EGO_HY,
    NUM_AGENTS,
    TIME_LEN,
)
from drivemlp.nuplan_env.sim import _compute_clearances


class DataProcessor(object):
    def __init__(self, config):
        self.past_time_horizon = 0  # [seconds]
        self.num_past_poses = 10 * self.past_time_horizon
        self.future_time_horizon = 0  # [seconds]
        self.num_future_poses = 10 * self.future_time_horizon

        self.num_agents = config.agent_num
        self.num_static = config.static_objects_num
        self.max_ped_bike = 10  # Limit the number of pedestrians and bicycles in the agent.
        self._radius = 100  # [m] query radius scope relative to the current pose.

        self._map_features = [
            "LANE",
            "LEFT_BOUNDARY",
            "RIGHT_BOUNDARY",
            "ROUTE_LANES",
        ]  # name of map features to be extracted.
        self._max_elements = {
            "LANE": config.lane_num,
            "LEFT_BOUNDARY": config.lane_num,
            "RIGHT_BOUNDARY": config.lane_num,
            "ROUTE_LANES": config.route_num,
        }  # maximum number of elements to extract per feature layer.
        self._max_points = {
            "LANE": config.lane_len,
            "LEFT_BOUNDARY": config.lane_len,
            "RIGHT_BOUNDARY": config.lane_len,
            "ROUTE_LANES": config.route_len,
        }  # maximum number of points per feature to extract per feature layer.

    def observation_adapter(self, history_buffer, traffic_light_data, map_api, route_roadblock_ids, device="cpu"):
        ego_agent_past = None
        ego_state = history_buffer.current_state[0]
        ego_coords = Point2D(ego_state.rear_axle.x, ego_state.rear_axle.y)
        anchor_ego_state = np.array(
            [ego_state.rear_axle.x, ego_state.rear_axle.y, ego_state.rear_axle.heading], dtype=np.float64
        )

        vx = ego_state.dynamic_car_state.rear_axle_velocity_2d.x
        vy = ego_state.dynamic_car_state.rear_axle_velocity_2d.y
        ax = ego_state.dynamic_car_state.rear_axle_acceleration_2d.x
        ay = ego_state.dynamic_car_state.rear_axle_acceleration_2d.y
        steering_angle = ego_state.tire_steering_angle
        yaw_rate = ego_state.dynamic_car_state.angular_velocity
        ego_current_state = np.array([0.0, 0.0, 1.0, 0.0, vx, vy, ax, ay, steering_angle, yaw_rate], dtype=np.float32)

        observation_buffer = history_buffer.observation_buffer
        neighbor_agents_past, neighbor_agents_types = sampled_tracked_objects_to_array_list(observation_buffer)
        static_objects, static_objects_types = sampled_static_objects_to_array_list(observation_buffer[-1])
        _, neighbor_agents_past, _, static_objects = agent_past_process(
            ego_agent_past,
            neighbor_agents_past,
            neighbor_agents_types,
            self.num_agents,
            static_objects,
            static_objects_types,
            self.num_static,
            self.max_ped_bike,
            anchor_ego_state,
        )

        route_roadblock_ids = route_roadblock_correction(ego_state, map_api, route_roadblock_ids)
        coords, traffic_light_data, speed_limit, lane_route = get_neighbor_vector_set_map(
            map_api, self._map_features, ego_coords, self._radius, traffic_light_data
        )
        vector_map = map_process(
            route_roadblock_ids,
            anchor_ego_state,
            coords,
            traffic_light_data,
            speed_limit,
            lane_route,
            self._map_features,
            self._max_elements,
            self._max_points,
        )

        data = {
            "neighbor_agents_past": neighbor_agents_past[:, -(self.num_past_poses + 1) :],
            "ego_current_state": ego_current_state,
            "static_objects": static_objects,
        }
        data.update(vector_map)
        data = convert_to_model_inputs(data, device)

        # Convert to numpy and append agent clearances
        for k, v in data.items():
            data[k] = v.squeeze(0).numpy()

        agents = data["neighbor_agents_past"]  # (NUM_AGENTS, 1, 11)
        clearance = _compute_clearances(
            agents[:, 0, :],
            EGO_CORNERS,
            EGO_CX,
            EGO_HX,
            EGO_HY,
            AGENT_WIDTH_IDX,
            AGENT_LENGTH_IDX,
        )
        out = np.empty((NUM_AGENTS, TIME_LEN, AGENTS_STATE_DIM_WITH_CLEARANCE), dtype=np.float32)
        out[:, :, :AGENTS_STATE_DIM] = agents
        out[:, 0, AGENTS_STATE_DIM] = clearance
        data["neighbor_agents_past"] = out

        return data
