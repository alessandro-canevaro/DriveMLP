# Adapted from Diffusion-Planner (https://github.com/ZhengYinan-AIR/Diffusion-Planner)
# Copyright 2025 Yinan Zheng, Ruiming Liang, Kexin ZHENG, Jinliang Zheng, Liyuan Mao, 
# Jianxiong Li, Weihao Gu, Rui Ai, Shengbo Eben Li, Xianyuan Zhan and Jingjing Liu
# Licensed under the CC BY 4.0 License (see LICENSE).

import os
from typing import Type

from nuplan.planning.simulation.observation.observation_type import DetectionsTracks, Observation
from nuplan.planning.simulation.planner.abstract_planner import (
    AbstractPlanner,
    PlannerInitialization,
    PlannerInput,
)
from nuplan.planning.simulation.trajectory.abstract_trajectory import AbstractTrajectory
from ray.rllib.connectors.env_to_module import EnvToModulePipeline
from ray.rllib.connectors.module_to_env import ModuleToEnvPipeline
from ray.rllib.core import (
    COMPONENT_ENV_RUNNER,
    COMPONENT_ENV_TO_MODULE_CONNECTOR,
    COMPONENT_LEARNER,
    COMPONENT_LEARNER_GROUP,
    COMPONENT_MODULE_TO_ENV_CONNECTOR,
    COMPONENT_RL_MODULE,
    DEFAULT_MODULE_ID,
)
from ray.rllib.core.columns import Columns
from ray.rllib.core.rl_module import RLModule
from ray.rllib.env.single_agent_episode import SingleAgentEpisode

from drivemlp.eval.config import Config
from drivemlp.eval.data_processor import DataProcessor
from drivemlp.eval.trajectory_builder import ActionTrajectoryBuilder
from drivemlp.nuplan_env.constants import OBS_SPACE


class DriveMLPPlanner(AbstractPlanner):
    def __init__(
        self,
        config: Config,
        ckpt_path: str,
        device: str = "cpu",
    ):
        self._ckpt_path = ckpt_path
        self._device = device
        self._trajectory_builder = ActionTrajectoryBuilder()
        self.data_processor = DataProcessor(config)

    def name(self) -> str:
        return "drivemlp_planner"

    def observation_type(self) -> Type[Observation]:
        return DetectionsTracks

    def initialize(self, initialization: PlannerInitialization) -> None:
        self._map_api = initialization.map_api
        self._route_roadblock_ids = initialization.route_roadblock_ids
        self._initialization = initialization

        self.obs_space = OBS_SPACE

        rl_path = os.path.join(
            self._ckpt_path,
            COMPONENT_LEARNER_GROUP,
            COMPONENT_LEARNER,
            COMPONENT_RL_MODULE,
            DEFAULT_MODULE_ID,
        )
        self.rl_module = RLModule.from_checkpoint(rl_path)

        self.env_to_module = EnvToModulePipeline.from_checkpoint(
            os.path.join(self._ckpt_path, COMPONENT_ENV_RUNNER, COMPONENT_ENV_TO_MODULE_CONNECTOR)
        )
        self.module_to_env = ModuleToEnvPipeline.from_checkpoint(
            os.path.join(self._ckpt_path, COMPONENT_ENV_RUNNER, COMPONENT_MODULE_TO_ENV_CONNECTOR)
        )

    def extract_obs(self, current_input: PlannerInput) -> dict:
        return self.data_processor.observation_adapter(
            current_input.history,
            list(current_input.traffic_light_data),
            self._initialization.map_api,
            self._initialization.route_roadblock_ids,
        )

    def compute_planner_trajectory(self, current_input: PlannerInput) -> AbstractTrajectory:
        raw_inputs = self.extract_obs(current_input)

        episode = SingleAgentEpisode(observations=[raw_inputs])
        shared_data = {}
        input_dict = self.env_to_module(
            episodes=[episode],
            rl_module=self.rl_module,
            explore=False,
            shared_data=shared_data,
        )
        rl_module_out = self.rl_module.forward_inference(input_dict)
        to_env = self.module_to_env(
            batch=rl_module_out,
            episodes=[episode],
            rl_module=self.rl_module,
            explore=False,
            shared_data=shared_data,
        )
        action = to_env.pop(Columns.ACTIONS_FOR_ENV)[0]

        ego_state, _ = current_input.history.current_state
        return self._trajectory_builder.build_trajectory(action, ego_state, {})
