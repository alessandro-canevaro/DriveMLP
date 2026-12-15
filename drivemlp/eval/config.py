# Adapted from Diffusion-Planner (https://github.com/ZhengYinan-AIR/Diffusion-Planner)
# Copyright 2025 Yinan Zheng, Ruiming Liang, Kexin ZHENG, Jinliang Zheng, Liyuan Mao, 
# Jianxiong Li, Weihao Gu, Rui Ai, Shengbo Eben Li, Xianyuan Zhan and Jingjing Liu
# Licensed under the CC BY 4.0 License (see LICENSE).

import json

import torch

from drivemlp.eval.normalizer import ObservationNormalizer, StateNormalizer


class Config:
    def __init__(self, args_file, guidance_fn):
        with open(args_file, "r") as f:
            args_dict = json.load(f)

        for key, value in args_dict.items():
            setattr(self, key, value)
        self.state_normalizer = StateNormalizer(self.state_normalizer["mean"], self.state_normalizer["std"])
        self.observation_normalizer = ObservationNormalizer(
            {
                k: {"mean": torch.as_tensor(v["mean"]), "std": torch.as_tensor(v["std"])}
                for k, v in self.observation_normalizer.items()
            }
        )

        self.guidance_fn = guidance_fn
