# Adapted from Diffusion-Planner (https://github.com/ZhengYinan-AIR/Diffusion-Planner)
# Copyright 2025 Yinan Zheng, Ruiming Liang, Kexin ZHENG, Jinliang Zheng, Liyuan Mao, 
# Jianxiong Li, Weihao Gu, Rui Ai, Shengbo Eben Li, Xianyuan Zhan and Jingjing Liu
# Licensed under the CC BY 4.0 License (see LICENSE).

import json

from mmengine import fileio


def openjson(path):
    value = fileio.get_text(path)
    dict = json.loads(value)
    return dict
