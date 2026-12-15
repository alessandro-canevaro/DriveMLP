"""
Compile-friendly PPO encoder stack for DriveMLP.

Obs dimensions are sourced directly from the env constants.
The inner FastMLPEncoder.forward is free of graph breaks (no isinstance, no
ndim checks, no conditional dtype casts) so torch.compile with reduce-overhead
works on Volta/Turing/Ampere hardware (sm >= 7.0).

Usage in train_ray.py
---------------------
    from drivemlp.model.encoder import FastCustomPPOCatalog
    ...
    .rl_module(rl_module_spec=RLModuleSpec(catalog_class=FastCustomPPOCatalog, ...))
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Callable, Dict

import torch
import torch.nn as nn
from ray.rllib.algorithms.ppo.ppo_catalog import PPOCatalog
from ray.rllib.core.columns import Columns
from ray.rllib.core.models.base import ENCODER_OUT, ActorCriticEncoder, Encoder
from ray.rllib.core.models.configs import (
    ActorCriticEncoderConfig,
    ModelConfig,
    _framework_implemented,
)
from ray.rllib.core.models.torch.base import TorchModel
from ray.rllib.utils.annotations import ExperimentalAPI

# ── Reuse stateless building blocks from the base model ──────────────────────
from drivemlp.model.layers import MLP, PointEncoder, SetEncoder
from drivemlp.nuplan_env.constants import (
    AGENTS_STATE_DIM,
    AGENTS_STATE_DIM_WITH_CLEARANCE,
    EGO_STATE_DIM,
    EGO_STATE_HISTORY_LEN,
    LANE_STATE_DIM,
    ROUTE_STATE_DIM,
    STATIC_OBJECTS_STATE_DIM,
)

# ═══════════════════════════════════════════════════════════════════════════
# FastMLPEncoder — same architecture as MLPEncoder, compile-friendly forward
# ═══════════════════════════════════════════════════════════════════════════


class FastMLPEncoder(nn.Module):
    """
    Drop-in replacement for MLPEncoder.

    Constructor takes explicit dimension args with env-constant defaults so
    there is no dependency on args_rl.json.  forward() accepts the same raw
    observation dict as the original MLPEncoder (bool speed-limit fields,
    (B, N, 1, D) agents with time dim) — all preprocessing is handled
    internally with unconditional ops that don't cause graph breaks.
    """

    def __init__(
        self,
        # Input feature dimensions — default to env constants
        ego_in_dim: int = EGO_STATE_DIM * EGO_STATE_HISTORY_LEN,
        lane_in_dim: int = LANE_STATE_DIM,
        route_in_dim: int = ROUTE_STATE_DIM,
        agent_in_dim: int = AGENTS_STATE_DIM_WITH_CLEARANCE,
        static_in_dim: int = STATIC_OBJECTS_STATE_DIM,
        # Network hyper-parameters
        latent_dim: int = 1024,
        hidden_dim: int = 256,
        point_hidden: int = 128,
        set_hidden: int = 256,
        activation: Callable = nn.SiLU,
        pooling: str = "mean",
        use_layernorm: bool = True,
        param_depth: int = 3,
    ):
        super().__init__()
        act = activation

        self.ego_mlp = MLP(
            ego_in_dim, hidden_dim, hidden_dim=hidden_dim, depth=max(2, param_depth), act=act, use_ln=use_layernorm
        )

        self.lane_point_enc = PointEncoder(
            point_in_dim=lane_in_dim,
            per_point_hidden=point_hidden,
            lane_embed_dim=set_hidden,
            depth=2,
            act=act,
            use_ln=use_layernorm,
            pooling=pooling,
        )
        lanes_elem_in = set_hidden + 2  # + has_speed_limit + speed_limit
        self.lanes_set_enc = SetEncoder(
            elem_in_dim=lanes_elem_in,
            elem_embed_dim=set_hidden,
            post_embed_dim=set_hidden,
            elem_depth=param_depth,
            post_depth=param_depth,
            act=act,
            pooling=pooling,
            use_ln=use_layernorm,
        )

        self.route_point_enc = PointEncoder(
            point_in_dim=route_in_dim,
            per_point_hidden=point_hidden,
            lane_embed_dim=set_hidden,
            depth=2,
            act=act,
            use_ln=use_layernorm,
            pooling=pooling,
        )
        self.route_set_enc = SetEncoder(
            elem_in_dim=lanes_elem_in,
            elem_embed_dim=set_hidden,
            post_embed_dim=set_hidden,
            elem_depth=param_depth,
            post_depth=param_depth,
            act=act,
            pooling=pooling,
            use_ln=use_layernorm,
        )

        self.agents_set_enc = SetEncoder(
            elem_in_dim=agent_in_dim,
            elem_embed_dim=set_hidden,
            post_embed_dim=set_hidden,
            elem_depth=param_depth,
            post_depth=param_depth,
            act=act,
            pooling=pooling,
            use_ln=use_layernorm,
        )

        self.static_set_enc = SetEncoder(
            elem_in_dim=static_in_dim,
            elem_embed_dim=set_hidden,
            post_embed_dim=set_hidden // 2,
            elem_depth=param_depth,
            post_depth=param_depth,
            act=act,
            pooling=pooling,
            use_ln=use_layernorm,
        )

        combined_dim = hidden_dim + set_hidden + set_hidden + set_hidden + (set_hidden // 2)
        self.final_mlp = MLP(
            combined_dim, latent_dim, hidden_dim=hidden_dim, depth=max(2, param_depth), act=act, use_ln=use_layernorm
        )

    def forward(self, obs: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Accepts the raw observation dict (after RLlib's NumpyToTensor conversion):
          - lanes_has_speed_limit / route_lanes_has_speed_limit may be bool
          - neighbor_agents_past may be (B, N, 1, D) with time dim
        """
        B = obs["ego_current_state"].shape[0]

        lanes = obs["lanes"]
        route = obs["route_lanes"]
        # Squeeze time dim: (B, N, 1, D) → (B, N, D) or keep (B, N, D) as-is
        agents = obs["neighbor_agents_past"].view(B, -1, obs["neighbor_agents_past"].shape[-1])
        static = obs["static_objects"]

        # Bool → float for speed-limit masks (no-op if already float)
        lanes_has_sl = obs["lanes_has_speed_limit"].float().view(B, -1, 1)
        route_has_sl = obs["route_lanes_has_speed_limit"].float().view(B, -1, 1)
        lanes_sl = obs["lanes_speed_limit"].view(B, -1, 1)
        route_sl = obs["route_lanes_speed_limit"].view(B, -1, 1)

        # ── validity masks (all independent, done in default stream) ──────
        lanes_mask = torch.any(torch.any(lanes.abs() > 1e-6, dim=3), dim=2).float()
        route_mask = torch.any(torch.any(route.abs() > 1e-6, dim=3), dim=2).float()
        agents_mask = torch.any(agents.abs() > 1e-6, dim=-1).float()
        static_mask = torch.any(static.abs() > 1e-6, dim=-1).float()

        ego_emb = self.ego_mlp(obs["ego_current_state"])
        lane_feats = self.lane_point_enc(lanes)
        lanes_cat = torch.cat([lane_feats, lanes_has_sl, lanes_sl], dim=-1)
        lanes_emb = self.lanes_set_enc(lanes_cat, mask=lanes_mask)
        route_feats = self.route_point_enc(route)
        route_cat = torch.cat([route_feats, route_has_sl, route_sl], dim=-1)
        route_emb = self.route_set_enc(route_cat, mask=route_mask)
        agents_emb = self.agents_set_enc(agents, mask=agents_mask)
        static_emb = self.static_set_enc(static, mask=static_mask)

        return self.final_mlp(torch.cat([ego_emb, lanes_emb, route_emb, agents_emb, static_emb], dim=-1))


# ═══════════════════════════════════════════════════════════════════════════
# RLlib wrapper — dtype/shape fixups outside the compiled module
# ═══════════════════════════════════════════════════════════════════════════


class FastTorchMLPEncoder(TorchModel, Encoder):
    """
    RLlib encoder wrapper around FastMLPEncoder.

    FastMLPEncoder.forward() now handles all preprocessing internally
    (bool→float, time-dim squeeze) so this wrapper only adds nan_to_num.
    """

    def __init__(self, config) -> None:
        TorchModel.__init__(self, config)
        Encoder.__init__(self, config)
        self.enc = FastMLPEncoder()

    def _forward(self, inputs: dict, **kwargs) -> dict:
        obs = inputs[Columns.OBS]
        latent = self.enc(obs)
        # No .any() — unconditional nan_to_num avoids CPU-GPU sync.
        latent = torch.nan_to_num(latent, nan=0.0)
        return {ENCODER_OUT: latent}


# ═══════════════════════════════════════════════════════════════════════════
# Catalog plumbing
# ═══════════════════════════════════════════════════════════════════════════


@ExperimentalAPI
@dataclass
class FastEncoderConfig(ModelConfig):
    """ModelConfig for FastTorchMLPEncoder. No file paths — all dims are hardcoded."""

    @_framework_implemented(tf2=False, torch=True)
    def build(self, framework: str = "torch"):
        if framework == "torch":
            return FastTorchMLPEncoder(
                self,
            )

    @property
    def output_dims(self):
        return (1024,)


class FastCustomTorchActorCriticEncoder(TorchModel, ActorCriticEncoder):
    framework = "torch"

    def __init__(self, config: ActorCriticEncoderConfig) -> None:
        TorchModel.__init__(self, config)
        Encoder.__init__(self, config)

        if config.shared:
            raise ValueError("FastCustomTorchActorCriticEncoder does not support shared encoders.")
        self.actor_encoder = config.base_encoder_config.build(framework=self.framework)
        self.critic_encoder = None
        if not config.inference_only:
            self.critic_encoder = config.base_encoder_config.build(framework=self.framework)


class FastCustomPPOCatalog(PPOCatalog):
    def _determine_components_hook(self):
        self._encoder_config = FastEncoderConfig(
            input_dims=self.observation_space.shape,
        )
        self._action_dist_class_fn = functools.partial(
            self._get_dist_cls_from_action_space,
            action_space=self.action_space,
        )
        self.latent_dims = self._encoder_config.output_dims

    def build_actor_critic_encoder(self, framework):
        if framework == "torch":
            return FastCustomTorchActorCriticEncoder(self.actor_critic_encoder_config)
