import math
from typing import Callable, Optional

import torch
import torch.nn as nn


# -------------------------
# Utilities: MLP block
# -------------------------
class MLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden_dim=None, depth=2, act=nn.SiLU, use_ln=False):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = out_dim
        layers = []
        dims = [in_dim] + [hidden_dim] * (depth - 1) + [out_dim]
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(act())
                if use_ln:
                    layers.append(nn.LayerNorm(dims[i + 1]))
        self.net = nn.Sequential(*layers)
        self.use_ln = use_ln
        self.final_dim = out_dim

        # init
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))
                if m.bias is not None:
                    fan_in, _ = nn.init._calculate_fan_in_and_fan_out(m.weight)
                    bound = 1 / math.sqrt(fan_in)
                    nn.init.uniform_(m.bias, -bound, bound)

    def forward(self, x):
        return self.net(x)


class SetEncoder(nn.Module):
    def __init__(
        self,
        elem_in_dim: int,
        elem_embed_dim: int,
        post_embed_dim: int,
        elem_depth: int = 2,
        post_depth: int = 2,
        act: Callable = nn.SiLU,
        pooling: str = "mean",
        use_ln: bool = True,
    ):
        super().__init__()
        assert pooling in ("mean", "sum", "max")
        self.pooling = pooling
        self.use_ln = use_ln
        self.elem_mlp = MLP(
            elem_in_dim, elem_embed_dim, hidden_dim=elem_embed_dim, depth=elem_depth, act=act, use_ln=use_ln
        )
        self.post_mlp = MLP(
            elem_embed_dim, post_embed_dim, hidden_dim=post_embed_dim, depth=post_depth, act=act, use_ln=use_ln
        )

    def forward(self, x, mask: Optional[torch.Tensor] = None):
        # x: (B, N, D)
        B, N, D = x.shape
        x_flat = x.view(B * N, D)
        e_flat = self.elem_mlp(x_flat)  # (B*N, E)
        E = e_flat.shape[-1]
        e = e_flat.view(B, N, E)
        if mask is not None:
            # mask: (B, N) with 1 for valid and 0 for padded
            mask = mask.to(e.dtype).unsqueeze(-1)  # (B,N,1)
            e = e * mask

        if self.pooling == "mean":
            if mask is not None:
                denom = mask.sum(dim=1).clamp(min=1e-6)  # (B, 1)
                pooled = e.sum(dim=1) / denom  # (B, E) / (B, 1) = (B, E)
            else:
                pooled = e.mean(dim=1)
        elif self.pooling == "sum":
            pooled = e.sum(dim=1)
        else:  # max
            if mask is not None:
                # set masked entries to large negative for max
                neg_inf = -1e9
                e = e + (1.0 - mask) * neg_inf
            pooled, _ = e.max(dim=1)

        out = self.post_mlp(pooled)  # (B, post_embed_dim)
        return out


# -------------------------
# PointEncoder: encodes per-lane sequence of points to a single vector
# Accepts (B, L, P, F) -> returns (B, L, lane_embed_dim)
# -------------------------
class PointEncoder(nn.Module):
    def __init__(
        self, point_in_dim, per_point_hidden, lane_embed_dim, depth=2, act=nn.SiLU, use_ln=True, pooling="mean"
    ):
        super().__init__()
        self.point_mlp = MLP(
            point_in_dim, per_point_hidden, hidden_dim=per_point_hidden, depth=depth, act=act, use_ln=use_ln
        )
        self.pooling = pooling
        self.post = MLP(per_point_hidden, lane_embed_dim, hidden_dim=lane_embed_dim, depth=2, act=act, use_ln=use_ln)

    def forward(self, x, point_mask: Optional[torch.Tensor] = None):
        # x: (B, L, P, F)
        B, L, P, F = x.shape
        flat = x.view(B * L * P, F)
        pt_emb = self.point_mlp(flat)  # (B*L*P, H)
        H = pt_emb.shape[-1]
        pt_emb = pt_emb.view(B, L, P, H)
        if point_mask is not None:
            mask = point_mask.unsqueeze(-1)  # (B,L,P,1)
            pt_emb = pt_emb * mask
        if self.pooling == "mean":
            if point_mask is not None:
                denom = point_mask.sum(dim=2, keepdim=True).clamp(min=1e-6)
                pooled = pt_emb.sum(dim=2) / denom
            else:
                pooled = pt_emb.mean(dim=2)
        elif self.pooling == "sum":
            pooled = pt_emb.sum(dim=2)
        else:
            if point_mask is not None:
                neg_inf = -1e9
                pt_emb = pt_emb + (1.0 - point_mask.unsqueeze(-1)) * neg_inf
            pooled, _ = pt_emb.max(dim=2)
        out = self.post(pooled)  # (B, L, lane_embed_dim)
        return out
