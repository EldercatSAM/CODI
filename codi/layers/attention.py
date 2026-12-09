# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

# References:
#   https://github.com/facebookresearch/dino/blob/master/vision_transformer.py
#   https://github.com/rwightman/pytorch-image-models/tree/master/timm/models/vision_transformer.py

import logging
import os
import warnings

import torch
from torch import Tensor
from torch import nn
import torch.nn.functional as F


logger = logging.getLogger("codi")


XFORMERS_ENABLED = os.environ.get("XFORMERS_DISABLED") is None
try:
    if XFORMERS_ENABLED:
        from xformers.ops import memory_efficient_attention, unbind

        XFORMERS_AVAILABLE = True
        warnings.warn("xFormers is available (Attention)")
    else:
        warnings.warn("xFormers is disabled (Attention)")
        raise ImportError
except ImportError:
    XFORMERS_AVAILABLE = False
    warnings.warn("xFormers is not available (Attention)")


class Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: Tensor) -> Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)

        q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        attn = q @ k.transpose(-2, -1)

        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class MemEffAttention(Attention):
    """xFormers attention. For the teacher's last block it can additionally record
    inverse CLS->patch attention weights, used to pool patch features for patch->CLS mixing."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._capture_cls_patch_attn = False
        self._num_register_tokens = 0
        self._cls_patch_attn_weights = None
        self._cls_patch_mass = None

    def enable_cls_patch_capture(self, num_register_tokens: int):
        self._capture_cls_patch_attn = True
        self._num_register_tokens = num_register_tokens
        self._cls_patch_attn_weights = None
        self._cls_patch_mass = None

    def disable_cls_patch_capture(self):
        self._capture_cls_patch_attn = False
        self._cls_patch_attn_weights = None
        self._cls_patch_mass = None

    def get_cls_patch_attn(self):
        return self._cls_patch_attn_weights, self._cls_patch_mass

    def forward(self, x: Tensor, attn_bias=None) -> Tensor:
        if not XFORMERS_AVAILABLE:
            if attn_bias is not None:
                raise AssertionError("xFormers is required for using nested tensors")
            return super().forward(x)

        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)

        q, k, v = unbind(qkv, 2)

        if self._capture_cls_patch_attn:
            self._compute_cls_patch_attention(q, k)

        x = memory_efficient_attention(q, k, v, attn_bias=attn_bias)
        x = x.reshape([B, N, C])

        x = self.proj(x)
        x = self.proj_drop(x)
        return x

    def _compute_cls_patch_attention(self, q: Tensor, k: Tensor, min_patch_mass: float = 0.1):
        """
        q, k: (B, N, num_heads, head_dim), token layout [CLS, registers, patches].
        Stores
          - patch weights (B, num_patches): head-averaged softmax of the *negated* CLS->patch scores,
            so that patches the CLS token attends to least receive the largest weight;
          - patch mass (B,): share of the (normal) CLS attention that goes to patches rather than registers.
        When the patch mass is below `min_patch_mass` the weights are blended towards uniform.
        """
        num_reg = self._num_register_tokens
        attn_scores = torch.einsum("bhd,bnhd->bhn", q[:, 0, :, :] * self.scale, k[:, 1:, :, :])  # (B, H, N-1)

        attn_probs = F.softmax(attn_scores, dim=-1).mean(dim=1)  # (B, N-1)
        patch_mass = attn_probs[:, num_reg:].sum(dim=-1)  # (B,)

        inv_probs = F.softmax(-attn_scores[:, :, num_reg:], dim=-1).mean(dim=1)  # (B, num_patches)

        num_patches = inv_probs.shape[-1]
        confidence = (patch_mass / min_patch_mass).clamp(max=1.0).unsqueeze(-1)  # (B, 1)
        uniform_weights = torch.ones_like(inv_probs) / num_patches
        patch_weights = confidence * inv_probs + (1.0 - confidence) * uniform_weights

        self._cls_patch_attn_weights = patch_weights
        self._cls_patch_mass = patch_mass
