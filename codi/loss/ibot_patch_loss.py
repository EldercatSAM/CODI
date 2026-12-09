# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

import logging

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn


logger = logging.getLogger("codi")


try:
    from xformers.ops import cross_entropy

    def lossfunc(t, s, temp):
        s = s.float()
        t = t.float()
        if s.ndim == 2:
            return -cross_entropy(s.unsqueeze(0), t.unsqueeze(0), temp, bw_inplace=True).squeeze(0)
        elif s.ndim == 3:
            return -cross_entropy(s, t, temp, bw_inplace=True)

except ImportError:

    def lossfunc(t, s, temp):
        return torch.sum(t * F.log_softmax(s / temp, dim=-1), dim=-1)


class iBOTPatchLoss(nn.Module):
    def __init__(self, patch_out_dim, student_temp=0.1, center_momentum=0.9, cls_mix_ratio=0.0):
        super().__init__()
        self.student_temp = student_temp
        self.center_momentum = center_momentum
        self.cls_mix_ratio = cls_mix_ratio
        self.register_buffer("center", torch.zeros(1, 1, patch_out_dim))
        self.updated = True
        self.reduce_handle = None
        self.len_teacher_patch_tokens = None
        self.async_batch_center = None

    @torch.no_grad()
    def softmax_center_teacher(self, teacher_patch_tokens, teacher_temp):
        self.apply_center_update()
        # as self.center is float32, the output is float32
        return F.softmax((teacher_patch_tokens - self.center) / teacher_temp, dim=-1)

    @torch.no_grad()
    def mix_cls_into_patch_targets(self, patch_targets, cls_distribution_swapped, mask_indices_list, num_patches):
        """
        CODI CLS->patch distillation: in-place
            patch_targets <- (1 - alpha) * patch_targets + alpha * cls_target(image of the patch).

        patch_targets: (n_masked_patches, K) teacher patch distributions.
        cls_distribution_swapped: (2, B, K) teacher CLS distributions in the DINO cross-view order,
            i.e. index 0 holds global crop 2 and index 1 holds global crop 1.
        mask_indices_list: (n_masked_patches,) flat indices into the (2 * B * num_patches) patch grid.
        """
        alpha = self.cls_mix_ratio
        batch_size = cls_distribution_swapped.shape[1]

        patch_targets.mul_(1.0 - alpha)

        # chunked gather to avoid materialising a (n_masked_patches, K) copy of the CLS targets
        chunk_size = 512
        n_masked = mask_indices_list.shape[0]
        for start in range(0, n_masked, chunk_size):
            end = min(start + chunk_size, n_masked)
            image_indices = mask_indices_list[start:end] // num_patches
            is_crop2 = (image_indices >= batch_size).long()
            within_crop_idx = image_indices % batch_size
            # undo the cross-view swap so that each patch receives the CLS target of its own view
            cls_chunk = cls_distribution_swapped[1 - is_crop2, within_crop_idx]
            patch_targets[start:end].add_(cls_chunk, alpha=alpha)

        return patch_targets

    def forward_masked(
        self,
        student_patch_tokens_masked,
        teacher_patch_tokens_masked,
        student_masks_flat,
        n_masked_patches=None,
        masks_weight=None,
        cls_distribution=None,
        mask_indices_list=None,
        num_patches=None,
    ):
        t = teacher_patch_tokens_masked
        s = student_patch_tokens_masked

        if self.cls_mix_ratio > 0.0 and cls_distribution is not None:
            t = self.mix_cls_into_patch_targets(t, cls_distribution, mask_indices_list, num_patches)

        loss = lossfunc(t, s, self.student_temp)
        if masks_weight is None:
            masks_weight = (
                (1 / student_masks_flat.sum(-1).clamp(min=1.0))
                .unsqueeze(-1)
                .expand_as(student_masks_flat)[student_masks_flat]
            )
        if n_masked_patches is not None:
            loss = loss[:n_masked_patches]
        loss = loss * masks_weight
        return -loss.sum() / student_masks_flat.shape[0]

    @torch.no_grad()
    def update_center(self, teacher_patch_tokens):
        self.reduce_center_update(teacher_patch_tokens)

    @torch.no_grad()
    def reduce_center_update(self, teacher_patch_tokens):
        self.updated = False
        self.len_teacher_patch_tokens = len(teacher_patch_tokens)
        self.async_batch_center = torch.sum(teacher_patch_tokens.mean(1), dim=0, keepdim=True)
        if dist.is_initialized():
            self.reduce_handle = dist.all_reduce(self.async_batch_center, async_op=True)

    @torch.no_grad()
    def apply_center_update(self):
        if self.updated is False:
            world_size = dist.get_world_size() if dist.is_initialized() else 1

            if self.reduce_handle is not None:
                self.reduce_handle.wait()
            _t = self.async_batch_center / (self.len_teacher_patch_tokens * world_size)

            self.center = self.center * self.center_momentum + _t * (1 - self.center_momentum)

            self.updated = True
