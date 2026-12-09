# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

from functools import partial
import logging

import torch
from torch import nn

from codi.loss import DINOLoss, iBOTPatchLoss, KoLeoLoss
from codi.models import build_model_from_cfg
from codi.layers import DINOHead
from codi.utils.utils import has_batchnorms
from codi.utils.param_groups import get_params_groups_with_decay, fuse_params_groups
from codi.fsdp import get_fsdp_wrapper, ShardedGradScaler, get_fsdp_modules, reshard_fsdp_model

from codi.models.vision_transformer import BlockChunk


try:
    from xformers.ops import fmha
except ImportError:
    raise AssertionError("xFormers is required for training")


logger = logging.getLogger("codi")


def get_last_block(backbone):
    """Return the last transformer block of a (possibly FSDP-wrapped, possibly chunked) ViT, and the unwrapped ViT."""
    unwrapped_backbone = backbone.module if hasattr(backbone, "module") else backbone
    if unwrapped_backbone.chunked_blocks:
        last_chunk = unwrapped_backbone.blocks[-1]
        if hasattr(last_chunk, "module"):
            last_chunk = last_chunk.module
        # chunks are left-padded with nn.Identity
        last_block = [blk for blk in last_chunk if not isinstance(blk, nn.Identity)][-1]
    else:
        last_block = unwrapped_backbone.blocks[-1]
        if hasattr(last_block, "module"):
            last_block = last_block.module
    return last_block, unwrapped_backbone


@torch.no_grad()
def compute_pooled_patch_distribution(patch_tokens, cls_head, dino_loss, teacher_temp, attn_weights):
    """
    Patch summary target for patch->CLS distillation: patch features are pooled with `attn_weights`,
    projected by the (teacher) CLS head and turned into a distribution with the CLS centering.

    patch_tokens: (n_images, n_patches, D), attn_weights: (n_images, n_patches). Returns (n_images, K).
    """
    num_images, num_patches, embed_dim = patch_tokens.shape

    # process ~256MB of patch features at a time
    bytes_per_image = num_patches * embed_dim * 4
    chunk_size = max(1, min(num_images, (256 * 1024 * 1024) // bytes_per_image))

    avg_distributions = None
    for img_start in range(0, num_images, chunk_size):
        img_end = min(img_start + chunk_size, num_images)
        chunk = patch_tokens[img_start:img_end]
        weights = attn_weights[img_start:img_end].to(dtype=chunk.dtype)
        pooled_features = torch.bmm(weights.unsqueeze(1), chunk).squeeze(1)  # (chunk, D)

        logits = cls_head(pooled_features)
        avg_chunk = dino_loss.softmax_center_teacher(logits.unsqueeze(0), teacher_temp).squeeze(0)

        if avg_distributions is None:
            avg_distributions = torch.zeros(
                num_images, avg_chunk.shape[-1], device=avg_chunk.device, dtype=avg_chunk.dtype
            )
        avg_distributions[img_start:img_end] = avg_chunk

    return avg_distributions


class SSLMetaArch(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.fp16_scaler = ShardedGradScaler() if cfg.compute_precision.grad_scaler else None

        student_model_dict = dict()
        teacher_model_dict = dict()

        student_backbone, teacher_backbone, embed_dim = build_model_from_cfg(cfg)
        student_model_dict["backbone"] = student_backbone
        teacher_model_dict["backbone"] = teacher_backbone
        logger.info(f"OPTIONS -- architecture : embed_dim: {embed_dim}")

        self.embed_dim = embed_dim
        self.dino_out_dim = cfg.dino.head_n_prototypes

        assert cfg.dino.loss_weight > 0 and cfg.ibot.loss_weight > 0, "CODI uses both the DINO and the iBOT loss"
        assert max(cfg.ibot.mask_ratio_min_max) > 0, "please provide a positive mask ratio tuple for ibot"
        assert cfg.ibot.mask_sample_probability > 0, "please provide a positive mask probability for ibot"
        self.dino_loss_weight = cfg.dino.loss_weight
        self.ibot_loss_weight = cfg.ibot.loss_weight
        self.do_koleo = cfg.dino.koleo_loss_weight > 0

        logger.info(f"OPTIONS -- DINO -- loss_weight: {cfg.dino.loss_weight}")
        logger.info(f"OPTIONS -- DINO -- head_n_prototypes: {cfg.dino.head_n_prototypes}")
        logger.info(f"OPTIONS -- DINO -- head_bottleneck_dim: {cfg.dino.head_bottleneck_dim}")
        logger.info(f"OPTIONS -- DINO -- head_hidden_dim: {cfg.dino.head_hidden_dim}")
        logger.info(f"OPTIONS -- IBOT -- loss_weight: {cfg.ibot.loss_weight} (head shared with DINO)")
        logger.info(f"OPTIONS -- IBOT masking -- ibot_mask_ratio_tuple: {cfg.ibot.mask_ratio_min_max}")
        logger.info(f"OPTIONS -- IBOT masking -- ibot_mask_sample_probability: {cfg.ibot.mask_sample_probability}")
        logger.info(f"OPTIONS -- CODI -- CLS->patch mixing ratio: {cfg.ibot.cls_mix_ratio}")
        logger.info(
            f"OPTIONS -- CODI -- patch->CLS mixing ratio: {cfg.dino.patch_mix_ratio} -> {cfg.dino.patch_mix_ratio_final}"
            f" (held at 0 for the first {cfg.dino.patch_mix_ratio_warmup_epochs} epochs)"
        )

        dino_head = partial(
            DINOHead,
            in_dim=embed_dim,
            out_dim=cfg.dino.head_n_prototypes,
            hidden_dim=cfg.dino.head_hidden_dim,
            bottleneck_dim=cfg.dino.head_bottleneck_dim,
            nlayers=cfg.dino.head_nlayers,
        )
        student_model_dict["dino_head"] = dino_head()
        teacher_model_dict["dino_head"] = dino_head()

        self.dino_loss = DINOLoss(self.dino_out_dim)
        self.ibot_patch_loss = iBOTPatchLoss(self.dino_out_dim, cls_mix_ratio=cfg.ibot.cls_mix_ratio)
        if self.do_koleo:
            logger.info("OPTIONS -- DINO -- applying KOLEO regularization")
            self.koleo_loss = KoLeoLoss()

        self.need_to_synchronize_fsdp_streams = True

        self.student = nn.ModuleDict(student_model_dict)
        self.teacher = nn.ModuleDict(teacher_model_dict)

        # there is no backpropagation through the teacher, so no need for gradients
        for p in self.teacher.parameters():
            p.requires_grad = False
        logger.info(f"Student and Teacher are built: they are both {cfg.student.arch} network.")

    def forward(self, inputs):
        raise NotImplementedError

    def backprop_loss(self, loss):
        if self.fp16_scaler is not None:
            self.fp16_scaler.scale(loss).backward()
        else:
            loss.backward()

    def forward_backward(self, images, teacher_temp, local_crops_loss_weight=1.0, patch_mix_ratio=0.0):
        n_global_crops = 2
        assert n_global_crops == 2
        n_local_crops = self.cfg.crops.local_crops_number

        global_crops = images["collated_global_crops"].cuda(non_blocking=True)
        local_crops = images["collated_local_crops"].cuda(non_blocking=True)

        masks = images["collated_masks"].cuda(non_blocking=True)
        mask_indices_list = images["mask_indices_list"].cuda(non_blocking=True)
        n_masked_patches = mask_indices_list.shape[0]
        upperbound = images["upperbound"]
        masks_weight = images["masks_weight"].cuda(non_blocking=True)

        n_local_crops_loss_terms = max(n_local_crops * n_global_crops, 1)
        n_global_crops_loss_terms = (n_global_crops - 1) * n_global_crops

        # loss scales
        ibot_loss_scale = 1.0 / n_global_crops

        do_patch_mix = patch_mix_ratio > 0.0

        # teacher output
        @torch.no_grad()
        def get_teacher_output():
            # inverse CLS->patch attention of the teacher's last block, used to pool patch features
            last_block = None
            if do_patch_mix:
                last_block, unwrapped_backbone = get_last_block(self.teacher.backbone)
                last_block.attn.enable_cls_patch_capture(num_register_tokens=unwrapped_backbone.num_register_tokens)
            try:
                teacher_backbone_output_dict = self.teacher.backbone(global_crops, is_training=True)
                attn_weights, patch_mass = (None, None) if last_block is None else last_block.attn.get_cls_patch_attn()
            finally:
                if last_block is not None:
                    last_block.attn.disable_cls_patch_capture()

            teacher_cls_tokens = teacher_backbone_output_dict["x_norm_clstoken"]
            teacher_cls_tokens = teacher_cls_tokens.chunk(n_global_crops)
            # watch out: these are chunked and cat'd in reverse so A is matched to B in the global crops dino loss
            teacher_cls_tokens = torch.cat((teacher_cls_tokens[1], teacher_cls_tokens[0]))
            ibot_teacher_patch_tokens = teacher_backbone_output_dict["x_norm_patchtokens"]
            _dim = ibot_teacher_patch_tokens.shape[-1]
            n_cls_tokens = teacher_cls_tokens.shape[0]

            # shared head: CLS tokens and masked patch tokens go through dino_head together
            buffer_tensor_teacher = ibot_teacher_patch_tokens.new_zeros(upperbound + n_cls_tokens, _dim)
            buffer_tensor_teacher[:n_cls_tokens].copy_(teacher_cls_tokens)
            torch.index_select(
                ibot_teacher_patch_tokens.flatten(0, 1),
                dim=0,
                index=mask_indices_list,
                out=buffer_tensor_teacher[n_cls_tokens : n_cls_tokens + n_masked_patches],
            )
            tokens_after_head = self.teacher.dino_head(buffer_tensor_teacher)
            teacher_cls_tokens_after_head = tokens_after_head[:n_cls_tokens]
            masked_teacher_patch_tokens_after_head = tokens_after_head[n_cls_tokens : n_cls_tokens + n_masked_patches]

            teacher_dino_softmaxed_centered_list = self.dino_loss.softmax_center_teacher(
                teacher_cls_tokens_after_head, teacher_temp=teacher_temp
            ).view(n_global_crops, -1, *teacher_cls_tokens_after_head.shape[1:])
            self.dino_loss.update_center(teacher_cls_tokens_after_head)

            masked_teacher_patch_tokens_after_head = masked_teacher_patch_tokens_after_head.unsqueeze(0)
            masked_teacher_ibot_softmaxed_centered = self.ibot_patch_loss.softmax_center_teacher(
                masked_teacher_patch_tokens_after_head[:, :n_masked_patches], teacher_temp=teacher_temp
            )
            masked_teacher_ibot_softmaxed_centered = masked_teacher_ibot_softmaxed_centered.squeeze(0)

            avg_patch_dist = None
            if do_patch_mix:
                avg_patch_dist = compute_pooled_patch_distribution(
                    ibot_teacher_patch_tokens,
                    self.teacher.dino_head,
                    self.dino_loss,
                    teacher_temp,
                    attn_weights=attn_weights,
                )

            self.ibot_patch_loss.update_center(masked_teacher_patch_tokens_after_head[:n_masked_patches])

            # CLS->patch: keep a copy of the CLS targets before patch->CLS mixing modifies them in place
            teacher_cls_for_patch_mixing = None
            if self.ibot_patch_loss.cls_mix_ratio > 0.0:
                teacher_cls_for_patch_mixing = teacher_dino_softmaxed_centered_list.clone()

            # patch->CLS: t_cls <- (1 - beta * m) * t_cls + beta * m * t_patch, where m is the CLS attention mass on patches
            if do_patch_mix:
                # reorder to the swapped CLS order: [crop2, crop1]
                batch_size = teacher_dino_softmaxed_centered_list.shape[1]
                avg_patch_dist_swapped = torch.stack([avg_patch_dist[batch_size:], avg_patch_dist[:batch_size]], dim=0)
                patch_mass_swapped = torch.stack([patch_mass[batch_size:], patch_mass[:batch_size]], dim=0)
                beta_eff = patch_mix_ratio * patch_mass_swapped.unsqueeze(-1)
                teacher_dino_softmaxed_centered_list.mul_(1.0 - beta_eff)
                teacher_dino_softmaxed_centered_list.addcmul_(avg_patch_dist_swapped, beta_eff)

            return teacher_dino_softmaxed_centered_list, masked_teacher_ibot_softmaxed_centered, teacher_cls_for_patch_mixing

        (
            teacher_dino_softmaxed_centered_list,
            masked_teacher_ibot_softmaxed_centered,
            teacher_cls_for_patch_mixing,
        ) = get_teacher_output()
        reshard_fsdp_model(self.teacher)

        loss_dict = {}

        loss_accumulator = 0  # for backprop
        student_global_backbone_output_dict, student_local_backbone_output_dict = self.student.backbone(
            [global_crops, local_crops], masks=[masks, None], is_training=True
        )

        inputs_for_student_head_list = []

        # 1a: local crops cls tokens
        student_local_cls_tokens = student_local_backbone_output_dict["x_norm_clstoken"]
        inputs_for_student_head_list.append(student_local_cls_tokens.unsqueeze(0))

        # 1b: global crops cls tokens
        student_global_cls_tokens = student_global_backbone_output_dict["x_norm_clstoken"]
        inputs_for_student_head_list.append(student_global_cls_tokens.unsqueeze(0))

        # 1c: global crops patch tokens
        _dim = student_global_backbone_output_dict["x_norm_clstoken"].shape[-1]
        ibot_student_patch_tokens = student_global_backbone_output_dict["x_norm_patchtokens"]
        buffer_tensor_patch_tokens = ibot_student_patch_tokens.new_zeros(upperbound, _dim)
        buffer_tensor_patch_tokens[:n_masked_patches].copy_(
            torch.index_select(ibot_student_patch_tokens.flatten(0, 1), dim=0, index=mask_indices_list)
        )
        inputs_for_student_head_list.append(buffer_tensor_patch_tokens.unsqueeze(0))

        # 2: run
        _attn_bias, cat_inputs = fmha.BlockDiagonalMask.from_tensor_list(inputs_for_student_head_list)
        outputs_list = _attn_bias.split(self.student.dino_head(cat_inputs))

        # 3a: local crops cls tokens
        student_local_cls_tokens_after_head = outputs_list.pop(0).squeeze(0)

        # 3b: global crops cls tokens
        student_global_cls_tokens_after_head = outputs_list.pop(0).squeeze(0)

        # 3c: global crops patch tokens
        student_global_masked_patch_tokens_after_head = outputs_list.pop(0).squeeze(0)[:n_masked_patches]

        if n_local_crops > 0:
            dino_local_crops_loss = self.dino_loss(
                student_output_list=student_local_cls_tokens_after_head.chunk(n_local_crops),
                teacher_out_softmaxed_centered_list=teacher_dino_softmaxed_centered_list,
            ) / (n_global_crops_loss_terms + n_local_crops_loss_terms)

            # store for display
            loss_dict["dino_local_crops_loss"] = dino_local_crops_loss

            # accumulate loss (the local-crop weight is annealed during training)
            loss_accumulator += self.dino_loss_weight * local_crops_loss_weight * dino_local_crops_loss

        # process global crops
        loss_scales = 2  # this is here since we process global crops together

        dino_global_crops_loss = (
            self.dino_loss(
                student_output_list=[student_global_cls_tokens_after_head],
                teacher_out_softmaxed_centered_list=[
                    teacher_dino_softmaxed_centered_list.flatten(0, 1)
                ],  # these were chunked and stacked in reverse so A is matched to B
            )
            * loss_scales
            / (n_global_crops_loss_terms + n_local_crops_loss_terms)
        )

        loss_dict["dino_global_crops_loss"] = dino_global_crops_loss

        # accumulate loss
        loss_accumulator += self.dino_loss_weight * dino_global_crops_loss

        if self.do_koleo:
            koleo_loss = self.cfg.dino.koleo_loss_weight * sum(
                self.koleo_loss(p) for p in student_global_cls_tokens.chunk(2)
            )  # we don't apply koleo loss between cls tokens of a same image
            loss_accumulator += koleo_loss
            loss_dict["koleo_loss"] = (
                koleo_loss / loss_scales
            )  # this is to display the same losses as before but we can remove eventually

        # iBOT loss, with the CLS->patch mixing applied to the teacher patch targets
        ibot_patch_loss = (
            self.ibot_patch_loss.forward_masked(
                student_global_masked_patch_tokens_after_head,
                masked_teacher_ibot_softmaxed_centered,
                student_masks_flat=masks,
                n_masked_patches=n_masked_patches,
                masks_weight=masks_weight,
                cls_distribution=teacher_cls_for_patch_mixing,
                mask_indices_list=mask_indices_list,
                num_patches=masks.shape[1],
            )
            * loss_scales
            * ibot_loss_scale
        )

        # store for display
        loss_dict["ibot_loss"] = ibot_patch_loss / 2

        # accumulate loss
        loss_accumulator += self.ibot_loss_weight * ibot_patch_loss

        self.backprop_loss(loss_accumulator)

        self.fsdp_synchronize_streams()

        return loss_dict

    def fsdp_synchronize_streams(self):
        if self.need_to_synchronize_fsdp_streams:
            torch.cuda.synchronize()
            for attr in {"_unshard_stream", "_post_backward_stream", "_pre_unshard_stream", "_all_reduce_stream", "_default_stream"}:
                stream = getattr(self.teacher.backbone, attr)
                setattr(self.student.dino_head, attr, stream)
                setattr(self.teacher.dino_head, attr, stream)
                setattr(self.student.backbone, attr, stream)
            self.need_to_synchronize_fsdp_streams = False

    def update_teacher(self, m):
        student_param_list = []
        teacher_param_list = []
        with torch.no_grad():
            for k in self.student.keys():
                for ms, mt in zip(get_fsdp_modules(self.student[k]), get_fsdp_modules(self.teacher[k])):
                    student_param_list += ms.params
                    teacher_param_list += mt.params
            torch._foreach_mul_(teacher_param_list, m)
            torch._foreach_add_(teacher_param_list, student_param_list, alpha=1 - m)

    def train(self):
        super().train()
        self.teacher.eval()

    def get_maybe_fused_params_for_submodel(self, m):
        params_groups = get_params_groups_with_decay(
            model=m,
            lr_decay_rate=self.cfg.optim.layerwise_decay,
            patch_embed_lr_mult=self.cfg.optim.patch_embed_lr_mult,
        )
        fused_params_groups = fuse_params_groups(params_groups)
        logger.info("fusing param groups")

        for g in fused_params_groups:
            g["foreach"] = True
        return fused_params_groups

    def get_params_groups(self):
        all_params_groups = []
        for m in self.student.values():
            all_params_groups += self.get_maybe_fused_params_for_submodel(m)
        return all_params_groups

    def prepare_for_distributed_training(self):
        logger.info("DISTRIBUTED FSDP -- preparing model for distributed training")
        if has_batchnorms(self.student):
            raise NotImplementedError
        # below will synchronize all student subnetworks across gpus:
        for k, v in self.student.items():
            self.teacher[k].load_state_dict(self.student[k].state_dict())
            student_model_cfg = self.cfg.compute_precision.student[k]
            self.student[k] = get_fsdp_wrapper(student_model_cfg, modules_to_wrap={BlockChunk})(self.student[k])
            teacher_model_cfg = self.cfg.compute_precision.teacher[k]
            self.teacher[k] = get_fsdp_wrapper(teacher_model_cfg, modules_to_wrap={BlockChunk})(self.teacher[k])
