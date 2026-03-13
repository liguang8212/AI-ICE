#!/usr/bin/env python3
"""
# Copyright (c) 2025, Shuxi. Inc. All Rights Reserved
# @brief     : Improved Multi-Task Loss for Multi-Task Learning
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiTaskLoss(nn.Module):
    """Multi-task loss (segmentation: Dice+CE; classification: CE)."""
    def __init__(self, seg_weight=1.0, clf_weight=1.0, ignore_index=255,
                 seg_class_weights=2.0, dice_ce_alpha=0.5, num_seg_classes=13,
                 include_background=False, smooth=1.0, enable_classification=True,
                 use_deep_supervision=False, deep_supervision_weight=0.4,
                 use_focal_loss=False, focal_gamma=2.0, focal_weight=0.5):
        super().__init__()
        self.seg_weight = seg_weight
        self.clf_weight = clf_weight
        self.ignore_index = ignore_index
        self.dice_ce_alpha = dice_ce_alpha
        self.num_seg_classes = num_seg_classes
        self.include_background = include_background
        self.smooth = smooth
        self.enable_classification = enable_classification
        self.use_deep_supervision = use_deep_supervision
        self.deep_supervision_weight = deep_supervision_weight
        self.use_focal_loss = use_focal_loss
        self.focal_gamma = focal_gamma
        self.focal_weight = max(0.0, min(1.0, focal_weight))

        if seg_class_weights is not None:
            class_weights = torch.tensor(seg_class_weights)
            if torch.cuda.is_available():
                class_weights = class_weights.cuda()
        else:
            class_weights = None

        # Segmentation loss (cross entropy)
        self.seg_criterion = nn.CrossEntropyLoss(
            ignore_index=ignore_index, weight=class_weights, reduction='mean'
        )

        # Classification loss
        self.clf_criterion = nn.CrossEntropyLoss()

    def _dice_loss(self, logits, targets):
        """Multi-class Dice Loss (background excluded by default)."""
        probs = F.softmax(logits, dim=1)

        # Handle ignore_index
        valid_mask = (targets != self.ignore_index)
        safe_targets = targets.clone()
        safe_targets[~valid_mask] = 0

        one_hot = F.one_hot(safe_targets, num_classes=self.num_seg_classes)
        one_hot = one_hot.permute(0, 3, 1, 2).float()

        valid_mask = valid_mask.unsqueeze(1)
        probs = probs * valid_mask
        one_hot = one_hot * valid_mask

        # Exclude background class
        start_idx = 0 if self.include_background else 1
        probs = probs[:, start_idx:]
        one_hot = one_hot[:, start_idx:]

        intersection = (probs * one_hot).sum(dim=(0, 2, 3))
        union = (probs + one_hot).sum(dim=(0, 2, 3))
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        dice_loss = 1.0 - dice.mean()
        return dice_loss
    
    def _resize_targets_for_logits(self, targets, logits):
        """Resize integer mask to logits spatial size using nearest interpolation."""
        if targets.shape[-2:] == logits.shape[-2:]:
            return targets
        resized = F.interpolate(
            targets.unsqueeze(1).float(),
            size=logits.shape[-2:],
            mode='nearest'
        )
        return resized.squeeze(1).long()
    
    def _focal_loss(self, logits, targets):
        """Multi-class focal loss with ignore_index handling."""
        log_probs = F.log_softmax(logits, dim=1)
        probs = torch.exp(log_probs)
        
        valid_mask = (targets != self.ignore_index)
        safe_targets = targets.clone()
        safe_targets[~valid_mask] = 0
        
        gather_index = safe_targets.unsqueeze(1)
        pt = probs.gather(1, gather_index).squeeze(1)
        log_pt = log_probs.gather(1, gather_index).squeeze(1)
        
        focal_factor = (1.0 - pt).pow(self.focal_gamma)
        focal_loss = -focal_factor * log_pt
        
        if valid_mask.any():
            return focal_loss[valid_mask].mean()
        return logits.sum() * 0.0
    
    def _compose_segmentation_loss(self, logits, targets):
        """Compose Dice + (CE/Focal) mixed loss for segmentation."""
        seg_ce = self.seg_criterion(logits, targets)
        seg_dice = self._dice_loss(logits, targets)
        seg_focal = None
        
        if self.use_focal_loss:
            seg_focal = self._focal_loss(logits, targets)
            seg_ce_mix = (1.0 - self.focal_weight) * seg_ce + self.focal_weight * seg_focal
        else:
            seg_ce_mix = seg_ce
        
        seg_loss = self.dice_ce_alpha * seg_dice + (1.0 - self.dice_ce_alpha) * seg_ce_mix
        return seg_loss, seg_ce, seg_dice, seg_focal

    def forward(self, outputs, targets, has_seg_labels):
        """
        Args:
            outputs: Model output dict
            targets: Target dict
            has_seg_labels: Mask indicating which samples have segmentation labels
        """
        losses = {}

        # Classification loss (all samples) - optional for segmentation-only experiments.
        if self.enable_classification:
            clf_loss = self.clf_criterion(outputs['classification'], targets['clf_labels'])
            losses['clf_loss'] = clf_loss
        else:
            losses['clf_loss'] = outputs['segmentation'].sum() * 0.0

        # Segmentation loss (only samples with labels)
        if has_seg_labels.sum() > 0:
            seg_outputs = outputs['segmentation'][has_seg_labels]
            seg_targets = targets['seg_masks'][has_seg_labels]
            seg_loss, seg_ce, seg_dice, seg_focal = self._compose_segmentation_loss(
                seg_outputs, seg_targets
            )
            losses['seg_loss'] = seg_loss
            losses['seg_ce'] = seg_ce
            losses['seg_dice'] = seg_dice
            if seg_focal is not None:
                losses['seg_focal'] = seg_focal

            # Optional deep supervision: add losses from auxiliary decoder heads.
            if self.use_deep_supervision:
                aux_outputs = outputs.get('segmentation_aux', [])
                aux_loss_total = seg_loss.new_tensor(0.0)
                for idx, aux_logits in enumerate(aux_outputs):
                    if aux_logits is None:
                        continue
                    aux_logits_valid = aux_logits[has_seg_labels]
                    aux_targets = self._resize_targets_for_logits(seg_targets, aux_logits_valid)
                    aux_loss, _, _, _ = self._compose_segmentation_loss(aux_logits_valid, aux_targets)
                    aux_scale = self.deep_supervision_weight / (2 ** idx)
                    aux_loss_total = aux_loss_total + aux_scale * aux_loss
                    losses[f'seg_aux_{idx + 1}'] = aux_loss
                losses['seg_aux_loss'] = aux_loss_total
                losses['seg_loss'] = losses['seg_loss'] + aux_loss_total
        else:
            losses['seg_loss'] = outputs['segmentation'].sum() * 0.0

        # Total loss
        total_loss = self.clf_weight * losses['clf_loss'] + self.seg_weight * losses['seg_loss']
        losses['total_loss'] = total_loss

        return losses


# Backward compatibility alias
ImprovedMultiTaskLoss = MultiTaskLoss
