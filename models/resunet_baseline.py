# -*- coding: utf-8 -*-
"""
# Copyright (c) 2025, Shuxi. Inc. All Rights Reserved
# @brief     : ResUNet Baseline Model for Ultrasound Video Analysis
"""

import torch
import torch.nn as nn

from .multitask_model import CNNFeatureExtractor, UNetDecoder


class ResUNetBaseline(nn.Module):
    """ResUNet baseline model without LSTM (segmentation + classification)."""
    def __init__(self, num_classes_seg, num_classes_clf, backbone='resnet50',
                 use_scse=False, deep_supervision=False, enable_classification_head=True):
        super().__init__()
        self.use_lstm = False
        self.deep_supervision = deep_supervision
        self.enable_classification_head = enable_classification_head
        self.num_classes_clf = num_classes_clf
        self.feature_extractor = CNNFeatureExtractor(backbone=backbone)
        self.seg_decoder = UNetDecoder(
            num_classes=num_classes_seg,
            lstm_feature_dim=0,
            use_lstm_fusion=False,
            use_scse=use_scse,
            deep_supervision=deep_supervision
        )

        classifier_input_dim = self.feature_extractor.feature_dim
        if self.enable_classification_head:
            self.classifier = nn.Sequential(
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
                nn.Linear(classifier_input_dim, classifier_input_dim // 4),
                nn.ReLU(inplace=True),
                nn.Dropout(0.5),
                nn.Linear(classifier_input_dim // 4, classifier_input_dim // 8),
                nn.ReLU(inplace=True),
                nn.Dropout(0.3),
                nn.Linear(classifier_input_dim // 8, num_classes_clf)
            )
        else:
            self.classifier = None

    def forward(self, x_current, x_sequence=None, return_features=False):
        current_features, skip_features = self.feature_extractor(
            x_current, return_multiscale=True
        )
        if self.enable_classification_head:
            clf_output = self.classifier(current_features)
        else:
            clf_output = x_current.new_zeros((x_current.shape[0], self.num_classes_clf))
        seg_output, seg_aux_outputs = self.seg_decoder(
            current_features, skip_features, lstm_features=None
        )

        if return_features:
            return {
                'segmentation': seg_output,
                'segmentation_aux': seg_aux_outputs,
                'classification': clf_output,
                'lstm_features': None,
                'current_features': current_features,
                'use_lstm': False
            }
        return {
            'segmentation': seg_output,
            'segmentation_aux': seg_aux_outputs,
            'classification': clf_output
        }
