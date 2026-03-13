# -*- coding: utf-8 -*-
"""
# Copyright (c) 2025, Shuxi. Inc. All Rights Reserved
# @brief     : Multi-Task Model for Ultrasound Video Analysis
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from torchvision.models import ResNet50_Weights, ResNet101_Weights
import math

class CNNFeatureExtractor(nn.Module):
    """CNN feature extractor."""
    def __init__(self, backbone='resnet50', pretrained=True):
        super().__init__()
        if backbone == 'resnet50':
            weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            resnet = models.resnet50(
                weights=weights,
                replace_stride_with_dilation=[False, False, True]
            )
            feature_dim = 2048
        elif backbone == 'resnet101':
            weights = ResNet101_Weights.IMAGENET1K_V2 if pretrained else None
            resnet = models.resnet101(
                weights=weights,
                replace_stride_with_dilation=[False, False, True]
            )
            feature_dim = 2048
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        if backbone in ['resnet50', 'resnet101']:
            self.encoder1 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)  # 64, 128x128
            self.maxpool = resnet.maxpool  # 64x64
            self.encoder2 = resnet.layer1  # 256, 64x64
            self.encoder3 = resnet.layer2  # 512, 32x32
            self.encoder4 = resnet.layer3  # 1024, 16x16
            self.encoder5 = resnet.layer4  # 2048, 16x16
            # Classification backbone, shared with segmentation
            self.backbone = nn.Sequential(
                self.encoder1, self.maxpool, self.encoder2, self.encoder3, self.encoder4, self.encoder5
            )
            self.feature_dim = feature_dim
        
    def forward(self, x, return_multiscale=False):
        if return_multiscale:
            # Return multi-scale features for segmentation (4x downsampling)
            e1 = self.encoder1(x)        # [B, 64, H/2, W/2]   = [B, 64, 128, 128]
            x = self.maxpool(e1)         # [B, 64, H/4, W/4]   = [B, 64, 64, 64]
            e2 = self.encoder2(x)        # [B, 256, H/4, W/4]  = [B, 256, 64, 64]
            e3 = self.encoder3(e2)       # [B, 512, H/8, W/8]  = [B, 512, 32, 32]
            e4 = self.encoder4(e3)       # [B, 1024, H/16, W/16] = [B, 1024, 16, 16]
            e5 = self.encoder5(e4)       # [B, 2048, H/16, W/16] = [B, 2048, 16, 16]
            return e5, [e1, e2, e3, e4]
        else:
            return self.backbone(x)


class SCSEBlock(nn.Module):
    """Spatial and channel squeeze-excitation block."""
    def __init__(self, channels, reduction=16):
        super().__init__()
        reduced_channels = max(channels // reduction, 1)
        self.channel_excitation = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, reduced_channels, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduced_channels, channels, kernel_size=1),
            nn.Sigmoid()
        )
        self.spatial_excitation = nn.Sequential(
            nn.Conv2d(channels, 1, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        cse = x * self.channel_excitation(x)
        sse = x * self.spatial_excitation(x)
        return cse + sse


class UNetDecoder(nn.Module):
    """U-Net decoder."""
    def __init__(self, num_classes, lstm_feature_dim=512, use_lstm_fusion=True,
                 use_scse=False, deep_supervision=False):
        super().__init__()
        self.lstm_feature_dim = lstm_feature_dim
        self.use_lstm_fusion = use_lstm_fusion
        self.use_scse = use_scse
        self.deep_supervision = deep_supervision
        decoder4_in_channels = 2048

        if self.use_lstm_fusion:
            # P1 fusion: gated residual fusion on encoder bottleneck features.
            self.lstm_proj = nn.Conv2d(lstm_feature_dim, 2048, kernel_size=1, stride=1)
            self.fusion_gate = nn.Sequential(
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Conv2d(2048 * 2, 512, kernel_size=1, stride=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(512, 2048, kernel_size=1, stride=1),
                nn.Sigmoid()
            )
        
        # Decoder layers - designed for actual ResNet feature sizes
        # decoder4: (2048 + lstm_dim) -> 512, 16x16 -> 16x16, skip: 1024
        self.decoder4_up = nn.Conv2d(decoder4_in_channels, 512, kernel_size=1, stride=1)
        self.decoder4_conv = self._make_conv_block(512 + 1024, 256)
        self.decoder4_scse = SCSEBlock(256) if self.use_scse else nn.Identity()
        
        # decoder3: 256, 16x16 -> 32x32, skip: 512  
        self.decoder3_up = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.decoder3_conv = self._make_conv_block(128 + 512, 128)
        self.decoder3_scse = SCSEBlock(128) if self.use_scse else nn.Identity()
        
        # decoder2: 128, 32x32 -> 64x64, skip: 256
        self.decoder2_up = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.decoder2_conv = self._make_conv_block(64 + 256, 64)
        self.decoder2_scse = SCSEBlock(64) if self.use_scse else nn.Identity()
        
        # decoder1: 64, 64x64 -> 128x128, skip: 64  
        self.decoder1_up = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.decoder1_conv = self._make_conv_block(32 + 64, 32)
        self.decoder1_scse = SCSEBlock(32) if self.use_scse else nn.Identity()
        
        # final upsample layers: 128x128 -> 256x256
        self.final_up1 = nn.ConvTranspose2d(32, 32, kernel_size=2, stride=2)  # 128x128 -> 256x256
        self.final_up2 = nn.Identity()
        
        # Final segmentation head
        self.seg_head = nn.Conv2d(32, num_classes, kernel_size=1)
        if self.deep_supervision:
            self.aux_head1 = nn.Conv2d(32, num_classes, kernel_size=1)   # 128x128
            self.aux_head2 = nn.Conv2d(64, num_classes, kernel_size=1)   # 64x64
            self.aux_head3 = nn.Conv2d(128, num_classes, kernel_size=1)  # 32x32
        
    def _make_conv_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, encoder_features, skip_features, lstm_features):
        # encoder_features: [B, 2048, H/16, W/16]
        # lstm_features: [B, lstm_dim, H/16, W/16]
        # skip_features: [e1, e2, e3, e4]
        
        # Fuse LSTM features when enabled (gated residual).
        if self.use_lstm_fusion:
            if lstm_features is not None:
                # Upsample LSTM features to match encoder_features size
                lstm_upsampled = F.interpolate(
                    lstm_features,
                    size=encoder_features.shape[-2:],
                    mode='bilinear',
                    align_corners=False
                )
                lstm_projected = self.lstm_proj(lstm_upsampled)
                gate_input = torch.cat([encoder_features, lstm_projected], dim=1)
                gate = self.fusion_gate(gate_input)
                x = encoder_features + gate * lstm_projected
            else:
                x = encoder_features
        else:
            x = encoder_features
        
        # Decoding process
        # decoder4: 2048 16x16 -> 512 16x16, then concat with skip[3] (1024) -> 256
        x = self.decoder4_up(x)  # 16x16 -> 16x16
        x = torch.cat([x, skip_features[3]], dim=1)  # Skip connection
        x = self.decoder4_conv(x)  # Conv
        x = self.decoder4_scse(x)
        
        # decoder3: 256 16x16 -> 128 32x32, then concat with skip[2] (512) -> 128
        x = self.decoder3_up(x)  # 16x16 -> 32x32
        x = torch.cat([x, skip_features[2]], dim=1)
        x = self.decoder3_conv(x)
        x = self.decoder3_scse(x)
        aux_out3 = self.aux_head3(x) if self.deep_supervision else None
        
        # decoder2: 128 32x32 -> 64 64x64, then concat with skip[1] (256) -> 64
        x = self.decoder2_up(x)  # 32x32 -> 64x64
        x = torch.cat([x, skip_features[1]], dim=1)
        x = self.decoder2_conv(x)
        x = self.decoder2_scse(x)
        aux_out2 = self.aux_head2(x) if self.deep_supervision else None
        
        # decoder1: 64 64x64 -> 32 128x128, then concat with skip[0] (64) -> 32
        x = self.decoder1_up(x)  # 64x64 -> 128x128
        x = torch.cat([x, skip_features[0]], dim=1)
        x = self.decoder1_conv(x)
        x = self.decoder1_scse(x)
        aux_out1 = self.aux_head1(x) if self.deep_supervision else None
        
        # Final upsample to 256x256
        x = self.final_up1(x)  # 128x128 -> 256x256
        x = self.final_up2(x)
        
        # Final segmentation output
        seg_output = self.seg_head(x)
        seg_aux_outputs = [aux_out1, aux_out2, aux_out3] if self.deep_supervision else []
        
        return seg_output, seg_aux_outputs


class LSTMHead(nn.Module):
    """LSTM head for temporal feature extraction."""
    def __init__(self, input_dim, hidden_dim=256, num_layers=3):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Feature dimensionality reduction
        self.feature_proj = nn.Sequential(
            nn.AdaptiveAvgPool2d((8, 8)),  # Global average pooling to fixed size
            nn.Conv2d(input_dim, hidden_dim, kernel_size=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True)
        )
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=hidden_dim * 8 * 8,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.1 if num_layers > 1 else 0
        )
        
        # Reshape back to spatial features
        self.spatial_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 8 * 8),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, features_sequence):
        """
        features_sequence: [B, T, C, H, W] - Temporal feature sequence
        """
        batch_size, seq_len, C, H, W = features_sequence.shape
        
        # Process features for each time step
        processed_features = []
        for t in range(seq_len):
            feat = self.feature_proj(features_sequence[:, t])  # [B, hidden_dim, 8, 8]
            feat_flat = feat.view(batch_size, -1)  # [B, hidden_dim * 8 * 8]
            processed_features.append(feat_flat)
        
        # Stack as sequence
        lstm_input = torch.stack(processed_features, dim=1)  # [B, T, hidden_dim * 8 * 8]
        
        # Through LSTM
        lstm_output, (h_n, c_n) = self.lstm(lstm_input)  # [B, T, hidden_dim]
        
        # Return last time step output and spatial features
        last_output = lstm_output[:, -1]  # [B, hidden_dim]
        
        # Reshape to spatial features for segmentation
        spatial_features = self.spatial_proj(last_output)  # [B, hidden_dim * 8 * 8]
        spatial_features = spatial_features.view(batch_size, self.hidden_dim, 8, 8)
        
        return last_output, spatial_features


class MultiTaskModel(nn.Module):
    """Multi-task model: segmentation + classification."""
    def __init__(self, num_classes_seg, num_classes_clf, sequence_length=5, 
                 backbone='resnet50', lstm_hidden_dim=256, use_lstm=True,
                 lstm_num_layers=3, lstm_clf_weight=1.0, lstm_seg_weight=0.5,
                 sequence_feature_mode='loop', decoder_use_scse=False,
                 deep_supervision=False, enable_classification_head=True):
        super().__init__()
        self.sequence_length = sequence_length
        self.use_lstm = use_lstm  # Ablation: control whether to use LSTM
        self.sequence_feature_mode = sequence_feature_mode  # loop | batch
        self.lstm_num_layers = lstm_num_layers
        self.lstm_clf_weight = lstm_clf_weight
        self.lstm_seg_weight = lstm_seg_weight
        self.deep_supervision = deep_supervision
        self.num_classes_clf = num_classes_clf
        self.enable_classification_head = enable_classification_head
        
        # CNN feature extractor
        self.feature_extractor = CNNFeatureExtractor(backbone=backbone)
        
        # LSTM head - create based on use_lstm parameter
        if self.use_lstm:
            self.lstm_head = LSTMHead(
                input_dim=self.feature_extractor.feature_dim,
                hidden_dim=lstm_hidden_dim,
                num_layers=lstm_num_layers
            )
            classifier_input_dim = lstm_hidden_dim
        else:
            self.lstm_head = None
            # Without LSTM, classifier uses CNN features directly
            classifier_input_dim = self.feature_extractor.feature_dim
        
        # Segmentation decoder
        self.seg_decoder = UNetDecoder(
            num_classes=num_classes_seg,
            lstm_feature_dim=lstm_hidden_dim if self.use_lstm else 0,
            use_lstm_fusion=self.use_lstm,
            use_scse=decoder_use_scse,
            deep_supervision=deep_supervision
        )
        
        # Classification head - adjust input dim and structure based on LSTM usage
        if self.enable_classification_head and self.use_lstm:
            # Classifier using LSTM features
            self.classifier = nn.Sequential(
                nn.Linear(classifier_input_dim, classifier_input_dim // 2),
                nn.ReLU(inplace=True),
                nn.Dropout(0.5),
                nn.Linear(classifier_input_dim // 2, num_classes_clf)
            )
        elif self.enable_classification_head:
            # Ablation: without LSTM, use CNN features directly for classification
            # Apply global average pooling first, then dimensionality reduction
            self.classifier = nn.Sequential(
                nn.AdaptiveAvgPool2d((1, 1)),  # Global average pooling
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
        """
        x_current: [B, C, H, W] - Current frame
        x_sequence: [B, T, C, H, W] - Temporal sequence (includes current frame)
        """
        # Use default multi-task model
        batch_size = x_current.shape[0]
        
        # Extract multi-scale features from current frame for segmentation
        current_features, skip_features = self.feature_extractor(
            x_current, return_multiscale=True
        )
        
        # Process temporal info based on use_lstm parameter
        lstm_features_1d = None
        lstm_features_spatial = None
        
        if self.use_lstm:
            if x_sequence is None:
                # Robust fallback: use repeated current frame when sequence is unavailable.
                x_sequence = x_current.unsqueeze(1).repeat(1, self.sequence_length, 1, 1, 1)
            # Extract features from each frame in sequence
            if self.sequence_feature_mode == 'batch':
                # CNN+LSTM style: merge sequence frames into a large batch for forward pass
                batch_size, seq_len, c, h, w = x_sequence.shape
                seq_flat = x_sequence.reshape(batch_size * seq_len, c, h, w)
                seq_feat = self.feature_extractor(seq_flat, return_multiscale=False)
                seq_feat = seq_feat.view(
                    batch_size, seq_len,
                    seq_feat.shape[1], seq_feat.shape[2], seq_feat.shape[3]
                )
                seq_features = seq_feat
            else:
                seq_features = []
                for t in range(x_sequence.shape[1]):
                    feat = self.feature_extractor(x_sequence[:, t], return_multiscale=False)
                    seq_features.append(feat)
                seq_features = torch.stack(seq_features, dim=1)  # [B, T, C, H, W]
            
            # Process temporal info through LSTM
            lstm_features_1d, lstm_features_spatial = self.lstm_head(seq_features)
            if lstm_features_1d is not None:
                lstm_features_1d = lstm_features_1d * self.lstm_clf_weight
            if lstm_features_spatial is not None:
                lstm_features_spatial = lstm_features_spatial * self.lstm_seg_weight
        
        # Classification output - different handling based on LSTM usage
        if self.enable_classification_head and self.use_lstm and lstm_features_1d is not None:
            # Classify using LSTM features
            clf_output = self.classifier(lstm_features_1d)
        elif self.enable_classification_head:
            # Ablation: use current frame CNN features directly for classification
            # No temporal info, only current frame
            clf_output = self.classifier(current_features)
        else:
            clf_output = x_current.new_zeros((batch_size, self.num_classes_clf))
        
        # Segmentation output
        seg_output, seg_aux_outputs = self.seg_decoder(
            current_features, skip_features, lstm_features_spatial
        )
        
        if return_features:
            return {
                'segmentation': seg_output,
                'segmentation_aux': seg_aux_outputs,
                'classification': clf_output,
                'lstm_features': lstm_features_1d,
                'current_features': current_features,
                'use_lstm': self.use_lstm  # Return LSTM usage for debugging
            }
        else:
            return {
                'segmentation': seg_output,
                'segmentation_aux': seg_aux_outputs,
                'classification': clf_output
            }

    def forward_with_feature_bank(self, x_current, x_sequence, sequence_paths, feature_bank, return_features=False):
        """
        Feature Memory Bank for inference:
        - Cache CNN features of sequence frames to avoid redundant computation
        - Only for default model (ResNet+LSTM)
        """
        if (not self.use_lstm) or x_sequence is None:
            return self.forward(x_current, x_sequence, return_features=return_features)
        if feature_bank is None or sequence_paths is None:
            return self.forward(x_current, x_sequence, return_features=return_features)
        
        # Only support batch_size=1 sequential inference (for cache hits)
        if x_sequence.shape[0] != 1:
            return self.forward(x_current, x_sequence, return_features=return_features)
        
        # Extract multi-scale features from current frame for segmentation
        current_features, skip_features = self.feature_extractor(
            x_current, return_multiscale=True
        )
        
        # Process sequence features (with caching)
        seq_features = []
        seq_paths = sequence_paths
        if isinstance(seq_paths, list) and len(seq_paths) > 0 and isinstance(seq_paths[0], list):
            # From collate_fn: batch_size=1 -> [ [path1, path2, ...] ]
            seq_paths = seq_paths[0]
        
        for t in range(x_sequence.shape[1]):
            frame_path = seq_paths[t] if seq_paths and t < len(seq_paths) else None
            cached_feat = None
            if frame_path:
                cached_feat = feature_bank.get(frame_path, device=x_current.device)
            
            if cached_feat is None:
                feat = self.feature_extractor(x_sequence[:, t], return_multiscale=False)
                if frame_path:
                    feature_bank.set(frame_path, feat.detach())
                seq_features.append(feat)
            else:
                seq_features.append(cached_feat)
        
        seq_features = torch.stack(seq_features, dim=1)  # [B, T, C, H, W]
        
        # LSTM temporal fusion
        lstm_features_1d, lstm_features_spatial = self.lstm_head(seq_features)
        if lstm_features_1d is not None:
            lstm_features_1d = lstm_features_1d * self.lstm_clf_weight
        if lstm_features_spatial is not None:
            lstm_features_spatial = lstm_features_spatial * self.lstm_seg_weight
        
        # Classification output
        if self.enable_classification_head:
            clf_output = self.classifier(lstm_features_1d)
        else:
            clf_output = x_current.new_zeros((x_current.shape[0], self.num_classes_clf))
        
        # Segmentation output
        seg_output, seg_aux_outputs = self.seg_decoder(
            current_features, skip_features, lstm_features_spatial
        )
        
        if return_features:
            return {
                'segmentation': seg_output,
                'segmentation_aux': seg_aux_outputs,
                'classification': clf_output,
                'lstm_features': lstm_features_1d,
                'current_features': current_features,
                'use_lstm': self.use_lstm
            }
        return {
            'segmentation': seg_output,
            'segmentation_aux': seg_aux_outputs,
            'classification': clf_output
        }


def test_model():
    """Test model."""
    print("🔬 Testing ablation model comparison...")
    
    # Test input
    batch_size = 2
    x_current = torch.randn(batch_size, 3, 256, 256)
    x_sequence = torch.randn(batch_size, 5, 3, 256, 256)
    
    # 1. Test default model with LSTM
    print("\n1. Default model (WITH LSTM)...")
    model_with_lstm = MultiTaskModel(
        num_classes_seg=13,  # Segmentation classes
        num_classes_clf=5,  # Classification classes
        sequence_length=5,
        use_lstm=True  # Use LSTM
    )
    
    # Forward pass
    outputs_with_lstm = model_with_lstm(x_current, x_sequence, return_features=True)
    
    print(f"   Segmentation output shape: {outputs_with_lstm['segmentation'].shape}")
    print(f"   Classification output shape: {outputs_with_lstm['classification'].shape}")
    print(f"   LSTM features shape: {outputs_with_lstm['lstm_features'].shape if outputs_with_lstm['lstm_features'] is not None else 'None'}")
    print(f"   Using LSTM: {outputs_with_lstm['use_lstm']}")
    
    # Count parameters
    total_params_lstm = sum(p.numel() for p in model_with_lstm.parameters())
    trainable_params_lstm = sum(p.numel() for p in model_with_lstm.parameters() if p.requires_grad)
    print(f"   Total parameters: {total_params_lstm:,}")
    print(f"   Trainable parameters: {trainable_params_lstm:,}")
    
    # 2. Test ablation model without LSTM
    print("\n2. Ablation model (WITHOUT LSTM)...")
    model_without_lstm = MultiTaskModel(
        num_classes_seg=13,  # Segmentation classes
        num_classes_clf=5,  # Classification classes
        sequence_length=5,
        use_lstm=False  # Ablation: do not use LSTM
    )
    
    # Forward pass (sequence not used even if provided)
    outputs_without_lstm = model_without_lstm(x_current, x_sequence, return_features=True)
    
    print(f"   Segmentation output shape: {outputs_without_lstm['segmentation'].shape}")
    print(f"   Classification output shape: {outputs_without_lstm['classification'].shape}")
    print(f"   LSTM features shape: {outputs_without_lstm['lstm_features'].shape if outputs_without_lstm['lstm_features'] is not None else 'None'}")
    print(f"   Using LSTM: {outputs_without_lstm['use_lstm']}")
    
    # Count parameters
    total_params_no_lstm = sum(p.numel() for p in model_without_lstm.parameters())
    trainable_params_no_lstm = sum(p.numel() for p in model_without_lstm.parameters() if p.requires_grad)
    print(f"   Total parameters: {total_params_no_lstm:,}")
    print(f"   Trainable parameters: {trainable_params_no_lstm:,}")
    
    # 3. Parameter comparison
    print(f"\n🔬 Ablation parameter comparison:")
    print(f"   LSTM parameter reduction: {total_params_lstm - total_params_no_lstm:,} ({((total_params_lstm - total_params_no_lstm) / total_params_lstm * 100):.1f}%)")
    
    # 4. Test current frame only (no sequence)
    print(f"\n3. Test current frame only (no sequence)...")
    outputs_current_only = model_without_lstm(x_current, x_sequence=None, return_features=True)
    print(f"   Segmentation output shape: {outputs_current_only['segmentation'].shape}")
    print(f"   Classification output shape: {outputs_current_only['classification'].shape}")
    print(f"   LSTM features: {'None' if outputs_current_only['lstm_features'] is None else 'Present'}")
    

if __name__ == "__main__":
    test_model()



