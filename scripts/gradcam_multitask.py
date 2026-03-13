#!/usr/bin/env python3
"""
# Copyright (c) 2025, Shuxi. Inc. All Rights Reserved
# @brief     : Multi-Task Model Grad-CAM Visualization for Ultrasound Video Analysis
"""

import os
import sys
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import argparse
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use('Agg')  # Avoid Qt backend in headless env
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import cv2

from models.multitask_model import MultiTaskModel
from models.resunet_baseline import ResUNetBaseline
from datasets.dataset import UltrasoundDataset, apply_label_mapping, collate_fn


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD = np.array([0.229, 0.224, 0.225])


def denormalize(img_tensor):
    """Denormalize image to 0-1 range."""
    img = img_tensor.detach().cpu().numpy().transpose(1, 2, 0)
    img = (img * IMAGENET_STD) + IMAGENET_MEAN
    img = np.clip(img, 0, 1)
    return img


class GradCAMMultiFrame:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.activations = []
        self.gradients = []
        self.record_activations = True
        self._register_hooks()
    
    def _register_hooks(self):
        self.target_layer.register_forward_hook(self._forward_hook)
        self.target_layer.register_full_backward_hook(self._backward_hook)
    
    def _forward_hook(self, module, inputs, output):
        if self.record_activations:
            self.activations.append(output.detach())
    
    def _backward_hook(self, module, grad_input, grad_output):
        if self.record_activations and grad_output[0] is not None:
            self.gradients.append(grad_output[0].detach())
    
    def reset(self):
        self.activations = []
        self.gradients = []
        self.record_activations = True

    def _has_lstm(self):
        return any(isinstance(module, nn.LSTM) for module in self.model.modules())

    def _freeze_bn_stats(self):
        prev_states = []
        for module in self.model.modules():
            if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                prev_states.append((module, module.track_running_stats))
                module.track_running_stats = False
        return prev_states

    def _restore_bn_stats(self, prev_states):
        for module, prev_value in prev_states:
            module.track_running_stats = prev_value
    
    def generate(self, current_images, sequence_images, class_idx=None):
        self.reset()
        was_training = self.model.training
        bn_prev_states = self._freeze_bn_stats()
        has_lstm = self._has_lstm()

        try:
            if has_lstm:
                self.record_activations = False
                self.model.eval()
                with torch.no_grad():
                    outputs_eval = self.model(current_images, sequence_images)
                    logits_eval = outputs_eval['classification']
                    probs = F.softmax(logits_eval, dim=1)
                
                if class_idx is None:
                    class_idx = int(torch.argmax(probs, dim=1)[0].item())
                
                self.reset()
                self.record_activations = True
                self.model.train()
                outputs_train = self.model(current_images, sequence_images)
                logits_train = outputs_train['classification']
                self.model.zero_grad()
                logits_train[0, class_idx].backward(retain_graph=True)
            else:
                self.model.eval()
                outputs = self.model(current_images, sequence_images)
                logits = outputs['classification']
                probs = F.softmax(logits, dim=1)
                if class_idx is None:
                    class_idx = int(torch.argmax(probs, dim=1)[0].item())
                self.model.zero_grad()
                logits[0, class_idx].backward(retain_graph=True)
        finally:
            self.record_activations = True
            self._restore_bn_stats(bn_prev_states)
            self.model.train(was_training)
        
        cam_maps = []
        activations = self.activations
        gradients = self.gradients
        
        # Batch forward: activation shape [B*T, C, H, W]
        if len(activations) == 1 and len(gradients) == 1:
            act = activations[0]
            grad = gradients[0]
            if act.dim() == 4:
                batch_size = current_images.shape[0]
                seq_len = sequence_images.shape[1]
                if act.shape[0] == batch_size * seq_len:
                    act = act.view(batch_size, seq_len, act.shape[1], act.shape[2], act.shape[3])
                    grad = grad.view(batch_size, seq_len, grad.shape[1], grad.shape[2], grad.shape[3])
                    for t in range(seq_len):
                        activation = act[:, t]
                        gradient = grad[:, t]
                        weights = torch.mean(gradient, dim=(2, 3), keepdim=True)
                        cam = torch.sum(weights * activation, dim=1, keepdim=False)
                        cam = F.relu(cam)
                        cam = cam - cam.min()
                        if cam.max() > 0:
                            cam = cam / cam.max()
                        cam_maps.append(cam[0].cpu().numpy())
        
        # Loop forward or fallback
        if len(cam_maps) == 0:
            if len(activations) != len(gradients):
                n = min(len(activations), len(gradients))
                activations = activations[-n:]
                gradients = gradients[-n:]
            for activation, gradient in zip(activations, gradients):
                weights = torch.mean(gradient, dim=(2, 3), keepdim=True)
                cam = torch.sum(weights * activation, dim=1, keepdim=False)
                cam = F.relu(cam)
                cam = cam - cam.min()
                if cam.max() > 0:
                    cam = cam / cam.max()
                cam_maps.append(cam[0].cpu().numpy())
        
        return cam_maps, class_idx, probs[0].detach().cpu().numpy()


def load_model(model_path, num_seg_classes, num_clf_classes, sequence_length, backbone, lstm_hidden_dim,
               lstm_num_layers, lstm_clf_weight, lstm_seg_weight, use_lstm, sequence_feature_mode, device):
    if use_lstm:
        model = MultiTaskModel(
            num_classes_seg=num_seg_classes,
            num_classes_clf=num_clf_classes,
            sequence_length=sequence_length,
            backbone=backbone,
            lstm_hidden_dim=lstm_hidden_dim,
            lstm_num_layers=lstm_num_layers,
            lstm_clf_weight=lstm_clf_weight,
            lstm_seg_weight=lstm_seg_weight,
            use_lstm=True,
            sequence_feature_mode=sequence_feature_mode
        )
    else:
        model = ResUNetBaseline(
            num_classes_seg=num_seg_classes,
            num_classes_clf=num_clf_classes,
            backbone=backbone
        )
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()
    return model


def save_gradcam_visualization(sequence_images, current_image, cam_maps, class_names, pred_idx, probs, save_path):
    n_frames = len(cam_maps)
    fig, axes = plt.subplots(3, n_frames, figsize=(4 * n_frames, 12))
    if n_frames == 1:
        axes = axes.reshape(3, 1)
    
    for frame_idx in range(n_frames):
        if n_frames == 1:
            img = denormalize(current_image)
        else:
            img = denormalize(sequence_images[frame_idx])
        time_label = f"t-{n_frames - 1 - frame_idx}" if frame_idx < n_frames - 1 else "t"
        cam_map = cam_maps[frame_idx]
        
        ax_orig = axes[0, frame_idx]
        ax_orig.imshow(img)
        ax_orig.set_title(f'Frame {frame_idx + 1} ({time_label})')
        ax_orig.axis('off')
        
        ax_cam = axes[1, frame_idx]
        cam_resized = cv2.resize(cam_map, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
        ax_cam.imshow(cam_resized, cmap='jet')
        ax_cam.set_title('Grad-CAM')
        ax_cam.axis('off')
        
        ax_overlay = axes[2, frame_idx]
        cam_colored = cm.jet(cam_resized)[:, :, :3]
        overlay = 0.6 * img + 0.4 * cam_colored
        overlay = np.clip(overlay, 0, 1)
        ax_overlay.imshow(overlay)
        ax_overlay.set_title('Overlay')
        ax_overlay.axis('off')
    
    pred_class = class_names[pred_idx]
    prob_str = ', '.join([f'{name}: {prob:.3f}' for name, prob in zip(class_names, probs)])
    fig.suptitle(f'Predicted: {pred_class}\n{prob_str}', fontsize=12, y=0.98)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def save_gradcam_report(results, class_names, output_dir, timestamp):
    total = len(results)
    if total == 0:
        report_path = os.path.join(output_dir, f'gradcam_analysis_report_{timestamp}.txt')
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("No samples available, no statistics generated.\n")
        return report_path

    correct = sum(1 for r in results if r['is_correct'])
    accuracy = correct / total
    per_class = {name: {'total': 0, 'correct': 0} for name in class_names}
    for r in results:
        true_name = r['true_label']
        per_class[true_name]['total'] += 1
        if r['is_correct']:
            per_class[true_name]['correct'] += 1

    report_path = os.path.join(output_dir, f'gradcam_analysis_report_{timestamp}.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("Grad-CAM Results Report\n")
        f.write(f"Total samples: {total}\n")
        f.write(f"Overall accuracy: {accuracy:.4f}\n\n")
        f.write("Per-class accuracy:\n")
        for name in class_names:
            total_c = per_class[name]['total']
            correct_c = per_class[name]['correct']
            acc_c = (correct_c / total_c) if total_c > 0 else 0.0
            f.write(f"- {name}: {correct_c}/{total_c} = {acc_c:.4f}\n")
    return report_path


def main():
    parser = argparse.ArgumentParser(description='Multi-task Grad-CAM inference')
    parser.add_argument('--csv_file', type=str, required=True, help='CSV path (with split column)')
    parser.add_argument('--model_path', type=str, required=True, help='Model weights')
    parser.add_argument('--output_dir', type=str, required=True, help='Output directory')
    parser.add_argument('--sequence_length', type=int, default=5, help='Sequence length')
    parser.add_argument('--num_seg_classes', type=int, default=13, help='Segmentation classes')
    parser.add_argument('--backbone', type=str, default='resnet50', help='Backbone')
    parser.add_argument('--lstm_hidden_dim', type=int, default=256, help='LSTM hidden dim')
    parser.add_argument('--lstm_num_layers', type=int, default=3, help='LSTM layers')
    parser.add_argument('--lstm_clf_weight', type=float, default=1.0, help='LSTM weight in clf branch')
    parser.add_argument('--lstm_seg_weight', type=float, default=0.5, help='LSTM weight in seg branch')
    parser.add_argument('--use_lstm', action='store_true', default=True, help='Use LSTM')
    parser.add_argument('--no_lstm', dest='use_lstm', action='store_false', help='No LSTM')
    parser.add_argument('--sequence_feature_mode', type=str, default='loop',
                        choices=['loop', 'batch'],
                        help='Sequence features: loop=per-frame, batch=merge')
    parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'], help='Device')
    parser.add_argument('--drop_labels', type=str, default='', help='Labels to drop')
    parser.add_argument('--target_split', type=str, default='val', choices=['val', 'test'], help='Target split')
    parser.add_argument('--max_samples', type=int, default=50, help='Max samples')
    parser.add_argument('--split_mode', type=str, default='predefined',
                        choices=['predefined', 'all'],
                        help='Split mode: predefined=use split column, all=full data')
    parser.add_argument('--only_misclassified', action='store_true', help='Save only misclassified samples')
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    analysis_dir = os.path.join(args.output_dir, 'gradcam_analysis')
    os.makedirs(analysis_dir, exist_ok=True)
    drop_labels_list = [x.strip() for x in args.drop_labels.split(',') if x.strip()]
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    
    df = pd.read_csv(args.csv_file)
    df = apply_label_mapping(df, drop_labels=drop_labels_list)
    if args.split_mode == 'predefined':
        if 'split' not in df.columns:
            raise ValueError("CSV missing split column")
        df = df[df['split'] == args.target_split].reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)
    tmp_csv = f'/tmp/gradcam_{args.target_split}_{os.getpid()}.csv'
    df.to_csv(tmp_csv, index=False)
    
    dataset = UltrasoundDataset(
        csv_file=tmp_csv,
        sequence_length=args.sequence_length,
        mode='val',
        seg_ratio=1.0,
        use_medical_augmentation=False,
        augmentation_level='none',
        task_type='both',
        drop_labels=drop_labels_list
    )
    class_names = dataset.class_names
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=1, collate_fn=collate_fn)
    
    model = load_model(
        args.model_path, args.num_seg_classes, len(class_names),
        args.sequence_length, args.backbone, args.lstm_hidden_dim,
        args.lstm_num_layers, args.lstm_clf_weight, args.lstm_seg_weight,
        args.use_lstm, args.sequence_feature_mode, device
    )
    
    # Target layer: ResNet layer4
    target_layer = model.feature_extractor.backbone[-1]
    gradcam = GradCAMMultiFrame(model, target_layer)
    
    saved = 0
    results = []
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    for idx, batch in enumerate(tqdm(loader, desc="Processing samples")):
        if saved >= args.max_samples:
            break
        
        current_images = batch['current_images'].to(device)
        sequence_images = batch['sequence_images'].to(device)
        clf_labels = batch.get('clf_labels', None)
        image_paths = batch.get('image_paths', None)
        
        cam_maps, pred_idx, probs = gradcam.generate(current_images, sequence_images)
        true_idx = int(clf_labels[0].item()) if clf_labels is not None else -1
        is_correct = (true_idx == pred_idx) if true_idx >= 0 else False
        if args.only_misclassified and true_idx >= 0 and is_correct:
            continue
        
        seq_imgs = sequence_images[0].detach().cpu()
        cur_img = current_images[0].detach().cpu()
        base_name = None
        if image_paths and len(image_paths) > 0:
            base_name = os.path.basename(image_paths[0])
        if base_name:
            save_name = f'gradcam_sample_{idx:04d}_{base_name}'
        else:
            save_name = f'gradcam_{idx:04d}.png'
        save_path = os.path.join(analysis_dir, save_name)
        save_gradcam_visualization(seq_imgs, cur_img, cam_maps, class_names, pred_idx, probs, save_path)
        saved += 1

        result_row = {
            'sample_idx': idx,
            'image_path': image_paths[0] if image_paths else '',
            'true_label': class_names[true_idx] if true_idx >= 0 else 'unknown',
            'pred_label': class_names[pred_idx],
            'pred_prob': float(probs[pred_idx]),
            'is_correct': is_correct,
            'gradcam_path': save_path
        }
        for name, prob in zip(class_names, probs):
            result_row[f'prob_{name}'] = float(prob)
        results.append(result_row)
    
    results_path = os.path.join(analysis_dir, f'gradcam_results_{timestamp}.csv')
    pd.DataFrame(results).to_csv(results_path, index=False)
    report_path = save_gradcam_report(results, class_names, analysis_dir, timestamp)
    print(f"✅ Grad-CAM done. Saved: {saved}")
    print(f"📄 Results CSV: {results_path}")
    print(f"📄 Report: {report_path}")


if __name__ == '__main__':
    main()
