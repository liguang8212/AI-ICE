#!/usr/bin/env python3
"""
# Copyright (c) 2025, Shuxi. Inc. All Rights Reserved
# @brief     : Noise Occlusion Experiment for Ultrasound Video Analysis
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import argparse
import numpy as np
import torch
import pandas as pd
from tqdm import tqdm
from torch.utils.data import DataLoader
import torch.nn.functional as F
import matplotlib

# Force a headless-safe backend to avoid Qt/xcb crashes on servers.
os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from models.multitask_model import MultiTaskModel
from models.resunet_baseline import ResUNetBaseline
from datasets.dataset import UltrasoundDataset, apply_label_mapping, collate_fn
from metrics.enhanced_metrics import EnhancedMetrics


def apply_random_occlusion(images, occlusion_ratio):
    """Apply random pixel occlusion to all channels."""
    if occlusion_ratio <= 0.0:
        return images
    
    occluded = images.clone()
    b, c, h, w = occluded.shape
    total_pixels = h * w
    num_occluded = int(total_pixels * occlusion_ratio)
    
    for i in range(b):
        indices = torch.randperm(total_pixels, device=occluded.device)[:num_occluded]
        row_idx = indices // w
        col_idx = indices % w
        occluded[i, :, row_idx, col_idx] = 0.0
    return occluded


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


def build_dataset(csv_file, split, sequence_length, drop_labels_list, split_mode='predefined'):
    df = pd.read_csv(csv_file)
    df = apply_label_mapping(df, drop_labels=drop_labels_list)
    if split_mode == 'predefined':
        if 'split' in df.columns:
            df = df[df['split'] == split].reset_index(drop=True)
        else:
            raise ValueError("CSV missing split column for occlusion experiment")
    else:
        df = df.reset_index(drop=True)
    
    tmp_csv = f'/tmp/occlusion_{split}_{os.getpid()}.csv'
    df.to_csv(tmp_csv, index=False)
    dataset = UltrasoundDataset(
        csv_file=tmp_csv,
        sequence_length=sequence_length,
        mode='val',
        seg_ratio=1.0,
        use_medical_augmentation=False,
        augmentation_level='none',
        task_type='both',
        drop_labels=drop_labels_list
    )
    return dataset


def run_occlusion_on_loader(model, loader, class_names, occlusion_ratio, use_lstm, device):
    all_preds = []
    all_targets = []
    all_probs = []
    
    with torch.no_grad():
        for batch in loader:
            current_images = batch['current_images'].to(device)
            sequence_images = batch['sequence_images'].to(device)
            clf_labels = batch['clf_labels'].to(device)
            
            current_images = apply_random_occlusion(current_images, occlusion_ratio)
            
            if use_lstm:
                sequence_images[:, -1] = apply_random_occlusion(sequence_images[:, -1], occlusion_ratio)
            
            outputs = model(current_images, sequence_images)
            probs = F.softmax(outputs['classification'], dim=1)
            preds = outputs['classification'].argmax(dim=1)
            
            all_preds.append(preds.detach().cpu())
            all_targets.append(clf_labels.detach().cpu())
            all_probs.append(probs.detach().cpu())
    
    all_preds = torch.cat(all_preds, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    all_probs = torch.cat(all_probs, dim=0)
    
    metrics = EnhancedMetrics(
        num_classes_clf=len(class_names),
        num_classes_seg=1,
        class_names_clf=class_names
    )
    clf_metrics = metrics.calculate_classification_metrics(all_preds, all_targets, all_probs)
    return clf_metrics


def summarize_macro_metrics(clf_metrics):
    class_metrics = clf_metrics.get('class_metrics', {})
    if not class_metrics:
        return {
            'macro_sensitivity': 0.0,
            'macro_specificity': 0.0,
            'macro_auc': clf_metrics.get('auc_scores', {}).get('overall', 0.0)
        }
    sensitivities = [m.get('sensitivity', 0.0) for m in class_metrics.values()]
    specificities = [m.get('specificity', 0.0) for m in class_metrics.values()]
    macro_sensitivity = float(np.mean(sensitivities)) if sensitivities else 0.0
    macro_specificity = float(np.mean(specificities)) if specificities else 0.0
    macro_auc = clf_metrics.get('auc_scores', {}).get('overall', 0.0)
    return {
        'macro_sensitivity': macro_sensitivity,
        'macro_specificity': macro_specificity,
        'macro_auc': macro_auc
    }


def plot_occlusion_curves(results_by_ratio, output_path, title):
    ratios = [r * 100 for r in results_by_ratio.keys()]
    accuracy = [v['overall_accuracy'] for v in results_by_ratio.values()]
    macro_sens = [v['macro_sensitivity'] for v in results_by_ratio.values()]
    macro_spec = [v['macro_specificity'] for v in results_by_ratio.values()]
    macro_auc = [v['macro_auc'] for v in results_by_ratio.values()]
    
    plt.rcParams['font.family'] = 'DejaVu Sans'
    plt.rcParams['font.size'] = 12
    plt.rcParams['axes.unicode_minus'] = False
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle(title, fontsize=16, fontweight='bold')
    
    axes[0, 0].plot(ratios, accuracy, marker='o', linewidth=2)
    axes[0, 0].set_title('Accuracy', fontweight='bold')
    axes[0, 0].set_xlabel('Occlusion Ratio (%)')
    axes[0, 0].set_ylabel('Overall Accuracy')
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].plot(ratios, macro_sens, marker='o', linewidth=2)
    axes[0, 1].set_title('Sensitivity', fontweight='bold')
    axes[0, 1].set_xlabel('Occlusion Ratio (%)')
    axes[0, 1].set_ylabel('Macro Sensitivity')
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[1, 0].plot(ratios, macro_spec, marker='o', linewidth=2)
    axes[1, 0].set_title('Specificity', fontweight='bold')
    axes[1, 0].set_xlabel('Occlusion Ratio (%)')
    axes[1, 0].set_ylabel('Macro Specificity')
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].plot(ratios, macro_auc, marker='o', linewidth=2)
    axes[1, 1].set_title('AUC', fontweight='bold')
    axes[1, 1].set_xlabel('Occlusion Ratio (%)')
    axes[1, 1].set_ylabel('Macro AUC')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Multi-task random occlusion experiment (classification)')
    parser.add_argument('--csv_file', type=str, required=True, help='CSV with split column')
    parser.add_argument('--model_path', type=str, required=True, help='Model weights path')
    parser.add_argument('--output_dir', type=str, required=True, help='Output directory')
    parser.add_argument('--sequence_length', type=int, default=5, help='Sequence length')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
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
    parser.add_argument('--split_mode', type=str, default='predefined',
                        choices=['predefined', 'all'],
                        help='Split mode: predefined=use split column, all=full data')
    parser.add_argument('--occlusion_ratios', type=str, default='0,0.05,0.1,0.15,0.2',
                        help='Occlusion ratios, comma-separated')
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    drop_labels_list = [x.strip() for x in args.drop_labels.split(',') if x.strip()]
    occlusion_ratios = [float(x.strip()) for x in args.occlusion_ratios.split(',') if x.strip()]
    
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    
    datasets = {}
    if args.split_mode == 'predefined':
        datasets['val'] = build_dataset(args.csv_file, 'val', args.sequence_length, drop_labels_list, args.split_mode)
        datasets['test'] = build_dataset(args.csv_file, 'test', args.sequence_length, drop_labels_list, args.split_mode)
    else:
        datasets['all'] = build_dataset(args.csv_file, None, args.sequence_length, drop_labels_list, args.split_mode)
    
    loaders = {
        name: DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=2, collate_fn=collate_fn)
        for name, ds in datasets.items()
    }
    class_names = next(iter(datasets.values())).class_names
    
    model = load_model(
        args.model_path, args.num_seg_classes, len(class_names),
        args.sequence_length, args.backbone, args.lstm_hidden_dim,
        args.lstm_num_layers, args.lstm_clf_weight, args.lstm_seg_weight,
        args.use_lstm, args.sequence_feature_mode, device
    )
    
    summary_rows = []
    for name, loader in tqdm(loaders.items(), desc="Processing datasets"):
        results_by_ratio = {}
        for ratio in tqdm(occlusion_ratios, desc="Processing occlusion ratios"):
            clf_metrics = run_occlusion_on_loader(model, loader, class_names, ratio, args.use_lstm, device)
            macro = summarize_macro_metrics(clf_metrics)
            results_by_ratio[ratio] = {
                'overall_accuracy': clf_metrics['overall_accuracy'],
                **macro
            }
            summary_rows.append({
                'dataset': name,
                'occlusion_ratio': ratio,
                'overall_accuracy': clf_metrics['overall_accuracy'],
                'macro_sensitivity': macro['macro_sensitivity'],
                'macro_specificity': macro['macro_specificity'],
                'macro_auc': macro['macro_auc']
            })
        
        fig_path = os.path.join(args.output_dir, f'occlusion_curves_{name}.png')
        plot_occlusion_curves(results_by_ratio, fig_path, f'Occlusion Experiment ({name})')
    
    summary_df = pd.DataFrame(summary_rows)
    summary_path = os.path.join(args.output_dir, 'occlusion_summary.csv')
    summary_df.to_csv(summary_path, index=False)
    print(f"✅ Occlusion experiment done. Summary: {summary_path}")


if __name__ == '__main__':
    main()
