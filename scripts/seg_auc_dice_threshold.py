#!/usr/bin/env python3
"""
# Copyright (c) 2025, Shuxi. Inc. All Rights Reserved
# @brief     : Dice Threshold-Based Segmentation AUC Calculation for Ultrasound Video Analysis
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import auc
from scipy import interpolate
from tqdm import tqdm 


def calculate_dice(pred_mask, gt_mask):
    intersection = np.sum(pred_mask * gt_mask, dtype=np.int64)
    union = np.sum(pred_mask, dtype=np.int64) + np.sum(gt_mask, dtype=np.int64)
    if union == 0:
        return 1.0
    return 2.0 * intersection / union


def precompute_prediction_masks(pred_classes, num_classes):
    masks = {}
    for class_idx in range(1, num_classes + 1):
        masks[class_idx] = (pred_classes == class_idx).astype(np.uint8)
    return masks


def calculate_intersection_fps_dice_based(pred_masks, target_class_gt, target_class_idx, dice_threshold, num_classes):
    fp_count = 0
    for other_class_idx in range(1, num_classes + 1):
        if other_class_idx == target_class_idx:
            continue
        other_pred_mask = pred_masks[other_class_idx]
        dice_score = calculate_dice(other_pred_mask, target_class_gt)
        if dice_score > dice_threshold:
            fp_count += 1
    return fp_count


def process_samples(pred_classes, targets, dice_threshold, num_classes):
    metrics = {i: {'TP': 0, 'FN': 0, 'TN': 0, 'FP': 0} for i in range(1, num_classes + 1)}
    
    for i in range(pred_classes.shape[0]):
        pred_masks = precompute_prediction_masks(pred_classes[i], num_classes)
        target = targets[i]
        
        for class_idx in range(1, num_classes + 1):
            pred_mask = pred_masks[class_idx]
            gt_mask = (target == class_idx).astype(np.uint8)
            
            gt_pixels = np.sum(gt_mask, dtype=np.int64)
            has_gt_class = gt_pixels >= 1
            predicted_pixels = np.sum(pred_mask, dtype=np.int64)
            
            if has_gt_class:
                dice_score = calculate_dice(pred_mask, gt_mask)
                if dice_score >= dice_threshold:
                    metrics[class_idx]['TP'] += 1
                else:
                    metrics[class_idx]['FN'] += 1
                
                intersection_fp = calculate_intersection_fps_dice_based(
                    pred_masks, gt_mask, class_idx, dice_threshold, num_classes
                )
                metrics[class_idx]['FP'] += intersection_fp
            else:
                if predicted_pixels < 1:
                    metrics[class_idx]['TN'] += 1
                else:
                    metrics[class_idx]['FP'] += 1
    
    return metrics


def calculate_sensitivity_specificity(metrics):
    sensitivity = {}
    specificity = {}
    for class_idx, stats in metrics.items():
        TP = stats['TP']
        FN = stats['FN']
        TN = stats['TN']
        FP = stats['FP']
        sensitivity[class_idx] = TP / (TP + FN) if (TP + FN) > 0 else 0.0
        specificity[class_idx] = TN / (TN + FP) if (TN + FP) > 0 else 0.0
    return sensitivity, specificity


def main():
    parser = argparse.ArgumentParser(description='Segmentation AUC Calculation with Dice Threshold')
    parser.add_argument('--npz_path', type=str, required=True,
                        help='Path to segmentation_probabilities.npz')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Output directory')
    parser.add_argument('--num_classes', type=int, default=12,
                        help='Number of foreground classes (default: 12, background: 0)')
    parser.add_argument('--title', type=str, default='Segmentation AUC',
                        help='Figure title')
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    data = np.load(args.npz_path, allow_pickle=True)
    targets = data['targets']  # [N, H, W]
    if 'predictions' in data:
        pred_classes = data['predictions']
    else:
        probabilities = data['probabilities']
        pred_classes = np.argmax(probabilities, axis=1)
    
    dice_thresholds = np.arange(1.0, -0.01, -0.05)
    all_sensitivity = {i: [] for i in range(1, args.num_classes + 1)}
    all_specificity = {i: [] for i in range(1, args.num_classes + 1)}
    all_detailed_metrics = {}
    
    for dice_threshold in tqdm(dice_thresholds, desc="Processing thresholds"):
        metrics = process_samples(pred_classes, targets, dice_threshold, args.num_classes)
        sensitivity, specificity = calculate_sensitivity_specificity(metrics)
        for class_idx in range(1, args.num_classes + 1):
            all_sensitivity[class_idx].append(sensitivity[class_idx])
            all_specificity[class_idx].append(specificity[class_idx])
        all_detailed_metrics[f"threshold_{dice_threshold:.3f}"] = {
            'dice_threshold': float(dice_threshold),
            'metrics': metrics,
            'sensitivity': sensitivity,
            'specificity': specificity
        }
    
    class_names = {
        1: 'LA', 2: 'RA', 3: 'RV', 4: 'LV', 5: 'FO', 6: 'DAO',
        7: 'AO', 8: 'LSPV', 9: 'LAA', 10: 'LIPV', 11: 'CS', 12: 'RVOT'
    }
    
    plt.rcParams['font.family'] = 'DejaVu Sans'
    plt.rcParams['font.size'] = 14
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['savefig.dpi'] = 600
    plt.rcParams['figure.dpi'] = 150
    
    fig, ax = plt.subplots(1, 1, figsize=(12, 10))
    colors = plt.cm.tab20(np.linspace(0, 1, args.num_classes))
    
    auc_scores = {}
    for class_idx in tqdm(range(1, args.num_classes + 1), desc="Calculating AUC"):
        sensitivity_vals = np.array(all_sensitivity[class_idx])
        specificity_vals = np.array(all_specificity[class_idx])
        fpr = 1 - specificity_vals
        tpr = sensitivity_vals
        
        sorted_indices = np.argsort(fpr)
        fpr_sorted = fpr[sorted_indices]
        tpr_sorted = tpr[sorted_indices]
        
        fpr_final = np.concatenate([[0], fpr_sorted, [1]])
        tpr_final = np.concatenate([[0], tpr_sorted, [1]])
        
        unique_fpr, indices = np.unique(fpr_final, return_inverse=True)
        unique_tpr = np.zeros_like(unique_fpr)
        for i in range(len(unique_fpr)):
            mask = indices == i
            unique_tpr[i] = np.max(tpr_final[mask])
        
        auc_score = auc(unique_fpr, unique_tpr) if len(unique_fpr) > 1 else 0.0
        auc_scores[class_idx] = auc_score
        
        class_name = class_names.get(class_idx, f'Class_{class_idx}')
        if len(unique_fpr) > 3:
            fpr_interp = np.linspace(0, np.max(unique_fpr), 1000)
            f_interp = interpolate.interp1d(unique_fpr, unique_tpr, kind='linear',
                                            bounds_error=False, fill_value=(0, unique_tpr[-1]))
            tpr_interp = f_interp(fpr_interp)
            ax.plot(fpr_interp, tpr_interp, color=colors[class_idx - 1], linewidth=2.5,
                    label=f'{class_name} (AUC = {auc_score:.3f})', alpha=0.8)
        else:
            ax.plot(unique_fpr, unique_tpr, color=colors[class_idx - 1], linewidth=2.5,
                    marker='o', markersize=4, label=f'{class_name} (AUC = {auc_score:.3f})', alpha=0.8)
    
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1.5, alpha=0.6, label='Random_Classifier')
    ax.set_xlabel('1 - Specificity', fontsize=16, fontweight='bold')
    ax.set_ylabel('Sensitivity', fontsize=16, fontweight='bold')
    ax.set_title(args.title, fontsize=18, fontweight='bold', pad=20)
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=11,
              frameon=True, fancybox=True, shadow=True, ncol=1)
    ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    ax.set_xticks(np.arange(0, 1.1, 0.1))
    ax.set_yticks(np.arange(0, 1.1, 0.1))
    ax.set_xticks(np.arange(0, 1.05, 0.05), minor=True)
    ax.set_yticks(np.arange(0, 1.05, 0.05), minor=True)
    for spine in ax.spines.values():
        spine.set_linewidth(1.2)
    
    plt.tight_layout()
    png_path = os.path.join(args.output_dir, 'segmentation_auc_curves.png')
    pdf_path = os.path.join(args.output_dir, 'segmentation_auc_curves.pdf')
    svg_path = os.path.join(args.output_dir, 'segmentation_auc_curves.svg')
    eps_path = os.path.join(args.output_dir, 'segmentation_auc_curves.eps')
    plt.savefig(png_path, dpi=600, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.savefig(pdf_path, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.savefig(svg_path, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.savefig(eps_path, bbox_inches='tight', facecolor='white', edgecolor='none')
    
    mean_auc = float(np.mean(list(auc_scores.values()))) if auc_scores else 0.0
    results = {
        'experiment_info': {
            'npz_path': args.npz_path,
            'dice_thresholds': dice_thresholds.tolist(),
            'num_classes': args.num_classes,
            'fp_logic': 'dice_based_intersection'
        },
        'auc_scores': {int(k): float(v) for k, v in auc_scores.items()},
        'mean_auc': mean_auc,
        'class_names': class_names,
        'sensitivity_by_class': {int(k): [float(x) for x in v] for k, v in all_sensitivity.items()},
        'specificity_by_class': {int(k): [float(x) for x in v] for k, v in all_specificity.items()},
        'detailed_metrics_by_threshold': all_detailed_metrics
    }
    
    results_path = os.path.join(args.output_dir, 'segmentation_auc_results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"✅ AUC results saved to: {results_path}")
    print(f"✅ Curve figure saved to: {png_path}")
    print(f"Mean AUC: {mean_auc:.4f}")


if __name__ == '__main__':
    main()
