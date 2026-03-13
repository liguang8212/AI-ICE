#!/usr/bin/env python3
"""
# Copyright (c) 2025, Shuxi. Inc. All Rights Reserved
# @brief     : Expert Comparison AUC Calculation for Ultrasound Video Analysis
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import json
import argparse
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from sklearn.metrics import auc, cohen_kappa_score
from scipy import interpolate


def load_nifti_data(file_path):
    print(f"Loading: {file_path}")
    nii = nib.load(file_path)
    data = nii.get_fdata().astype(np.uint8)
    print(f"Data shape: {data.shape}")
    print(f"Unique values: {np.unique(data)}")
    return data


def calculate_dice(pred_mask, gt_mask):
    intersection = np.sum(pred_mask * gt_mask, dtype=np.int64)
    union = np.sum(pred_mask, dtype=np.int64) + np.sum(gt_mask, dtype=np.int64)
    if union == 0:
        return 1.0
    return 2.0 * intersection / union


def precompute_prediction_masks(pred_data, num_classes=12):
    masks = {}
    for class_idx in range(1, num_classes + 1):
        masks[class_idx] = (pred_data == class_idx).astype(np.uint8)
    return masks


def calculate_intersection_fps_dice_based(pred_masks, target_class_gt, target_class_idx, dice_threshold, num_classes=12):
    fp_count = 0
    for other_class_idx in range(1, num_classes + 1):
        if other_class_idx == target_class_idx:
            continue
        other_pred_mask = pred_masks[other_class_idx]
        dice_score = calculate_dice(other_pred_mask, target_class_gt)
        if dice_score > dice_threshold:
            fp_count += 1
    return fp_count


def process_volume_for_threshold(pred_data, gt_data, dice_threshold, num_classes=12):
    metrics = {i: {'TP': 0, 'FN': 0, 'TN': 0, 'FP': 0} for i in range(1, num_classes + 1)}
    pred_masks = precompute_prediction_masks(pred_data, num_classes)
    total_slices = pred_data.shape[2]
    
    for slice_idx in range(total_slices):
        pred_slice_masks = {i: pred_masks[i][:, :, slice_idx] for i in range(1, num_classes + 1)}
        gt_slice = gt_data[:, :, slice_idx]
        
        for class_idx in range(1, num_classes + 1):
            pred_mask = pred_slice_masks[class_idx]
            gt_mask = (gt_slice == class_idx).astype(np.uint8)
            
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
                    pred_slice_masks, gt_mask, class_idx, dice_threshold, num_classes
                )
                metrics[class_idx]['FP'] += intersection_fp
            else:
                if predicted_pixels < 1:
                    metrics[class_idx]['TN'] += 1
                else:
                    metrics[class_idx]['FP'] += 1
    return metrics


def calculate_all_metrics(metrics):
    accuracy = {}
    sensitivity = {}
    specificity = {}
    for class_idx, stats in metrics.items():
        TP = stats['TP']
        FN = stats['FN']
        TN = stats['TN']
        FP = stats['FP']
        total = TP + FN + TN + FP
        accuracy[class_idx] = (TP + TN) / total if total > 0 else 0.0
        sensitivity[class_idx] = TP / (TP + FN) if (TP + FN) > 0 else 0.0
        specificity[class_idx] = TN / (TN + FP) if (TN + FP) > 0 else 0.0
    return accuracy, sensitivity, specificity


def calculate_kappa_coefficient(pred_data, gt_data, num_classes=12):
    total_slices = pred_data.shape[2]
    overall_pred_labels = []
    overall_gt_labels = []
    per_class_pred = {i: [] for i in range(1, num_classes + 1)}
    per_class_gt = {i: [] for i in range(1, num_classes + 1)}
    
    for slice_idx in range(total_slices):
        pred_slice = pred_data[:, :, slice_idx]
        gt_slice = gt_data[:, :, slice_idx]
        
        pred_counts = np.bincount(pred_slice.flatten(), minlength=num_classes + 1)
        gt_counts = np.bincount(gt_slice.flatten(), minlength=num_classes + 1)
        
        pred_dominant = np.argmax(pred_counts[1:]) + 1 if np.sum(pred_counts[1:]) > 0 else 0
        gt_dominant = np.argmax(gt_counts[1:]) + 1 if np.sum(gt_counts[1:]) > 0 else 0
        
        overall_pred_labels.append(pred_dominant)
        overall_gt_labels.append(gt_dominant)
        
        for class_idx in range(1, num_classes + 1):
            pred_present = int(np.sum(pred_slice == class_idx) >= 1)
            gt_present = int(np.sum(gt_slice == class_idx) >= 1)
            per_class_pred[class_idx].append(pred_present)
            per_class_gt[class_idx].append(gt_present)
    
    try:
        overall_kappa = cohen_kappa_score(overall_gt_labels, overall_pred_labels)
    except Exception:
        overall_kappa = 0.0
    
    per_class_kappa = {}
    for class_idx in range(1, num_classes + 1):
        pred_presence = np.array(per_class_pred[class_idx])
        gt_presence = np.array(per_class_gt[class_idx])
        if np.sum(gt_presence) == 0:
            per_class_kappa[class_idx] = 0.0
            continue
        if len(np.unique(pred_presence)) == 1 and len(np.unique(gt_presence)) == 1:
            per_class_kappa[class_idx] = 1.0 if pred_presence[0] == gt_presence[0] else 0.0
        else:
            try:
                per_class_kappa[class_idx] = cohen_kappa_score(gt_presence, pred_presence)
            except Exception:
                per_class_kappa[class_idx] = 0.0
    
    return overall_kappa, per_class_kappa


def main():
    parser = argparse.ArgumentParser(description='Expert Comparison AUC Calculation')
    parser.add_argument('--pred_nifti', type=str, required=True, help='Predicted NIFTI file')
    parser.add_argument('--gt_nifti', type=str, required=True, help='Expert-annotated NIFTI file')
    parser.add_argument('--output_dir', type=str, required=True, help='Output directory')
    parser.add_argument('--num_classes', type=int, default=12, help='Number of foreground classes')
    parser.add_argument('--title', type=str, default='Expert Annotation Comparison', help='Figure title')
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    pred_data = load_nifti_data(args.pred_nifti)
    gt_data = load_nifti_data(args.gt_nifti)
    if pred_data.shape != gt_data.shape:
        raise ValueError(f"Shape mismatch - Pred: {pred_data.shape}, GT: {gt_data.shape}")
    
    dice_thresholds = np.arange(1.0, -0.01, -0.05)
    all_accuracy = {i: [] for i in range(1, args.num_classes + 1)}
    all_sensitivity = {i: [] for i in range(1, args.num_classes + 1)}
    all_specificity = {i: [] for i in range(1, args.num_classes + 1)}
    all_detailed_metrics = {}
    
    overall_kappa, per_class_kappa = calculate_kappa_coefficient(pred_data, gt_data, args.num_classes)
    
    for dice_threshold in dice_thresholds:
        metrics = process_volume_for_threshold(pred_data, gt_data, dice_threshold, args.num_classes)
        accuracy, sensitivity, specificity = calculate_all_metrics(metrics)
        for class_idx in range(1, args.num_classes + 1):
            all_accuracy[class_idx].append(accuracy[class_idx])
            all_sensitivity[class_idx].append(sensitivity[class_idx])
            all_specificity[class_idx].append(specificity[class_idx])
        all_detailed_metrics[f"threshold_{dice_threshold:.3f}"] = {
            'dice_threshold': float(dice_threshold),
            'metrics': metrics,
            'accuracy': accuracy,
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
    for class_idx in range(1, args.num_classes + 1):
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
    
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1.5, alpha=0.6, label='Random')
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
    png_path = os.path.join(args.output_dir, 'expert_auc_curves.png')
    pdf_path = os.path.join(args.output_dir, 'expert_auc_curves.pdf')
    svg_path = os.path.join(args.output_dir, 'expert_auc_curves.svg')
    eps_path = os.path.join(args.output_dir, 'expert_auc_curves.eps')
    plt.savefig(png_path, dpi=600, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.savefig(pdf_path, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.savefig(svg_path, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.savefig(eps_path, bbox_inches='tight', facecolor='white', edgecolor='none')
    
    mean_auc = float(np.mean(list(auc_scores.values()))) if auc_scores else 0.0
    mean_kappa = float(np.mean(list(per_class_kappa.values()))) if per_class_kappa else 0.0
    
    results = {
        'experiment_info': {
            'pred_nifti': args.pred_nifti,
            'gt_nifti': args.gt_nifti,
            'dice_thresholds': dice_thresholds.tolist(),
            'num_classes': args.num_classes,
            'fp_logic': 'dice_based_intersection',
            'kappa_calculation': 'contour_level_slice_wise_presence'
        },
        'kappa_scores': {
            'overall_kappa': float(overall_kappa),
            'per_class_kappa': {int(k): float(v) for k, v in per_class_kappa.items()},
            'mean_kappa': mean_kappa
        },
        'auc_scores': {int(k): float(v) for k, v in auc_scores.items()},
        'mean_auc': mean_auc,
        'class_names': class_names,
        'accuracy_by_class': {int(k): [float(x) for x in v] for k, v in all_accuracy.items()},
        'sensitivity_by_class': {int(k): [float(x) for x in v] for k, v in all_sensitivity.items()},
        'specificity_by_class': {int(k): [float(x) for x in v] for k, v in all_specificity.items()},
        'detailed_metrics_by_threshold': all_detailed_metrics
    }
    
    results_path = os.path.join(args.output_dir, 'expert_annotation_results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"✅ Results saved to: {results_path}")
    print(f"Overall Kappa: {overall_kappa:.4f}")
    print(f"Mean AUC: {mean_auc:.4f}")


if __name__ == '__main__':
    main()
