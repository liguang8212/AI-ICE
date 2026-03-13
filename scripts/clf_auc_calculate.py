# -*- coding: utf-8 -*-
"""
# Copyright (c) 2025, Shuxi. Inc. All Rights Reserved
# @brief     : Multi-Class ROC/AUC Calculation Script for Classification
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import argparse
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional, Dict
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_curve, auc

_LABEL_CANDIDATES = ['label', 'target', 'y', 'gt', 'class', 'truth', 'y_true']
_PROB_KEYWORDS = ['prob', 'score', 'softmax', 'logit', 'p_', 'probability']
_IGNORE_COL_KEYWORDS = ['id', 'uid', 'case', 'study', 'slice', 'index', 'fold', 'epoch', 'iter', 'step', 'loss', 'acc', 'accuracy']


def _find_label_column(df: pd.DataFrame) -> str:
    cols_lower = {c.lower(): c for c in df.columns}
    for key in _LABEL_CANDIDATES:
        if key in cols_lower:
            return cols_lower[key]
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            nunique = df[c].nunique(dropna=True)
            if 2 <= nunique <= 1000:
                return c
    for c in df.columns:
        if pd.api.types.is_integer_dtype(df[c]):
            nunique = int(pd.Series(df[c]).nunique(dropna=True))
            if 2 <= nunique <= 1000:
                return c
    raise RuntimeError('Unable to locate a label column. Please set it explicitly.')


def _is_prob_like_series(s: pd.Series) -> bool:
    if not pd.api.types.is_numeric_dtype(s):
        return False
    vals = s.astype(float)
    finite = np.isfinite(vals.values)
    if finite.sum() == 0:
        return False
    v = vals.values[finite]
    frac_in_01 = np.mean((v >= -1e-6) & (v <= 1 + 1e-6))
    return frac_in_01 > 0.95


def _name_suggests_prob(col: str) -> bool:
    l = col.lower()
    if any(k in l for k in _IGNORE_COL_KEYWORDS):
        return False
    return any(k in l for k in _PROB_KEYWORDS)


def _detect_prob_columns(df: pd.DataFrame, label_col: str, classes: List[str]) -> List[str]:
    prob_cols_name = [c for c in df.columns if c != label_col and _name_suggests_prob(c) and _is_prob_like_series(df[c])]
    if len(prob_cols_name) >= 2:
        name_map = {c.lower(): c for c in df.columns}
        cols_by_class = []
        matched = 0
        for cls in classes:
            if cls.lower() in name_map and _is_prob_like_series(df[name_map[cls.lower()]]):
                cols_by_class.append(name_map[cls.lower()])
                matched += 1
            else:
                candidates = [pc for pc in prob_cols_name if cls.lower() in pc.lower()]
                if len(candidates) == 1:
                    cols_by_class.append(candidates[0])
                    matched += 1
        if matched >= 2:
            used = set(cols_by_class)
            rest = [c for c in prob_cols_name if c not in used]
            return cols_by_class + rest
        return prob_cols_name
    
    direct_cols = [c for c in df.columns if c != label_col and c in classes and _is_prob_like_series(df[c])]
    if len(direct_cols) >= 2:
        return direct_cols
    
    numeric_01_cols = [c for c in df.columns if c != label_col and _is_prob_like_series(df[c]) and not any(k in c.lower() for k in _IGNORE_COL_KEYWORDS)]
    if len(numeric_01_cols) >= 2:
        row_sum = df[numeric_01_cols].astype(float).sum(axis=1)
        mean_sum = float(np.nanmean(row_sum))
        if 0.95 <= mean_sum <= 1.05:
            return numeric_01_cols
        print('[Warn] Selected numeric [0,1] columns whose row-sum is not ~1. Proceeding anyway.')
        return numeric_01_cols
    
    raise RuntimeError('Unable to detect probability columns. Please rename or specify them.')


def _align_prob_scores(df: pd.DataFrame, prob_cols: List[str], label_col: str, classes: List[str]) -> Tuple[np.ndarray, List[str]]:
    col_lower_map = {c.lower(): c for c in prob_cols}
    ordered_cols: List[str] = []
    matched = 0
    for cls in classes:
        if cls.lower() in col_lower_map:
            ordered_cols.append(col_lower_map[cls.lower()])
            matched += 1
        else:
            hits = [c for c in prob_cols if cls.lower() in c.lower()]
            if len(hits) == 1:
                ordered_cols.append(hits[0])
                matched += 1
    if matched >= 2:
        used = set(ordered_cols)
        rest = [c for c in prob_cols if c not in used]
        ordered_cols.extend(rest)
    else:
        ordered_cols = prob_cols
    
    scores = df[ordered_cols].astype(float).values
    return scores, ordered_cols


def main():
    parser = argparse.ArgumentParser(description='Classification AUC Calculation')
    parser.add_argument('--csv_path', type=str, required=True, help='Path to classification prediction CSV')
    parser.add_argument('--output_dir', type=str, required=True, help='Output directory')
    parser.add_argument('--title', type=str, default='Classification AUC', help='Figure title')
    parser.add_argument('--expected_num_classes', type=int, default=None, help='Expected number of classes (optional)')
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    df = pd.read_csv(args.csv_path)
    label_col = _find_label_column(df)
    y_raw = df[label_col].astype(str).fillna('')
    classes = sorted(y_raw.unique().tolist())
    if args.expected_num_classes is not None and len(classes) != args.expected_num_classes:
        print(f'[Warn] Detected {len(classes)} classes, expected {args.expected_num_classes}. Using detected set: {classes}')
    
    prob_cols = _detect_prob_columns(df, label_col, classes)
    if len(prob_cols) > len(classes):
        prob_cols = prob_cols[:len(classes)]
    
    y_scores, ordered_prob_cols = _align_prob_scores(df, prob_cols, label_col, classes)
    Y = label_binarize(y_raw, classes=classes)
    if Y.shape[1] != len(ordered_prob_cols):
        min_k = min(Y.shape[1], len(ordered_prob_cols))
        Y = Y[:, :min_k]
        ordered_prob_cols = ordered_prob_cols[:min_k]
        classes = classes[:min_k]
        y_scores = y_scores[:, :min_k]
    
    roc_dict: Dict[str, Tuple[np.ndarray, np.ndarray, float]] = {}
    valid_classes: List[str] = []
    for i, cls in enumerate(classes):
        y_true_i = Y[:, i]
        pos = int(y_true_i.sum())
        if pos == 0 or pos == y_true_i.shape[0]:
            print(f'[Warn] Class {cls}: insufficient positives/negatives, skip ROC/AUC')
            continue
        fpr, tpr, _ = roc_curve(y_true_i, y_scores[:, i])
        auc_i = auc(fpr, tpr)
        roc_dict[cls] = (fpr, tpr, auc_i)
        valid_classes.append(cls)
    
    plt.rcParams['font.family'] = 'DejaVu Sans'
    plt.rcParams['font.size'] = 14
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['savefig.dpi'] = 600
    plt.rcParams['figure.dpi'] = 150
    
    fig, ax = plt.subplots(1, 1, figsize=(12, 10))
    colors = plt.cm.tab10(np.linspace(0, 1, max(10, len(valid_classes))))
    
    for idx, cls in enumerate(valid_classes):
        fpr, tpr, auc_i = roc_dict[cls]
        ax.plot(fpr, tpr, color=colors[idx], linewidth=2.5, alpha=0.8,
                label=f'{cls} (AUC={auc_i:.3f})')
    
    ax.plot([0, 1], [0, 1], linestyle='--', color='gray', linewidth=2.0, alpha=0.7)
    ax.set_xlabel('1 - Specificity', fontsize=16, fontweight='bold')
    ax.set_ylabel('Sensitivity', fontsize=16, fontweight='bold')
    ax.set_title(args.title, fontsize=18, fontweight='bold', pad=20)
    ax.legend(loc='lower right', fontsize=11, frameon=True, fancybox=True,
              shadow=True, framealpha=0.9, facecolor='white', edgecolor='gray')
    ax.grid(True, linestyle='-', alpha=0.3, color='gray', linewidth=0.5)
    ax.set_axisbelow(True)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.set_xticks(np.arange(0, 1.1, 0.1))
    ax.set_yticks(np.arange(0, 1.1, 0.1))
    ax.set_xticks(np.arange(0.05, 1.0, 0.1), minor=True)
    ax.set_yticks(np.arange(0.05, 1.0, 0.1), minor=True)
    for spine in ax.spines.values():
        spine.set_linewidth(1.2)
        spine.set_color('black')
    plt.tight_layout()
    
    png_path = os.path.join(args.output_dir, 'classification_auc_curves.png')
    pdf_path = os.path.join(args.output_dir, 'classification_auc_curves.pdf')
    svg_path = os.path.join(args.output_dir, 'classification_auc_curves.svg')
    eps_path = os.path.join(args.output_dir, 'classification_auc_curves.eps')
    
    plt.savefig(png_path, dpi=600, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.savefig(pdf_path, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.savefig(svg_path, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.savefig(eps_path, bbox_inches='tight', facecolor='white', edgecolor='none')
    
    auc_values = [roc_dict[cls][2] for cls in valid_classes]
    mean_auc = float(np.mean(auc_values)) if auc_values else 0.0
    
    results = {
        'classes': valid_classes,
        'auc_scores': {cls: float(roc_dict[cls][2]) for cls in valid_classes},
        'mean_auc': mean_auc
    }
    results_path = os.path.join(args.output_dir, 'classification_auc_results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"✅ AUC results saved to: {results_path}")
    print(f"Mean AUC: {mean_auc:.4f}")


if __name__ == '__main__':
    main()
