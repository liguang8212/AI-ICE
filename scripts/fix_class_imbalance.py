#!/usr/bin/env python3
"""
# Copyright (c) 2025, Shuxi. Inc. All Rights Reserved
# @brief     : Class Imbalance Analysis and Solution for Ultrasound Video Analysis
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns

def analyze_class_distribution(csv_file):
    """Analyze class distribution."""
    print("📊 Analyzing class distribution...")
    df = pd.read_csv(csv_file)
    
    clf_dist = df['clf_label'].value_counts()
    print("\nClassification label distribution:")
    print(clf_dist)
    print(f"\nClass proportion:")
    for label, count in clf_dist.items():
        print(f"  {label}: {count} ({count/len(df)*100:.2f}%)")
    
    seg_count = (df['seg_label'] != 'none').sum()
    print(f"\nSegmentation label stats:")
    print(f"  With seg: {seg_count} ({seg_count/len(df)*100:.2f}%)")
    print(f"  Without seg: {len(df)-seg_count} ({(len(df)-seg_count)/len(df)*100:.2f}%)")
    
    plt.figure(figsize=(10, 5))
    
    plt.subplot(1, 2, 1)
    clf_dist.plot(kind='bar')
    plt.title('Classification Label Distribution')
    plt.ylabel('Count')
    plt.xticks(rotation=45)
    
    plt.subplot(1, 2, 2)
    clf_dist.plot(kind='pie', autopct='%1.1f%%')
    plt.title('Classification Label Proportion')
    plt.ylabel('')
    
    plt.tight_layout()
    plt.savefig('class_distribution.png', dpi=300, bbox_inches='tight')
    print(f"\n📈 Distribution saved: class_distribution.png")
    
    return df, clf_dist

def calculate_class_weights(class_counts, method='inverse_freq'):
    """Compute class weights."""
    print(f"\n⚖️ Computing class weights (method: {method})...")
    
    if method == 'inverse_freq':
        total = class_counts.sum()
        weights = {}
        for class_name, count in class_counts.items():
            weights[class_name] = total / (len(class_counts) * count)
    
    elif method == 'effective_num':
        beta = 0.9999  # Closer to 1 = more focus on minority
        weights = {}
        for class_name, count in class_counts.items():
            effective_num = (1 - beta**count) / (1 - beta)
            weights[class_name] = 1.0 / effective_num
    
    elif method == 'sqrt':
        weights = {}
        for class_name, count in class_counts.items():
            weights[class_name] = 1.0 / np.sqrt(count)
    
    total_weight = sum(weights.values())
    for class_name in weights:
        weights[class_name] = weights[class_name] / total_weight * len(weights)
    
    print("\nComputed class weights:")
    for class_name, weight in weights.items():
        print(f"  {class_name}: {weight:.4f}")
    
    return weights

class FocalLoss(nn.Module):
    """Focal Loss for class imbalance."""
    def __init__(self, alpha=None, gamma=2, reduction='mean'):
        super().__init__()
        self.alpha = alpha  # Class weights
        self.gamma = gamma  # Focusing parameter
        self.reduction = reduction
        
    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        
        focal_loss = (1 - pt) ** self.gamma * ce_loss
        
        if self.alpha is not None:
            if isinstance(self.alpha, (float, int)):
                alpha_t = self.alpha
            else:
                alpha_t = self.alpha.gather(0, targets)
            focal_loss = alpha_t * focal_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

def create_weighted_sampler(df, class_column='clf_label'):
    """Create weighted sampler."""
    print("\n🎲 Creating weighted sampler...")
    
    class_counts = df[class_column].value_counts()
    class_weights = calculate_class_weights(class_counts, method='effective_num')
    
    class_to_idx = {name: idx for idx, name in enumerate(sorted(df[class_column].unique()))}
    
    sample_weights = []
    for _, row in df.iterrows():
        class_name = row[class_column]
        weight = class_weights[class_name]
        sample_weights.append(weight)
    
    sample_weights = torch.tensor(sample_weights, dtype=torch.float)
    
    from torch.utils.data import WeightedRandomSampler
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )
    
    print(f"  Sampler created. Samples: {len(sample_weights)}")
    print(f"  Weight range: [{sample_weights.min():.4f}, {sample_weights.max():.4f}]")
    
    return sampler, class_weights

def generate_training_config(csv_file):
    """Generate improved training config."""
    df, clf_dist = analyze_class_distribution(csv_file)
    
    print("\n🔧 Generating training config...")
    
    weights_inv = calculate_class_weights(clf_dist, method='inverse_freq')
    weights_eff = calculate_class_weights(clf_dist, method='effective_num')
    weights_sqrt = calculate_class_weights(clf_dist, method='sqrt')
    
    sampler, _ = create_weighted_sampler(df)
    
    config = {
        "data_analysis": {
            "total_samples": len(df),
            "class_distribution": clf_dist.to_dict(),
            "min_class": clf_dist.idxmin(),
            "min_class_samples": int(clf_dist.min()),
            "max_class": clf_dist.idxmax(),
            "max_class_samples": int(clf_dist.max()),
            "imbalance_ratio": float(clf_dist.max() / clf_dist.min())
        },
        "recommended_weights": {
            "inverse_frequency": {k: float(v) for k, v in weights_inv.items()},
            "effective_number": {k: float(v) for k, v in weights_eff.items()},
            "sqrt_balanced": {k: float(v) for k, v in weights_sqrt.items()}
        },
        "focal_loss_params": {
            "gamma": 2.0,
            "alpha": list(weights_eff.values())
        },
        "training_suggestions": {
            "use_weighted_sampler": True,
            "use_focal_loss": True,
            "augment_minority_class": True,
            "monitor_per_class_metrics": True,
            "early_stopping_metric": "min_class_f1",
            "batch_size": 16,
            "min_samples_per_class": 2
        }
    }
    
    import json
    with open('class_balance_config.json', 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"\n💾 Config saved: class_balance_config.json")
    
    return config

def create_balanced_loss_function(class_weights, use_focal=True):
    """Create balanced loss function."""
    if use_focal:
        weights_list = [class_weights[f'Class_{i}'] for i in range(len(class_weights))]
        alpha = torch.tensor(weights_list)
        
        return FocalLoss(alpha=alpha, gamma=2)
    else:
        weights_list = [class_weights[f'Class_{i}'] for i in range(len(class_weights))]
        weight = torch.tensor(weights_list)
        
        return nn.CrossEntropyLoss(weight=weight)

def main():
    csv_file = "data/data_v1.0/data_v1.0.csv"
    config = generate_training_config(csv_file)
    
    print("\n" + "="*60)
    print("📝 Suggested changes:")
    print("="*60)
    
    print("\n1. In scripts/train_with_logging.py, replace the loss:")
    print("""
# Replace classification loss
self.clf_criterion = FocalLoss(
    alpha=torch.tensor([{weights}]),
    gamma=2.0
)
""".format(weights=", ".join([f"{w:.4f}" for w in config['focal_loss_params']['alpha']])))
    
    print("\n2. In dataset.py create_data_loaders, add:")
    print("""
# Create weighted sampler
train_sampler = WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(train_dataset),
    replacement=True
)

# Modify DataLoader
train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    sampler=train_sampler,
    num_workers=num_workers,
    collate_fn=collate_fn,
    pin_memory=True
)
""")
    
    print("\n3. Monitor per-class performance:")
    print("""
# In training loop, focus on minority classes
if epoch % 5 == 0:
    # e.g. check precision/recall for minority in class_metrics
    pass
""")
    
    print("\n✅ These changes should improve minority class performance.")

if __name__ == "__main__":
    main()
