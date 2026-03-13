#!/usr/bin/env python3
"""
# Copyright (c) 2025, Shuxi. Inc. All Rights Reserved
# @brief     : Visualize Predictions for Ultrasound Video Analysis
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
import numpy as np
import matplotlib.pyplot as plt
from datasets.dataset import create_data_loaders
from models.multitask_model import MultiTaskModel

def visualize_predictions():
    """Visualize prediction results."""
    
    train_loader, val_loader, num_classes = create_data_loaders(
        csv_file=os.path.join(PROJECT_ROOT, 'data', 'sample_data.csv'),
        batch_size=4,
        sequence_length=5,
        seg_ratio=0.6,
        val_split=0.2,
        num_workers=4
    )
    
    model = MultiTaskModel(
        num_classes_seg=13,
        num_classes_clf=num_classes,
        sequence_length=5
    )
    
    # Load trained model if available:
    # checkpoint = torch.load('path/to/checkpoint.pth')
    # model.load_state_dict(checkpoint['model_state_dict'])
    
    model.eval()
    
    for batch in val_loader:
        current_images = batch['current_images']
        sequence_images = batch['sequence_images']
        seg_masks = batch['seg_masks']
        
        with torch.no_grad():
            outputs = model(current_images, sequence_images)
            pred_masks = outputs['segmentation'].argmax(dim=1)
        
        fig, axes = plt.subplots(4, 3, figsize=(15, 20))
        
        for i in range(4):
            img = current_images[i].permute(1, 2, 0).numpy()
            axes[i, 0].imshow(img)
            axes[i, 0].set_title(f'Sample {i+1} - Original')
            axes[i, 0].axis('off')
            
            true_mask = seg_masks[i].numpy()
            axes[i, 1].imshow(true_mask, cmap='tab20')
            axes[i, 1].set_title(f'Sample {i+1} - Ground Truth')
            axes[i, 1].axis('off')
            
            pred_mask = pred_masks[i].numpy()
            axes[i, 2].imshow(pred_mask, cmap='tab20')
            axes[i, 2].set_title(f'Sample {i+1} - Prediction')
            axes[i, 2].axis('off')
        
        plt.tight_layout()
        plt.savefig('prediction_visualization.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        break

if __name__ == "__main__":
    visualize_predictions()
