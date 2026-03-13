#!/usr/bin/env python3
"""
# Copyright (c) 2025, Shuxi. Inc. All Rights Reserved
# @brief     : Multi-Task Model Inference and Metrics Calculation for Ultrasound Video Analysis
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
import torch.nn.functional as F
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import json
import warnings
from tqdm import tqdm
import cv2
from sklearn.metrics import confusion_matrix
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend

warnings.filterwarnings("ignore")

from models.multitask_model import MultiTaskModel
from models.resunet_baseline import ResUNetBaseline
from models.feature_memory_bank import FeatureMemoryBank
from torch.utils.data import DataLoader
from datasets.dataset import UltrasoundDataset, apply_label_mapping, collate_fn
from metrics.enhanced_metrics import EnhancedMetrics

class MultiTaskInference:
    """Multi-task model inference."""
    
    def __init__(self, args):
        self.args = args
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        print(f"🔧 Device: {self.device}")
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.output_dir = os.path.join(args.output_dir, f'inference_{timestamp}')
        os.makedirs(self.output_dir, exist_ok=True)
        
        self.save_config()
        
        self.create_data_loader()
        self.load_model()
        self.create_metrics_calculator()
        
        self.feature_bank = None
        if self.args.use_feature_bank:
            if self.args.batch_size != 1:
                print("⚠️  Feature Bank requires batch_size=1, disabled")
                self.args.use_feature_bank = False
            else:
                self.feature_bank = FeatureMemoryBank(
                    max_size=self.args.feature_bank_size,
                    store_device=self.args.feature_bank_device
                )
        
        print(f"📁 Results will save to: {self.output_dir}")
    
    def save_config(self):
        """Save config."""
        config = {
            'csv_file': self.args.csv_file,
            'model_path': self.args.model_path,
            'batch_size': self.args.batch_size,
            'sequence_length': self.args.sequence_length,
            'num_seg_classes': self.args.num_seg_classes,
            'device': str(self.device),
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        
        with open(os.path.join(self.output_dir, 'inference_config.json'), 'w') as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
    
    def create_data_loader(self):
        """Create data loader."""
        print("📊 Creating data loader...")
        
        df = pd.read_csv(self.args.csv_file)
        df = apply_label_mapping(df, drop_labels=self.args.drop_labels_list)
        
        indices = None
        if self.args.split_mode == 'predefined':
            if 'split' not in df.columns:
                raise ValueError("CSV missing split column for predefined split")
            indices = df.index[df['split'] == self.args.target_split].tolist()
        
        full_dataset_for_sequence = None
        if indices is not None:
            full_dataset_for_sequence = UltrasoundDataset(
                csv_file=self.args.csv_file,
                sequence_length=self.args.sequence_length,
                mode='val',
                seg_ratio=1.0,
                use_medical_augmentation=False,
                augmentation_level='none',
                task_type='both',
                drop_labels=self.args.drop_labels_list
            )
        
        dataset = UltrasoundDataset(
            csv_file=self.args.csv_file,
            sequence_length=self.args.sequence_length,
            mode='val',  # Val mode for inference, no train aug
            seg_ratio=1.0,
            use_medical_augmentation=False,
            augmentation_level='none',
            task_type='both',
            indices=indices,
            full_dataset_for_sequence=full_dataset_for_sequence,
            drop_labels=self.args.drop_labels_list
        )
        
        self.test_loader = DataLoader(
            dataset,
            batch_size=self.args.batch_size,
            shuffle=False,
            num_workers=self.args.num_workers,
            collate_fn=collate_fn,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=self.args.num_workers > 0
        )
        
        self.class_names = dataset.class_names
        self.num_classes = dataset.num_classes
        
        print(f"✅ Test batches: {len(self.test_loader)}")
        print(f"✅ Classes: {self.num_classes}")
    
    def load_model(self):
        """Load pretrained model."""
        print(f"🔄 Loading model: {self.args.model_path}")
        
        if not os.path.exists(self.args.model_path):
            raise FileNotFoundError(f"Model file not found: {self.args.model_path}")
        
        checkpoint = torch.load(self.args.model_path, map_location=self.device, weights_only=False)
        
        if 'args' in checkpoint:
            model_args = checkpoint['args']
            use_lstm = getattr(model_args, 'use_lstm', True)
            if use_lstm:
                self.model = MultiTaskModel(
                    num_classes_seg=model_args.num_seg_classes,
                    num_classes_clf=self.num_classes,
                    sequence_length=model_args.sequence_length,
                    backbone=getattr(model_args, 'backbone', 'resnet50'),
                    lstm_hidden_dim=getattr(model_args, 'lstm_hidden_dim', self.args.lstm_hidden_dim),
                    lstm_num_layers=getattr(model_args, 'lstm_num_layers', self.args.lstm_num_layers),
                    lstm_clf_weight=getattr(model_args, 'lstm_clf_weight', self.args.lstm_clf_weight),
                    lstm_seg_weight=getattr(model_args, 'lstm_seg_weight', self.args.lstm_seg_weight),
                    use_lstm=True,
                    sequence_feature_mode=getattr(model_args, 'sequence_feature_mode', self.args.sequence_feature_mode)
                ).to(self.device)
            else:
                self.model = ResUNetBaseline(
                    num_classes_seg=model_args.num_seg_classes,
                    num_classes_clf=self.num_classes,
                    backbone=getattr(model_args, 'backbone', 'resnet50')
                ).to(self.device)
            
            print(f"📋 Model config:")
            print(f"  - Backbone: {getattr(model_args, 'backbone', 'resnet50')}")
            print(f"  - LSTM hidden dim: {getattr(model_args, 'lstm_hidden_dim', self.args.lstm_hidden_dim)}")
            print(f"  - LSTM layers: {getattr(model_args, 'lstm_num_layers', self.args.lstm_num_layers)}")
            print(f"  - LSTM clf weight: {getattr(model_args, 'lstm_clf_weight', self.args.lstm_clf_weight)}")
            print(f"  - LSTM seg weight: {getattr(model_args, 'lstm_seg_weight', self.args.lstm_seg_weight)}")
            print(f"  - Sequence feature mode: {getattr(model_args, 'sequence_feature_mode', self.args.sequence_feature_mode)}")
            print(f"  - Use LSTM: {use_lstm}")
            print(f"  - Seg classes: {model_args.num_seg_classes}")
        else:
            self.model = MultiTaskModel(
                num_classes_seg=self.args.num_seg_classes,
                num_classes_clf=self.num_classes,
                sequence_length=self.args.sequence_length,
                backbone='resnet50',
                lstm_hidden_dim=self.args.lstm_hidden_dim,
                lstm_num_layers=self.args.lstm_num_layers,
                lstm_clf_weight=self.args.lstm_clf_weight,
                lstm_seg_weight=self.args.lstm_seg_weight,
                use_lstm=True,
                sequence_feature_mode=self.args.sequence_feature_mode
            ).to(self.device)
            
            print("⚠️  Using default model config (no args in checkpoint)")
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"✅ Model loaded. Params: {total_params:,}")
        
        if 'epoch' in checkpoint:
            print(f"📈 Epoch: {checkpoint['epoch']}")
        if 'best_val_acc' in checkpoint:
            print(f"🎯 Best val acc: {checkpoint['best_val_acc']:.4f}")
    
    def create_metrics_calculator(self):
        """Create metrics calculator."""
        class_names_clf = self.class_names
        
        class_names_seg = [f'Seg_{i}' for i in range(self.args.num_seg_classes)]
        
        self.metrics_calculator = EnhancedMetrics(
            num_classes_clf=self.num_classes,
            num_classes_seg=self.args.num_seg_classes,
            class_names_clf=class_names_clf,
            class_names_seg=class_names_seg
        )
        
        print(f"📊 Metrics calculator ready")
        print(f"  - Clf classes: {class_names_clf}")
        print(f"  - Seg classes: {self.args.num_seg_classes}")
    
    def run_inference(self):
        """Run inference."""
        print("🚀 Starting inference...")
        
        self.model.eval()
        
        all_clf_preds = []
        all_clf_targets = []
        all_clf_probs = []
        all_seg_preds = []
        all_seg_targets = []
        all_seg_probs = []
        all_image_paths = []
        
        total_samples = 0
        samples_with_seg = 0
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(tqdm(self.test_loader, desc='Inference')):
                current_images = batch['current_images'].to(self.device)
                sequence_images = batch['sequence_images'].to(self.device)
                seg_masks = batch['seg_masks'].to(self.device)
                clf_labels = batch['clf_labels'].to(self.device)
                has_seg_labels = batch['has_seg_labels'].to(self.device)
                all_image_paths.extend(batch.get('image_paths', []))
                
                if self.args.use_feature_bank and self.feature_bank is not None:
                    outputs = self.model.forward_with_feature_bank(
                        current_images, sequence_images,
                        batch.get('sequence_paths', None),
                        self.feature_bank
                    )
                else:
                    outputs = self.model(current_images, sequence_images)
                
                clf_probs = F.softmax(outputs['classification'], dim=1)
                clf_pred = outputs['classification'].argmax(dim=1)
                
                all_clf_preds.append(clf_pred.detach().cpu())
                all_clf_targets.append(clf_labels.detach().cpu())
                all_clf_probs.append(clf_probs.detach().cpu())
                
                if has_seg_labels.sum() > 0:
                    seg_outputs = outputs['segmentation'][has_seg_labels]
                    if self.args.save_seg_probs:
                        seg_probs = F.softmax(seg_outputs, dim=1)
                        all_seg_probs.append(seg_probs.detach().cpu())
                    seg_pred = seg_outputs.argmax(dim=1).to(torch.uint8)
                    seg_target = seg_masks[has_seg_labels].to(torch.uint8)
                    
                    all_seg_preds.append(seg_pred.detach().cpu())
                    all_seg_targets.append(seg_target.detach().cpu())
                    
                    samples_with_seg += has_seg_labels.sum().item()
                
                total_samples += current_images.size(0)
                
                if batch_idx % 50 == 0:
                    torch.cuda.empty_cache()
        
        print(f"✅ Inference done")
        print(f"  - Total samples: {total_samples}")
        print(f"  - Samples with seg: {samples_with_seg}")
        
        all_clf_preds = torch.cat(all_clf_preds, dim=0)
        all_clf_targets = torch.cat(all_clf_targets, dim=0)
        all_clf_probs = torch.cat(all_clf_probs, dim=0)
        
        if all_seg_preds:
            all_seg_preds = torch.cat(all_seg_preds, dim=0)
            all_seg_targets = torch.cat(all_seg_targets, dim=0)
            all_seg_probs = torch.cat(all_seg_probs, dim=0) if self.args.save_seg_probs else None
        else:
            all_seg_preds = None
            all_seg_targets = None
            all_seg_probs = None
        
        return {
            'clf_preds': all_clf_preds,
            'clf_targets': all_clf_targets,
            'clf_probs': all_clf_probs,
            'seg_preds': all_seg_preds,
            'seg_targets': all_seg_targets,
            'seg_probs': all_seg_probs,
            'total_samples': total_samples,
            'samples_with_seg': samples_with_seg,
            'image_paths': all_image_paths
        }
    
    def calculate_metrics(self, inference_results):
        """Calculate detailed metrics."""
        print("📊 Computing metrics...")
        
        clf_metrics = self.metrics_calculator.calculate_classification_metrics(
            inference_results['clf_preds'],
            inference_results['clf_targets'],
            inference_results['clf_probs']
        )
        
        if inference_results['seg_preds'] is not None and inference_results['seg_targets'] is not None:
            seg_metrics = self.metrics_calculator.calculate_segmentation_metrics(
                inference_results['seg_preds'],
                inference_results['seg_targets'],
                prob_masks=inference_results['seg_probs'],
                ignore_index=255,
                min_contour_area=20
            )
        else:
            seg_metrics = {
                'overall_dice': 0.0,
                'overall_contour_hit_rate': 0.0,
                'total_contours': 0,
                'hit_contours': 0,
                'class_metrics': {}
            }
            print("⚠️  No segmentation data")
        
        print("✅ Metrics done")
        
        return clf_metrics, seg_metrics
    
    def create_visualizations(self, inference_results, clf_metrics, seg_metrics):
        """Create visualizations."""
        print("🎨 Generating visualizations...")
        
        self.plot_confusion_matrix(
            inference_results['clf_targets'].numpy(),
            inference_results['clf_preds'].numpy(),
            clf_metrics
        )
        
        self.plot_classification_metrics(clf_metrics)
        
        if inference_results['seg_preds'] is not None:
            self.plot_segmentation_metrics(seg_metrics)
            self.plot_segmentation_confusion_matrix(seg_metrics)
            self.plot_segmentation_roc_curves(seg_metrics)
        
        print("✅ Visualizations done")
    
    def plot_confusion_matrix(self, y_true, y_pred, clf_metrics):
        """Plot classification confusion matrix."""
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(10, 8))
        
        class_names = self.metrics_calculator.class_names_clf
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names,
                   yticklabels=class_names)
        
        plt.title('Classification Confusion Matrix', fontsize=16, fontweight='bold')
        plt.xlabel('Predicted Label', fontsize=14)
        plt.ylabel('True Label', fontsize=14)
        plt.tight_layout()
        
        save_path = os.path.join(self.output_dir, 'confusion_matrix.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✅ Confusion matrix saved: {save_path}")
    
    def plot_classification_metrics(self, clf_metrics):
        """Plot classification metrics bar chart."""
        class_names = list(clf_metrics['class_metrics'].keys())
        metrics_names = ['accuracy', 'sensitivity', 'specificity', 'precision', 'f1_score']
        
        if 'auc_scores' in clf_metrics and clf_metrics['auc_scores']:
            metrics_names.append('auc')
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        
        for i, metric in enumerate(metrics_names):
            if i >= len(axes):
                break
                
            values = []
            for class_name in class_names:
                if metric == 'auc' and 'auc_scores' in clf_metrics:
                    values.append(clf_metrics['auc_scores'].get(class_name, 0))
                else:
                    values.append(clf_metrics['class_metrics'][class_name][metric])
            
            axes[i].bar(class_names, values, color='skyblue', alpha=0.7)
            axes[i].set_title(f'{metric.upper()}', fontweight='bold')
            axes[i].set_ylabel('Score')
            axes[i].set_ylim(0, 1.15)
            axes[i].grid(True, alpha=0.3)
            
            for j, v in enumerate(values):
                axes[i].text(j, v + 0.02, f'{v:.3f}', ha='center', va='bottom', fontsize=9)
        
        for i in range(len(metrics_names), len(axes)):
            axes[i].set_visible(False)
        
        plt.suptitle('Classification Metrics by Class', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        save_path = os.path.join(self.output_dir, 'classification_metrics.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✅ Classification metrics saved: {save_path}")
    
    def plot_segmentation_metrics(self, seg_metrics):
        """Plot segmentation metrics."""
        if not seg_metrics['class_metrics']:
            print("  ⚠️  No segmentation metrics to plot")
            return
        
        class_names = list(seg_metrics['class_metrics'].keys())
        metrics_names = ['dice', 'contour_hit_rate', 'accuracy', 'sensitivity']
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.flatten()
        
        for i, metric in enumerate(metrics_names):
            values = []
            for class_name in class_names:
                values.append(seg_metrics['class_metrics'][class_name][metric])
            
            axes[i].bar(class_names, values, color='lightcoral', alpha=0.7)
            axes[i].set_title(f'Segmentation {metric.replace("_", " ").title()}', fontweight='bold')
            axes[i].set_ylabel('Score')
            axes[i].set_ylim(0, 1.15)
            axes[i].grid(True, alpha=0.3)
            axes[i].tick_params(axis='x', rotation=45)
            
            for j, v in enumerate(values):
                axes[i].text(j, v + 0.02, f'{v:.3f}', ha='center', va='bottom', fontsize=9)
        
        plt.suptitle('Segmentation Metrics by Class', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        save_path = os.path.join(self.output_dir, 'segmentation_metrics.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✅ Seg metrics saved: {save_path}")
    
    def plot_segmentation_confusion_matrix(self, seg_metrics):
        """
        Plot segmentation 'confusion matrix' (contour-level TP/FP/FN stats).
        Segmentation differs from classification; shows contour-based stats.
        """
        if not seg_metrics['class_metrics']:
            print("  ⚠️  No segmentation metrics for confusion matrix")
            return
        
        class_names = list(seg_metrics['class_metrics'].keys())
        num_classes = len(class_names)
        
        confusion_data = []
        labels = ['TP', 'FP', 'FN', 'TN']
        
        for class_name in class_names:
            metrics = seg_metrics['class_metrics'][class_name]
            confusion_data.append([
                metrics['tp'],
                metrics['fp'],
                metrics['fn'],
                metrics['tn']
            ])
        
        confusion_data = np.array(confusion_data)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        im = ax.imshow(confusion_data, cmap='Blues', aspect='auto')
        
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(num_classes))
        ax.set_xticklabels(labels)
        ax.set_yticklabels(class_names)
        
        for i in range(num_classes):
            for j in range(len(labels)):
                text = ax.text(j, i, confusion_data[i, j],
                             ha="center", va="center", color="black", fontweight='bold')
        
        ax.set_title('Segmentation Confusion Matrix\n(Contour-level TP/FP/FN + Image-level TN)',
                    fontsize=14, fontweight='bold', pad=20)
        ax.set_xlabel('Prediction Type', fontsize=12)
        ax.set_ylabel('Segmentation Class', fontsize=12)
        
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Count', rotation=270, labelpad=15)
        
        plt.tight_layout()
        
        save_path = os.path.join(self.output_dir, 'segmentation_confusion_matrix.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✅ Seg confusion matrix saved: {save_path}")
        print(f"  📋 TP/FP/FN: contour-level, TN: image-level")
    
    def plot_segmentation_roc_curves(self, seg_metrics):
        """
        Plot ROC curves for segmentation classes.
        Uses image-level confidence from probability maps.
        """
        if not seg_metrics['class_metrics']:
            print("  ⚠️  No segmentation metrics for ROC")
            return
        
        from sklearn.metrics import roc_curve, auc
        import matplotlib.pyplot as plt
        
        valid_classes = []
        for class_name, metrics in seg_metrics['class_metrics'].items():
            if 'roc_data' in metrics and len(np.unique(metrics['roc_data']['y_true'])) > 1:
                valid_classes.append(class_name)
        
        if not valid_classes:
            print("  ⚠️  Insufficient pos/neg samples for ROC")
            return
        
        n_classes = len(valid_classes)
        if n_classes == 1:
            fig, axes = plt.subplots(1, 1, figsize=(8, 6))
            axes = [axes]
        elif n_classes == 2:
            fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        else:
            cols = min(3, n_classes)
            rows = (n_classes + cols - 1) // cols
            fig, axes = plt.subplots(rows, cols, figsize=(6*cols, 6*rows))
            if rows == 1:
                axes = axes if n_classes > 1 else [axes]
            else:
                axes = axes.flatten()
        
        colors = ['darkorange', 'darkgreen', 'darkblue', 'darkred', 'purple', 'brown']
        
        for i, class_name in enumerate(valid_classes):
            metrics = seg_metrics['class_metrics'][class_name]
            y_true = metrics['roc_data']['y_true']
            y_score = metrics['roc_data']['y_score']
            
            fpr, tpr, _ = roc_curve(y_true, y_score)
            roc_auc = auc(fpr, tpr)
            
            color = colors[i % len(colors)]
            axes[i].plot(fpr, tpr, color=color, lw=2,
                        label=f'ROC curve (AUC = {roc_auc:.3f})')
            
            axes[i].plot([0, 1], [0, 1], color='navy', lw=1, linestyle='--',
                        label='Random Classifier (AUC = 0.500)')
            
            axes[i].set_xlim([0.0, 1.0])
            axes[i].set_ylim([0.0, 1.05])
            axes[i].set_xlabel('False Positive Rate', fontsize=12)
            axes[i].set_ylabel('True Positive Rate', fontsize=12)
            axes[i].set_title(f'{class_name} ROC Curve', fontsize=14, fontweight='bold')
            axes[i].legend(loc="lower right", fontsize=10)
            axes[i].grid(True, alpha=0.3)
            
            n_positive = np.sum(y_true == 1)
            n_negative = np.sum(y_true == 0)
            axes[i].text(0.6, 0.2, f'Positive: {n_positive}\nNegative: {n_negative}',
                        fontsize=10, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        for i in range(len(valid_classes), len(axes)):
            axes[i].set_visible(False)
        
        plt.suptitle('Segmentation ROC Curves (Probability-based)', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        save_path = os.path.join(self.output_dir, 'segmentation_roc_curves.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✅ Seg ROC curves saved: {save_path}")
        print(f"  📊 Plotted {len(valid_classes)} classes")
    
    def save_detailed_results(self, inference_results, clf_metrics, seg_metrics):
        """Save detailed results."""
        print("💾 Saving results...")
        
        report = self.metrics_calculator.format_metrics_report(clf_metrics, seg_metrics)
        
        with open(os.path.join(self.output_dir, 'metrics_report.txt'), 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write("Multi-task Inference Report\n")
            f.write("=" * 80 + "\n")
            f.write(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"CSV: {self.args.csv_file}\n")
            f.write(f"Model: {self.args.model_path}\n")
            f.write(f"Total samples: {inference_results['total_samples']}\n")
            f.write(f"Samples with seg: {inference_results['samples_with_seg']}\n")
            f.write("\n" + report)
        
        
        detailed_metrics = {
            'summary': {
                'total_samples': inference_results['total_samples'],
                'samples_with_segmentation': inference_results['samples_with_seg'],
                'classification_accuracy': float(clf_metrics['overall_accuracy']),
                'segmentation_dice': float(seg_metrics['overall_dice']),
                'contour_hit_rate': float(seg_metrics['overall_contour_hit_rate'])
            },
            'classification_metrics': {
                'overall_accuracy': float(clf_metrics['overall_accuracy']),
                'class_metrics': {}
            },
            'segmentation_metrics': {
                'overall_dice': float(seg_metrics['overall_dice']),
                'overall_contour_hit_rate': float(seg_metrics['overall_contour_hit_rate']),
                'total_contours': int(seg_metrics['total_contours']),
                'hit_contours': int(seg_metrics['hit_contours']),
                'class_metrics': {}
            }
        }
        
        for class_name, metrics in clf_metrics['class_metrics'].items():
            detailed_metrics['classification_metrics']['class_metrics'][class_name] = {
                k: float(v) if isinstance(v, (int, float, np.number)) else int(v)
                for k, v in metrics.items()
            }
        
        if 'auc_scores' in clf_metrics and clf_metrics['auc_scores']:
            detailed_metrics['classification_metrics']['auc_scores'] = {
                k: float(v) for k, v in clf_metrics['auc_scores'].items()
            }
        
        for class_name, metrics in seg_metrics['class_metrics'].items():
            detailed_metrics['segmentation_metrics']['class_metrics'][class_name] = {
                k: float(v) if isinstance(v, (int, float, np.number)) else int(v)
                for k, v in metrics.items()
                if not isinstance(v, dict)  # Skip dict fields (e.g. roc_data)
            }
        
        with open(os.path.join(self.output_dir, 'detailed_metrics.json'), 'w', encoding='utf-8') as f:
            json.dump(detailed_metrics, f, indent=2, ensure_ascii=False)
        
        
        predictions_data = {
            'classification_predictions': inference_results['clf_preds'].numpy().tolist(),
            'classification_targets': inference_results['clf_targets'].numpy().tolist(),
            'classification_probabilities': inference_results['clf_probs'].numpy().tolist()
        }
        
        if inference_results['seg_preds'] is not None:
            predictions_data['segmentation_predictions'] = inference_results['seg_preds'].numpy().tolist()
            predictions_data['segmentation_targets'] = inference_results['seg_targets'].numpy().tolist()
            
            if self.args.save_seg_npz:
                seg_npz_path = os.path.join(self.output_dir, 'segmentation_probabilities.npz')
                payload = {
                    'predictions': inference_results['seg_preds'].numpy(),
                    'targets': inference_results['seg_targets'].numpy(),
                    'num_classes': self.args.num_seg_classes,
                    'num_samples': inference_results['seg_preds'].shape[0],
                    'image_height': inference_results['seg_preds'].shape[1],
                    'image_width': inference_results['seg_preds'].shape[2]
                }
                if inference_results['seg_probs'] is not None:
                    payload['probabilities'] = inference_results['seg_probs'].numpy()
                np.savez_compressed(seg_npz_path, **payload)
                
                print(f"  ✅ Seg results saved: segmentation_probabilities.npz")
                if inference_results['seg_probs'] is not None:
                    prob_shape = inference_results['seg_probs'].shape
                    file_size_mb = os.path.getsize(seg_npz_path) / (1024 * 1024)
                    print(f"    📊 Prob shape: {prob_shape} (N, C, H, W)")
                    print(f"    💾 Compressed size: {file_size_mb:.1f} MB")
        
        with open(os.path.join(self.output_dir, 'predictions.json'), 'w') as f:
            json.dump(predictions_data, f, indent=2)

        try:
            import pandas as pd
            clf_probs = inference_results['clf_probs'].numpy()
            clf_targets = inference_results['clf_targets'].numpy()
            clf_preds = inference_results['clf_preds'].numpy()
            image_paths = inference_results.get('image_paths', [])
            if len(image_paths) != len(clf_targets):
                image_paths = ["" for _ in range(len(clf_targets))]
            
            clf_df = pd.DataFrame({
                'image_path': image_paths,
                'true_label_idx': clf_targets,
                'predicted_label_idx': clf_preds
            })
            
            class_names = self.metrics_calculator.class_names_clf
            clf_df['true_label'] = [class_names[i] for i in clf_targets]
            clf_df['predicted_label'] = [class_names[i] for i in clf_preds]
            
            for i, class_name in enumerate(class_names):
                clf_df[f'prob_{class_name}'] = clf_probs[:, i]
            
            clf_csv_path = os.path.join(self.output_dir, 'classification_predictions.csv')
            clf_df.to_csv(clf_csv_path, index=False)
        except Exception as e:
            print(f"⚠️ Clf CSV save failed: {e}")
        
        print(f"  ✅ Results saved to: {self.output_dir}")
        print(f"    - Report: metrics_report.txt")
        print(f"    - Metrics: detailed_metrics.json")
        print(f"    - Predictions: predictions.json")
        print(f"    - Clf CSV: classification_predictions.csv")
        if self.args.save_seg_npz:
            print(f"    - Seg NPZ: segmentation_probabilities.npz")
    
    def run(self):
        """Run full inference pipeline."""
        print("🚀 Starting multi-task inference")
        print("=" * 80)
        
        inference_results = self.run_inference()
        
        clf_metrics, seg_metrics = self.calculate_metrics(inference_results)
        self.create_visualizations(inference_results, clf_metrics, seg_metrics)
        self.save_detailed_results(inference_results, clf_metrics, seg_metrics)
        self.print_summary(clf_metrics, seg_metrics, inference_results)
        
        print("=" * 80)
        print("✅ Inference done")
        print(f"📁 Results: {self.output_dir}")
    
    def print_summary(self, clf_metrics, seg_metrics, inference_results):
        """Print results summary."""
        print("\n" + "=" * 80)
        print("📊 Inference Summary")
        print("=" * 80)
        
        print(f"📈 Classification:")
        print(f"  - Accuracy: {clf_metrics['overall_accuracy']:.4f}")
        if 'auc_scores' in clf_metrics and clf_metrics['auc_scores']:
            print(f"  - AUC: {clf_metrics['auc_scores'].get('overall', 0):.4f}")
        
        print(f"\n🎯 Segmentation:")
        print(f"  - Dice: {seg_metrics['overall_dice']:.4f}")
        print(f"  - Contour hit rate: {seg_metrics['overall_contour_hit_rate']:.4f}")
        print(f"  - Total contours: {seg_metrics['total_contours']}")
        print(f"  - Hit contours: {seg_metrics['hit_contours']}")
        
        print(f"\n📊 Data:")
        print(f"  - Total samples: {inference_results['total_samples']}")
        print(f"  - Samples with seg: {inference_results['samples_with_seg']}")

def main():
    parser = argparse.ArgumentParser(description='Multi-task inference and metrics')
    
    parser.add_argument('--csv_file', type=str, required=True,
                      help='Input CSV path')
    parser.add_argument('--model_path', type=str, required=True,
                      help='Pretrained model path')
    
    parser.add_argument('--batch_size', type=int, default=8,
                      help='Batch size')
    parser.add_argument('--sequence_length', type=int, default=5,
                      help='Sequence length')
    parser.add_argument('--lstm_hidden_dim', type=int, default=256,
                      help='LSTM hidden dim')
    parser.add_argument('--lstm_num_layers', type=int, default=3,
                      help='LSTM layers')
    parser.add_argument('--lstm_clf_weight', type=float, default=1.0,
                      help='LSTM weight in clf branch')
    parser.add_argument('--lstm_seg_weight', type=float, default=0.5,
                      help='LSTM weight in seg branch')
    parser.add_argument('--sequence_feature_mode', type=str, default='loop',
                      choices=['loop', 'batch'],
                      help='Sequence features: loop=per-frame, batch=merge')
    parser.add_argument('--num_seg_classes', type=int, default=13,
                      help='Segmentation classes')
    parser.add_argument('--num_workers', type=int, default=4,
                      help='Data loader workers')
    parser.add_argument('--drop_labels', type=str, default='',
                      help='Labels to drop, comma-separated')
    parser.add_argument('--split_mode', type=str, default='all',
                      choices=['all', 'predefined'],
                      help='Split mode: all=full data, predefined=use split column')
    parser.add_argument('--target_split', type=str, default='val',
                      choices=['train', 'val', 'test'],
                      help='Target split when using predefined')
    parser.add_argument('--save_seg_npz', action='store_true',
                      help='Save seg pred/target NPZ')
    parser.add_argument('--save_seg_probs', action='store_true',
                      help='Also save seg probs in NPZ (large)')
    
    parser.add_argument('--output_dir', type=str, default='./inference_results',
                      help='Output directory')
    parser.add_argument('--use_feature_bank', action='store_true', default=True,
                      help='Use Feature Memory Bank (batch_size=1 only)')
    parser.add_argument('--no_feature_bank', dest='use_feature_bank', action='store_false',
                      help='Disable Feature Memory Bank')
    parser.add_argument('--feature_bank_size', type=int, default=5000,
                      help='Feature bank max cache entries')
    parser.add_argument('--feature_bank_device', type=str, default='cpu',
                      choices=['cpu', 'cuda'], help='Feature cache device')
    
    args = parser.parse_args()

    if args.drop_labels.strip():
        args.drop_labels_list = [label.strip() for label in args.drop_labels.split(',') if label.strip()]
    else:
        args.drop_labels_list = []
    
    if args.save_seg_probs:
        args.save_seg_npz = True
    
    if not os.path.exists(args.csv_file):
        raise FileNotFoundError(f"CSV not found: {args.csv_file}")
    
    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"Model not found: {args.model_path}")
    
    inferencer = MultiTaskInference(args)
    inferencer.run()

if __name__ == "__main__":
    main()
