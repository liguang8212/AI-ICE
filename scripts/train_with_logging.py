#!/usr/bin/env python3
"""
# Copyright (c) 2025, Shuxi. Inc. All Rights Reserved
# @brief     : Multi-Task Training Script with Detailed Logging for Ultrasound Video Analysis
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
import argparse
import gc
import time
import numpy as np
from datetime import datetime
import json
from tqdm import tqdm
import warnings
import logging
import platform
import psutil
import GPUtil
import random

warnings.filterwarnings("ignore")

from models.multitask_model import MultiTaskModel
from models.resunet_baseline import ResUNetBaseline
from datasets.dataset import create_data_loaders, create_predefined_split_data_loaders
from utils.utils import AverageMeter, calculate_metrics, save_checkpoint, load_checkpoint
from metrics.enhanced_metrics import EnhancedMetrics
from losses.improved_multitask_loss import MultiTaskLoss
from torch.cuda.amp import autocast

def set_random_seed(seed=42):
    """
    Set random seeds for reproducibility across libraries.

    Args:
        seed (int): Random seed value, default 42.
    """
    print(f"🎲 Setting random seed: {seed}")
    
    # Python built-in random
    random.seed(seed)
    
    # NumPy
    np.random.seed(seed)
    
    # PyTorch CPU
    torch.manual_seed(seed)
    
    # PyTorch GPU
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # Multi-GPU
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        
        print("  ✅ CUDA random seed set")
        print("  ⚠️  Deterministic CUDA enabled (may affect performance)")
    
    os.environ['PYTHONHASHSEED'] = str(seed)
    
    print(f"  ✅ All random seeds set to: {seed}")
    return seed

class DetailedLogger:
    """Detailed logger for training."""
    
    def __init__(self, log_file_path, console_output=True):
        self.log_file_path = log_file_path
        self.console_output = console_output
        
        self.logger = logging.getLogger('multitask_training')
        self.logger.setLevel(logging.INFO)
        
        for handler in self.logger.handlers[:]:
            self.logger.removeHandler(handler)
        
        file_handler = logging.FileHandler(log_file_path, mode='w', encoding='utf-8')
        file_handler.setLevel(logging.INFO)
        
        if console_output:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(logging.INFO)
            self.logger.addHandler(console_handler)
        
        formatter = logging.Formatter(
            '%(asctime)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        file_handler.setFormatter(formatter)
        if console_output:
            console_handler.setFormatter(formatter)
        
        self.logger.addHandler(file_handler)
        
    def info(self, message):
        self.logger.info(message)
        
    def warning(self, message):
        self.logger.warning(message)
        
    def error(self, message):
        self.logger.error(message)

class Trainer:
    def __init__(self, args):
        self.args = args
        self.segmentation_only = bool(args.segmentation_only)
        if self.segmentation_only:
            # Segmentation-only experiment: disable classification supervision.
            self.args.clf_weight = 0.0
            self.args.auto_clf_weight = False
        
        self.random_seed = set_random_seed(args.random_seed)
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.output_dir = os.path.join(args.output_dir, f'multitask_{timestamp}')
        os.makedirs(self.output_dir, exist_ok=True)
        
        self.setup_logging()
        
        with open(os.path.join(self.output_dir, 'config.json'), 'w') as f:
            json.dump(vars(args), f, indent=2)
        
        self.writer = SummaryWriter(os.path.join(self.output_dir, 'logs'))
        
        self.log_system_info()
        self.log_training_setup()
        
        self.logger.info("Creating data loaders...")
        if args.use_predefined_split:
            self.logger.info("Using predefined split...")
            self.train_loader, self.val_loader, self.num_classes = create_predefined_split_data_loaders(
                csv_file=args.csv_file,
                batch_size=args.batch_size,
                sequence_length=args.sequence_length,
                seg_ratio=args.seg_ratio,
                num_workers=args.num_workers,
                random_seed=args.random_seed,
                use_medical_augmentation=args.use_medical_augmentation,
                augmentation_level=args.augmentation_level,
                task_type=args.task_type,
                drop_labels=args.drop_labels_list,
                seg_only_train=args.seg_only_train,
                class_aware_sampling=args.class_aware_sampling,
                class_aware_power=args.class_aware_power,
                class_aware_min_pixels=args.class_aware_min_pixels
            )
        else:
            self.logger.info("Using dynamic split...")
            self.train_loader, self.val_loader, self.num_classes = create_data_loaders(
                csv_file=args.csv_file,
                batch_size=args.batch_size,
                sequence_length=args.sequence_length,
                seg_ratio=args.seg_ratio,
                val_split=args.val_split,
                num_workers=args.num_workers,
                random_seed=args.random_seed,
                use_medical_augmentation=args.use_medical_augmentation,
                augmentation_level=args.augmentation_level,
                task_type=args.task_type,
                split_mode=args.split_mode,
                drop_labels=args.drop_labels_list,
                seg_only_train=args.seg_only_train,
                class_aware_sampling=args.class_aware_sampling,
                class_aware_power=args.class_aware_power,
                class_aware_min_pixels=args.class_aware_min_pixels
            )
        
        self.logger.info(f"Classification classes: {self.num_classes}")
        self.logger.info(f"Train batches: {len(self.train_loader)}")
        self.logger.info(f"Val batches: {len(self.val_loader)}")
        
        self.logger.info("Creating model...")
        if args.use_lstm:
            self.model = MultiTaskModel(
                num_classes_seg=args.num_seg_classes,
                num_classes_clf=self.num_classes,
                sequence_length=args.sequence_length,
                backbone=args.backbone,
                lstm_hidden_dim=args.lstm_hidden_dim,
                lstm_num_layers=args.lstm_num_layers,
                lstm_clf_weight=args.lstm_clf_weight,
                lstm_seg_weight=args.lstm_seg_weight,
                use_lstm=True,
                sequence_feature_mode=args.sequence_feature_mode,
                decoder_use_scse=args.decoder_use_scse,
                deep_supervision=args.deep_supervision,
                enable_classification_head=not self.segmentation_only
            ).to(self.device)
        else:
            self.model = ResUNetBaseline(
                num_classes_seg=args.num_seg_classes,
                num_classes_clf=self.num_classes,
                backbone=args.backbone,
                use_scse=args.decoder_use_scse,
                deep_supervision=args.deep_supervision,
                enable_classification_head=not self.segmentation_only
            ).to(self.device)
        
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self.logger.info(f"Model params: {total_params:,} (trainable: {trainable_params:,})")
        
        # Loss function
        self.criterion = MultiTaskLoss( 
            seg_weight=args.seg_weight,
            clf_weight=args.clf_weight, 
            seg_class_weights=args.seg_class_weights,
            dice_ce_alpha=args.dice_ce_alpha,
            num_seg_classes=args.num_seg_classes,
            enable_classification=not self.segmentation_only,
            use_deep_supervision=args.deep_supervision,
            deep_supervision_weight=args.deep_supervision_weight,
            use_focal_loss=args.use_focal_loss,
            focal_gamma=args.focal_gamma,
            focal_weight=args.focal_weight
        )
        
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=args.learning_rate,
            weight_decay=args.weight_decay
        )
        
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=args.epochs,
            eta_min=args.lr_min if args.lr_min is not None else (args.learning_rate * 0.01)
        )
        
        self.use_amp = args.use_amp
        if self.use_amp:
            from torch.cuda.amp import autocast, GradScaler
            self.scaler = GradScaler(init_scale=args.amp_scale)
            self.logger.info(f"🚀 AMP enabled, scale: {args.amp_scale}")
        else:
            self.scaler = None
        
        class_names_clf = self.train_loader.dataset.class_names
        class_names_seg = [f'Seg_{i}' for i in range(args.num_seg_classes)]
        
        self.metrics_calculator = EnhancedMetrics(
            num_classes_clf=self.num_classes,
            num_classes_seg=args.num_seg_classes,
            class_names_clf=class_names_clf,
            class_names_seg=class_names_seg
        )
        
        self.start_epoch = 0
        self.best_val_acc = 0.0
        self.best_val_iou = 0.0
        self.auto_clf_acc_streak = 0
        self.auto_clf_weight_active = False
        
        if args.resume:
            self.load_checkpoint(args.resume)
    
    def log_memory_usage(self, stage=""):
        """Log memory usage."""
        if torch.cuda.is_available():
            memory_allocated = torch.cuda.memory_allocated() / 1024**3  # GB
            memory_reserved = torch.cuda.memory_reserved() / 1024**3   # GB
            memory_cached = torch.cuda.memory_cached() / 1024**3
            self.logger.info(f"[{stage}] GPU - allocated: {memory_allocated:.2f}GB, reserved: {memory_reserved:.2f}GB, cached: {memory_cached:.2f}GB")
        
        system_memory = psutil.virtual_memory()
        self.logger.info(f"[{stage}] System - used: {system_memory.used / 1024**3:.2f}GB, available: {system_memory.available / 1024**3:.2f}GB, percent: {system_memory.percent:.1f}%")
    
    def cleanup_memory(self):
        """Clean up GPU memory."""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            gc.collect()
            memory_allocated = torch.cuda.memory_allocated() / 1024**3
            self.logger.info(f"Memory cleanup done - GPU allocated: {memory_allocated:.2f}GB")
    
    def force_memory_cleanup(self):
        """Force memory cleanup after validation."""
        if torch.cuda.is_available():
            for _ in range(3):
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            gc.collect()
            memory_allocated = torch.cuda.memory_allocated() / 1024**3
            memory_reserved = torch.cuda.memory_reserved() / 1024**3
            self.logger.info(f"Force memory cleanup done - GPU allocated: {memory_allocated:.2f}GB, reserved: {memory_reserved:.2f}GB")

    def _maybe_adjust_clf_weight(self, val_acc, epoch):
        """Auto-reduce classification loss weight when accuracy is stably high."""
        if not self.args.auto_clf_weight:
            return
        
        if val_acc >= self.args.auto_clf_threshold:
            self.auto_clf_acc_streak += 1
        else:
            self.auto_clf_acc_streak = 0
        
        if self.auto_clf_acc_streak < self.args.auto_clf_patience:
            return
        
        old_weight = float(self.criterion.clf_weight)
        new_weight = max(old_weight * self.args.auto_clf_factor, self.args.auto_clf_min)
        
        if new_weight < old_weight:
            self.criterion.clf_weight = new_weight
            self.args.clf_weight = new_weight
            self.auto_clf_weight_active = True
            self.logger.info(
                f"📉 Auto weight reduction: ClfWeight {old_weight:.4f} -> {new_weight:.4f} "
                f"(val_acc={val_acc:.4f})"
            )
            self.writer.add_scalar('Train/ClfWeight', new_weight, epoch)
        else:
            self.logger.info(
                f"⚠️ Auto reduction at lower bound: ClfWeight={old_weight:.4f}, "
                f"min={self.args.auto_clf_min}"
            )
        
        self.auto_clf_acc_streak = 0
    
    def setup_logging(self):
        """Setup detailed logging."""
        log_file_path = os.path.join(self.output_dir, 'training_log.txt')
        self.logger = DetailedLogger(log_file_path, console_output=True)
        
    def log_system_info(self):
        """Log system information."""
        self.logger.info("="*80)
        self.logger.info("System Info")
        self.logger.info("="*80)
        
        self.logger.info(f"OS: {platform.system()} {platform.release()}")
        self.logger.info(f"Python: {platform.python_version()}")
        self.logger.info(f"PyTorch: {torch.__version__}")
        
        self.logger.info(f"CPU: {platform.processor()}")
        self.logger.info(f"CPU cores: {psutil.cpu_count(logical=False)} physical, {psutil.cpu_count(logical=True)} logical")
        
        memory = psutil.virtual_memory()
        self.logger.info(f"Total memory: {memory.total / (1024**3):.1f} GB")
        self.logger.info(f"Available memory: {memory.available / (1024**3):.1f} GB")
        
        if torch.cuda.is_available():
            self.logger.info(f"CUDA: {torch.version.cuda}")
            self.logger.info(f"GPU count: {torch.cuda.device_count()}")
            
            try:
                gpus = GPUtil.getGPUs()
                for i, gpu in enumerate(gpus):
                    self.logger.info(f"GPU {i}: {gpu.name}")
                    self.logger.info(f"  - VRAM: {gpu.memoryTotal}MB total, {gpu.memoryFree}MB free")
                    self.logger.info(f"  - Load: {gpu.load*100:.1f}%")
            except:
                for i in range(torch.cuda.device_count()):
                    self.logger.info(f"GPU {i}: {torch.cuda.get_device_name(i)}")
        else:
            self.logger.info("No CUDA GPU detected")
        
        self.logger.info("")
    
    def log_training_setup(self):
        """Log training configuration."""
        self.logger.info("="*80)
        self.logger.info("Training Config")
        self.logger.info("="*80)
        
        self.logger.info(f"Output dir: {self.output_dir}")
        self.logger.info(f"Device: {self.device}")
        self.logger.info(f"🎲 Random seed: {self.args.random_seed}")
        self.logger.info(f"CSV file: {self.args.csv_file}")
        self.logger.info(f"Batch size: {self.args.batch_size}")
        self.logger.info(f"Sequence length: {self.args.sequence_length}")
        self.logger.info(f"Seg ratio: {self.args.seg_ratio}")
        self.logger.info(f"Seg-only train: {'on' if self.args.seg_only_train else 'off'}")
        self.logger.info(f"Class-aware seg sampling: {'on' if self.args.class_aware_sampling else 'off'}")
        if self.args.class_aware_sampling:
            self.logger.info(f"  Class-aware power: {self.args.class_aware_power}")
            self.logger.info(f"  Class-aware min pixels: {self.args.class_aware_min_pixels}")
        self.logger.info(f"Segmentation-only task: {'on' if self.segmentation_only else 'off'}")
        self.logger.info(f"Val split: {self.args.val_split}")
        self.logger.info(f"🔀 Split mode: {self.args.split_mode}")
        self.logger.info(f"🔬 Medical aug: {'on' if self.args.use_medical_augmentation else 'off'}")
        if self.args.use_medical_augmentation:
            self.logger.info(f"  Aug level: {self.args.augmentation_level}")
            self.logger.info(f"  Task type: {self.args.task_type}")
        self.logger.info(f"🚀 AMP: {'on' if self.args.use_amp else 'off'}")
        if self.args.use_amp:
            self.logger.info(f"  Scale: {self.args.amp_scale}")
        self.logger.info(f"Epochs: {self.args.epochs}")
        self.logger.info(f"LR: {self.args.learning_rate}")
        effective_lr_min = self.args.lr_min if self.args.lr_min is not None else (self.args.learning_rate * 0.01)
        self.logger.info(f"LR min: {effective_lr_min}")
        self.logger.info(f"Weight decay: {self.args.weight_decay}")
        self.logger.info(f"Seg weight: {self.args.seg_weight}")
        self.logger.info(f"Clf weight: {self.args.clf_weight}")
        if self.segmentation_only:
            self.logger.info("  Classification branch supervision disabled (loss/metrics skipped)")
        self.logger.info(f"Focal loss mix: {'on' if self.args.use_focal_loss else 'off'}")
        if self.args.use_focal_loss:
            self.logger.info(f"  Focal gamma: {self.args.focal_gamma}")
            self.logger.info(f"  Focal weight: {self.args.focal_weight}")
        self.logger.info(f"Eval interval: every {self.args.eval_interval} epochs")
        self.logger.info(f"Max train batches/epoch: {self.args.max_train_batches if self.args.max_train_batches > 0 else 'all'}")
        self.logger.info(f"Max val batches/epoch: {self.args.max_val_batches if self.args.max_val_batches > 0 else 'all'}")
        if self.args.auto_clf_weight:
            self.logger.info("🔧 Auto clf weight reduction on")
            self.logger.info(f"  Threshold: {self.args.auto_clf_threshold}")
            self.logger.info(f"  Patience: {self.args.auto_clf_patience}")
            self.logger.info(f"  Factor: {self.args.auto_clf_factor}")
            self.logger.info(f"  Min weight: {self.args.auto_clf_min}")
        self.logger.info(f"Backbone: {self.args.backbone}")
        self.logger.info(f"LSTM hidden dim: {self.args.lstm_hidden_dim}")
        self.logger.info(f"LSTM layers: {self.args.lstm_num_layers}")
        self.logger.info(f"LSTM clf weight: {self.args.lstm_clf_weight}")
        self.logger.info(f"LSTM seg weight: {self.args.lstm_seg_weight}")
        self.logger.info(f"Sequence feature mode: {self.args.sequence_feature_mode}")
        self.logger.info(f"Decoder scSE: {'on' if self.args.decoder_use_scse else 'off'}")
        self.logger.info(f"Deep supervision: {'on' if self.args.deep_supervision else 'off'}")
        if self.args.deep_supervision:
            self.logger.info(f"  Deep supervision weight: {self.args.deep_supervision_weight}")
        self.logger.info(f"🔬 Use LSTM: {'yes' if self.args.use_lstm else 'no (ablation)'}")
        self.logger.info(f"Seg classes: {self.args.num_seg_classes}")
        self.logger.info("")

    def load_checkpoint(self, checkpoint_path):
        """Load checkpoint."""
        if not os.path.exists(checkpoint_path):
            if (not checkpoint_path.endswith(".pth")) and os.path.exists(f"{checkpoint_path}.pth"):
                checkpoint_path = f"{checkpoint_path}.pth"
            else:
                raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
        self.logger.info(f"Loading checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        
        # Load only shape-compatible parameters to support warm-start across task settings
        # (e.g., seg-only checkpoint -> multitask with classification head).
        ckpt_state = checkpoint['model_state_dict']
        model_state = self.model.state_dict()
        compatible_state = {}
        skipped_keys = []
        
        for key, value in ckpt_state.items():
            if key in model_state and model_state[key].shape == value.shape:
                compatible_state[key] = value
            else:
                skipped_keys.append(key)
        
        missing_in_ckpt = [key for key in model_state.keys() if key not in compatible_state]
        self.model.load_state_dict(compatible_state, strict=False)
        
        # Full resume only when model structure is fully compatible.
        full_resume = (len(skipped_keys) == 0 and len(missing_in_ckpt) == 0)
        if full_resume:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            self.start_epoch = checkpoint['epoch'] + 1
            self.best_val_acc = checkpoint.get('best_val_acc', 0.0)
            self.best_val_iou = checkpoint.get('best_val_iou', 0.0)
            self.logger.info(f"Resuming from epoch {self.start_epoch}")
        else:
            self.start_epoch = 0
            self.best_val_acc = 0.0
            self.best_val_iou = 0.0
            self.logger.warning(
                "Checkpoint structure mismatch detected, switching to warm-start mode "
                "(model weights loaded, optimizer/scheduler reset)."
            )
            self.logger.warning(
                f"Skipped checkpoint keys: {len(skipped_keys)}, "
                f"missing model keys: {len(missing_in_ckpt)}"
            )
        
        prev_args = checkpoint.get('args', None)
        def _get_prev_arg(name, default=None):
            if prev_args is None:
                return default
            if isinstance(prev_args, dict):
                return prev_args.get(name, default)
            return getattr(prev_args, name, default)
        
        prev_clf_weight = _get_prev_arg('clf_weight', None)
        if self.segmentation_only:
            self.args.clf_weight = 0.0
            self.criterion.clf_weight = 0.0
            self.logger.info("Segmentation-only mode active, forcing clf weight to 0.0")
        elif full_resume and (prev_clf_weight is not None):
            self.args.clf_weight = prev_clf_weight
            self.criterion.clf_weight = prev_clf_weight
            self.logger.info(f"Restored clf weight: {self.args.clf_weight}")
        elif (not full_resume) and (prev_clf_weight is not None):
            self.logger.info(
                f"Warm-start mode: keep current clf weight={self.args.clf_weight}, "
                f"checkpoint clf weight was {prev_clf_weight}"
            )
    
    def save_checkpoint(self, epoch, is_best=False):
        """Save checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_acc': self.best_val_acc,
            'best_val_iou': self.best_val_iou,
            'args': self.args
        }
        
        latest_path = os.path.join(self.output_dir, 'latest.pth')
        torch.save(checkpoint, latest_path)
        
        if is_best:
            best_path = os.path.join(self.output_dir, 'best.pth')
            torch.save(checkpoint, best_path)
            self.logger.info(f"Saved best model: {best_path}")
        
        if epoch % self.args.save_interval == 0:
            epoch_path = os.path.join(self.output_dir, f'epoch_{epoch}.pth')
            torch.save(checkpoint, epoch_path)
    
    def train_epoch(self, epoch):
        """Train one epoch."""
        self.model.train()
        
        losses = AverageMeter()
        seg_losses = AverageMeter()
        seg_aux_losses = AverageMeter()
        clf_losses = AverageMeter()
        
        all_clf_preds = []
        all_clf_targets = []
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch}')
        
        for batch_idx, batch in enumerate(pbar):
            if self.args.max_train_batches > 0 and batch_idx >= self.args.max_train_batches:
                break

            current_images = batch['current_images'].to(self.device)
            sequence_images = batch['sequence_images'].to(self.device)
            seg_masks = batch['seg_masks'].to(self.device)
            clf_labels = batch['clf_labels'].to(self.device)
            has_seg_labels = batch['has_seg_labels'].to(self.device)
            
            if self.use_amp:
                with autocast():
                    outputs = self.model(current_images, sequence_images)
                    targets = {
                        'seg_masks': seg_masks,
                        'clf_labels': clf_labels
                    }
                    
                    loss_dict = self.criterion(outputs, targets, has_seg_labels)
                
                self.optimizer.zero_grad()
                self.scaler.scale(loss_dict['total_loss']).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(current_images, sequence_images)
                targets = {
                    'seg_masks': seg_masks,
                    'clf_labels': clf_labels
                }
                
                loss_dict = self.criterion(outputs, targets, has_seg_labels)
                self.optimizer.zero_grad()
                loss_dict['total_loss'].backward()
                self.optimizer.step()
            
            losses.update(loss_dict['total_loss'].item(), current_images.size(0))
            seg_losses.update(loss_dict['seg_loss'].item(), current_images.size(0))
            seg_aux_loss_value = loss_dict.get('seg_aux_loss', loss_dict['seg_loss'] * 0.0).item()
            seg_aux_losses.update(seg_aux_loss_value, current_images.size(0))
            clf_losses.update(loss_dict['clf_loss'].item(), current_images.size(0))
            
            clf_pred = None
            clf_acc = 0.0
            if not self.segmentation_only:
                with torch.no_grad():
                    clf_pred = outputs['classification'].argmax(dim=1)
                    all_clf_preds.append(clf_pred.detach().cpu())
                    all_clf_targets.append(clf_labels.detach().cpu())
                    clf_acc = (clf_pred == clf_labels).float().mean().item()

            postfix = {
                'Seg loss': f'{seg_losses.val:.4f}',
                'Clf loss': f'{clf_losses.val:.4f}',
                'LR': f'{self.optimizer.param_groups[0]["lr"]:.6f}'
            }
            if self.args.deep_supervision:
                postfix['Seg aux'] = f'{seg_aux_losses.val:.4f}'
            if not self.segmentation_only:
                postfix['Acc'] = f'{clf_acc:.3f}'
            pbar.set_postfix(postfix)
            
            global_step = epoch * len(self.train_loader) + batch_idx
            if batch_idx % 1500 == 0:
                self.writer.add_scalar('Train/Loss', losses.val, global_step)
                self.writer.add_scalar('Train/SegLoss', seg_losses.val, global_step)
                if self.args.deep_supervision:
                    self.writer.add_scalar('Train/SegAuxLoss', seg_aux_losses.val, global_step)
                self.writer.add_scalar('Train/ClfLoss', clf_losses.val, global_step)
                if not self.segmentation_only:
                    self.writer.add_scalar('Train/Accuracy', clf_acc, global_step)
                self.writer.add_scalar('Train/LR', self.optimizer.param_groups[0]['lr'], global_step)
            
            if batch_idx % 100 == 0:
                torch.cuda.empty_cache()
                del outputs, loss_dict
                if clf_pred is not None:
                    del clf_pred
                if has_seg_labels.sum() > 0:
                    del seg_masks, clf_labels
        
        torch.cuda.empty_cache()
        if self.segmentation_only or len(all_clf_preds) == 0:
            clf_acc = 0.0
        else:
            all_clf_preds = torch.cat(all_clf_preds, dim=0)
            all_clf_targets = torch.cat(all_clf_targets, dim=0)
            clf_metrics = self.metrics_calculator.calculate_classification_metrics(
                all_clf_preds, all_clf_targets
            )
            clf_acc = clf_metrics['overall_accuracy']

            del all_clf_preds, all_clf_targets
            torch.cuda.empty_cache()

        if not self.segmentation_only:
            self.writer.add_scalar('Train/DetailedAccuracy', clf_acc, epoch)

        return {
            'loss': losses.avg,
            'seg_loss': seg_losses.avg,
            'seg_aux_loss': seg_aux_losses.avg,
            'clf_loss': clf_losses.avg,
            'accuracy': clf_acc
        }
    
    def validate_epoch(self, epoch):
        """Validate one epoch."""
        self.model.eval()
        
        losses = AverageMeter()
        seg_losses = AverageMeter()
        seg_aux_losses = AverageMeter()
        clf_losses = AverageMeter()
        
        all_clf_preds = []
        all_clf_targets = []
        all_clf_probs = []
        seg_stream = self.metrics_calculator.init_segmentation_stream()
        
        initial_memory = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(tqdm(self.val_loader, desc='Validating')):
                if self.args.max_val_batches > 0 and batch_idx >= self.args.max_val_batches:
                    break

                current_images = batch['current_images'].to(self.device)
                sequence_images = batch['sequence_images'].to(self.device)
                seg_masks = batch['seg_masks'].to(self.device)
                clf_labels = batch['clf_labels'].to(self.device)
                has_seg_labels = batch['has_seg_labels'].to(self.device)
                
                if self.use_amp:
                    with autocast():
                        outputs = self.model(current_images, sequence_images)
                        targets = {
                            'seg_masks': seg_masks,
                            'clf_labels': clf_labels
                        }
                        
                        loss_dict = self.criterion(outputs, targets, has_seg_labels)
                    
                    losses.update(loss_dict['total_loss'].item(), current_images.size(0))
                    seg_losses.update(loss_dict['seg_loss'].item(), current_images.size(0))
                    seg_aux_loss_value = loss_dict.get('seg_aux_loss', loss_dict['seg_loss'] * 0.0).item()
                    seg_aux_losses.update(seg_aux_loss_value, current_images.size(0))
                    clf_losses.update(loss_dict['clf_loss'].item(), current_images.size(0))
                    clf_probs = None
                    clf_pred = None
                    if not self.segmentation_only:
                        clf_probs = F.softmax(outputs['classification'], dim=1)
                        clf_pred = outputs['classification'].argmax(dim=1)
                        all_clf_preds.append(clf_pred.detach().cpu())
                        all_clf_targets.append(clf_labels.detach().cpu())
                        all_clf_probs.append(clf_probs.detach().cpu())
                    if has_seg_labels.sum() > 0:
                        seg_outputs = outputs['segmentation'][has_seg_labels]
                        seg_pred = seg_outputs.argmax(dim=1)
                        seg_target = seg_masks[has_seg_labels]
                        self.metrics_calculator.update_segmentation_stream(
                            seg_stream, seg_pred, seg_target, prob_masks=None
                        )
                    if batch_idx % 100 == 0:
                        torch.cuda.empty_cache()
                        del outputs, loss_dict
                        if clf_probs is not None:
                            del clf_probs
                        if clf_pred is not None:
                            del clf_pred
                        if has_seg_labels.sum() > 0:
                            del seg_outputs, seg_pred, seg_target
                else:
                    outputs = self.model(current_images, sequence_images)
                    targets = {
                        'seg_masks': seg_masks,
                        'clf_labels': clf_labels
                    }
                    
                    loss_dict = self.criterion(outputs, targets, has_seg_labels)
                    losses.update(loss_dict['total_loss'].item(), current_images.size(0))
                    seg_losses.update(loss_dict['seg_loss'].item(), current_images.size(0))
                    seg_aux_loss_value = loss_dict.get('seg_aux_loss', loss_dict['seg_loss'] * 0.0).item()
                    seg_aux_losses.update(seg_aux_loss_value, current_images.size(0))
                    clf_losses.update(loss_dict['clf_loss'].item(), current_images.size(0))
                    clf_probs = None
                    clf_pred = None
                    if not self.segmentation_only:
                        clf_probs = F.softmax(outputs['classification'], dim=1)
                        clf_pred = outputs['classification'].argmax(dim=1)
                        all_clf_preds.append(clf_pred.detach().cpu())
                        all_clf_targets.append(clf_labels.detach().cpu())
                        all_clf_probs.append(clf_probs.detach().cpu())
                    if has_seg_labels.sum() > 0:
                        seg_outputs = outputs['segmentation'][has_seg_labels]
                        seg_pred = seg_outputs.argmax(dim=1)
                        seg_target = seg_masks[has_seg_labels]
                        self.metrics_calculator.update_segmentation_stream(
                            seg_stream, seg_pred, seg_target, prob_masks=None
                        )
                    
                    if batch_idx % 50 == 0:
                        torch.cuda.empty_cache()
                        del outputs, loss_dict
                        if clf_probs is not None:
                            del clf_probs
                        if clf_pred is not None:
                            del clf_pred
                        if has_seg_labels.sum() > 0:
                            del seg_outputs, seg_pred, seg_target
        
        torch.cuda.empty_cache()
        seg_metrics = self.metrics_calculator.finalize_segmentation_stream(
            seg_stream, prob_masks=None
        )

        if self.segmentation_only or len(all_clf_preds) == 0:
            clf_metrics = {
                'overall_accuracy': 0.0,
                'class_metrics': {},
                'confusion_matrix': None,
                'auc_scores': {}
            }
        else:
            all_clf_preds = torch.cat(all_clf_preds, dim=0)
            all_clf_targets = torch.cat(all_clf_targets, dim=0)
            all_clf_probs = torch.cat(all_clf_probs, dim=0)

            clf_metrics = self.metrics_calculator.calculate_classification_metrics(
                all_clf_preds, all_clf_targets, all_clf_probs
            )

            del all_clf_preds, all_clf_targets, all_clf_probs
            torch.cuda.empty_cache()
        
        self.writer.add_scalar('Val/Loss', losses.avg, epoch)
        self.writer.add_scalar('Val/SegLoss', seg_losses.avg, epoch)
        if self.args.deep_supervision:
            self.writer.add_scalar('Val/SegAuxLoss', seg_aux_losses.avg, epoch)
        self.writer.add_scalar('Val/ClfLoss', clf_losses.avg, epoch)
        if not self.segmentation_only:
            self.writer.add_scalar('Val/Accuracy', clf_metrics['overall_accuracy'], epoch)
        self.writer.add_scalar('Val/Dice', seg_metrics['overall_dice'], epoch)
        self.writer.add_scalar('Val/ContourHitRate', seg_metrics['overall_contour_hit_rate'], epoch)
        
        if (not self.segmentation_only) and 'auc_scores' in clf_metrics and clf_metrics['auc_scores']:
            overall_auc = clf_metrics['auc_scores'].get('overall', 0)
            self.writer.add_scalar('Val/AUC', overall_auc, epoch)
        
        if not self.segmentation_only:
            for class_name, metrics in clf_metrics['class_metrics'].items():
                self.writer.add_scalar(f'Val/Clf_{class_name}_Acc', metrics['accuracy'], epoch)
                self.writer.add_scalar(f'Val/Clf_{class_name}_Sensitivity', metrics['sensitivity'], epoch)
                self.writer.add_scalar(f'Val/Clf_{class_name}_Specificity', metrics['specificity'], epoch)
                self.writer.add_scalar(f'Val/Clf_{class_name}_Precision', metrics['precision'], epoch)
                self.writer.add_scalar(f'Val/Clf_{class_name}_F1', metrics['f1_score'], epoch)
                
                if 'auc_scores' in clf_metrics and clf_metrics['auc_scores']:
                    auc = clf_metrics['auc_scores'].get(class_name, 0)
                    self.writer.add_scalar(f'Val/Clf_{class_name}_AUC', auc, epoch)
        
        for class_name, metrics in seg_metrics['class_metrics'].items():
            self.writer.add_scalar(f'Val/Seg_{class_name}_Dice', metrics['dice'], epoch)
            self.writer.add_scalar(f'Val/Seg_{class_name}_IoU', metrics['iou'], epoch)
            self.writer.add_scalar(f'Val/Seg_{class_name}_ContourHitRate', metrics['contour_hit_rate'], epoch)
            self.writer.add_scalar(f'Val/Seg_{class_name}_Accuracy', metrics['accuracy'], epoch)
            self.writer.add_scalar(f'Val/Seg_{class_name}_Sensitivity', metrics['sensitivity'], epoch)
            self.writer.add_scalar(f'Val/Seg_{class_name}_Specificity', metrics['specificity'], epoch)
        
        report_text = self.metrics_calculator.format_metrics_report(
            clf_metrics,
            seg_metrics,
            epoch,
            include_classification=not self.segmentation_only
        )
        self.logger.info(f"\n{report_text}")
        
        report_path = os.path.join(self.output_dir, f'metrics_epoch_{epoch}.txt')
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report_text)
        
        return {
            'loss': losses.avg,
            'seg_loss': seg_losses.avg,
            'seg_aux_loss': seg_aux_losses.avg,
            'clf_loss': clf_losses.avg,
            'accuracy': clf_metrics['overall_accuracy'],
            'dice': seg_metrics['overall_dice'],
            'contour_hit_rate': seg_metrics['overall_contour_hit_rate']
        }
    
    def train(self):
        """Start training."""
        self.logger.info("="*80)
        self.logger.info("Starting training")
        self.logger.info("="*80)
        self.logger.info(f"Output dir: {self.output_dir}")
        self.logger.info(f"Device: {self.device}")
        
        self.log_memory_usage("Before training")
        
        start_time = time.time()
        
        for epoch in range(self.start_epoch, self.args.epochs):
            epoch_start = time.time()
            
            self.log_memory_usage(f"Before epoch {epoch}")
            
            train_metrics = self.train_epoch(epoch)
            
            self.cleanup_memory()
            self.log_memory_usage(f"After epoch {epoch} train")
            
            do_eval = ((epoch - self.start_epoch) % self.args.eval_interval == 0) or (epoch == self.args.epochs - 1)
            val_metrics = None
            if do_eval:
                val_metrics = self.validate_epoch(epoch)
                self.force_memory_cleanup()
                self.log_memory_usage(f"After epoch {epoch} val")
                if not self.segmentation_only:
                    self._maybe_adjust_clf_weight(val_metrics['accuracy'], epoch)
            
            self.scheduler.step()
            
            if do_eval:
                is_best_acc = val_metrics['accuracy'] > self.best_val_acc
                is_best_dice = val_metrics['dice'] > self.best_val_iou
                is_best = is_best_dice if self.segmentation_only else (is_best_acc or is_best_dice)
                
                if (not self.segmentation_only) and is_best_acc:
                    self.best_val_acc = val_metrics['accuracy']
                if is_best_dice:
                    self.best_val_iou = val_metrics['dice']
                
                self.save_checkpoint(epoch, is_best)
            else:
                self.save_checkpoint(epoch, is_best=False)
            
            epoch_time = time.time() - epoch_start
            
            self.logger.info(f"\nEpoch {epoch}:")
            if self.segmentation_only:
                self.logger.info(f"  Train - Loss: {train_metrics['loss']:.4f}, "
                               f"Seg: {train_metrics['seg_loss']:.4f}, "
                               f"SegAux: {train_metrics['seg_aux_loss']:.4f}, "
                               f"Clf: {train_metrics['clf_loss']:.4f} (disabled)")
            else:
                self.logger.info(f"  Train - Loss: {train_metrics['loss']:.4f}, "
                               f"Seg: {train_metrics['seg_loss']:.4f}, "
                               f"SegAux: {train_metrics['seg_aux_loss']:.4f}, "
                               f"Clf: {train_metrics['clf_loss']:.4f}, "
                               f"Acc: {train_metrics['accuracy']:.3f}")
            if do_eval:
                if self.segmentation_only:
                    self.logger.info(f"  Val   - Loss: {val_metrics['loss']:.4f}, "
                                   f"Seg: {val_metrics['seg_loss']:.4f}, "
                                   f"SegAux: {val_metrics['seg_aux_loss']:.4f}, "
                                   f"Clf: {val_metrics['clf_loss']:.4f} (disabled), "
                                   f"Dice: {val_metrics['dice']:.3f}, "
                                   f"Contour: {val_metrics['contour_hit_rate']:.3f}")
                else:
                    self.logger.info(f"  Val   - Loss: {val_metrics['loss']:.4f}, "
                                   f"Seg: {val_metrics['seg_loss']:.4f}, "
                                   f"SegAux: {val_metrics['seg_aux_loss']:.4f}, "
                                   f"Clf: {val_metrics['clf_loss']:.4f}, "
                                   f"Acc: {val_metrics['accuracy']:.3f}, "
                                   f"Dice: {val_metrics['dice']:.3f}, "
                                   f"Contour: {val_metrics['contour_hit_rate']:.3f}")
            else:
                self.logger.info(f"  Val: skipped (eval_interval={self.args.eval_interval})")
            self.logger.info(f"  Time: {epoch_time:.1f}s")
            
            if do_eval:
                if is_best:
                    if (not self.segmentation_only) and is_best_acc:
                        self.logger.info(f"  🎉 New best acc: {self.best_val_acc:.3f}")
                    if is_best_dice:
                        self.logger.info(f"  🎉 New best Dice: {self.best_val_iou:.3f}")
                if self.segmentation_only:
                    self.logger.info(f"  Best - Dice: {self.best_val_iou:.3f}")
                else:
                    self.logger.info(f"  Best - Acc: {self.best_val_acc:.3f}, Dice: {self.best_val_iou:.3f}")
            
            self.cleanup_memory()
        
        total_time = time.time() - start_time
        self.logger.info(f"\nTraining done. Total time: {total_time/3600:.1f}h")
        if self.segmentation_only:
            self.logger.info(f"Best - Dice={self.best_val_iou:.3f}")
        else:
            self.logger.info(f"Best - Acc={self.best_val_acc:.3f}, Dice={self.best_val_iou:.3f}")
        self.logger.info(f"Results saved to: {self.output_dir}")
        
        self.log_memory_usage("After training")
        
        self.writer.close()

def main():
    def str2bool(value):
        if isinstance(value, bool):
            return value
        value = value.lower()
        if value in ('true', '1', 'yes', 'y', 't'):
            return True
        if value in ('false', '0', 'no', 'n', 'f'):
            return False
        raise argparse.ArgumentTypeError("Boolean value expected.")

    parser = argparse.ArgumentParser(description='Multi-task ultrasound video training with enhanced metrics')
    
    parser.add_argument('--random_seed', type=int, default=42,
                      help='Random seed for reproducibility')
    
    parser.add_argument('--csv_file', type=str, default=os.path.join(PROJECT_ROOT, 'data', 'sample_data.csv'),
                      help='CSV data file path')
    parser.add_argument('--use_predefined_split', type=str2bool, default=True,
                      help='Use predefined split (CSV must have split column)')
    parser.add_argument('--drop_labels', type=str, default='',
                      help='Classification labels to drop, comma-separated')
    parser.add_argument('--batch_size', type=int, default=32,
                      help='Batch size')
    parser.add_argument('--sequence_length', type=int, default=5,
                      help='Sequence length')
    parser.add_argument('--seg_ratio', type=float, default=0.8,
                      help='Segmentation data ratio per batch')
    parser.add_argument('--seg_only_train', type=str2bool, default=False,
                      help='Train only with segmentation-labeled samples')
    parser.add_argument('--segmentation_only', type=str2bool, default=False,
                      help='Disable classification supervision and run pure segmentation training')
    parser.add_argument('--val_split', type=float, default=0.1,
                      help='Validation split ratio (when use_predefined_split=False)')
    parser.add_argument('--num_workers', type=int, default=4,
                      help='Data loader workers')
    
    parser.add_argument('--split_mode', type=str, default='video',
                      choices=['video', 'image'],
                      help='Split mode: video or image')
    
    parser.add_argument('--use_medical_augmentation', type=str2bool, default=True,
                      help='Enable medical data augmentation')
    parser.add_argument('--augmentation_level', type=str, default='medium',
                      choices=['light', 'medium', 'strong'],
                      help='Augmentation strength')
    parser.add_argument('--task_type', type=str, default='both',
                      choices=['both', 'classification', 'segmentation'],
                      help='Task type for augmentation strategy')
    
    parser.add_argument('--use_amp', type=str2bool, default=True,
                      help='Enable mixed precision training')
    parser.add_argument('--amp_scale', type=int, default=65536,
                      help='Gradient scaling factor')
    
    parser.add_argument('--backbone', type=str, default='resnet50',
                      choices=['resnet50', 'resnet101'],
                      help='Backbone network')
    parser.add_argument('--lstm_hidden_dim', type=int, default=256,
                      help='LSTM hidden dimension')
    parser.add_argument('--lstm_num_layers', type=int, default=3,
                      help='LSTM layers')
    parser.add_argument('--lstm_clf_weight', type=float, default=2.0,
                      help='LSTM weight in classification branch')
    parser.add_argument('--lstm_seg_weight', type=float, default=0.2,
                      help='LSTM weight in segmentation branch')
    parser.add_argument('--sequence_feature_mode', type=str, default='loop',
                      choices=['loop', 'batch'],
                      help='Sequence features: loop=per-frame, batch=merge')
    parser.add_argument('--use_lstm', type=str2bool, default=True,
                      help='Use LSTM; False for ablation (CNN-only)')
    parser.add_argument('--num_seg_classes', type=int, default=13,
                      help='Segmentation classes')
    parser.add_argument('--seg_class_weights', type=float, nargs='+', 
                      default=[0.05, 0.1, 0.15, 0.15, 0.15, 0.15, 0.2, 0.15, 0.2, 0.2, 0.3, 0.3, 0.2],
                      help='Per-class segmentation weights')
    
    parser.add_argument('--epochs', type=int, default=300,
                      help='Training epochs')
    parser.add_argument('--learning_rate', type=float, default=1e-4,
                      help='Learning rate')
    parser.add_argument('--lr_min', type=float, default=None,
                      help='Minimum learning rate for cosine schedule (default: learning_rate*0.01)')
    parser.add_argument('--weight_decay', type=float, default=2e-4,
                      help='Weight decay')
    parser.add_argument('--seg_weight', type=float, default=2.0,
                      help='Segmentation loss weight')
    parser.add_argument('--clf_weight', type=float, default=0.2,
                      help='Classification loss weight')
    parser.add_argument('--eval_interval', type=int, default=2,
                      help='Evaluation interval (epochs)')
    parser.add_argument('--max_train_batches', type=int, default=-1,
                      help='Maximum train batches per epoch; <=0 means all')
    parser.add_argument('--max_val_batches', type=int, default=-1,
                      help='Maximum validation batches per epoch; <=0 means all')
    parser.add_argument('--dice_ce_alpha', type=float, default=0.5,
                      help='Dice-CE combination weight')
    
    parser.add_argument('--output_dir', type=str, default='./outputs',
                      help='Output directory')
    parser.add_argument('--resume', type=str, default='',
                      help='Checkpoint path to resume')
    parser.add_argument('--save_interval', type=int, default=2,
                      help='Checkpoint save interval (epochs)')
    
    args = parser.parse_args()

    # Keep experimental options fixed-off in the public training entrypoint.
    args.class_aware_sampling = False
    args.class_aware_power = 1.0
    args.class_aware_min_pixels = 20
    args.decoder_use_scse = False
    args.deep_supervision = False
    args.deep_supervision_weight = 0.4
    args.auto_clf_weight = False
    args.auto_clf_threshold = 0.998
    args.auto_clf_patience = 3
    args.auto_clf_factor = 0.5
    args.auto_clf_min = 0.1
    args.use_focal_loss = False
    args.focal_gamma = 2.0
    args.focal_weight = 0.5
    
    if args.lr_min is not None:
        if args.lr_min < 0.0:
            raise ValueError(f"lr_min must be >= 0, got {args.lr_min}")
        if args.lr_min > args.learning_rate:
            raise ValueError(f"lr_min must be <= learning_rate ({args.learning_rate}), got {args.lr_min}")

    if args.drop_labels.strip():
        args.drop_labels_list = [label.strip() for label in args.drop_labels.split(',') if label.strip()]
    else:
        args.drop_labels_list = []

    trainer = Trainer(args)
    trainer.train()

if __name__ == "__main__":
    main()



