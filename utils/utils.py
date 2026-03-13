"""
# Copyright (c) 2025, Shuxi. Inc. All Rights Reserved
# @brief     : Utility Functions for Ultrasound Video Analysis
"""

import torch
import torch.nn as nn
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import cv2
from PIL import Image


class AverageMeter:
    """Average value calculator"""
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def calculate_metrics(predictions, targets, num_classes, class_names=None):
    """Calculate classification metrics"""
    # Convert to numpy array
    if torch.is_tensor(predictions):
        predictions = predictions.cpu().numpy()
    if torch.is_tensor(targets):
        targets = targets.cpu().numpy()
    
    # Calculate accuracy
    accuracy = (predictions == targets).mean()
    
    # Compute confusion matrix
    cm = confusion_matrix(targets, predictions, labels=list(range(num_classes)))
    
    # Compute per-class precision, recall, F1 score
    report = classification_report(targets, predictions, 
                                 labels=list(range(num_classes)),
                                 target_names=class_names,
                                 output_dict=True, 
                                 zero_division=0)
    
    return {
        'accuracy': accuracy,
        'confusion_matrix': cm,
        'classification_report': report
    }


def calculate_iou(pred_mask, true_mask, num_classes, ignore_index=255):
    """Calculate IoU metric"""
    ious = []
    
    for c in range(num_classes):
        pred_c = (pred_mask == c)
        true_c = (true_mask == c)
        
        # Ignore ignore_index
        if ignore_index is not None:
            valid_mask = (true_mask != ignore_index)
            pred_c = pred_c & valid_mask
            true_c = true_c & valid_mask
        
        intersection = (pred_c & true_c).sum()
        union = (pred_c | true_c).sum()
        
        if union == 0:
            iou = 1.0 if intersection == 0 else 0.0
        else:
            iou = intersection.float() / union.float()
        
        ious.append(iou.item() if torch.is_tensor(iou) else iou)
    
    return ious


def dice_coefficient(pred_mask, true_mask, num_classes, ignore_index=255):
    """Calculate Dice coefficient"""
    dice_scores = []
    
    for c in range(num_classes):
        pred_c = (pred_mask == c)
        true_c = (true_mask == c)
        
        # Ignore ignore_index
        if ignore_index is not None:
            valid_mask = (true_mask != ignore_index)
            pred_c = pred_c & valid_mask
            true_c = true_c & valid_mask
        
        intersection = (pred_c & true_c).sum()
        total = pred_c.sum() + true_c.sum()
        
        if total == 0:
            dice = 1.0 if intersection == 0 else 0.0
        else:
            dice = (2.0 * intersection.float()) / total.float()
        
        dice_scores.append(dice.item() if torch.is_tensor(dice) else dice)
    
    return dice_scores


def save_checkpoint(model, optimizer, scheduler, epoch, best_metrics, save_path):
    """Save checkpoint"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'best_metrics': best_metrics
    }
    
    torch.save(checkpoint, save_path)
    print(f"Checkpoint saved to: {save_path}")


def load_checkpoint(model, optimizer, scheduler, checkpoint_path):
    """Load checkpoint"""
    if not os.path.exists(checkpoint_path):
        print(f"Checkpoint file does not exist: {checkpoint_path}")
        return 0, {}
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    if scheduler and 'scheduler_state_dict' in checkpoint and checkpoint['scheduler_state_dict']:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    epoch = checkpoint.get('epoch', 0)
    best_metrics = checkpoint.get('best_metrics', {})
    
    print(f"Checkpoint loaded: epoch {epoch}")
    return epoch, best_metrics


def visualize_predictions(images, seg_preds, seg_targets, clf_preds, clf_targets, 
                         class_names, save_path=None, max_samples=8):
    """Visualize prediction results"""
    batch_size = min(len(images), max_samples)
    fig, axes = plt.subplots(batch_size, 4, figsize=(16, 4 * batch_size))
    
    if batch_size == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(batch_size):
        # Original image
        img = images[i]
        if torch.is_tensor(img):
            img = img.cpu().numpy()
        if img.shape[0] == 3:  # CHW -> HWC
            img = img.transpose(1, 2, 0)
        img = (img - img.min()) / (img.max() - img.min())  # Normalize to [0,1]
        
        axes[i, 0].imshow(img)
        axes[i, 0].set_title('Original')
        axes[i, 0].axis('off')
        
        # Segmentation prediction
        seg_pred = seg_preds[i] if not torch.is_tensor(seg_preds[i]) else seg_preds[i].cpu().numpy()
        axes[i, 1].imshow(seg_pred, cmap='tab10')
        axes[i, 1].set_title('Segmentation Pred')
        axes[i, 1].axis('off')
        
        # Segmentation ground truth
        seg_target = seg_targets[i] if not torch.is_tensor(seg_targets[i]) else seg_targets[i].cpu().numpy()
        axes[i, 2].imshow(seg_target, cmap='tab10')
        axes[i, 2].set_title('Segmentation GT')
        axes[i, 2].axis('off')
        
        # Classification result
        clf_pred = clf_preds[i] if not torch.is_tensor(clf_preds[i]) else clf_preds[i].cpu().item()
        clf_target = clf_targets[i] if not torch.is_tensor(clf_targets[i]) else clf_targets[i].cpu().item()
        
        axes[i, 3].text(0.5, 0.6, f'Pred: {class_names[clf_pred]}', 
                       ha='center', va='center', fontsize=12, 
                       color='green' if clf_pred == clf_target else 'red')
        axes[i, 3].text(0.5, 0.4, f'GT: {class_names[clf_target]}', 
                       ha='center', va='center', fontsize=12)
        axes[i, 3].set_title('Classification')
        axes[i, 3].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_confusion_matrix(cm, class_names, save_path=None):
    """Plot confusion matrix"""
    plt.figure(figsize=(10, 8))
    
    # Calculate percentage
    cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    
    # Plot heatmap
    sns.heatmap(cm_percent, annot=True, fmt='.1f', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    
    plt.title('Confusion Matrix (%)')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_training_curves(train_losses, val_losses, train_accs, val_accs, save_path=None):
    """Plot training curves"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Loss curve
    epochs = range(1, len(train_losses) + 1)
    ax1.plot(epochs, train_losses, 'b-', label='Train Loss')
    ax1.plot(epochs, val_losses, 'r-', label='Val Loss')
    ax1.set_title('Loss Curve')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)
    
    # Accuracy curve
    ax2.plot(epochs, train_accs, 'b-', label='Train Acc')
    ax2.plot(epochs, val_accs, 'r-', label='Val Acc')
    ax2.set_title('Accuracy Curve')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def colorize_mask(mask, num_classes):
    """Add color to segmentation mask"""
    # Create color palette
    palette = [
        [0, 0, 0],      # Background - black
        [255, 0, 0],    # Class 1 - red
        [0, 255, 0],    # Class 2 - green
        [0, 0, 255],    # Class 3 - blue
        [255, 255, 0],  # Class 4 - yellow
        [255, 0, 255],  # Class 5 - magenta
        [0, 255, 255],  # Class 6 - cyan
        [128, 128, 128], # Class 7 - gray
    ]
    
    # Extend palette to required number of classes
    while len(palette) < num_classes:
        palette.append([np.random.randint(0, 256) for _ in range(3)])
    
    # Create colored mask
    colored_mask = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    
    for i in range(num_classes):
        colored_mask[mask == i] = palette[i]
    
    return colored_mask


def overlay_mask_on_image(image, mask, alpha=0.5):
    """Overlay segmentation mask on original image"""
    if torch.is_tensor(image):
        image = image.cpu().numpy()
    if torch.is_tensor(mask):
        mask = mask.cpu().numpy()
    
    # Ensure image format is correct
    if image.shape[0] == 3:  # CHW -> HWC
        image = image.transpose(1, 2, 0)
    
    # Normalize image to [0, 255]
    image = ((image - image.min()) / (image.max() - image.min()) * 255).astype(np.uint8)
    
    # Ensure mask is colored
    if len(mask.shape) == 2:
        num_classes = int(mask.max()) + 1
        mask = colorize_mask(mask, num_classes)
    
    # Overlay
    overlay = cv2.addWeighted(image, 1 - alpha, mask, alpha, 0)
    
    return overlay


def create_video_from_frames(frame_paths, output_path, fps=10):
    """Create video from frame sequence"""
    if not frame_paths:
        return
    
    # Read first frame to get dimensions
    first_frame = cv2.imread(frame_paths[0])
    height, width, _ = first_frame.shape
    
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Write all frames
    for frame_path in frame_paths:
        frame = cv2.imread(frame_path)
        video_writer.write(frame)
    
    video_writer.release()
    print(f"Video saved to: {output_path}")


def count_parameters(model):
    """Count model parameters"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        'total': total_params,
        'trainable': trainable_params,
        'frozen': total_params - trainable_params
    }


def get_lr(optimizer):
    """Get current learning rate"""
    for param_group in optimizer.param_groups:
        return param_group['lr']


def set_lr(optimizer, lr):
    """Set learning rate"""
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


class EarlyStopping:
    """Early stopping mechanism"""
    def __init__(self, patience=10, min_delta=0.001, mode='max'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best_score = None
        self.counter = 0
        self.early_stop = False
        
    def __call__(self, score):
        if self.best_score is None:
            self.best_score = score
        elif self.mode == 'max':
            if score < self.best_score + self.min_delta:
                self.counter += 1
            else:
                self.best_score = score
                self.counter = 0
        else:  # mode == 'min'
            if score > self.best_score - self.min_delta:
                self.counter += 1
            else:
                self.best_score = score
                self.counter = 0
                
        if self.counter >= self.patience:
            self.early_stop = True
            
        return self.early_stop


def freeze_layers(model, layer_names):
    """Freeze parameters of specified layers"""
    for name, param in model.named_parameters():
        for layer_name in layer_names:
            if layer_name in name:
                param.requires_grad = False
                break


def unfreeze_layers(model, layer_names):
    """Unfreeze parameters of specified layers"""
    for name, param in model.named_parameters():
        for layer_name in layer_names:
            if layer_name in name:
                param.requires_grad = True
                break
