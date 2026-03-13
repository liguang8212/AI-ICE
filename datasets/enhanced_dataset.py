#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
# Copyright (c) 2025, Shuxi. Inc. All Rights Reserved
# @brief     : Enhanced Ultrasound Video Dataset with Medical Data Augmentation
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import pandas as pd
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
from torchvision.transforms import InterpolationMode
import os
import re
from collections import defaultdict
import random
import tempfile
import time

# Import medical augmentation module
from utils.medical_augmentation import create_medical_transforms, AdaptiveAugmentation


class EnhancedUltrasoundDataset(Dataset):
    """Enhanced ultrasound video dataset with integrated medical data augmentation."""
    
    def __init__(self, csv_file, sequence_length=5, transform=None, mode='train', 
                 seg_ratio=0.3, augmentation_level='medium', task_type='both',
                 current_epoch=0, total_epochs=300):
        """
        Args:
            csv_file: Path to CSV data file
            sequence_length: Temporal sequence length
            transform: Custom data transform (optional)
            mode: 'train' or 'val'
            seg_ratio: Ratio of samples with segmentation labels in each batch
            augmentation_level: 'light', 'medium', 'strong' augmentation strength
            task_type: 'classification', 'segmentation', 'both' task type
            current_epoch: Current training epoch (for adaptive augmentation)
            total_epochs: Total training epochs
        """
        self.csv_file = csv_file
        self.sequence_length = sequence_length
        self.mode = mode
        self.seg_ratio = seg_ratio
        self.augmentation_level = augmentation_level
        self.task_type = task_type
        self.current_epoch = current_epoch
        self.total_epochs = total_epochs
        
        # Adaptive augmentation
        self.adaptive_aug = AdaptiveAugmentation(total_epochs)
        
        # Use medical augmentation as default transform
        self.transform = transform or self.default_transform()
        
        # Load data
        self.df = pd.read_csv(csv_file)
        
        # Process classification labels
        self.class_names = sorted(self.df['clf_label'].unique())
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}
        self.num_classes = len(self.class_names)
        
        # Group data by video
        self.video_groups = self._group_by_video()
        print(f"Total video_groups number: {len(self.video_groups)}")
        
        # Separate data with and without segmentation labels
        self.seg_data, self.clf_only_data = self._separate_data()
        
        print(f"Dataset statistics ({mode}):")
        print(f"  Total images: {len(self.df)}")
        print(f"  Total videos: {len(self.video_groups)}")
        print(f"  Data with segmentation labels: {len(self.seg_data)}")
        print(f"  Classification-only data: {len(self.clf_only_data)}")
        print(f"  Classification classes: {self.class_names}")
        
    def default_transform(self):
        """Default medical data augmentation."""
        # Adjust augmentation strength by training stage
        if self.mode == 'train':
            aug_level = self.adaptive_aug.get_augmentation_level(
                self.current_epoch
            )
        else:
            aug_level = 'light'
        
        return create_medical_transforms(
            mode=self.mode,
            task_type=self.task_type,
            augmentation_level=aug_level
        )
    
    def _group_by_video(self):
        """Group data by video."""
        video_groups = defaultdict(list)
        
        for idx, row in self.df.iterrows():
            file_path = row['file_name']
            
            # Extract video ID from file path (based on filename pattern)
            # e.g.: .../2023112702_27_NBRFQP8U_view_000010.png
            base_name = os.path.basename(file_path)
            # Remove frame number part, keep video identifier
            video_id = '_'.join(base_name.split('_')[:-2])
            
            video_groups[video_id].append(idx)
        
        # Sort each video's data by frame number
        for video_id in video_groups:
            video_groups[video_id] = sorted(video_groups[video_id], 
                                          key=lambda x: self.df.iloc[x]['file_name'])
        
        return dict(video_groups)
    
    def _separate_data(self):
        """Separate data with and without segmentation labels."""
        seg_data = []
        clf_only_data = []
        
        for idx, row in self.df.iterrows():
            if row['seg_label'] != 'none':
                seg_data.append(idx)
            else:
                clf_only_data.append(idx)
        
        return seg_data, clf_only_data
    
    def _get_sequence_for_index(self, idx):
        """Get temporal sequence for given index."""
        file_path = self.df.iloc[idx]['file_name']
        base_name = os.path.basename(file_path)
        video_id = '_'.join(base_name.split('_')[:-2])
        
        # Get all frames of this video
        video_indices = self.video_groups.get(video_id, [idx])
        
        # Find current frame position in video
        try:
            current_pos = video_indices.index(idx)
        except ValueError:
            current_pos = 0
        
        # Build sequence (current frame and preceding frames)
        sequence_indices = []
        for i in range(self.sequence_length):
            frame_pos = current_pos - (self.sequence_length - 1 - i)
            if frame_pos < 0:
                # If out of range, use first frame
                sequence_indices.append(video_indices[0])
            else:
                sequence_indices.append(video_indices[min(frame_pos, len(video_indices) - 1)])
        
        return sequence_indices
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        """Get single sample."""
        row = self.df.iloc[idx]
        
        # Current frame info
        image_path = row['file_name']
        seg_label_path = row['seg_label']
        clf_label = self.class_to_idx[row['clf_label']]
        
        # Load current frame image
        try:
            current_image = Image.open(image_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            # Return black image as fallback
            current_image = torch.zeros(3, 256, 256)
        
        # Load segmentation label
        has_seg_label = seg_label_path != 'none'
        if has_seg_label:
            try:
                seg_mask = Image.open(seg_label_path).convert('L')
                # Use nearest-neighbor interpolation to preserve integer labels, avoid connected-component fragmentation
                seg_mask = transforms.Resize((256, 256), interpolation=InterpolationMode.NEAREST)(seg_mask)
            except Exception as e:
                print(f"Error loading segmentation mask {seg_label_path}: {e}")
                seg_mask = Image.new('L', (256, 256), 0)
                has_seg_label = False
        else:
            seg_mask = Image.new('L', (256, 256), 0)
        
        # Get temporal sequence
        sequence_indices = self._get_sequence_for_index(idx)
        sequence_images = []
        
        # Load all temporal images
        all_images = [current_image]  # Include current frame
        for seq_idx in sequence_indices:
            seq_path = self.df.iloc[seq_idx]['file_name']
            try:
                seq_image = Image.open(seq_path).convert('RGB')
                all_images.append(seq_image)
            except Exception as e:
                # Use black image as fallback
                all_images.append(torch.zeros(3, 256, 256))
        
        # Apply medical data augmentation (to all images and masks)
        if self.mode == 'train':
            # Medical augmentation requires numpy array format
            all_images_np = [np.array(img) if isinstance(img, Image.Image) else img for img in all_images]
            
            if has_seg_label:
                # Augment both image and mask together
                current_image, seg_mask = self.transform(all_images_np[0], np.array(seg_mask))
            else:
                current_image = self.transform(all_images_np[0])
            
            # Apply same transform to temporal frames
            for seq_img in all_images_np[1:]:
                seq_img_tensor = self.transform(seq_img)
                sequence_images.append(seq_img_tensor)
        else:
            # Validation mode: only normalization
            current_image = self.transform(np.array(current_image))
            for seq_img in all_images[1:]:
                seq_img_tensor = self.transform(np.array(seq_img))
                sequence_images.append(seq_img_tensor)
        
        # Convert segmentation mask to tensor
        if has_seg_label and not torch.is_tensor(seg_mask):
            seg_mask = torch.from_numpy(seg_mask).long()
        elif not has_seg_label:
            seg_mask = torch.zeros(256, 256, dtype=torch.long)
        
        sequence_images = torch.stack(sequence_images)  # [T, C, H, W]
        
        return {
            'current_image': current_image,      # [C, H, W]
            'sequence_images': sequence_images,  # [T, C, H, W]
            'seg_mask': seg_mask,               # [H, W]
            'clf_label': clf_label,             # scalar
            'has_seg_label': has_seg_label,     # bool
            'image_path': image_path           # string
        }


class EnhancedBalancedBatchSampler:
    """Enhanced balanced sampler."""
    
    def __init__(self, dataset, batch_size, seg_ratio=0.3, drop_last=True):
        self.dataset = dataset
        self.batch_size = batch_size
        self.seg_ratio = seg_ratio
        self.drop_last = drop_last
        
        self.seg_indices = dataset.seg_data
        self.clf_indices = dataset.clf_only_data
        
        # Compute segmentation and classification counts per batch
        self.seg_per_batch = int(batch_size * seg_ratio)
        self.clf_per_batch = batch_size - self.seg_per_batch
        
        print(f"Enhanced sampler config:")
        print(f"  Batch size: {batch_size}")
        print(f"  Segmentation samples per batch: {self.seg_per_batch}")
        print(f"  Classification samples per batch: {self.clf_per_batch}")
        print(f"  Total segmentation samples: {len(self.seg_indices)}")
        print(f"  Total classification samples: {len(self.clf_indices)}")
        
        # Compute epoch length
        self.epoch_length = max(
            len(self.seg_indices) // max(1, self.seg_per_batch),
            len(self.clf_indices) // max(1, self.clf_per_batch)
        )
        
        print(f"  Batches per epoch: {self.epoch_length}")
        
    def __iter__(self):
        # Create index pools
        seg_pool = self.seg_indices.copy()
        clf_pool = self.clf_indices.copy()
        
        # Shuffle
        random.shuffle(seg_pool)
        random.shuffle(clf_pool)
        
        seg_idx = 0
        clf_idx = 0
        
        for _ in range(self.epoch_length):
            batch_indices = []
            
            # Add segmentation data
            for _ in range(self.seg_per_batch):
                if seg_idx >= len(seg_pool):
                    seg_idx = 0
                    random.shuffle(seg_pool)
                batch_indices.append(seg_pool[seg_idx])
                seg_idx += 1
            
            # Add classification data
            for _ in range(self.clf_per_batch):
                if clf_idx >= len(clf_pool):
                    clf_idx = 0
                    random.shuffle(clf_pool)
                batch_indices.append(clf_pool[clf_idx])
                clf_idx += 1
            
            # Shuffle batch
            random.shuffle(batch_indices)
            yield batch_indices
    
    def __len__(self):
        return self.epoch_length


def enhanced_collate_fn(batch):
    """Enhanced collate function."""
    current_images = torch.stack([item['current_image'] for item in batch])
    sequence_images = torch.stack([item['sequence_images'] for item in batch])
    seg_masks = torch.stack([item['seg_mask'] for item in batch])
    clf_labels = torch.tensor([item['clf_label'] for item in batch])
    has_seg_labels = torch.tensor([item['has_seg_label'] for item in batch])
    
    return {
        'current_images': current_images,     # [B, C, H, W]
        'sequence_images': sequence_images,   # [B, T, C, H, W]
        'seg_masks': seg_masks,              # [B, H, W]
        'clf_labels': clf_labels,            # [B]
        'has_seg_labels': has_seg_labels,    # [B]
        'image_paths': [item['image_path'] for item in batch]
    }


def create_enhanced_data_loaders(csv_file, batch_size=8, sequence_length=5, 
                               seg_ratio=0.3, val_split=0.2, num_workers=2,
                               augmentation_level='medium', task_type='both',
                               current_epoch=0, total_epochs=30):
    """Create enhanced data loaders."""
    
    # Load all data
    df = pd.read_csv(csv_file)
    print(f"📊 Total images loaded: {len(df)}")
    
    # Split train and validation by video ID
    video_ids = []
    for _, row in df.iterrows():
        file_path = row['file_name']
        base_name = os.path.basename(file_path)
        video_id = '_'.join(base_name.split('_')[:-2])
        video_ids.append(video_id)
    
    unique_video_ids = list(set(video_ids))
    random.shuffle(unique_video_ids)
    
    val_size = int(len(unique_video_ids) * val_split)
    val_video_ids = set(unique_video_ids[:val_size])
    
    # Split data
    train_indices = []
    val_indices = []
    
    for idx, video_id in enumerate(video_ids):
        if video_id in val_video_ids:
            val_indices.append(idx)
        else:
            train_indices.append(idx)
    
    # Create train and validation subsets
    train_df = df.iloc[train_indices].reset_index(drop=True)
    val_df = df.iloc[val_indices].reset_index(drop=True)
    
    # Save temporary CSV files
    train_csv = f'/tmp/enhanced_train_data_{int(time.time())}.csv'
    val_csv = f'/tmp/enhanced_val_data_{int(time.time())}.csv'
    train_df.to_csv(train_csv, index=False)
    val_df.to_csv(val_csv, index=False)
    
    # Create datasets
    train_dataset = EnhancedUltrasoundDataset(
        csv_file=train_csv,
        sequence_length=sequence_length,
        mode='train',
        seg_ratio=seg_ratio,
        augmentation_level=augmentation_level,
        task_type=task_type,
        current_epoch=current_epoch,
        total_epochs=total_epochs
    )
    
    val_dataset = EnhancedUltrasoundDataset(
        csv_file=val_csv,
        sequence_length=sequence_length,
        mode='val',
        seg_ratio=seg_ratio,
        augmentation_level=augmentation_level,
        task_type=task_type,
        current_epoch=current_epoch,
        total_epochs=total_epochs
    )
    
    # Create samplers
    train_sampler = EnhancedBalancedBatchSampler(
        dataset=train_dataset,
        batch_size=batch_size,
        seg_ratio=seg_ratio
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_sampler=train_sampler,
        num_workers=num_workers,
        collate_fn=enhanced_collate_fn,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=enhanced_collate_fn,
        pin_memory=True
    )
    
    return train_loader, val_loader, train_dataset.num_classes


# Test code
if __name__ == "__main__":
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    csv_file = os.path.join(project_root, "data", "sample_data.csv")
    
    print("🧪 Testing enhanced dataset...")
    train_loader, val_loader, num_classes = create_enhanced_data_loaders(
        csv_file=csv_file,
        batch_size=4,
        sequence_length=5,
        seg_ratio=0.3
    )
    
    print(f"Number of classification classes: {num_classes}")
    print(f"Train batches: {len(train_loader)}")
    print(f"Validation batches: {len(val_loader)}")
