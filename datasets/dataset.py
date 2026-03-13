# -*- coding: utf-8 -*-
"""
# Copyright (c) 2025, Shuxi. Inc. All Rights Reserved
# @brief     : Ultrasound Video Dataset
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


def apply_label_mapping(df, label_map=None, drop_labels=None, label_col='clf_label'):
    """Apply classification label mapping and filtering."""
    if label_map:
        df[label_col] = df[label_col].map(lambda x: label_map.get(x, x))
    if drop_labels:
        df = df[~df[label_col].isin(drop_labels)].reset_index(drop=True)
    return df


class UltrasoundDataset(Dataset):
    """Ultrasound video dataset."""
    
    def __init__(self, csv_file, sequence_length=5, transform=None, mode='train', 
                 seg_ratio=0.3, use_medical_augmentation=False, 
                 augmentation_level='medium', task_type='both', 
                 indices=None, full_dataset_for_sequence=None,
                 label_map=None, drop_labels=None):
        """
        Args:
            csv_file: Path to CSV data file
            sequence_length: Temporal sequence length
            transform: Data transforms
            mode: 'train' or 'val'
            seg_ratio: Ratio of samples with segmentation labels in each batch
            use_medical_augmentation: Whether to use medical data augmentation
            augmentation_level: Augmentation strength ('light', 'medium', 'strong')
            task_type: Task type ('both', 'classification', 'segmentation')
            indices: If provided, only use data at these indices (for image-level split)
            full_dataset_for_sequence: Reference to full dataset for sequence building (image-level split)
        """
        self.csv_file = csv_file
        self.csv_dir = os.path.dirname(os.path.abspath(csv_file))
        self.sequence_length = sequence_length
        self.mode = mode
        self.seg_ratio = seg_ratio
        self.use_medical_augmentation = use_medical_augmentation
        self.augmentation_level = augmentation_level
        self.task_type = task_type
        self.transform = transform or self.default_transform()
        
        # Deduplication log for missing files (each worker records separately)
        self.missing_image_paths = set()
        self.missing_mask_paths = set()
        
        # Video-level temporally consistent transform cache
        self.video_transform_cache = {}
        
        # Load data
        self.full_df = pd.read_csv(csv_file)
        # Normalize paths: remove invisible whitespace
        self.full_df['file_name'] = self.full_df['file_name'].map(self._normalize_path_value)
        self.full_df['seg_label'] = self.full_df['seg_label'].map(self._normalize_path_value)
        # Apply label mapping and filtering
        self.full_df = apply_label_mapping(
            self.full_df, label_map=label_map, drop_labels=drop_labels
        )
        
        # Image-level index filtering support
        self.indices = indices
        self.full_dataset_for_sequence = full_dataset_for_sequence
        
        if indices is not None:
            # Image-level split: use only specified indices
            self.df = self.full_df.iloc[indices].reset_index(drop=True)
            # Store original index mapping for sequence construction
            self.original_indices = {new_idx: original_idx for new_idx, original_idx in enumerate(indices)}
            print(f"📸 Using image-level split, current set contains {len(indices)} images")
        else:
            # Video-level split: use all data
            self.df = self.full_df
            self.original_indices = None
            print(f"🎬 Using video-level split")
        
        # Process classification labels (ensure class consistency from full dataset)
        self.class_names = sorted(self.full_df['clf_label'].unique())
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}
        self.num_classes = len(self.class_names)
        
        # Group data by video (from full dataset, for sequence construction)
        if self.full_dataset_for_sequence is not None:
            # Use provided full dataset reference
            self.video_groups = self.full_dataset_for_sequence.video_groups
            self.full_df_for_sequence = self.full_dataset_for_sequence.full_df
            print(f"🔗 Using external full dataset for sequence construction")
        else:
            # Build video groups from current data
            self.video_groups = self._group_by_video(self.full_df)
            self.full_df_for_sequence = self.full_df
            print(f"🏗️ Building video groups from current data")
        
        print(f"Total video_groups number: {len(self.video_groups)}")
        
        # Separate data with and without segmentation labels (based on current dataset)
        self.seg_data, self.clf_only_data = self._separate_data() 
        
        print(f"Dataset statistics ({mode}):")
        print(f"  Images in current set: {len(self.df)}")
        print(f"  Total videos: {len(self.video_groups)}")
        print(f"  Data with segmentation labels: {len(self.seg_data)}")
        print(f"  Classification-only data: {len(self.clf_only_data)}")
        print(f"  Classification classes: {self.class_names}")
        
    def default_transform(self):
        """Default data transforms."""
        # If medical augmentation is enabled, use the medical augmentation module
        if self.use_medical_augmentation:
            try:
                from utils.medical_augmentation import create_medical_transforms
                return create_medical_transforms(
                    mode=self.mode,
                    task_type=self.task_type,
                    augmentation_level=self.augmentation_level
                )
            except ImportError:
                print("⚠️ Medical augmentation module not found, using default augmentation")
                # Fallback to default augmentation
                pass
        
        # Default torchvision augmentation
        if self.mode == 'train':
            return transforms.Compose([
                transforms.Resize((256, 256)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ])
        else:
            return transforms.Compose([
                transforms.Resize((256, 256)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ])

    def _normalize_path_value(self, value):
        if not isinstance(value, str):
            return value
        return value.replace('\xa0', ' ').strip()

    def _resolve_path(self, path):
        if not isinstance(path, str):
            return path
        clean = self._normalize_path_value(path)
        if clean.lower() == 'none' or clean == '':
            return clean
        # Absolute path: use directly
        if os.path.isabs(clean) and os.path.exists(clean):
            return clean
        # Try relative to CSV directory
        candidate = os.path.join(self.csv_dir, clean)
        if os.path.exists(candidate):
            return candidate
        return clean

    def _log_missing(self, path, error, is_mask=False):
        if not path:
            return
        cache = self.missing_mask_paths if is_mask else self.missing_image_paths
        if path in cache:
            return
        cache.add(path)
        print(f"Error loading {'segmentation mask' if is_mask else 'image'} {path}: {error}")
    
    def create_sequence_consistent_transform(self):
        """Create temporally consistent data augmentation transform.
        
        Merge current frame and temporal frames for augmentation with identical transform parameters.
        """
        if self.mode != 'train':
            # Validation mode does not need random augmentation
            return self.transform
        
        # Create merged augmentation transform class
        class MergedSequenceTransform:
            def __init__(self, base_transform):
                self.base_transform = base_transform
                self.random_params = None
            
            def __call__(self, images):
                """
                Apply consistent transform to merged images.
                Args:
                    images: List of images [current_image, seq_image1, seq_image2, ...]
                Returns:
                    transformed_images: List of transformed images
                """
                # Generate random params on first call
                if self.random_params is None:
                    self.random_params = self._generate_random_params()
                
                # Apply same transform parameters to all images
                transformed_images = []
                for img in images:
                    transformed_img = self._apply_transform_with_params(img, self.random_params)
                    transformed_images.append(transformed_img)
                
                return transformed_images
            
            def _generate_random_params(self):
                """Generate random transform parameters."""
                return {
                    'horizontal_flip': random.random() < 0.3,  # 30% chance horizontal flip
                    'color_jitter': {
                        'brightness': random.uniform(0.9, 1.1),
                        'contrast': random.uniform(0.9, 1.1),
                        'saturation': random.uniform(0.9, 1.1),
                        'hue': random.uniform(-0.05, 0.05)
                    }
                }
            
            def _apply_transform_with_params(self, img, params):
                """Apply transform with fixed parameters."""
                # Apply color jitter
                if isinstance(img, Image.Image):
                    # PIL Image format
                    img = self._apply_color_jitter_pil(img, params['color_jitter'])
                    
                    # Apply horizontal flip
                    if params['horizontal_flip']:
                        img = transforms.functional.hflip(img)
                    
                    # Apply base transform (Resize, ToTensor, Normalize)
                    img = self.base_transform(img)
                else:
                    # numpy array format (medical augmentation)
                    # For medical augmentation, assume temporal consistency is already handled
                    img = self.base_transform(img)
                
                return img
            
            def _apply_color_jitter_pil(self, img, color_params):
                """Apply color jitter to PIL image."""
                from PIL import ImageEnhance
                
                # Brightness adjustment
                if color_params['brightness'] != 1.0:
                    enhancer = ImageEnhance.Brightness(img)
                    img = enhancer.enhance(color_params['brightness'])
                
                # Contrast adjustment
                if color_params['contrast'] != 1.0:
                    enhancer = ImageEnhance.Contrast(img)
                    img = enhancer.enhance(color_params['contrast'])
                
                # Saturation adjustment
                if color_params['saturation'] != 1.0:
                    enhancer = ImageEnhance.Color(img)
                    img = enhancer.enhance(color_params['saturation'])
                
                # Hue adjustment (convert to HSV, adjust H, convert back to RGB)
                if color_params['hue'] != 0.0:
                    img = self._adjust_hue_pil(img, color_params['hue'])
                
                return img
            
            def _adjust_hue_pil(self, img, hue_factor):
                """Adjust hue of PIL image."""
                import colorsys
                
                # Convert to numpy array
                img_array = np.array(img)
                
                # Convert to HSV
                hsv = np.zeros_like(img_array)
                for i in range(img_array.shape[0]):
                    for j in range(img_array.shape[1]):
                        r, g, b = img_array[i, j] / 255.0
                        h, s, v = colorsys.rgb_to_hsv(r, g, b)
                        h = (h + hue_factor) % 1.0
                        r, g, b = colorsys.hsv_to_rgb(h, s, v)
                        hsv[i, j] = [r * 255, g * 255, b * 255]
                
                return Image.fromarray(hsv.astype(np.uint8))
            
            def reset_params(self):
                """Reset random params for next sample."""
                self.random_params = None
        
        return MergedSequenceTransform(self.transform)
    
    def _apply_geometric_transform_to_mask(self, mask, transform):
        """Apply geometric transform to segmentation mask (excluding color transform).
        
        Args:
            mask: Segmentation mask in PIL Image format
            transform: Transform object
        Returns:
            transformed_mask: Transformed mask
        """
        if self.mode != 'train':
            # Validation mode does not need random transform
            return mask
        
        # For merged augmentation, extract geometric transform params
        if hasattr(transform, 'random_params') and transform.random_params is not None:
            params = transform.random_params
            
            # Apply horizontal flip
            if params['horizontal_flip']:
                mask = transforms.functional.hflip(mask)
            
            # Note: do not apply color transform, mask is grayscale
            # Only apply geometric part of base transform (Resize already done during load)
            
            return mask
        else:
            # For normal transform, assume it only contains geometric transform
            # Adjust based on actual transform content
            return mask
    
    def _group_by_video(self, df):
        """Group data by video."""
        video_groups = defaultdict(list)
        
        for idx, row in df.iterrows():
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
                                          key=lambda x: df.iloc[x]['file_name'])
        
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
        """Get temporal sequence for given index.
        
        Supports image-level split: even when current dataset has only part of images,
        sequences can be built from the full dataset.
        """
        # Get index in original dataset
        if self.original_indices is not None:
            # Image-level split: map current index back to original index
            original_idx = self.original_indices[idx]
            file_path = self.full_df_for_sequence.iloc[original_idx]['file_name']
        else:
            # Video-level split: use current index directly
            original_idx = idx
            file_path = self.df.iloc[idx]['file_name']
        
        base_name = os.path.basename(file_path)
        video_id = '_'.join(base_name.split('_')[:-2])
        
        # Get all frames of this video (from full dataset)
        video_indices = self.video_groups.get(video_id, [original_idx])
        
        # Find current frame position in video
        try:
            current_pos = video_indices.index(original_idx)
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
        image_path = self._resolve_path(row['file_name'])
        seg_label_path = self._resolve_path(row['seg_label'])
        clf_label = self.class_to_idx[row['clf_label']]
        
        # Get video ID for temporally consistent transform
        video_id = '_'.join(os.path.basename(image_path).split('_')[:-2])
        
        # Get or create video-level temporally consistent transform
        # (only needed for torchvision pipeline; medical augmentation uses replay)
        if self.mode == 'train' and (not self.use_medical_augmentation):
            if video_id not in self.video_transform_cache:
                self.video_transform_cache[video_id] = self.create_sequence_consistent_transform()
            merged_transform = self.video_transform_cache[video_id]
        else:
            merged_transform = None
        
        # Load current frame image
        try:
            current_image = Image.open(image_path).convert('RGB')
        except Exception as e:
            self._log_missing(image_path, e, is_mask=False)
            # Return black image as fallback (keep PIL for later augmentation)
            current_image = Image.new('RGB', (256, 256), (0, 0, 0))
        
        # Load segmentation label
        has_seg_label = seg_label_path != 'none'
        if has_seg_label:
            try:
                seg_mask = Image.open(seg_label_path).convert('L')
                # Use nearest-neighbor interpolation to preserve integer labels, avoid connected-component fragmentation
                seg_mask = transforms.Resize((256, 256), interpolation=InterpolationMode.NEAREST)(seg_mask)
            except Exception as e:
                self._log_missing(seg_label_path, e, is_mask=True)
                seg_mask = Image.new('L', (256, 256), 0)
                has_seg_label = False
        else:
            seg_mask = Image.new('L', (256, 256), 0)
        
        # Get temporal sequence
        sequence_indices = self._get_sequence_for_index(idx)
        sequence_images = []
        sequence_paths = []
        
        # Load all temporal images
        all_images = [current_image]  # Include current frame
        for seq_idx in sequence_indices:
            # Load temporal images from full dataset
            seq_row = self.full_df_for_sequence.iloc[seq_idx]
            seq_path = self._resolve_path(seq_row['file_name'])
            sequence_paths.append(seq_path)
            try:
                seq_image = Image.open(seq_path).convert('RGB')
                all_images.append(seq_image)
            except Exception as e:
                self._log_missing(seq_path, e, is_mask=False)
                # Use black image as fallback (keep PIL for later augmentation)
                fallback_size = current_image.size if isinstance(current_image, Image.Image) else (256, 256)
                all_images.append(Image.new('RGB', fallback_size, (0, 0, 0)))
        
        # Data augmentation
        if self.use_medical_augmentation:
            # Medical augmentation path: use replay to guarantee current/sequence/mask sync.
            current_np = np.array(current_image) if isinstance(current_image, Image.Image) else current_image
            sequence_np = [
                np.array(seq_image) if isinstance(seq_image, Image.Image) else seq_image
                for seq_image in all_images[1:]
            ]

            if self.mode == 'train':
                if has_seg_label:
                    seg_np = np.array(seg_mask) if isinstance(seg_mask, Image.Image) else seg_mask
                    current_image, seg_mask, replay = self.transform(
                        current_np, seg_np, return_replay=True
                    )
                else:
                    current_image, replay = self.transform(current_np, return_replay=True)

                sequence_images = [
                    self.transform.apply_replay(seq_image, replay)
                    for seq_image in sequence_np
                ]
            else:
                current_image = self.transform(current_np)
                sequence_images = [self.transform(seq_image) for seq_image in sequence_np]
        elif self.mode == 'train' and merged_transform is not None:
            transformed_images = merged_transform(all_images)

            # Separate current frame and temporal frames
            current_image = transformed_images[0]
            sequence_images = transformed_images[1:]

            # Apply same geometric transform to segmentation mask (excluding color)
            if has_seg_label:
                seg_mask = self._apply_geometric_transform_to_mask(seg_mask, merged_transform)
        else:
            # Validation mode or no merged transform: use normal transform
            current_image = self.transform(current_image)

            # Apply same transform to temporal frames
            for seq_image in all_images[1:]:
                seq_image = self.transform(seq_image)
                sequence_images.append(seq_image)

            # Apply same geometric transform to segmentation mask
            if has_seg_label:
                seg_mask = self._apply_geometric_transform_to_mask(seg_mask, self.transform)
        
        # Convert segmentation mask to tensor
        if has_seg_label:
            if torch.is_tensor(seg_mask):
                seg_mask = seg_mask.long()
            else:
                seg_mask = torch.from_numpy(np.array(seg_mask)).long()
        else:
            seg_mask = torch.zeros(256, 256, dtype=torch.long)
        
        sequence_images = torch.stack(sequence_images)  # [T, C, H, W]
        
        # Clear expired transform cache (avoid memory leak)
        if len(self.video_transform_cache) > 100:  # Limit cache size
            # Keep most recently used 50
            recent_videos = list(self.video_transform_cache.keys())[-50:]
            self.video_transform_cache = {k: v for k, v in self.video_transform_cache.items() 
                                        if k in recent_videos}
        
        return {
            'current_image': current_image,      # [C, H, W]
            'sequence_images': sequence_images,  # [T, C, H, W]
            'seg_mask': seg_mask,               # [H, W]
            'clf_label': clf_label,             # scalar
            'has_seg_label': has_seg_label,     # bool
            'image_path': image_path,           # string
            'video_id': video_id,
            'sequence_paths': sequence_paths    # List[str], length T
        }


class BalancedBatchSampler:
    """Balanced batch sampler: ensures fixed ratio of segmentation data per batch, avoids data waste."""
    
    def __init__(self, dataset, batch_size, seg_ratio=0.3, drop_last=True,
                 class_aware_sampling=False, class_aware_power=1.0,
                 class_aware_min_pixels=20):
        self.dataset = dataset
        self.batch_size = batch_size
        self.seg_ratio = seg_ratio
        self.drop_last = drop_last
        self.class_aware_sampling = class_aware_sampling
        self.class_aware_power = class_aware_power
        self.class_aware_min_pixels = class_aware_min_pixels
        
        self.seg_indices = dataset.seg_data
        self.clf_indices = dataset.clf_only_data
        self.seg_sampling_weights = None
        
        # Compute segmentation and classification counts per batch
        self.seg_per_batch = int(batch_size * seg_ratio)
        self.clf_per_batch = batch_size - self.seg_per_batch
        
        print(f"Batch sampler config:")
        print(f"  Batch size: {batch_size}")
        print(f"  Segmentation samples per batch: {self.seg_per_batch}")
        print(f"  Classification samples per batch: {self.clf_per_batch}")
        print(f"  Total segmentation samples: {len(self.seg_indices)}")
        print(f"  Total classification samples: {len(self.clf_indices)}")
        if self.class_aware_sampling:
            print(f"  Class-aware sampling: on (power={self.class_aware_power}, min_pixels={self.class_aware_min_pixels})")
        else:
            print(f"  Class-aware sampling: off")
        
        # Use segmentation data to compute epoch length, ensure enough segmentation samples per epoch
        if self.seg_per_batch > 0 and len(self.seg_indices) > 0:
            self.epoch_length = len(self.seg_indices) // self.seg_per_batch
        elif self.clf_per_batch > 0:
            self.epoch_length = len(self.clf_indices) // self.clf_per_batch
        else:
            self.epoch_length = 1
        
        # Ensure at least some batches
        self.epoch_length = max(1, self.epoch_length)
        
        print(f"  Batches per epoch: {self.epoch_length}")
        
        if self.class_aware_sampling and self.seg_per_batch > 0 and len(self.seg_indices) > 0:
            self.seg_sampling_weights = self._build_seg_sampling_weights()
    
    def _extract_foreground_classes(self, seg_label_path):
        """Extract foreground class ids from segmentation mask."""
        seg_label_path = self.dataset._resolve_path(seg_label_path)
        if (not isinstance(seg_label_path, str)) or seg_label_path == 'none' or (not os.path.exists(seg_label_path)):
            return set()
        
        try:
            mask = np.array(Image.open(seg_label_path).convert('L'))
            classes, counts = np.unique(mask, return_counts=True)
            fg_classes = set()
            for cls, cnt in zip(classes, counts):
                cls_int = int(cls)
                if cls_int <= 0:
                    continue
                if int(cnt) >= int(self.class_aware_min_pixels):
                    fg_classes.add(cls_int)
            return fg_classes
        except Exception:
            return set()
    
    def _build_seg_sampling_weights(self):
        """Build per-sample weights based on rarity of foreground classes."""
        class_presence = {}
        class_frequency = defaultdict(int)
        
        for idx in self.seg_indices:
            seg_label_path = self.dataset.df.iloc[idx]['seg_label']
            fg_classes = self._extract_foreground_classes(seg_label_path)
            class_presence[idx] = fg_classes
            for cls in fg_classes:
                class_frequency[cls] += 1
        
        if len(class_frequency) == 0:
            print("  ⚠️ Class-aware sampling fallback: no valid foreground classes found, using uniform sampling")
            return [1.0 for _ in self.seg_indices]
        
        max_freq = max(class_frequency.values())
        class_weights = {
            cls: (max_freq / max(freq, 1)) ** self.class_aware_power
            for cls, freq in class_frequency.items()
        }
        
        sample_weights = []
        for idx in self.seg_indices:
            fg_classes = class_presence.get(idx, set())
            if not fg_classes:
                sample_weights.append(1.0)
                continue
            weight = max(class_weights.get(cls, 1.0) for cls in fg_classes)
            sample_weights.append(float(weight))
        
        sorted_freq = sorted(class_frequency.items(), key=lambda x: x[1])
        preview_items = sorted_freq[: min(6, len(sorted_freq))]
        preview = ", ".join([f"class {cls}: {freq}" for cls, freq in preview_items])
        print(f"  Class-aware frequency preview (rarest first): {preview}")
        
        return sample_weights
        
    def _create_repeated_indices(self, indices, needed_count):
        """Create repeated index list to ensure enough data."""
        if len(indices) == 0:
            return []
        
        # Compute how many repeats needed
        repeat_times = (needed_count + len(indices) - 1) // len(indices)
        
        # Create repeated index list
        repeated_indices = []
        for _ in range(repeat_times):
            shuffled = indices.copy()
            random.shuffle(shuffled)
            repeated_indices.extend(shuffled)
        
        # Return needed count
        return repeated_indices[:needed_count]
    
    def _create_weighted_seg_indices(self, needed_count):
        """Create class-aware weighted index list for segmentation samples."""
        if len(self.seg_indices) == 0:
            return []
        if self.seg_sampling_weights is None:
            return self._create_repeated_indices(self.seg_indices, needed_count)
        
        return random.choices(self.seg_indices, weights=self.seg_sampling_weights, k=needed_count)
        
    def __iter__(self):
        # Total data needed for this epoch
        total_seg_needed = self.epoch_length * self.seg_per_batch
        total_clf_needed = self.epoch_length * self.clf_per_batch
        
        # Create enough indices, allow reasonable reuse
        if self.seg_per_batch > 0:
            if self.class_aware_sampling:
                seg_indices_epoch = self._create_weighted_seg_indices(total_seg_needed)
            else:
                seg_indices_epoch = self._create_repeated_indices(self.seg_indices, total_seg_needed)
        else:
            seg_indices_epoch = []
            
        if self.clf_per_batch > 0:
            clf_indices_epoch = self._create_repeated_indices(self.clf_indices, total_clf_needed)
        else:
            clf_indices_epoch = []
        
        # Generate batches
        for i in range(self.epoch_length):
            batch_indices = []
            
            # Add segmentation data
            if self.seg_per_batch > 0:
                seg_start = i * self.seg_per_batch
                seg_end = seg_start + self.seg_per_batch
                batch_indices.extend(seg_indices_epoch[seg_start:seg_end])
            
            # Add classification data
            if self.clf_per_batch > 0:
                clf_start = i * self.clf_per_batch
                clf_end = clf_start + self.clf_per_batch
                batch_indices.extend(clf_indices_epoch[clf_start:clf_end])
            
            # Shuffle samples within batch
            random.shuffle(batch_indices)
            yield batch_indices
    
    def __len__(self):
        return self.epoch_length


class ValidationBatchSampler:
    """Validation sampler: iterate all validation data, ensure each batch has segmentation labels."""
    
    def __init__(self, dataset, batch_size, min_seg_per_batch=1):
        self.dataset = dataset
        self.batch_size = batch_size
        self.min_seg_per_batch = min_seg_per_batch
        
        self.seg_indices = dataset.seg_data
        self.clf_indices = dataset.clf_only_data
        self.all_indices = list(range(len(dataset)))
        
        print(f"Validation sampler config:")
        print(f"  Batch size: {batch_size}")
        print(f"  Min segmentation samples per batch: {min_seg_per_batch}")
        print(f"  Total segmentation samples: {len(self.seg_indices)}")
        print(f"  Total classification samples: {len(self.clf_indices)}")
        print(f"  Total validation samples: {len(self.all_indices)}")
        
        # Compute how many batches to cover all data
        self.total_batches = (len(self.all_indices) + batch_size - 1) // batch_size
        print(f"  Total batches: {self.total_batches}")
        
    def __iter__(self):
        # Use deterministic data order to avoid different batch composition each run
        # No random shuffle, use fixed order for validation consistency
        all_indices_shuffled = self.all_indices.copy()
        # random.shuffle(all_indices_shuffled)  # Removed random shuffle
        
        # Segmentation data pool (for replenishment) - used in fixed order
        seg_pool = self.seg_indices.copy()
        # random.shuffle(seg_pool)  # Removed random shuffle
        seg_pool_idx = 0
        
        # Generate batches
        for batch_idx in range(self.total_batches):
            start_idx = batch_idx * self.batch_size
            end_idx = min(start_idx + self.batch_size, len(all_indices_shuffled))
            
            # Get original indices for this batch
            batch_indices = all_indices_shuffled[start_idx:end_idx]
            
            # Check how many segmentation samples in this batch
            seg_count_in_batch = sum(1 for idx in batch_indices if idx in self.seg_indices)
            
            # If segmentation data insufficient, replenish from pool
            if seg_count_in_batch < self.min_seg_per_batch:
                needed_seg = self.min_seg_per_batch - seg_count_in_batch
                
                # Remove some classification samples from batch to make room for segmentation
                clf_indices_in_batch = [idx for idx in batch_indices if idx not in self.seg_indices]
                
                if len(clf_indices_in_batch) >= needed_seg:
                    # Remove some classification samples
                    for _ in range(needed_seg):
                        if clf_indices_in_batch:
                            batch_indices.remove(clf_indices_in_batch.pop())
                
                # Add segmentation data
                for _ in range(needed_seg):
                    if seg_pool_idx < len(seg_pool):
                        # Ensure no duplicate
                        if seg_pool[seg_pool_idx] not in batch_indices:
                            batch_indices.append(seg_pool[seg_pool_idx])
                        seg_pool_idx += 1
                    else:
                        # If pool exhausted, restart (allow reuse across batches)
                        seg_pool_idx = 0
                        if seg_pool and seg_pool[seg_pool_idx] not in batch_indices:
                            batch_indices.append(seg_pool[seg_pool_idx])
                        seg_pool_idx += 1
            
            # Ensure batch size
            while len(batch_indices) < self.batch_size and len(batch_indices) < len(self.all_indices):
                # Replenish from remaining classification data
                for idx in self.clf_indices:
                    if idx not in batch_indices:
                        batch_indices.append(idx)
                        break
                else:
                    break  # No more data available
            
            # Remove in-batch shuffle for validation determinism
            # random.shuffle(batch_indices)  # Removed, keep fixed order
            yield batch_indices
    
    def __len__(self):
        return self.total_batches


def collate_fn(batch):
    """Custom collate function."""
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
        'image_paths': [item['image_path'] for item in batch],
        'video_ids': [item['video_id'] for item in batch],
        'sequence_paths': [item['sequence_paths'] for item in batch]
    }


def create_data_loaders(csv_file, batch_size=8, sequence_length=5,
                      seg_ratio=0.3, val_split=0.2, num_workers=2, random_seed=None,
                      use_medical_augmentation=False, augmentation_level='medium',
                      task_type='both', split_mode='video',
                      label_map=None, drop_labels=None, seg_only_train=False,
                      class_aware_sampling=False, class_aware_power=1.0,
                      class_aware_min_pixels=20):
    """Create training and validation data loaders.
    
    Args:
        csv_file: Path to CSV data file
        batch_size: Batch size
        sequence_length: Temporal sequence length
        seg_ratio: Ratio of samples with segmentation labels in each batch
        val_split: Validation set ratio
        num_workers: Number of data loading workers
        random_seed: Random seed
        use_medical_augmentation: Whether to use medical data augmentation
        augmentation_level: Augmentation strength
        task_type: Task type
        split_mode: Data split mode ('video' or 'image')
                   - 'video': Split by video; all frames of same video in same set
                   - 'image': Random split by image; preserves sequence construction
        seg_only_train: If True, train only on samples with segmentation labels
        class_aware_sampling: Whether to upsample rare segmentation classes
        class_aware_power: Strength of rarity weighting (>1 stronger)
        class_aware_min_pixels: Min pixels to count a class as present
    """
    
    # Set random seed for data split
    if random_seed is not None:
        random.seed(random_seed)
        np.random.seed(random_seed)
        print(f"  🎲 Data split random seed: {random_seed}")
    
    # Load all data
    df = pd.read_csv(csv_file)
    df = apply_label_mapping(df, label_map=label_map, drop_labels=drop_labels)
    print(f"📊 Total images loaded: {len(df)}")
    print(f"🔀 Split mode: {split_mode}")
    
    if split_mode == 'video':
        # Split train and validation by video ID
        video_ids = []
        for _, row in df.iterrows():
            file_path = row['file_name']
            base_name = os.path.basename(file_path)
            video_id = '_'.join(base_name.split('_')[:-2])
            video_ids.append(video_id)
        
        # Sort first then shuffle for consistent initial order
        unique_video_ids = sorted(set(video_ids))  # Sort for consistent order
        random.shuffle(unique_video_ids)           # Shuffle based on consistent initial order
        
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
        
        print(f"🎬 Video-level split result:")
        print(f"  Train videos: {len(unique_video_ids) - val_size}")
        print(f"  Validation videos: {val_size}")
        print(f"  Train images: {len(train_indices)}")
        print(f"  Validation images: {len(val_indices)}")
        
        # Create train and validation subsets
        train_df = df.iloc[train_indices].reset_index(drop=True)
        val_df = df.iloc[val_indices].reset_index(drop=True)
        
        # Save temporary CSV files - use timestamp for uniqueness
        timestamp = str(int(time.time() * 1000))
        train_csv = f'/tmp/train_data_{timestamp}.csv'
        val_csv = f'/tmp/val_data_{timestamp}.csv'
        # Example for project-local debug files:
        # train_csv = os.path.join('tmp', f'test1_data_{timestamp}.csv')
        # val_csv = os.path.join('tmp', f'test2_data_{timestamp}.csv')
        train_df.to_csv(train_csv, index=False)
        val_df.to_csv(val_csv, index=False)
        
        # Create datasets
        train_dataset = UltrasoundDataset(
            csv_file=train_csv,
            sequence_length=sequence_length,
            mode='train',
            seg_ratio=seg_ratio,
            use_medical_augmentation=use_medical_augmentation,
            augmentation_level=augmentation_level,
            task_type=task_type,
            label_map=label_map,
            drop_labels=drop_labels
        )
        
        val_dataset = UltrasoundDataset(
            csv_file=val_csv,
            sequence_length=sequence_length,
            mode='val',
            seg_ratio=seg_ratio,
            use_medical_augmentation=use_medical_augmentation,
            augmentation_level=augmentation_level,
            task_type=task_type,
            label_map=label_map,
            drop_labels=drop_labels
        )
        
    elif split_mode == 'image':
        # Random split by image for train and validation
        all_indices = list(range(len(df)))
        random.shuffle(all_indices)  # Shuffle all image indices
        
        val_size = int(len(all_indices) * val_split)
        train_indices = all_indices[val_size:]
        val_indices = all_indices[:val_size]
        
        print(f"📸 Image-level split result:")
        print(f"  Train images: {len(train_indices)}")
        print(f"  Validation images: {len(val_indices)}")
        
        # Create full dataset for sequence construction
        full_dataset = UltrasoundDataset(
            csv_file=csv_file,
            sequence_length=sequence_length,
            mode='full',  # Special mode for building complete video groups
            seg_ratio=seg_ratio,
            use_medical_augmentation=use_medical_augmentation,
            augmentation_level=augmentation_level,
            task_type=task_type,
            label_map=label_map,
            drop_labels=drop_labels
        )
        
        # Create train and validation datasets (with index filtering)
        train_dataset = UltrasoundDataset(
            csv_file=csv_file,
            sequence_length=sequence_length,
            mode='train',
            seg_ratio=seg_ratio,
            use_medical_augmentation=use_medical_augmentation,
            augmentation_level=augmentation_level,
            task_type=task_type,
            indices=train_indices,  # Use image index filtering
            full_dataset_for_sequence=full_dataset,  # Provide full dataset for sequence construction
            label_map=label_map,
            drop_labels=drop_labels
        )
        
        val_dataset = UltrasoundDataset(
            csv_file=csv_file,
            sequence_length=sequence_length,
            mode='val',
            seg_ratio=seg_ratio,
            use_medical_augmentation=use_medical_augmentation,
            augmentation_level=augmentation_level,
            task_type=task_type,
            indices=val_indices,  # Use image index filtering
            full_dataset_for_sequence=full_dataset,  # Provide full dataset for sequence construction
            label_map=label_map,
            drop_labels=drop_labels
        )
        
    else:
        raise ValueError(f"Unsupported split mode: {split_mode}, use 'video' or 'image'")
    
    train_seg_ratio = 1.0 if seg_only_train else seg_ratio
    if seg_only_train:
        print("🧪 seg_only_train=True: training will sample only segmentation-labeled data")

    # Training: use balanced sampler to control classification/segmentation ratio in batch
    train_sampler = BalancedBatchSampler(
        dataset=train_dataset,
        batch_size=batch_size,
        seg_ratio=train_seg_ratio,
        class_aware_sampling=class_aware_sampling,
        class_aware_power=class_aware_power,
        class_aware_min_pixels=class_aware_min_pixels
    )
    
    # Validation: iterate all validation data, ensure each batch has segmentation labels
    val_sampler = ValidationBatchSampler(
        dataset=val_dataset,
        batch_size=batch_size,
        min_seg_per_batch=1  # Ensure at least one segmentation label per batch
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_sampler=train_sampler,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True, 
        # persistent_workers=False
    )
    
    # Validation: iterate all validation data, ensure each batch has segmentation labels
    val_loader = DataLoader(
        val_dataset,
        batch_sampler=val_sampler,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
        # persistent_workers=False,
        drop_last=False  # Ensure all validation data is used
    )
    
    print(f"\n📊 Data loader stats:")
    print(f"  Split mode: {split_mode}")
    if seg_only_train:
        print(f"  Train strategy: Seg-only sampling (100% segmentation-labeled)")
    else:
        print(f"  Train strategy: Balanced sampling ({seg_ratio:.0%} segmentation per batch)")
    if class_aware_sampling:
        print(f"  Seg class-aware sampling: on (power={class_aware_power}, min_pixels={class_aware_min_pixels})")
    print(f"  Train batches: {len(train_loader)} (may not include all classification data)")
    print(f"  Validation strategy: Iterate all data + ensure segmentation labels")
    print(f"  Validation batches: {len(val_loader)} (all validation data, ≥1 segmentation label per batch)")
    
    return train_loader, val_loader, train_dataset.num_classes


def create_predefined_split_data_loaders(csv_file, batch_size=8, sequence_length=5,
                                      seg_ratio=0.3, num_workers=2, random_seed=None,
                                      use_medical_augmentation=False, augmentation_level='medium',
                                      task_type='both', label_map=None, drop_labels=None,
                                      seg_only_train=False, class_aware_sampling=False,
                                      class_aware_power=1.0, class_aware_min_pixels=20):
    """Create train and validation data loaders with predefined split.
    
    Args:
        csv_file: Path to CSV file with 'split' column; values: 'train', 'val', 'test' (train uses train/val only)
        batch_size: Batch size
        sequence_length: Temporal sequence length
        seg_ratio: Ratio of samples with segmentation labels in each batch
        num_workers: Number of data loading workers
        random_seed: Random seed
        use_medical_augmentation: Whether to use medical data augmentation
        augmentation_level: Augmentation strength
        task_type: Task type
        seg_only_train: If True, train only on samples with segmentation labels
        class_aware_sampling: Whether to upsample rare segmentation classes
        class_aware_power: Strength of rarity weighting (>1 stronger)
        class_aware_min_pixels: Min pixels to count a class as present
    
    Returns:
        train_loader, val_loader, num_classes
    """
    
    # Set random seed
    if random_seed is not None:
        random.seed(random_seed)
        np.random.seed(random_seed)
        print(f"  🎲 Data loading random seed: {random_seed}")
    
    # Load all data
    df = pd.read_csv(csv_file)
    df = apply_label_mapping(df, label_map=label_map, drop_labels=drop_labels)
    print(f"📊 Total images loaded: {len(df)}")
    
    # Check for split column
    if 'split' not in df.columns:
        raise ValueError("CSV file must contain 'split' column with 'train', 'val', 'test' values")
    
    # Split data by split column
    val_df = df[df['split'] == 'val'].reset_index(drop=True)
    train_df = df[df['split'] == 'train'].reset_index(drop=True)
    
    print(f"📈 Predefined split result:")
    print(f"  Train set: {len(train_df)} images")
    print(f"  Validation set: {len(val_df)} images")
    
    # Save temporary CSV files - use timestamp for uniqueness
    timestamp = str(int(time.time() * 1000))
    train_csv = f'/tmp/predefined_train_data_{timestamp}.csv'
    val_csv = f'/tmp/predefined_val_data_{timestamp}.csv'
    
    train_df.to_csv(train_csv, index=False)
    val_df.to_csv(val_csv, index=False)
    
    # Create datasets
    train_dataset = UltrasoundDataset(
        csv_file=train_csv,
        sequence_length=sequence_length,
        mode='train',
        seg_ratio=seg_ratio,
        use_medical_augmentation=use_medical_augmentation,
        augmentation_level=augmentation_level,
        task_type=task_type,
        label_map=label_map,
        drop_labels=drop_labels
    )
    
    val_dataset = UltrasoundDataset(
        csv_file=val_csv,
        sequence_length=sequence_length,
        mode='val',
        seg_ratio=seg_ratio,
        use_medical_augmentation=use_medical_augmentation,
        augmentation_level=augmentation_level,
        task_type=task_type,
        label_map=label_map,
        drop_labels=drop_labels
    )
    
    
    train_seg_ratio = 1.0 if seg_only_train else seg_ratio
    if seg_only_train:
        print("🧪 seg_only_train=True: training will sample only segmentation-labeled data")

    # Training: use balanced sampler to control classification/segmentation ratio in batch
    train_sampler = BalancedBatchSampler(
        dataset=train_dataset,
        batch_size=batch_size,
        seg_ratio=train_seg_ratio,
        class_aware_sampling=class_aware_sampling,
        class_aware_power=class_aware_power,
        class_aware_min_pixels=class_aware_min_pixels
    )
    
    # Validation: iterate all data, ensure each batch has segmentation labels
    val_sampler = ValidationBatchSampler(
        dataset=val_dataset,
        batch_size=batch_size,
        min_seg_per_batch=1  # Ensure at least one segmentation label per batch
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_sampler=train_sampler,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_sampler=val_sampler,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=False  # Ensure all validation data is used
    )
    
    print(f"\n📊 Data loader stats:")
    print(f"  Split mode: predefined")
    if seg_only_train:
        print(f"  Train strategy: Seg-only sampling (100% segmentation-labeled)")
    else:
        print(f"  Train strategy: Balanced sampling ({seg_ratio:.0%} segmentation per batch)")
    if class_aware_sampling:
        print(f"  Seg class-aware sampling: on (power={class_aware_power}, min_pixels={class_aware_min_pixels})")
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Validation batches: {len(val_loader)}")
    
    return train_loader, val_loader, train_dataset.num_classes


# Test code
if __name__ == "__main__":
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    csv_file = os.path.join(project_root, "data", "sample_data.csv")
    
    print("="*50)
    print("🎬 Test video-level split")
    print("="*50)
    
    # Create data loaders with video-level split
    train_loader_video, val_loader_video, num_classes = create_data_loaders(
        csv_file=csv_file,
        batch_size=4,
        sequence_length=5,
        seg_ratio=0.3,
        split_mode='image'  # Video-level split
    )
    
    print(f"\nNumber of classification classes: {num_classes}")
    print(f"Train batches: {len(train_loader_video)}")
    print(f"Validation batches: {len(val_loader_video)}")
    
    # Test one batch
    for batch in train_loader_video:
        print(f"\nBatch example (video-level split):")
        print(f"  Current image shape: {batch['current_images'].shape}")
        print(f"  Sequence image shape: {batch['sequence_images'].shape}")
        print(f"  Segmentation mask shape: {batch['seg_masks'].shape}")
        print(f"  Classification label shape: {batch['clf_labels'].shape}")
        print(f"  With segmentation labels: {batch['has_seg_labels'].sum().item()}/{len(batch['has_seg_labels'])}")
        break
    
    print("\n" + "="*50)
    print("📸 Test image-level split")
    print("="*50)
    
    # Create data loaders with image-level split
    train_loader_image, val_loader_image, num_classes = create_data_loaders(
        csv_file=csv_file,
        batch_size=4,
        sequence_length=5,
        seg_ratio=0.3,
        split_mode='image'  # Image-level split
    )
    
    print(f"\nNumber of classification classes: {num_classes}")
    print(f"Train batches: {len(train_loader_image)}")
    print(f"Validation batches: {len(val_loader_image)}")
    
    # Test one batch
    for batch in train_loader_image:
        print(f"\nBatch example (image-level split):")
        print(f"  Current image shape: {batch['current_images'].shape}")
        print(f"  Sequence image shape: {batch['sequence_images'].shape}")
        print(f"  Segmentation mask shape: {batch['seg_masks'].shape}")
        print(f"  Classification label shape: {batch['clf_labels'].shape}")
        print(f"  With segmentation labels: {batch['has_seg_labels'].sum().item()}/{len(batch['has_seg_labels'])}")
        break
    
    print("\n✅ Both split mode tests completed!")
