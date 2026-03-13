#!/usr/bin/env python3
"""
# Copyright (c) 2025, Shuxi. Inc. All Rights Reserved
# @brief     : Medical Data Augmentation for Ultrasound Video Analysis
"""

import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from torchvision.transforms import InterpolationMode
import numpy as np
import cv2
from PIL import Image, ImageEnhance, ImageFilter
import random
from scipy.ndimage import map_coordinates, gaussian_filter
import albumentations as A
from albumentations.pytorch import ToTensorV2


class UltrasoundAugmentation:
    """Ultrasound image augmentation class"""
    
    def __init__(self, mode='train', task_type='both', augmentation_level='medium'):
        """
        Args:
            mode: 'train' or 'val'
            task_type: 'classification', 'segmentation', 'both'
            augmentation_level: 'light', 'medium', 'strong'
        """
        self.mode = mode
        self.task_type = task_type
        self.augmentation_level = augmentation_level
        
        if mode == 'train':
            self.transform = self._create_train_transform()
        else:
            self.transform = self._create_val_transform()
    
    def _create_train_transform(self):
        """Create augmentation strategy for training"""
        
        # Set parameters based on augmentation level
        params = self._get_augmentation_params()
        
        # Basic augmentations - for all tasks
        basic_augs = [
            A.Resize(256, 256, interpolation=cv2.INTER_LINEAR),
            
            # Flip transforms - common in medical images
            A.HorizontalFlip(p=0.1),  # Horizontal flip
            A.VerticalFlip(p=0.2),    # Vertical flip
            
            # Geometric transforms - medical image friendly
            A.Rotate(limit=params['rotate_limit'], 
                     interpolation=cv2.INTER_LINEAR, 
                     border_mode=cv2.BORDER_REFLECT_101, p=0.2),
            
            A.Affine(
                scale=(0.9, 1.1),
                translate_percent=(-0.1, 0.1),
                rotate=0,  # Handled above
                interpolation=cv2.INTER_LINEAR,
                p=0.2
            ),
            
            # Elastic deformation - simulates cardiac motion and breathing
            A.ElasticTransform(
                alpha=params['elastic_alpha'],
                sigma=params['elastic_sigma'],
                alpha_affine=params['elastic_alpha_affine'],
                interpolation=cv2.INTER_LINEAR,
                border_mode=cv2.BORDER_REFLECT_101,
                p=0.02
            ),
        ]
        
        # Intensity transforms - simulate different ultrasound devices and settings
        intensity_augs = [
            # Brightness and contrast - simulate ultrasound gain adjustment
            A.RandomBrightnessContrast(
                brightness_limit=params['brightness_limit'],
                contrast_limit=params['contrast_limit'],
                p=0.2
            ),
            
            # Gamma correction - simulate different display settings
            A.RandomGamma(
                gamma_limit=(80, 140),  # Integer form, range 0.8-1.4
                p=0.2
            ),
            
            # Ultrasound-specific noise
            A.GaussNoise(
                var_limit=params['noise_var'],
                p=0.4
            ),
            
            # Blur - simulate motion blur or focus issues
            A.OneOf([
                A.GaussianBlur(blur_limit=(1, 3), p=1.0),
                A.MotionBlur(blur_limit=3, p=1.0),
            ], p=0.2),
            
            # CLAHE - improve local contrast
            A.CLAHE(
                clip_limit=2.0,
                tile_grid_size=(8, 8),
                p=0.2
            ),
        ]
        
        # Adjust augmentation strategy by task type
        if self.task_type == 'classification':
            # Classification needs stronger augmentation to prevent overfitting
            intensity_augs.extend([
                A.HueSaturationValue(
                    hue_shift_limit=10,
                    sat_shift_limit=15,
                    val_shift_limit=10,
                    p=0.2
                ),
                A.RandomFog(fog_coef_lower=0.1, fog_coef_upper=0.3, p=0.2),
                # A.Cutout(num_holes=3, max_h_size=32, max_w_size=32, p=0.3),
            ])
        
        # Combine all augmentations
        aug_list = basic_augs + intensity_augs
        
        # Final processing
        aug_list.extend([
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ])
        
        # ReplayCompose allows reusing exactly the same random params on
        # current frame / sequence frames / mask to keep temporal-spatial consistency.
        return A.ReplayCompose(aug_list, is_check_shapes=False)
    
    def _create_val_transform(self):
        """Create validation transform (minimal augmentation)"""
        return A.ReplayCompose([
            A.Resize(256, 256, interpolation=cv2.INTER_LINEAR),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ], is_check_shapes=False)
    
    def _get_augmentation_params(self):
        """Return parameters based on augmentation level"""
        if self.augmentation_level == 'light':
            return {
                'rotate_limit': 10,
                'elastic_alpha': 30,
                'elastic_sigma': 4,
                'elastic_alpha_affine': 20,
                'brightness_limit': 0.15,
                'contrast_limit': 0.15,
                'noise_var': (5, 15)
            }
        elif self.augmentation_level == 'medium':
            return {
                'rotate_limit': 15,
                'elastic_alpha': 50,
                'elastic_sigma': 5,
                'elastic_alpha_affine': 30,
                'brightness_limit': 0.25,
                'contrast_limit': 0.25,
                'noise_var': (10, 25)
            }
        else:  # strong
            return {
                'rotate_limit': 20,
                'elastic_alpha': 80,
                'elastic_sigma': 6,
                'elastic_alpha_affine': 40,
                'brightness_limit': 0.35,
                'contrast_limit': 0.35,
                'noise_var': (15, 35)
            }
    
    def __call__(self, image, mask=None, return_replay=False):
        """
        Apply data augmentation.
        Args:
            image: PIL Image or numpy array
            mask: Segmentation mask (optional)
            return_replay: Whether to return replay params for deterministic reuse
        Returns:
            Augmented image and mask (if provided). If return_replay=True,
            replay params are appended to return tuple.
        """
        # Convert to numpy array
        if isinstance(image, Image.Image):
            image = np.array(image)
        
        if mask is not None:
            if isinstance(mask, Image.Image):
                mask = np.array(mask)
            
            # Apply transform to both image and mask
            augmented = self.transform(image=image, mask=mask)
            if return_replay:
                return augmented['image'], augmented['mask'], augmented.get('replay')
            return augmented['image'], augmented['mask']
        else:
            # Apply transform to image only
            augmented = self.transform(image=image)
            if return_replay:
                return augmented['image'], augmented.get('replay')
            return augmented['image']

    def apply_replay(self, image, replay, mask=None):
        """Apply the same replay params to another frame (and optional mask)."""
        if isinstance(image, Image.Image):
            image = np.array(image)
        if mask is not None and isinstance(mask, Image.Image):
            mask = np.array(mask)

        if replay is None:
            return self(image, mask=mask)

        replay_inputs = {'image': image}
        if mask is not None:
            replay_inputs['mask'] = mask
        augmented = A.ReplayCompose.replay(replay, **replay_inputs)
        if mask is not None:
            return augmented['image'], augmented['mask']
        return augmented['image']


class MedicalMixUp:
    """MixUp augmentation for medical images"""
    
    def __init__(self, alpha=0.2, prob=0.5):
        self.alpha = alpha
        self.prob = prob
    
    def __call__(self, batch_data):
        """
        Apply MixUp to batch.
        Args:
            batch_data: dict with 'images' and 'labels'
        """
        if random.random() > self.prob:
            return batch_data
        
        images = batch_data['images']
        labels = batch_data['labels']
        
        batch_size = images.size(0)
        lam = np.random.beta(self.alpha, self.alpha)
        
        # Randomly select samples to mix
        index = torch.randperm(batch_size)
        
        # Mix images
        mixed_images = lam * images + (1 - lam) * images[index]
        
        # Mix labels (for classification)
        mixed_labels = lam * labels + (1 - lam) * labels[index]
        
        return {
            'images': mixed_images,
            'labels': mixed_labels,
            'lambda': lam,
            'index': index
        }


class CutMix:
    """CutMix augmentation for medical images"""
    
    def __init__(self, alpha=1.0, prob=0.5):
        self.alpha = alpha
        self.prob = prob
    
    def __call__(self, batch_data):
        """Apply CutMix to batch"""
        if random.random() > self.prob:
            return batch_data
        
        images = batch_data['images']
        labels = batch_data['labels']
        
        batch_size = images.size(0)
        lam = np.random.beta(self.alpha, self.alpha)
        
        # Randomly select samples to mix
        index = torch.randperm(batch_size)
        
        # Generate random region
        _, _, H, W = images.shape
        cut_rat = np.sqrt(1. - lam)
        cut_w = int(W * cut_rat)
        cut_h = int(H * cut_rat)
        
        cx = np.random.randint(W)
        cy = np.random.randint(H)
        
        bbx1 = np.clip(cx - cut_w // 2, 0, W)
        bby1 = np.clip(cy - cut_h // 2, 0, H)
        bbx2 = np.clip(cx + cut_w // 2, 0, W)
        bby2 = np.clip(cy + cut_h // 2, 0, H)
        
        # Apply CutMix
        mixed_images = images.clone()
        mixed_images[:, :, bby1:bby2, bbx1:bbx2] = images[index, :, bby1:bby2, bbx1:bbx2]
        
        # Adjust lambda
        lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (W * H))
        
        return {
            'images': mixed_images,
            'labels': labels,
            'labels_shuffled': labels[index],
            'lambda': lam
        }


class AdaptiveAugmentation:
    """Adaptive augmentation - adjust intensity based on training phase"""
    
    def __init__(self, total_epochs, task_performances=None):
        self.total_epochs = total_epochs
        self.task_performances = task_performances or {}
        
    def get_augmentation_level(self, current_epoch, classification_acc=None, segmentation_dice=None):
        """Determine augmentation level based on current epoch and task performance"""
        
        # Base intensity from training progress
        progress = current_epoch / self.total_epochs
        
        if progress < 0.3:
            base_level = 'light'
        elif progress < 0.7:
            base_level = 'medium'
        else:
            base_level = 'strong'
        
        # Adjust based on task performance
        if classification_acc is not None and classification_acc > 0.95:
            # Classification overfitting, increase augmentation
            if base_level == 'light':
                base_level = 'medium'
            elif base_level == 'medium':
                base_level = 'strong'
        
        if segmentation_dice is not None and segmentation_dice < 0.3:
            # Poor segmentation, reduce augmentation to avoid affecting learning
            if base_level == 'strong':
                base_level = 'medium'
            elif base_level == 'medium':
                base_level = 'light'
        
        return base_level


def create_medical_transforms(mode='train', task_type='both', augmentation_level='medium'):
    """
    Create data transforms for medical ultrasound images.
    
    Args:
        mode: 'train' or 'val'
        task_type: 'classification', 'segmentation', 'both'
        augmentation_level: 'light', 'medium', 'strong'
    
    Returns:
        UltrasoundAugmentation instance
    """
    return UltrasoundAugmentation(
        mode=mode,
        task_type=task_type,
        augmentation_level=augmentation_level
    )


# Test and demo code
if __name__ == "__main__":
    # Create augmentations at different levels
    light_aug = create_medical_transforms('train', 'both', 'light')
    medium_aug = create_medical_transforms('train', 'both', 'medium')
    strong_aug = create_medical_transforms('train', 'both', 'strong')
    
    print("Medical ultrasound augmentation module created successfully")
    print("Includes the following augmentation strategies:")
    print("  Geometric: rotation, affine, elastic deformation")
    print("  Intensity: brightness/contrast, gamma, noise")
    print("  Task-specific: classification anti-overfitting, segmentation structure preservation")
    print("  Adaptive: adjust intensity by training progress and performance")
    print("  Medical-specific: CLAHE, ultrasound noise, motion blur")
