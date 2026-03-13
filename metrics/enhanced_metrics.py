# -*- coding: utf-8 -*-
"""
# Copyright (c) 2025, Shuxi. Inc. All Rights Reserved
# @brief     : Enhanced Metrics Calculator for Multi-Task Learning
"""

import torch
import torch.nn as nn
import numpy as np
import cv2
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.preprocessing import label_binarize
from scipy import ndimage
import warnings


class EnhancedMetrics:
    """Enhanced metrics calculator (fixed version)."""
    
    def __init__(self, num_classes_clf, num_classes_seg, class_names_clf=None, class_names_seg=None):
        self.num_classes_clf = num_classes_clf
        self.num_classes_seg = num_classes_seg
        self.class_names_clf = class_names_clf or [f'Class_{i}' for i in range(num_classes_clf)]
        self.class_names_seg = class_names_seg or [f'Seg_{i}' for i in range(num_classes_seg)]
        
    def calculate_classification_metrics(self, predictions, targets, probabilities=None):
        """
        Compute classification metrics.
        Args:
            predictions: Predicted labels [N]
            targets: Ground truth labels [N]
            probabilities: Predicted probabilities [N, num_classes] (for AUC)
        """
        # Convert to numpy
        if torch.is_tensor(predictions):
            predictions = predictions.cpu().numpy()
        if torch.is_tensor(targets):
            targets = targets.cpu().numpy()
        if probabilities is not None and torch.is_tensor(probabilities):
            probabilities = probabilities.cpu().numpy()
        
        # Basic metrics
        overall_acc = (predictions == targets).mean()
        
        # Confusion matrix
        cm = confusion_matrix(targets, predictions, labels=list(range(self.num_classes_clf)))
        
        # Per-class metrics
        class_metrics = {}
        
        for i in range(self.num_classes_clf):
            # True Positive, False Positive, True Negative, False Negative
            tp = cm[i, i]
            fp = cm[:, i].sum() - tp
            fn = cm[i, :].sum() - tp
            tn = cm.sum() - tp - fp - fn
            
            # Compute various metrics
            accuracy = (tp + tn) / (tp + fp + fn + tn) if (tp + fp + fn + tn) > 0 else 0
            sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            f1_score = 2 * (precision * sensitivity) / (precision + sensitivity) if (precision + sensitivity) > 0 else 0
            
            class_metrics[self.class_names_clf[i]] = {
                'accuracy': accuracy,
                'sensitivity': sensitivity,
                'specificity': specificity,
                'precision': precision,
                'f1_score': f1_score,
                'tp': int(tp),
                'fp': int(fp),
                'tn': int(tn),
                'fn': int(fn)
            }
        
        # AUC computation
        auc_scores = {}
        if probabilities is not None:
            try:
                # Multi-class AUC (One-vs-Rest)
                if self.num_classes_clf > 2:
                    y_bin = label_binarize(targets, classes=list(range(self.num_classes_clf)))
                    if y_bin.shape[1] == 1:  # Only two classes
                        y_bin = np.hstack([1-y_bin, y_bin])
                    
                    for i in range(self.num_classes_clf):
                        if i < y_bin.shape[1]:
                            auc_value = roc_auc_score(y_bin[:, i], probabilities[:, i])
                            auc_scores[self.class_names_clf[i]] = auc_value
                            # Add AUC to corresponding class metrics
                            class_metrics[self.class_names_clf[i]]['auc'] = auc_value
                        else:
                            auc_scores[self.class_names_clf[i]] = 0.5
                            class_metrics[self.class_names_clf[i]]['auc'] = 0.5
                    
                    # Macro-average AUC
                    auc_scores['overall'] = np.mean(list(auc_scores.values()))
                else:
                    # Binary classification
                    auc_value = roc_auc_score(targets, probabilities[:, 1])
                    auc_scores[self.class_names_clf[1]] = auc_value
                    auc_scores['overall'] = auc_value
                    class_metrics[self.class_names_clf[1]]['auc'] = auc_value
            except Exception as e:
                warnings.warn(f"AUC computation failed: {e}")
                auc_scores = {name: 0.5 for name in self.class_names_clf}
                auc_scores['overall'] = 0.5
                # Add default AUC for all classes
                for i in range(self.num_classes_clf):
                    class_metrics[self.class_names_clf[i]]['auc'] = 0.5
        
        return {
            'overall_accuracy': overall_acc,
            'class_metrics': class_metrics,
            'confusion_matrix': cm,
            'auc_scores': auc_scores
        }
    
    def calculate_segmentation_metrics(self, pred_masks, true_masks, prob_masks=None, ignore_index=255, min_contour_area=20):
        """
        Enhanced segmentation metrics (image-level TN and hit-based AUC).
        Args:
            pred_masks: Predicted masks [N, H, W]
            true_masks: Ground truth masks [N, H, W]
            prob_masks: Predicted probabilities [N, C, H, W] (for AUC)
            min_contour_area: Minimum contour area to filter noise (default 20 pixels)
        """
        # Convert to numpy
        if torch.is_tensor(pred_masks):
            pred_masks = pred_masks.cpu().numpy()
        if torch.is_tensor(true_masks):
            true_masks = true_masks.cpu().numpy()
        if prob_masks is not None and torch.is_tensor(prob_masks):
            prob_masks = prob_masks.cpu().numpy()
        
        batch_size = pred_masks.shape[0]
        
        # Initialize per-class stats, skip background class 0
        class_stats = {
            i: {
                'tp_contours': 0, 'fp_contours': 0, 'tn_images': 0, 'fn_contours': 0,
                'dice': [], 'iou': [],
                'contour_hits': 0, 'contour_total': 0,
                # For hit-based AUC
                'image_has_class': [],  # Whether each image has this class [True/False]
                'image_predicted_class': [],  # Whether each image predicted this class [True/False]
                'image_hit_score': []  # Hit score per image [0.0-1.0]
            } 
            for i in range(1, self.num_classes_seg)  # Start from 1, skip background
        }
        
        # Overall contour statistics
        overall_contour_hits = 0
        overall_contour_total = 0
        
        # Debug statistics
        filtered_contours_count = 0
        total_raw_contours = 0
        
        for b in range(batch_size):
            pred_mask = pred_masks[b]
            true_mask = true_masks[b]
            
            # Create valid mask
            if ignore_index is not None:
                valid_mask = (true_mask != ignore_index)
            else:
                valid_mask = np.ones_like(true_mask, dtype=bool)
            
            # Image-level and contour-level computation per class
            for c in range(1, self.num_classes_seg):  # Skip background
                # Get true and predicted masks for current class
                pred_c = (pred_mask == c) & valid_mask
                true_c = (true_mask == c) & valid_mask
                
                # Image-level presence detection
                image_has_true_class = true_c.any()
                image_has_pred_class = pred_c.any()
                
                # Pixel-level IoU and Dice (original logic)
                intersection = (pred_c & true_c).sum()
                union = (pred_c | true_c).sum()
                
                if union > 0:
                    iou = intersection / union
                    class_stats[c]['iou'].append(iou)
                
                if pred_c.sum() + true_c.sum() > 0:
                    dice = (2 * intersection) / (pred_c.sum() + true_c.sum())
                    class_stats[c]['dice'].append(dice)
                
                # Contour-level and image-level confusion matrix
                image_hit_score = 0.0  # Hit score for current image
                
                if image_has_true_class:
                    # With ground truth: analyze contours of true mask
                    labeled_true, num_true_raw = ndimage.label(true_c)
                    total_raw_contours += num_true_raw
                    
                    # Filter small contours
                    true_valid_contours = []
                    for contour_id in range(1, num_true_raw + 1):
                        contour_mask = (labeled_true == contour_id)
                        if contour_mask.sum() >= min_contour_area:
                            true_valid_contours.append(contour_id)
                        else:
                            filtered_contours_count += 1
                    
                    num_true_valid = len(true_valid_contours)
                    class_stats[c]['contour_total'] += num_true_valid
                    overall_contour_total += num_true_valid
                    
                    # Analyze contours of predicted mask
                    pred_valid_contours = []
                    if image_has_pred_class:
                        labeled_pred, num_pred_raw = ndimage.label(pred_c)
                        for contour_id in range(1, num_pred_raw + 1):
                            contour_mask = (labeled_pred == contour_id)
                            if contour_mask.sum() >= min_contour_area:
                                pred_valid_contours.append(contour_id)
                    
                    num_pred_valid = len(pred_valid_contours)
                    
                    # Contour-level confusion matrix
                    true_contour_hits = 0
                    
                    # Compute predicted contour centroid (if exists)
                    if image_has_pred_class:
                        pred_coords = np.where(pred_c)
                        pred_centroid_y = np.mean(pred_coords[0])
                        pred_centroid_x = np.mean(pred_coords[1])
                        
                        # Global Dice for judgment
                        global_dice = self._calculate_dice(pred_c, true_c)
                        
                        # Check hit for each true contour
                        for contour_id in true_valid_contours:
                            contour_mask = (labeled_true == contour_id)
                            
                            # Compute contour centroid
                            contour_coords = np.where(contour_mask)
                            true_centroid_y = np.mean(contour_coords[0])
                            true_centroid_x = np.mean(contour_coords[1])
                            
                            # Hit conditions
                            # Condition 1: predicted centroid inside contour
                            centroid_in_contour = contour_mask[
                                min(int(round(pred_centroid_y)), contour_mask.shape[0]-1),
                                min(int(round(pred_centroid_x)), contour_mask.shape[1]-1)
                            ]
                            
                            # Condition 2: centroid distance < 10 pixels
                            centroid_distance = np.sqrt(
                                (pred_centroid_y - true_centroid_y)**2 + 
                                (pred_centroid_x - true_centroid_x)**2
                            )
                            centroid_close = centroid_distance < 10
                            
                            # Condition 3: global Dice > 0.5
                            global_dice_ok = global_dice > 0.5
                            
                            # Hit if any condition satisfied
                            if centroid_in_contour or centroid_close or global_dice_ok:
                                true_contour_hits += 1
                                class_stats[c]['contour_hits'] += 1
                                overall_contour_hits += 1
                    
                    # Compute image-level hit score (0-1)
                    if num_true_valid > 0:
                        image_hit_score = true_contour_hits / num_true_valid
                    
                    # Contour-level confusion matrix
                    # TP: # of true contours correctly predicted
                    tp_contours = true_contour_hits
                    
                    # FN: # of true contours not predicted
                    fn_contours = num_true_valid - true_contour_hits
                    
                    # FP: # of predicted contours not matching any true contour
                    if num_pred_valid > true_contour_hits:
                        fp_contours = num_pred_valid - true_contour_hits
                    else:
                        fp_contours = 0
                    
                    # Update stats
                    class_stats[c]['tp_contours'] += tp_contours
                    class_stats[c]['fp_contours'] += fp_contours
                    class_stats[c]['fn_contours'] += fn_contours
                
                elif image_has_pred_class:
                    # No ground truth but has predictions: all predictions are FP
                    labeled_pred, num_pred_raw = ndimage.label(pred_c)
                    fp_contours = 0
                    for contour_id in range(1, num_pred_raw + 1):
                        contour_mask = (labeled_pred == contour_id)
                        if contour_mask.sum() >= min_contour_area:
                            fp_contours += 1
                    
                    class_stats[c]['fp_contours'] += fp_contours
                    # image_hit_score stays 0.0
                
                else:
                    # Neither ground truth nor prediction: TN (image-level)
                    class_stats[c]['tn_images'] += 1
                    # image_hit_score stays 0.0, does not affect AUC in this case
                
                # Save image-level info for AUC
                class_stats[c]['image_has_class'].append(image_has_true_class)
                class_stats[c]['image_predicted_class'].append(image_has_pred_class)
                # For AUC: use prediction confidence
                # - If predicted, use hit score as confidence
                # - If not predicted, confidence is 0
                pred_confidence = image_hit_score if image_has_pred_class else 0.0
                class_stats[c]['image_hit_score'].append(pred_confidence)
        
        # Compute summary metrics
        metrics = {
            'overall_iou': 0.0,
            'overall_dice': 0.0,
            'class_metrics': {},
            'contour_metrics': {},
            # Filter statistics
            'contour_filter_stats': {
                'total_raw_contours': total_raw_contours,
                'filtered_small_contours': filtered_contours_count,
                'valid_contours': overall_contour_total,
                'min_contour_area': min_contour_area
            }
        }
        
        # Compute per-class metrics
        dice_sum = 0
        valid_class_count = 0
        
        
        for c in range(1, self.num_classes_seg):  # Start from 1, skip background
            stats = class_stats[c]
            
            # Image-level confusion matrix metrics (with TN)
            tp = stats['tp_contours']
            fp = stats['fp_contours']
            fn = stats['fn_contours']
            tn = stats['tn_images']  # Image-level TN
            
            total_samples = tp + fp + fn + tn
            
            # Recompute accuracy, sensitivity, specificity (with TN)
            if total_samples > 0:
                accuracy = (tp + tn) / total_samples
            else:
                accuracy = 0
                
            sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0  # True specificity
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            
            # Dice and IoU (pixel-level)
            mean_dice = np.mean(stats['dice']) if stats['dice'] else 0
            mean_iou = np.mean(stats['iou']) if stats['iou'] else 0
            
            if mean_dice > 0 or mean_iou > 0:  # Only count when class actually exists
                dice_sum += mean_dice
                valid_class_count += 1
            
            # Contour hit rate
            contour_hit_rate = stats['contour_hits'] / stats['contour_total'] if stats['contour_total'] > 0 else 0
            
            # Hit-based AUC
            if prob_masks is not None:
                # Use probability map for more precise AUC
                prob_based_auc, y_true_for_plot, y_score_for_plot = self._calculate_probability_based_auc(
                    c, stats['image_has_class'], prob_masks, true_masks, 
                    ignore_index, min_contour_area, return_data_for_plot=True
                )
                hit_based_auc = prob_based_auc
                # Save ROC curve data
                stats['roc_data'] = {
                    'y_true': y_true_for_plot,
                    'y_score': y_score_for_plot
                }
            else:
                # Fallback to hit-rate AUC
                hit_based_auc = self._calculate_hit_based_auc(
                    stats['image_has_class'],
                    stats['image_hit_score']
                )
                # Save ROC data for compatibility
                stats['roc_data'] = {
                    'y_true': np.array(stats['image_has_class']),
                    'y_score': np.array(stats['image_hit_score'])
                }
            
            class_result = {
                'accuracy': accuracy,  # With TN
                'sensitivity': sensitivity,
                'specificity': specificity,  # True specificity
                'precision': precision,
                'dice': mean_dice,  # Pixel-level Dice
                'iou': mean_iou,   # Pixel-level IoU
                'contour_hit_rate': contour_hit_rate,
                'contour_hits': stats['contour_hits'],
                'contour_total': stats['contour_total'],
                'tp': tp,  # Contour-level TP
                'fp': fp,  # Contour-level FP
                'tn': tn,  # Image-level TN
                'fn': fn,  # Contour-level FN
                'auc': hit_based_auc  # Hit-based AUC
            }
            
            # Add ROC data if exists
            if 'roc_data' in stats:
                class_result['roc_data'] = stats['roc_data']
            
            metrics['class_metrics'][self.class_names_seg[c]] = class_result
        
        # Compute overall metrics
        metrics['overall_dice'] = dice_sum / valid_class_count if valid_class_count > 0 else 0.0
        metrics['overall_contour_hit_rate'] = overall_contour_hits / overall_contour_total if overall_contour_total > 0 else 0
        metrics['overall_contour_sensitivity'] = metrics['overall_contour_hit_rate']
        metrics['total_contours'] = overall_contour_total
        metrics['hit_contours'] = overall_contour_hits
        
        return metrics

    def init_segmentation_stream(self, ignore_index=255, min_contour_area=20):
        """Initialize streaming stats for segmentation metrics (avoid storing full masks)."""
        class_stats = {
            i: {
                'tp_contours': 0, 'fp_contours': 0, 'tn_images': 0, 'fn_contours': 0,
                'dice_sum': 0.0, 'dice_count': 0,
                'iou_sum': 0.0, 'iou_count': 0,
                'contour_hits': 0, 'contour_total': 0,
                'image_has_class': [],
                'image_predicted_class': [],
                'image_hit_score': []
            }
            for i in range(1, self.num_classes_seg)
        }

        return {
            'class_stats': class_stats,
            'overall_contour_hits': 0,
            'overall_contour_total': 0,
            'total_raw_contours': 0,
            'filtered_contours_count': 0,
            'min_contour_area': min_contour_area,
            'ignore_index': ignore_index
        }

    def update_segmentation_stream(self, stream_stats, pred_masks, true_masks, prob_masks=None, ignore_index=255, min_contour_area=20):
        """Update segmentation streaming stats (process by batch)."""
        if torch.is_tensor(pred_masks):
            pred_masks = pred_masks.cpu().numpy()
        if torch.is_tensor(true_masks):
            true_masks = true_masks.cpu().numpy()
        if prob_masks is not None and torch.is_tensor(prob_masks):
            prob_masks = prob_masks.cpu().numpy()

        batch_size = pred_masks.shape[0]
        class_stats = stream_stats['class_stats']

        for b in range(batch_size):
            pred_mask = pred_masks[b]
            true_mask = true_masks[b]

            if ignore_index is not None:
                valid_mask = (true_mask != ignore_index)
            else:
                valid_mask = np.ones_like(true_mask, dtype=bool)

            for c in range(1, self.num_classes_seg):
                stats = class_stats[c]
                pred_c = (pred_mask == c) & valid_mask
                true_c = (true_mask == c) & valid_mask

                image_has_true_class = true_c.any()
                image_has_pred_class = pred_c.any()

                intersection = (pred_c & true_c).sum()
                union = (pred_c | true_c).sum()

                if union > 0:
                    stats['iou_sum'] += float(intersection / union)
                    stats['iou_count'] += 1

                denom = pred_c.sum() + true_c.sum()
                if denom > 0:
                    stats['dice_sum'] += float((2 * intersection) / denom)
                    stats['dice_count'] += 1

                image_hit_score = 0.0

                if image_has_true_class:
                    labeled_true, num_true_raw = ndimage.label(true_c)
                    stream_stats['total_raw_contours'] += num_true_raw

                    true_valid_contours = []
                    for contour_id in range(1, num_true_raw + 1):
                        contour_mask = (labeled_true == contour_id)
                        if contour_mask.sum() >= min_contour_area:
                            true_valid_contours.append(contour_id)
                        else:
                            stream_stats['filtered_contours_count'] += 1

                    num_true_valid = len(true_valid_contours)
                    stats['contour_total'] += num_true_valid
                    stream_stats['overall_contour_total'] += num_true_valid

                    pred_valid_contours = []
                    if image_has_pred_class:
                        labeled_pred, num_pred_raw = ndimage.label(pred_c)
                        for contour_id in range(1, num_pred_raw + 1):
                            contour_mask = (labeled_pred == contour_id)
                            if contour_mask.sum() >= min_contour_area:
                                pred_valid_contours.append(contour_id)

                    num_pred_valid = len(pred_valid_contours)
                    true_contour_hits = 0

                    if image_has_pred_class:
                        pred_coords = np.where(pred_c)
                        pred_centroid_y = np.mean(pred_coords[0])
                        pred_centroid_x = np.mean(pred_coords[1])

                        global_dice = self._calculate_dice(pred_c, true_c)

                        for contour_id in true_valid_contours:
                            contour_mask = (labeled_true == contour_id)

                            centroid_in_contour = contour_mask[
                                min(int(round(pred_centroid_y)), contour_mask.shape[0] - 1),
                                min(int(round(pred_centroid_x)), contour_mask.shape[1] - 1)
                            ]

                            centroid_distance = np.sqrt(
                                (pred_centroid_y - np.mean(np.where(contour_mask)[0])) ** 2 +
                                (pred_centroid_x - np.mean(np.where(contour_mask)[1])) ** 2
                            )
                            centroid_close = centroid_distance < 10
                            global_dice_ok = global_dice > 0.5

                            if centroid_in_contour or centroid_close or global_dice_ok:
                                true_contour_hits += 1
                                stats['contour_hits'] += 1
                                stream_stats['overall_contour_hits'] += 1

                    if num_true_valid > 0:
                        image_hit_score = true_contour_hits / num_true_valid

                    tp_contours = true_contour_hits
                    fn_contours = num_true_valid - true_contour_hits
                    fp_contours = max(num_pred_valid - true_contour_hits, 0)

                    stats['tp_contours'] += tp_contours
                    stats['fp_contours'] += fp_contours
                    stats['fn_contours'] += fn_contours

                elif image_has_pred_class:
                    labeled_pred, num_pred_raw = ndimage.label(pred_c)
                    fp_contours = 0
                    for contour_id in range(1, num_pred_raw + 1):
                        contour_mask = (labeled_pred == contour_id)
                        if contour_mask.sum() >= min_contour_area:
                            fp_contours += 1
                    stats['fp_contours'] += fp_contours
                else:
                    stats['tn_images'] += 1

                stats['image_has_class'].append(image_has_true_class)
                stats['image_predicted_class'].append(image_has_pred_class)
                pred_confidence = image_hit_score if image_has_pred_class else 0.0
                stats['image_hit_score'].append(pred_confidence)

    def finalize_segmentation_stream(self, stream_stats, prob_masks=None, true_masks=None, ignore_index=255, min_contour_area=20):
        """Finalize segmentation streaming stats and output final metrics."""
        if prob_masks is not None:
            warnings.warn("Streaming segmentation metrics do not support prob_masks, fallback to hit-rate AUC.")

        metrics = {
            'overall_iou': 0.0,
            'overall_dice': 0.0,
            'class_metrics': {},
            'contour_metrics': {},
            'contour_filter_stats': {
                'total_raw_contours': stream_stats.get('total_raw_contours', 0),
                'filtered_small_contours': stream_stats.get('filtered_contours_count', 0),
                'valid_contours': stream_stats.get('overall_contour_total', 0),
                'min_contour_area': min_contour_area
            }
        }

        dice_sum = 0.0
        valid_class_count = 0

        for c in range(1, self.num_classes_seg):
            stats = stream_stats['class_stats'][c]

            tp = stats['tp_contours']
            fp = stats['fp_contours']
            fn = stats['fn_contours']
            tn = stats['tn_images']

            total_samples = tp + fp + fn + tn
            accuracy = (tp + tn) / total_samples if total_samples > 0 else 0
            sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0

            mean_dice = stats['dice_sum'] / stats['dice_count'] if stats['dice_count'] > 0 else 0
            mean_iou = stats['iou_sum'] / stats['iou_count'] if stats['iou_count'] > 0 else 0

            if mean_dice > 0 or mean_iou > 0:
                dice_sum += mean_dice
                valid_class_count += 1

            contour_hit_rate = stats['contour_hits'] / stats['contour_total'] if stats['contour_total'] > 0 else 0

            hit_based_auc = self._calculate_hit_based_auc(
                stats['image_has_class'],
                stats['image_hit_score']
            )

            class_result = {
                'accuracy': accuracy,
                'sensitivity': sensitivity,
                'specificity': specificity,
                'precision': precision,
                'dice': mean_dice,
                'iou': mean_iou,
                'contour_hit_rate': contour_hit_rate,
                'contour_hits': stats['contour_hits'],
                'contour_total': stats['contour_total'],
                'tp': tp,
                'fp': fp,
                'tn': tn,
                'fn': fn,
                'auc': hit_based_auc,
                'roc_data': {
                    'y_true': np.array(stats['image_has_class']),
                    'y_score': np.array(stats['image_hit_score'])
                }
            }

            metrics['class_metrics'][self.class_names_seg[c]] = class_result

        metrics['overall_dice'] = dice_sum / valid_class_count if valid_class_count > 0 else 0.0
        metrics['overall_contour_hit_rate'] = (
            stream_stats['overall_contour_hits'] / stream_stats['overall_contour_total']
            if stream_stats['overall_contour_total'] > 0 else 0
        )
        metrics['overall_contour_sensitivity'] = metrics['overall_contour_hit_rate']
        metrics['total_contours'] = stream_stats['overall_contour_total']
        metrics['hit_contours'] = stream_stats['overall_contour_hits']

        return metrics
    
    def _calculate_dice(self, pred, true):
        """Compute Dice coefficient."""
        intersection = (pred & true).sum()
        return (2 * intersection) / (pred.sum() + true.sum()) if (pred.sum() + true.sum()) > 0 else 0
    
    def _calculate_segmentation_auc(self, metrics, prob_masks, true_masks, ignore_index):
        """Compute segmentation AUC metrics."""
        # Flatten all pixels
        flat_true = true_masks.reshape(-1)
        flat_probs = prob_masks.transpose(0, 2, 3, 1).reshape(-1, self.num_classes_seg)
        
        # Create valid mask
        if ignore_index is not None:
            valid_mask = (flat_true != ignore_index)
            flat_true = flat_true[valid_mask]
            flat_probs = flat_probs[valid_mask]
        
        # Binary AUC
        if self.num_classes_seg == 2:
            try:
                auc = roc_auc_score(flat_true, flat_probs[:, 1])
                metrics['class_metrics'][self.class_names_seg[1]]['auc'] = auc
                metrics['overall_auc'] = auc
            except Exception:
                metrics['class_metrics'][self.class_names_seg[1]]['auc'] = 0.5
                metrics['overall_auc'] = 0.5
        # Multi-class AUC
        else:
            try:
                # One-vs-Rest AUC
                y_true_bin = label_binarize(
                    flat_true, classes=list(range(self.num_classes_seg))
                )
                
                auc_scores = {}
                # Compute AUC for non-background classes only, consistent with class_metrics
                for c in range(1, self.num_classes_seg):  # Skip background
                    try:
                        auc_scores[c] = roc_auc_score(
                            y_true_bin[:, c], flat_probs[:, c])
                    except Exception:
                        auc_scores[c] = 0.5
                    
                    # Add AUC only for existing class_metrics
                    if self.class_names_seg[c] in metrics['class_metrics']:
                        metrics['class_metrics'][self.class_names_seg[c]]['auc'] = auc_scores[c]
                
                metrics['overall_auc'] = np.mean(list(auc_scores.values())) if auc_scores else 0.5
            except Exception:
                # Add default AUC for existing class_metrics only
                for c in range(1, self.num_classes_seg):  # Skip background
                    if self.class_names_seg[c] in metrics['class_metrics']:
                        metrics['class_metrics'][self.class_names_seg[c]]['auc'] = 0.5
                metrics['overall_auc'] = 0.5
    
    def _calculate_hit_based_auc(self, image_has_class, image_hit_score):
        """
        Hit-based AUC computation.
        
        Image-level classification AUC:
        - Label: whether each image contains the class (1=yes, 0=no)
        - Score: if predicted contours exist, use contour hit rate; else 0
        
        Args:
            image_has_class: Boolean list [N] - whether each image has this class
            image_hit_score: Predicted confidence list [N] (0.0-1.0)
        Returns:
            AUC value (0.5-1.0)
        """
        import numpy as np
        
        # Convert to numpy array
        image_has_class = np.array(image_has_class)
        image_hit_score = np.array(image_hit_score)
        
        # Ensure input lengths match
        if len(image_has_class) != len(image_hit_score):
            warnings.warn("image_has_class and image_hit_score length mismatch, cannot compute AUC.")
            return 0.5
        
        # Need at least positive and negative samples for AUC
        if len(np.unique(image_has_class)) < 2:
            # If all samples same class, cannot compute AUC
            return 0.5
        
        try:
            # Compute ROC AUC: ground truth vs predicted confidence
            auc = roc_auc_score(image_has_class.astype(int), image_hit_score)
        except Exception as e:
            warnings.warn(f"Hit-based AUC computation failed: {e}")
            auc = 0.5
        
        return auc
    
    def _calculate_probability_based_auc(self, class_idx, image_has_class, prob_masks, true_masks, ignore_index, min_contour_area, return_data_for_plot=False):
        """
        Probability-based AUC for segmentation.
        
        Flow:
        1. For each image, find ground truth contours of the class
        2. Compute predicted probability in contour region as contour confidence
        3. Fuse contour confidences to get image-level confidence
        4. Compute image-level classification AUC
        
        Args:
            class_idx: Class index (1-based, skip background)
            image_has_class: Boolean list [N] - whether each image has this class
            prob_masks: Predicted probabilities [N, C, H, W]
            true_masks: Ground truth masks [N, H, W]
            ignore_index: Ignored pixel value
            min_contour_area: Minimum contour area
            return_data_for_plot: Whether to return ROC curve data
        Returns:
            If return_data_for_plot=False: AUC value
            If return_data_for_plot=True: (AUC value, y_true, y_score)
        """
        import numpy as np
        from scipy import ndimage
        
        # Convert to numpy array
        image_has_class = np.array(image_has_class)
        batch_size = prob_masks.shape[0]
        
        # Extract probability map for this class [N, H, W]
        class_prob_maps = prob_masks[:, class_idx, :, :]
        
        # Compute predicted confidence per image
        image_confidences = []
        
        for b in range(batch_size):
            true_mask = true_masks[b]
            prob_map = class_prob_maps[b]
            
            # Create valid mask
            if ignore_index is not None:
                valid_mask = (true_mask != ignore_index)
            else:
                valid_mask = np.ones_like(true_mask, dtype=bool)
            
            # Get ground truth mask for current class
            true_c = (true_mask == class_idx) & valid_mask
            
            if image_has_class[b]:
                # Image has this class, compute contour-level confidence
                image_confidence = self._calculate_contour_based_confidence(
                    true_c, prob_map, min_contour_area
                )
            else:
                # Image does not have this class
                # Use mean probability of background region (should be low) as confidence
                if valid_mask.sum() > 0:
                    # Mean probability of background region (non-class)
                    background_mask = (~true_c) & valid_mask
                    if background_mask.sum() > 0:
                        image_confidence = prob_map[background_mask].mean()
                    else:
                        image_confidence = 0.0
                else:
                    image_confidence = 0.0
            
            image_confidences.append(image_confidence)
        
        image_confidences = np.array(image_confidences)
        
        # Check sufficient positive and negative samples
        if len(np.unique(image_has_class)) < 2:
            return 0.5
        
        try:
            # Compute AUC
            auc = roc_auc_score(image_has_class.astype(int), image_confidences)
        except Exception as e:
            warnings.warn(f"Probability-based AUC computation failed: {e}")
            auc = 0.5
        
        if return_data_for_plot:
            return auc, image_has_class.astype(int), image_confidences
        else:
            return auc
    
    def _calculate_contour_based_confidence(self, true_mask, prob_map, min_contour_area):
        """
        Contour-based confidence computation.
        
        Strategies for contour region prediction confidence:
        1. Mean probability inside contour
        2. Max probability inside contour  
        3. Probability at contour centroid
        4. Weighted fusion of multi-contour confidences
        
        Args:
            true_mask: Ground truth mask for class [H, W] (bool)
            prob_map: Probability map for class [H, W] (0-1)
            min_contour_area: Minimum contour area
        Returns:
            Image-level confidence (0-1)
        """
        from scipy import ndimage
        
        if not true_mask.any():
            return 0.0
        
        # Find all contours
        labeled_mask, num_contours = ndimage.label(true_mask)
        
        if num_contours == 0:
            return 0.0
        
        contour_confidences = []
        contour_areas = []
        
        for contour_id in range(1, num_contours + 1):
            contour_mask = (labeled_mask == contour_id)
            contour_area = contour_mask.sum()
            
            # Filter small contours
            if contour_area < min_contour_area:
                continue
            
            # Extract probabilities in contour region
            contour_probs = prob_map[contour_mask]
            
            if len(contour_probs) == 0:
                continue
            
            # Compute contour confidence (multiple strategies)
            mean_prob = contour_probs.mean()           # Mean probability
            max_prob = contour_probs.max()             # Max probability
            
            # Probability at contour centroid
            contour_coords = np.where(contour_mask)
            if len(contour_coords[0]) > 0:
                centroid_y = int(np.mean(contour_coords[0]))
                centroid_x = int(np.mean(contour_coords[1]))
                centroid_prob = prob_map[centroid_y, centroid_x]
            else:
                centroid_prob = mean_prob
            
            # Fusion: weighted average
            # Weights: mean 40%, max 40%, centroid 20%
            contour_confidence = (
                0.4 * mean_prob + 
                0.4 * max_prob + 
                0.2 * centroid_prob
            )
            
            contour_confidences.append(contour_confidence)
            contour_areas.append(contour_area)
        
        if not contour_confidences:
            return 0.0
        
        # Image-level confidence: area-weighted average
        contour_confidences = np.array(contour_confidences)
        contour_areas = np.array(contour_areas)
        
        # Area-weighted average
        total_area = contour_areas.sum()
        if total_area > 0:
            image_confidence = np.sum(contour_confidences * contour_areas) / total_area
        else:
            image_confidence = contour_confidences.mean()
        
        return float(np.clip(image_confidence, 0.0, 1.0))
    
    def format_metrics_report(self, clf_metrics, seg_metrics, epoch=None, include_classification=True):
        """Format metrics report (fixed version)."""
        report = []
        
        if epoch is not None:
            report.append(f"=== Epoch {epoch} Metrics Report ===")
        else:
            report.append("=== Metrics Report ===")
        
        # Classification metrics
        if include_classification and clf_metrics is not None:
            report.append("\n📊 Classification Metrics:")
            report.append(f"Overall Accuracy: {clf_metrics['overall_accuracy']:.4f}")

            if 'auc_scores' in clf_metrics and clf_metrics['auc_scores']:
                report.append(f"Overall AUC: {clf_metrics['auc_scores'].get('overall', 0):.4f}")

            report.append("\nPer-class Classification:")
            for class_name, metrics in clf_metrics['class_metrics'].items():
                report.append(f"  {class_name}:")
                report.append(f"    Accuracy: {metrics['accuracy']:.4f}")
                report.append(f"    Sensitivity: {metrics['sensitivity']:.4f}")
                report.append(f"    Specificity: {metrics['specificity']:.4f}")
                report.append(f"    Precision: {metrics['precision']:.4f}")
                report.append(f"    F1-Score: {metrics['f1_score']:.4f}")

                if 'auc_scores' in clf_metrics and clf_metrics['auc_scores']:
                    auc = clf_metrics['auc_scores'].get(class_name, 0)
                    report.append(f"    AUC: {auc:.4f}")

                report.append(f"    True Positives: {metrics['tp']}")
                report.append(f"    False Positives: {metrics['fp']}")
                report.append(f"    True Negatives: {metrics['tn']}")
                report.append(f"    False Negatives: {metrics['fn']}")
        else:
            report.append("\n📊 Classification Metrics: skipped (segmentation-only mode)")
        
        # Segmentation metrics
        report.append("\n🎯 Segmentation Metrics (Excluding Background Class):")
        report.append(f"Overall Dice: {seg_metrics['overall_dice']:.4f} (mean per non-background class)")
        report.append(f"Overall Contour Hit Rate: {seg_metrics['overall_contour_hit_rate']:.4f}")
        report.append(f"Total Contours: {seg_metrics['total_contours']}")
        report.append(f"Hit Contours: {seg_metrics['hit_contours']}")
        
        # Contour filter statistics
        if 'contour_filter_stats' in seg_metrics:
            filter_stats = seg_metrics['contour_filter_stats']
            report.append(f"\n🔧 Contour Filtering Stats:")
            report.append(f"Raw Contours (before filtering): {filter_stats['total_raw_contours']}")
            report.append(f"Filtered Small Contours: {filter_stats['filtered_small_contours']}")
            report.append(f"Valid Contours (after filtering): {filter_stats['valid_contours']}")
            report.append(f"Min Contour Area Threshold: {filter_stats['min_contour_area']} pixels")
            
            if filter_stats['total_raw_contours'] > 0:
                filter_rate = filter_stats['filtered_small_contours'] / filter_stats['total_raw_contours']
                report.append(f"Filtering Rate: {filter_rate:.1%}")
        
        if 'overall_auc' in seg_metrics:
            report.append(f"Overall AUC: {seg_metrics['overall_auc']:.4f}")
        
        report.append("\nPer-class Segmentation (Non-background Classes):")
        for class_name, metrics in seg_metrics['class_metrics'].items():
            report.append(f"  {class_name}:")
            report.append(f"    📊 Image & Contour-level Metrics:")
            report.append(f"      Accuracy: {metrics['accuracy']:.4f} (TP+TN / Total samples)")
            report.append(f"      Sensitivity: {metrics['sensitivity']:.4f} (TP contours / Total true contours)")
            report.append(f"      Specificity: {metrics['specificity']:.4f} (TN images / Total negative images)")
            report.append(f"      Precision: {metrics['precision']:.4f} (TP contours / Total predicted contours)")
            report.append(f"      Contour Hit Rate: {metrics['contour_hit_rate']:.4f}")
            report.append(f"      Contours Hit/Total: {metrics['contour_hits']}/{metrics['contour_total']}")
            report.append(f"      TP/FP/TN/FN: {metrics['tp']}/{metrics['fp']}/{metrics['tn']}/{metrics['fn']}")
            
            report.append(f"    🖼️  Pixel-level Metrics:")
            report.append(f"      Dice: {metrics['dice']:.4f}")
            report.append(f"      IoU: {metrics['iou']:.4f}")
            
            if 'auc' in metrics:
                # Check for probability info (infer from AUC value)
                auc_description = "Probability-based AUC" if metrics['auc'] != 0.5 else "Hit-based AUC"
                report.append(f"      {auc_description}: {metrics['auc']:.4f} (image-level classification)")
        
        return "\n".join(report)
