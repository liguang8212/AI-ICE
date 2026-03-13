#!/usr/bin/env python3
"""
# Copyright (c) 2025, Shuxi. Inc. All Rights Reserved
# @brief     : Full-val inference + PNG visualization
"""

import os
import sys
import argparse
import random
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.inference_and_metrics import MultiTaskInference
from models.multitask_model import MultiTaskModel
from models.resunet_baseline import ResUNetBaseline


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _get_model_arg(model_args, key, default_value):
    if model_args is None:
        return default_value
    if isinstance(model_args, dict):
        return model_args.get(key, default_value)
    return getattr(model_args, key, default_value)


class AdaptiveInference(MultiTaskInference):
    """Inference class that adapts to old/new checkpoint model configs."""

    def load_model(self):
        print(f"🔄 Loading model: {self.args.model_path}")
        checkpoint = torch.load(self.args.model_path, map_location=self.device, weights_only=False)
        checkpoint_args = checkpoint.get("args", None)

        use_lstm = bool(_get_model_arg(checkpoint_args, "use_lstm", True))
        backbone = _get_model_arg(checkpoint_args, "backbone", "resnet50")
        sequence_length = int(_get_model_arg(checkpoint_args, "sequence_length", self.args.sequence_length))
        lstm_hidden_dim = int(_get_model_arg(checkpoint_args, "lstm_hidden_dim", self.args.lstm_hidden_dim))
        lstm_num_layers = int(_get_model_arg(checkpoint_args, "lstm_num_layers", self.args.lstm_num_layers))
        lstm_clf_weight = float(_get_model_arg(checkpoint_args, "lstm_clf_weight", self.args.lstm_clf_weight))
        lstm_seg_weight = float(_get_model_arg(checkpoint_args, "lstm_seg_weight", self.args.lstm_seg_weight))
        sequence_feature_mode = _get_model_arg(checkpoint_args, "sequence_feature_mode", self.args.sequence_feature_mode)
        decoder_use_scse = bool(_get_model_arg(checkpoint_args, "decoder_use_scse", False))
        deep_supervision = bool(_get_model_arg(checkpoint_args, "deep_supervision", False))
        segmentation_only = bool(_get_model_arg(checkpoint_args, "segmentation_only", False))
        num_seg_classes = int(_get_model_arg(checkpoint_args, "num_seg_classes", self.args.num_seg_classes))

        self.args.num_seg_classes = num_seg_classes
        self.classification_enabled = not segmentation_only

        if use_lstm:
            self.model = MultiTaskModel(
                num_classes_seg=num_seg_classes,
                num_classes_clf=self.num_classes,
                sequence_length=sequence_length,
                backbone=backbone,
                lstm_hidden_dim=lstm_hidden_dim,
                use_lstm=True,
                lstm_num_layers=lstm_num_layers,
                lstm_clf_weight=lstm_clf_weight,
                lstm_seg_weight=lstm_seg_weight,
                sequence_feature_mode=sequence_feature_mode,
                decoder_use_scse=decoder_use_scse,
                deep_supervision=deep_supervision,
                enable_classification_head=self.classification_enabled,
            ).to(self.device)
        else:
            self.model = ResUNetBaseline(
                num_classes_seg=num_seg_classes,
                num_classes_clf=self.num_classes,
                backbone=backbone,
                use_scse=decoder_use_scse,
                deep_supervision=deep_supervision,
                enable_classification_head=self.classification_enabled,
            ).to(self.device)

        # Load only shape-compatible keys for robust old/new checkpoint compatibility.
        ckpt_state = checkpoint["model_state_dict"]
        model_state = self.model.state_dict()
        compatible_state = {}
        skipped = []
        for key, value in ckpt_state.items():
            if key in model_state and model_state[key].shape == value.shape:
                compatible_state[key] = value
            else:
                skipped.append(key)
        self.model.load_state_dict(compatible_state, strict=False)
        self.model.eval()

        print("📋 Model config:")
        print(f"  - Backbone: {backbone}")
        print(f"  - Use LSTM: {use_lstm}")
        print(f"  - Segmentation-only checkpoint: {segmentation_only}")
        print(f"  - Decoder scSE: {decoder_use_scse}")
        print(f"  - Deep supervision: {deep_supervision}")
        print(f"  - Seg classes: {num_seg_classes}")
        if skipped:
            print(f"  - Skipped incompatible params: {len(skipped)}")

        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"✅ Model loaded. Params: {total_params:,}")
        if "epoch" in checkpoint:
            print(f"📈 Epoch: {checkpoint['epoch']}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run full val inference (same pipeline as inference_and_metrics.py) and save visualization images."
    )
    parser.add_argument(
        "--csv_file",
        type=str,
        default=os.path.join(PROJECT_ROOT, "data", "sample_data.csv"),
        help="Input CSV path",
    )
    parser.add_argument("--model_path", type=str, required=True, help="Pretrained model path")
    parser.add_argument("--output_dir", type=str, default="./outputs/metrics/png_vis", help="Output root directory")
    parser.add_argument("--num_vis", type=int, default=0, help="Number of visualized samples (0 means all)")
    parser.add_argument("--random_seed", type=int, default=42, help="Random seed for visualization sampling")
    parser.add_argument("--target_split", type=str, default="val", choices=["train", "val", "test"], help="Target split")
    parser.add_argument("--split_mode", type=str, default="predefined", choices=["all", "predefined"], help="Split mode")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
    parser.add_argument("--sequence_length", type=int, default=5, help="Sequence length")
    parser.add_argument("--lstm_hidden_dim", type=int, default=256, help="LSTM hidden dim")
    parser.add_argument("--lstm_num_layers", type=int, default=3, help="LSTM layers")
    parser.add_argument("--lstm_clf_weight", type=float, default=2.0, help="LSTM weight in clf branch")
    parser.add_argument("--lstm_seg_weight", type=float, default=0.2, help="LSTM weight in seg branch")
    parser.add_argument("--sequence_feature_mode", type=str, default="loop", choices=["loop", "batch"], help="Sequence feature mode")
    parser.add_argument("--num_seg_classes", type=int, default=13, help="Segmentation classes")
    parser.add_argument("--num_workers", type=int, default=4, help="Data loader workers")
    parser.add_argument("--drop_labels", type=str, default="", help="Labels to drop, comma-separated")
    parser.add_argument("--save_seg_npz", action="store_true", help="Save segmentation NPZ")
    parser.add_argument("--save_seg_probs", action="store_true", help="Also save segmentation probabilities")
    parser.add_argument("--use_feature_bank", action="store_true", default=False, help="Use Feature Memory Bank")
    parser.add_argument("--no_feature_bank", dest="use_feature_bank", action="store_false", help="Disable Feature Memory Bank")
    parser.add_argument("--feature_bank_size", type=int, default=5000, help="Feature bank max cache entries")
    parser.add_argument("--feature_bank_device", type=str, default="cpu", choices=["cpu", "cuda"], help="Feature cache device")
    return parser.parse_args()


def denormalize_chw_to_hwc(image_chw):
    img = image_chw.detach().cpu().numpy().transpose(1, 2, 0).astype(np.float32)
    img = img * IMAGENET_STD + IMAGENET_MEAN
    return np.clip(img, 0.0, 1.0)


def colorize_mask(mask_2d, num_classes):
    palette = np.array(
        [
            [0, 0, 0],
            [255, 0, 0],
            [0, 255, 0],
            [0, 0, 255],
            [255, 255, 0],
            [255, 0, 255],
            [0, 255, 255],
            [128, 128, 128],
            [255, 165, 0],
            [128, 0, 255],
            [0, 128, 255],
            [0, 200, 120],
            [200, 80, 80],
        ],
        dtype=np.uint8,
    )
    if num_classes > len(palette):
        extra = np.random.RandomState(0).randint(0, 256, size=(num_classes - len(palette), 3), dtype=np.uint8)
        palette = np.concatenate([palette, extra], axis=0)
    return palette[np.clip(mask_2d.astype(np.int64), 0, num_classes - 1)]


def overlay_mask(image_hwc, mask_rgb, alpha=0.45):
    image_u8 = (image_hwc * 255.0).astype(np.uint8)
    return ((1.0 - alpha) * image_u8 + alpha * mask_rgb).astype(np.uint8)


def compute_per_class_dice(pred_mask, true_mask, num_seg_classes, ignore_index=255):
    """
    Compute Dice for every segmentation class index [0, num_seg_classes-1].
    If both pred and gt are empty for one class, define Dice=1.0 for that class.
    """
    pred = pred_mask.astype(np.int64)
    true = true_mask.astype(np.int64)
    valid = true != ignore_index

    dice_dict = {}
    for cls in range(num_seg_classes):
        pred_c = (pred == cls) & valid
        true_c = (true == cls) & valid
        pred_sum = int(pred_c.sum())
        true_sum = int(true_c.sum())
        if pred_sum == 0 and true_sum == 0:
            dice_dict[cls] = 1.0
            continue
        inter = int((pred_c & true_c).sum())
        dice_dict[cls] = float((2.0 * inter) / (pred_sum + true_sum + 1e-8))
    return dice_dict


def select_visualization_indices(total, num_vis, seed):
    if num_vis <= 0 or num_vis >= total:
        return list(range(total))
    random.seed(seed)
    return sorted(random.sample(range(total), num_vis))


def run_full_pipeline(inferencer):
    # Keep exactly the same pipeline as inference_and_metrics.py
    inference_results = inferencer.run_inference()
    clf_metrics, seg_metrics = inferencer.calculate_metrics(inference_results)
    inferencer.create_visualizations(inference_results, clf_metrics, seg_metrics)
    inferencer.save_detailed_results(inference_results, clf_metrics, seg_metrics)
    inferencer.print_summary(clf_metrics, seg_metrics, inference_results)
    return inference_results, clf_metrics, seg_metrics


def save_visualizations(inferencer, args):
    vis_dir = os.path.join(inferencer.output_dir, "prediction_visualizations")
    os.makedirs(vis_dir, exist_ok=True)

    dataset_size = len(inferencer.test_loader.dataset)
    selected = set(select_visualization_indices(dataset_size, args.num_vis, args.random_seed))
    class_names = inferencer.class_names
    num_seg_classes = inferencer.args.num_seg_classes

    summary_rows = []
    global_idx = 0
    saved = 0
    classification_enabled = getattr(inferencer, "classification_enabled", True)

    inferencer.model.eval()
    with torch.no_grad():
        for batch in tqdm(inferencer.test_loader, desc="Saving visualization images"):
            current_images = batch["current_images"].to(inferencer.device)
            sequence_images = batch["sequence_images"].to(inferencer.device)
            clf_labels = batch["clf_labels"].to(inferencer.device)
            image_paths = batch.get("image_paths", [""] * current_images.size(0))

            if inferencer.args.use_feature_bank and inferencer.feature_bank is not None:
                outputs = inferencer.model.forward_with_feature_bank(
                    current_images, sequence_images, batch.get("sequence_paths", None), inferencer.feature_bank
                )
            else:
                outputs = inferencer.model(current_images, sequence_images)

            clf_probs = F.softmax(outputs["classification"], dim=1)
            clf_preds = outputs["classification"].argmax(dim=1)
            seg_preds = outputs["segmentation"].argmax(dim=1).to(torch.uint8)
            seg_masks = batch["seg_masks"].to(inferencer.device)
            has_seg_labels = batch["has_seg_labels"]

            bs = current_images.size(0)
            for i in range(bs):
                if global_idx not in selected:
                    global_idx += 1
                    continue

                img = denormalize_chw_to_hwc(current_images[i])
                pred_mask = seg_preds[i].detach().cpu().numpy().astype(np.uint8)
                mask_rgb = colorize_mask(pred_mask, num_seg_classes)
                over = overlay_mask(img, mask_rgb, alpha=0.45)

                true_idx = int(clf_labels[i].item())
                pred_idx = int(clf_preds[i].item())
                probs = clf_probs[i].detach().cpu().numpy()
                true_name = class_names[true_idx] if classification_enabled else "N/A(seg-only)"
                pred_name = class_names[pred_idx] if classification_enabled else "N/A(seg-only)"
                has_seg = bool(has_seg_labels[i].item())
                if has_seg:
                    true_mask = seg_masks[i].detach().cpu().numpy().astype(np.uint8)
                    dice_per_class = compute_per_class_dice(pred_mask, true_mask, num_seg_classes=num_seg_classes)
                else:
                    dice_per_class = None

                if dice_per_class is None:
                    dice_text_lines = ["Dice per class: N/A (no seg label)"]
                else:
                    # Multi-line compact text for readability on figure title.
                    items = [f"c{cls}:{dice_per_class[cls]:.3f}" for cls in range(num_seg_classes)]
                    line_width = 6  # classes per line
                    dice_text_lines = []
                    for start in range(0, len(items), line_width):
                        dice_text_lines.append(" ".join(items[start:start + line_width]))

                fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
                axes[0].imshow(img)
                axes[0].set_title("Original")
                axes[0].axis("off")

                axes[1].imshow(mask_rgb)
                axes[1].set_title("Predicted Mask")
                axes[1].axis("off")

                axes[2].imshow(over)
                axes[2].set_title("Overlay")
                axes[2].axis("off")

                img_path = image_paths[i] if i < len(image_paths) else ""
                fname = os.path.basename(img_path) if img_path else f"sample_{global_idx:06d}.png"
                vis_name = f"{saved + 1:03d}_{os.path.splitext(fname)[0]}_pred.png"
                vis_path = os.path.join(vis_dir, vis_name)

                if classification_enabled:
                    title_line_1 = f"True: {true_name} | Pred: {pred_name} | Prob: {probs[pred_idx]:.3f}"
                else:
                    title_line_1 = "Classification: disabled in segmentation-only checkpoint"
                title_line_2 = "Dice per class -> " + dice_text_lines[0]
                extra_lines = "\n".join(dice_text_lines[1:]) if len(dice_text_lines) > 1 else ""
                full_title = title_line_1 + "\n" + title_line_2
                if extra_lines:
                    full_title += "\n" + extra_lines
                fig.suptitle(full_title, fontsize=10)
                plt.tight_layout()
                plt.savefig(vis_path, dpi=200, bbox_inches="tight")
                plt.close(fig)

                row = {
                    "global_index": global_idx,
                    "image_path": img_path,
                    "true_label_idx": true_idx,
                    "true_label": true_name,
                    "pred_label_idx": pred_idx,
                    "pred_label": pred_name,
                    "pred_prob": float(probs[pred_idx]) if classification_enabled else None,
                    "vis_path": vis_path,
                }
                if dice_per_class is not None:
                    for cls in range(num_seg_classes):
                        row[f"dice_class_{cls}"] = float(dice_per_class[cls])
                else:
                    for cls in range(num_seg_classes):
                        row[f"dice_class_{cls}"] = None
                for c, name in enumerate(class_names):
                    row[f"prob_{name}"] = float(probs[c]) if classification_enabled else None
                summary_rows.append(row)

                saved += 1
                global_idx += 1

    summary_csv = os.path.join(vis_dir, "prediction_visualization_summary.csv")
    pd.DataFrame(summary_rows).to_csv(summary_csv, index=False)
    print(f"✅ Visualization done. Saved images: {saved}")
    print(f"📁 Visualization directory: {vis_dir}")
    print(f"📄 Visualization summary: {summary_csv}")


def main():
    args = parse_args()
    if not os.path.exists(args.csv_file):
        raise FileNotFoundError(f"CSV not found: {args.csv_file}")
    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"Model not found: {args.model_path}")

    # Keep argument behavior consistent with inference_and_metrics.py
    if args.drop_labels.strip():
        args.drop_labels_list = [label.strip() for label in args.drop_labels.split(",") if label.strip()]
    else:
        args.drop_labels_list = []
    if args.save_seg_probs:
        args.save_seg_npz = True

    # Give this script its own timestamped root; MultiTaskInference will create a subfolder inside.
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    args.output_dir = os.path.join(args.output_dir, f"full_val_infer_{timestamp}")
    os.makedirs(args.output_dir, exist_ok=True)

    inferencer = AdaptiveInference(args)
    run_full_pipeline(inferencer)
    save_visualizations(inferencer, args)


if __name__ == "__main__":
    main()

