#!/usr/bin/env python3
"""
# Copyright (c) 2025, Shuxi. Inc. All Rights Reserved
# @brief     : NIfTI inference for multi-task model (classification + segmentation)
"""

import os
import sys
import argparse
from types import SimpleNamespace

import cv2
import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.multitask_model import MultiTaskModel
from models.resunet_baseline import ResUNetBaseline


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run multi-task inference on NIfTI files and save classification CSV + segmentation masks."
    )
    parser.add_argument("--input_path", type=str, required=True, help="Path to a .nii/.nii.gz file or a directory")
    parser.add_argument("--model_path", type=str, required=True, help="Model checkpoint path (.pth)")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"], help="Inference device")
    parser.add_argument("--sequence_length", type=int, default=5, help="Sequence length for temporal inference")
    parser.add_argument("--num_seg_classes", type=int, default=13, help="Fallback number of segmentation classes")
    parser.add_argument("--num_clf_classes", type=int, default=5, help="Number of classification classes (auto if omitted)")
    parser.add_argument("--backbone", type=str, default="resnet50", help="Fallback backbone if checkpoint has no args")
    parser.add_argument("--lstm_hidden_dim", type=int, default=256, help="Fallback LSTM hidden dim")
    parser.add_argument("--lstm_num_layers", type=int, default=3, help="Fallback LSTM num layers")
    parser.add_argument("--lstm_clf_weight", type=float, default=2.0, help="Fallback LSTM clf branch weight")
    parser.add_argument("--lstm_seg_weight", type=float, default=0.2, help="Fallback LSTM seg branch weight")
    parser.add_argument(
        "--sequence_feature_mode",
        type=str,
        default="batch",
        choices=["loop", "batch"],
        help="Fallback sequence feature mode",
    )
    parser.add_argument(
        "--class_names",
        type=str,
        default="",
        help="Comma-separated class names for CSV output (optional)",
    )
    parser.add_argument(
        "--slice_axis",
        type=int,
        default=2,
        choices=[0, 1, 2, -1],
        help="Slice axis for inference. -1 means auto-select (smallest dim among first 3 spatial dims).",
    )
    parser.add_argument(
        "--intensity_mode",
        type=str,
        default="fixed_0_255",
        choices=["fixed_0_255", "per_slice_minmax"],
        help="Intensity preprocessing mode. Use fixed_0_255 for inputs already in [0,255].",
    )
    parser.add_argument(
        "--transpose_xy",
        action="store_true",
        help="Transpose each slice (x/y) before inference. Useful if viewer overlay appears swapped.",
    )
    parser.add_argument(
        "--input_layout",
        type=str,
        default="whs",
        choices=["hws", "whs"],
        help="NIfTI data layout before slicing. Use whs if loaded data is [W, H, S].",
    )
    return parser.parse_args()


def resolve_nifti_files(input_path):
    if os.path.isfile(input_path):
        if input_path.endswith(".nii") or input_path.endswith(".nii.gz"):
            return [input_path]
        raise ValueError(f"Unsupported file type: {input_path}")

    if not os.path.isdir(input_path):
        raise FileNotFoundError(f"Input path not found: {input_path}")

    files = []
    for name in sorted(os.listdir(input_path)):
        full_path = os.path.join(input_path, name)
        if os.path.isfile(full_path) and (name.endswith(".nii") or name.endswith(".nii.gz")):
            files.append(full_path)
    if not files:
        raise ValueError(f"No NIfTI files found in directory: {input_path}")
    return files


def normalize_to_uint8(img_2d):
    img = np.nan_to_num(img_2d.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    min_v = float(np.min(img))
    max_v = float(np.max(img))
    if max_v <= min_v:
        return np.zeros_like(img, dtype=np.uint8)
    img = (img - min_v) / (max_v - min_v)
    img = (img * 255.0).clip(0.0, 255.0).astype(np.uint8)
    return img


def preprocess_slice(img_2d, target_size=(256, 256), intensity_mode="fixed_0_255", transpose_xy=False):
    if transpose_xy:
        img_2d = img_2d.T

    if intensity_mode == "fixed_0_255":
        u8 = np.clip(np.nan_to_num(img_2d.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0), 0, 255).astype(np.uint8)
    else:
        u8 = normalize_to_uint8(img_2d)

    resized = cv2.resize(u8, target_size, interpolation=cv2.INTER_LINEAR)
    rgb = np.stack([resized, resized, resized], axis=-1).astype(np.float32) / 255.0
    rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    chw = np.transpose(rgb, (2, 0, 1))
    return torch.from_numpy(chw).float()


def get_nifti_stem(nifti_path):
    base = os.path.basename(nifti_path)
    if base.endswith(".nii.gz"):
        return base[:-7]
    if base.endswith(".nii"):
        return base[:-4]
    return base


def build_seg_palette(num_classes):
    palette = np.array(
        [
            [0, 0, 0],
            [255, 0, 0],
            [0, 255, 0],
            [0, 0, 255],
            [255, 255, 0],
            [255, 0, 255],
            [0, 255, 255],
            [255, 165, 0],
            [128, 0, 255],
            [0, 128, 255],
            [0, 200, 120],
            [200, 80, 80],
            [180, 180, 180],
        ],
        dtype=np.uint8,
    )
    if num_classes > len(palette):
        rng = np.random.RandomState(0)
        extra = rng.randint(0, 256, size=(num_classes - len(palette), 3), dtype=np.uint8)
        palette = np.concatenate([palette, extra], axis=0)
    return palette[:num_classes]


def colorize_mask(mask_2d, palette):
    idx = np.clip(mask_2d.astype(np.int64), 0, len(palette) - 1)
    return palette[idx]


def slice_to_uint8(slice_2d, intensity_mode="fixed_0_255"):
    if intensity_mode == "fixed_0_255":
        return np.clip(np.nan_to_num(slice_2d.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0), 0, 255).astype(
            np.uint8
        )
    return normalize_to_uint8(slice_2d)


def save_slice_visualizations(
    volume_hws,
    seg_masks_hws,
    vis_root_dir,
    nifti_stem,
    num_seg_classes,
    intensity_mode="fixed_0_255",
    overlay_alpha=0.45,
):
    if volume_hws.shape != seg_masks_hws.shape:
        raise ValueError(
            f"Visualization shape mismatch: volume {volume_hws.shape} vs seg {seg_masks_hws.shape}"
        )

    alpha = float(np.clip(overlay_alpha, 0.0, 1.0))
    palette = build_seg_palette(num_seg_classes)
    target_dir = os.path.join(vis_root_dir, nifti_stem)
    os.makedirs(target_dir, exist_ok=True)

    h, w, num_slices = volume_hws.shape
    for i in range(num_slices):
        img_u8 = slice_to_uint8(volume_hws[:, :, i], intensity_mode=intensity_mode)
        img_bgr = cv2.cvtColor(img_u8, cv2.COLOR_GRAY2BGR)

        mask_rgb = colorize_mask(seg_masks_hws[:, :, i], palette)
        mask_bgr = cv2.cvtColor(mask_rgb, cv2.COLOR_RGB2BGR)

        overlay_bgr = cv2.addWeighted(img_bgr, 1.0 - alpha, mask_bgr, alpha, 0.0)
        panel = np.concatenate([img_bgr, mask_bgr, overlay_bgr], axis=1)

        cv2.putText(panel, "Image", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(panel, "Mask", (w + 10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(panel, "Overlay", (2 * w + 10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        save_path = os.path.join(target_dir, f"slice_{i:04d}.png")
        cv2.imwrite(save_path, panel)

    return target_dir, num_slices


def reduce_to_3d(data, nifti_path):
    """Reduce NIfTI array to a 3D volume while preserving spatial axes order."""
    arr = np.asarray(data)

    # Remove singleton dimensions first (common for [H, W, S, 1, 1]-like data).
    arr = np.squeeze(arr)

    if arr.ndim < 3:
        raise ValueError(f"NIfTI must have at least 3 dims after squeeze: {nifti_path}, shape={arr.shape}")

    if arr.ndim == 3:
        return arr

    # For ndim > 3, keep the first 3 dimensions as spatial and select index 0 for the rest.
    # This avoids accidentally mixing channel/time dims into spatial layout.
    slicing = [slice(None), slice(None), slice(None)] + [0] * (arr.ndim - 3)
    reduced = arr[tuple(slicing)]
    return reduced


def resolve_slice_axis(volume_3d, slice_axis):
    """Resolve slice axis; auto mode chooses smallest dimension as depth."""
    if slice_axis in [0, 1, 2]:
        return slice_axis
    # auto mode
    spatial_shape = volume_3d.shape[:3]
    return int(np.argmin(spatial_shape))


def parse_checkpoint_args(ckpt):
    if "args" in ckpt:
        return ckpt["args"]
    return SimpleNamespace(
        use_lstm=True,
        num_seg_classes=None,
        sequence_length=None,
        backbone=None,
        lstm_hidden_dim=None,
        lstm_num_layers=None,
        lstm_clf_weight=None,
        lstm_seg_weight=None,
        sequence_feature_mode=None,
    )


def infer_num_clf_classes_from_state_dict(state_dict):
    """Infer number of classification classes from final classifier layer shape."""
    candidates = []
    for key, value in state_dict.items():
        if key.startswith("classifier.") and key.endswith(".weight") and hasattr(value, "shape") and len(value.shape) == 2:
            candidates.append(int(value.shape[0]))
    if not candidates:
        return None
    return min(candidates)


def build_model_from_checkpoint(ckpt, args, device):
    ckpt_args = parse_checkpoint_args(ckpt)
    state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    inferred_num_clf = infer_num_clf_classes_from_state_dict(state_dict)
    num_clf_classes = args.num_clf_classes or inferred_num_clf or 5

    use_lstm = bool(getattr(ckpt_args, "use_lstm", True))
    num_seg_classes = int(getattr(ckpt_args, "num_seg_classes", None) or args.num_seg_classes)
    sequence_length = int(getattr(ckpt_args, "sequence_length", None) or args.sequence_length)
    backbone = getattr(ckpt_args, "backbone", None) or args.backbone
    lstm_hidden_dim = int(getattr(ckpt_args, "lstm_hidden_dim", None) or args.lstm_hidden_dim)
    lstm_num_layers = int(getattr(ckpt_args, "lstm_num_layers", None) or args.lstm_num_layers)
    lstm_clf_weight = float(getattr(ckpt_args, "lstm_clf_weight", None) or args.lstm_clf_weight)
    lstm_seg_weight = float(getattr(ckpt_args, "lstm_seg_weight", None) or args.lstm_seg_weight)
    sequence_feature_mode = getattr(ckpt_args, "sequence_feature_mode", None) or args.sequence_feature_mode

    if use_lstm:
        model = MultiTaskModel(
            num_classes_seg=num_seg_classes,
            num_classes_clf=num_clf_classes,
            sequence_length=sequence_length,
            backbone=backbone,
            lstm_hidden_dim=lstm_hidden_dim,
            lstm_num_layers=lstm_num_layers,
            lstm_clf_weight=lstm_clf_weight,
            lstm_seg_weight=lstm_seg_weight,
            use_lstm=True,
            sequence_feature_mode=sequence_feature_mode,
        )
    else:
        model = ResUNetBaseline(
            num_classes_seg=num_seg_classes,
            num_classes_clf=num_clf_classes,
            backbone=backbone,
        )

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    return model, use_lstm, sequence_length, num_seg_classes, num_clf_classes


def infer_one_volume(
    model,
    volume,
    nifti_path,
    class_names,
    use_lstm,
    sequence_length,
    device,
    intensity_mode="fixed_0_255",
    transpose_xy=False,
):
    if volume.ndim != 3:
        raise ValueError(f"Only 3D NIfTI is supported. Got shape: {volume.shape} for {nifti_path}")

    h, w, num_slices = volume.shape
    preprocessed = [
        preprocess_slice(volume[:, :, i], intensity_mode=intensity_mode, transpose_xy=transpose_xy)
        for i in range(num_slices)
    ]
    seg_masks = np.zeros((h, w, num_slices), dtype=np.uint8)
    csv_rows = []

    with torch.no_grad():
        for i in range(num_slices):
            current = preprocessed[i].unsqueeze(0).to(device)  # [1, 3, 256, 256]

            seq_tensors = []
            for t in range(sequence_length):
                idx = i - (sequence_length - 1 - t)
                if idx < 0:
                    idx = 0
                seq_tensors.append(preprocessed[idx])
            sequence = torch.stack(seq_tensors, dim=0).unsqueeze(0).to(device)  # [1, T, 3, 256, 256]

            outputs = model(current, sequence if use_lstm else sequence)
            clf_logits = outputs["classification"]
            seg_logits = outputs["segmentation"]

            probs = F.softmax(clf_logits, dim=1)[0].detach().cpu().numpy()
            pred_idx = int(np.argmax(probs))
            pred_label = class_names[pred_idx] if pred_idx < len(class_names) else str(pred_idx)

            pred_mask_256 = torch.argmax(seg_logits, dim=1)[0].detach().cpu().numpy().astype(np.uint8)
            if transpose_xy:
                # Input slice was transposed before preprocessing: [h, w] -> [w, h].
                # So we first restore mask to [w, h], then transpose back to [h, w].
                pred_mask_wh = cv2.resize(pred_mask_256, (h, w), interpolation=cv2.INTER_NEAREST)
                pred_mask_orig = pred_mask_wh.T
            else:
                pred_mask_orig = cv2.resize(pred_mask_256, (w, h), interpolation=cv2.INTER_NEAREST)
            seg_masks[:, :, i] = pred_mask_orig

            row = {
                "nifti_file": os.path.basename(nifti_path),
                "slice_index": i,
                "pred_class_index": pred_idx,
                "pred_class_name": pred_label,
            }
            for c, p in enumerate(probs):
                cname = class_names[c] if c < len(class_names) else f"class_{c}"
                row[f"prob_{cname}"] = float(p)
            csv_rows.append(row)

    return seg_masks, csv_rows


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    seg_dir = os.path.join(args.output_dir, "segmentation_nifti")
    os.makedirs(seg_dir, exist_ok=True)
    vis_root_dir = os.path.join(args.output_dir, "segmentation_visualizations")
    os.makedirs(vis_root_dir, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.model_path, map_location=device, weights_only=False)
    model, use_lstm, sequence_length, num_seg_classes, num_clf_classes = build_model_from_checkpoint(ckpt, args, device)

    class_names = [x.strip() for x in args.class_names.split(",") if x.strip()]
    if not class_names:
        class_names = [f"class_{i}" for i in range(num_clf_classes)]
    if len(class_names) != num_clf_classes:
        print(
            f"⚠️ class_names count ({len(class_names)}) != num_clf_classes ({num_clf_classes}). "
            "Using auto class names."
        )
        class_names = [f"class_{i}" for i in range(num_clf_classes)]

    print(f" Device: {device}")
    print(f" use_lstm: {use_lstm}")
    print(f" sequence_length: {sequence_length}")
    print(f" num_seg_classes: {num_seg_classes}")
    print(f" num_clf_classes: {num_clf_classes}")
    print(f" slice_axis: {args.slice_axis}")
    print(f" intensity_mode: {args.intensity_mode}")
    print(f" transpose_xy: {args.transpose_xy}")
    print(f" input_layout: {args.input_layout}")
    if args.input_layout == "whs" and args.transpose_xy:
        print("⚠️  input_layout=whs with transpose_xy=true may double-transpose slices.")

    nifti_files = resolve_nifti_files(args.input_path)
    all_rows = []

    for nifti_path in tqdm(nifti_files, desc="Processing NIfTI files"):
        nii = nib.load(nifti_path)
        data = nii.get_fdata(dtype=np.float32)
        data_3d = reduce_to_3d(data, nifti_path)

        axis = resolve_slice_axis(data_3d, args.slice_axis)
        if axis not in [0, 1, 2]:
            raise ValueError(f"Invalid resolved slice_axis: {axis}")

        # Move selected slice axis to the end so shape is [H, W, S].
        if axis != 2:
            data_for_infer = np.moveaxis(data_3d, axis, 2)
        else:
            data_for_infer = data_3d

        # Layout correction: ensure [H, W, S] for model input
        layout_transposed = False
        if args.input_layout == "whs":
            data_for_infer = np.transpose(data_for_infer, (1, 0, 2))
            layout_transposed = True

        seg_pred, rows = infer_one_volume(
            model=model,
            volume=data_for_infer,
            nifti_path=nifti_path,
            class_names=class_names,
            use_lstm=use_lstm,
            sequence_length=sequence_length,
            device=device,
            intensity_mode=args.intensity_mode,
            transpose_xy=args.transpose_xy,
        )

        stem = get_nifti_stem(nifti_path)
        vis_dir, vis_num_slices = save_slice_visualizations(
            volume_hws=data_for_infer,
            seg_masks_hws=seg_pred,
            vis_root_dir=vis_root_dir,
            nifti_stem=stem,
            num_seg_classes=num_seg_classes,
            intensity_mode=args.intensity_mode,
            overlay_alpha=0.45,
        )

        # Move axis back to original before saving, if needed.
        out_data = seg_pred.astype(np.uint8)
        if layout_transposed:
            out_data = np.transpose(out_data, (1, 0, 2))
        if axis != 2:
            out_data = np.moveaxis(out_data, 2, axis)
        save_img = nib.Nifti1Image(out_data, affine=nii.affine, header=nii.header.copy())

        seg_path = os.path.join(seg_dir, f"{stem}_pred_mask.nii.gz")
        nib.save(save_img, seg_path)

        for r in rows:
            r["seg_mask_path"] = seg_path
            r["seg_vis_dir"] = vis_dir
            slice_idx = int(r.get("slice_index", 0))
            r["seg_vis_path"] = os.path.join(vis_dir, f"slice_{slice_idx:04d}.png")
        all_rows.extend(rows)

        print(f"  ✅ {stem}: saved {vis_num_slices} slice visualizations to {vis_dir}")

    csv_path = os.path.join(args.output_dir, "classification_predictions.csv")
    pd.DataFrame(all_rows).to_csv(csv_path, index=False)

    print(f"✅ Done. Classification CSV: {csv_path}")
    print(f"✅ Done. Segmentation NIfTI directory: {seg_dir}")
    print(f"✅ Done. Segmentation visualization root: {vis_root_dir}")


if __name__ == "__main__":
    main()
