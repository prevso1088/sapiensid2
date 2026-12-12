import os
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def _safe_open_image(image_path: str):
    if not image_path:
        return None
    if not os.path.isfile(image_path):
        return None
    try:
        return Image.open(image_path).convert("RGB")
    except Exception:
        return None


def _to_displayable_rgb(image_data):
    if image_data is None:
        return None

    # Accept torch tensors without requiring torch import.
    if hasattr(image_data, "detach"):
        image_data = image_data.detach().cpu().numpy()

    arr = np.asarray(image_data)
    if arr.ndim == 3 and arr.shape[0] in (1, 3):  # CHW -> HWC
        arr = np.transpose(arr, (1, 2, 0))
    if arr.ndim == 2:  # grayscale -> RGB
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.ndim != 3:
        return None

    arr = arr.astype(np.float32)
    # Per-image normalization makes this robust to different preprocessing.
    arr_min = float(np.min(arr))
    arr_max = float(np.max(arr))
    if arr_max > arr_min:
        arr = (arr - arr_min) / (arr_max - arr_min)
    else:
        arr = np.zeros_like(arr, dtype=np.float32)
    arr = np.clip(arr, 0.0, 1.0)
    return arr


def save_pair_figure(
    left_image_path: str,
    right_image_path: str,
    output_path: str,
    title: str,
    left_caption: str,
    right_caption: str,
    detail_lines: List[str],
):
    left_image = _safe_open_image(left_image_path)
    right_image = _safe_open_image(right_image_path)
    if left_image is None or right_image is None:
        return False

    fig, axes = plt.subplots(1, 2, figsize=(9, 5))
    axes[0].imshow(left_image)
    axes[0].axis("off")
    axes[0].set_title(left_caption, fontsize=10)

    axes[1].imshow(right_image)
    axes[1].axis("off")
    axes[1].set_title(right_caption, fontsize=10)

    details = "\n".join(detail_lines)
    fig.suptitle(title, fontsize=12, y=0.98)
    fig.text(0.5, 0.01, details, ha="center", va="bottom", fontsize=9)
    plt.tight_layout(rect=[0, 0.06, 1, 0.93])

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return True


def save_pair_figure_from_data(
    left_image_data,
    right_image_data,
    output_path: str,
    title: str,
    left_caption: str,
    right_caption: str,
    detail_lines: List[str],
):
    left_image = _to_displayable_rgb(left_image_data)
    right_image = _to_displayable_rgb(right_image_data)
    if left_image is None or right_image is None:
        return False

    fig, axes = plt.subplots(1, 2, figsize=(9, 5))
    axes[0].imshow(left_image)
    axes[0].axis("off")
    axes[0].set_title(left_caption, fontsize=10)

    axes[1].imshow(right_image)
    axes[1].axis("off")
    axes[1].set_title(right_caption, fontsize=10)

    details = "\n".join(detail_lines)
    fig.suptitle(title, fontsize=12, y=0.98)
    fig.text(0.5, 0.01, details, ha="center", va="bottom", fontsize=9)
    plt.tight_layout(rect=[0, 0.06, 1, 0.93])

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return True


def build_error_mining_config(raw_config, default_output_dir: str, default_tag: str) -> Dict:
    cfg = {
        "enabled": False,
        "max_pairs": 100,
        "output_dir": os.path.join(default_output_dir, "error_mining", default_tag),
    }
    if raw_config is None:
        return cfg
    if isinstance(raw_config, dict):
        cfg.update(raw_config)
        return cfg

    # OmegaConf container
    for key in ["enabled", "max_pairs", "output_dir"]:
        if hasattr(raw_config, key):
            cfg[key] = getattr(raw_config, key)
    return cfg


def best_acc_threshold(dist: np.ndarray, actual_issame: np.ndarray):
    thresholds = np.arange(0, 4, 0.001)
    best_threshold = 0.0
    best_acc = -1.0
    for threshold in thresholds:
        predict_issame = dist < threshold
        acc = np.mean(predict_issame == actual_issame)
        if acc > best_acc:
            best_acc = acc
            best_threshold = float(threshold)
    return best_threshold, best_acc
