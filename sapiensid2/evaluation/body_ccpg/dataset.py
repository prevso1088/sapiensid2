import pickle

import numpy as np
import torch
from torch.utils.data import Dataset


def _numpy_video_to_pil_frames(arr):
    """arr: T x 3 x H x W (uint8 or float)."""
    from PIL import Image

    if arr.ndim != 4 or arr.shape[1] != 3:
        raise ValueError(f"Expected Tx3xHxW, got {arr.shape}")
    t = arr.shape[0]
    frames = np.transpose(arr, (0, 2, 3, 1))
    out = []
    for i in range(t):
        fr = frames[i]
        if fr.dtype != np.uint8:
            fr = np.clip(fr, 0.0, 1.0)
            if fr.max() <= 1.0:
                fr = (fr * 255.0).astype(np.uint8)
            else:
                fr = np.clip(fr, 0, 255).astype(np.uint8)
        out.append(Image.fromarray(fr, mode="RGB"))
    return out


class CCPGSequenceDataset(Dataset):
    """One PKL sequence per index: load, PIL decode, transform each frame (workers run I/O + CPU aug in parallel)."""

    def __init__(self, manifest, transform, flip_images=False):
        self.manifest = manifest
        self.transform = transform
        self.flip_images = flip_images

    def __len__(self):
        return len(self.manifest)

    def __getitem__(self, idx):
        item = self.manifest[idx]
        with open(item["path"], "rb") as f:
            raw = pickle.load(f)
        arr = raw if isinstance(raw, np.ndarray) else np.asarray(raw)
        frames = _numpy_video_to_pil_frames(arr)
        pixel_list = [self.transform(im) for im in frames]
        pixel_values = torch.stack(pixel_list, dim=0).to(memory_format=torch.contiguous_format).float()
        if self.flip_images:
            pixel_values = torch.flip(pixel_values, dims=[3])
        return {"pixel_values": pixel_values, "index": idx}
