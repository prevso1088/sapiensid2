"""Temporal fill for missing keypoints (e.g. -1 placeholders)."""

import torch


def interpolate_missing_keypoints_temporal(ldmks: torch.Tensor) -> torch.Tensor:
    """
    Fill missing joints along time using forward-fill then backward-fill per coordinate.

    Args:
        ldmks: (T, K, 2) normalized coordinates. Missing values use -1 (common convention).

    Returns:
        Tensor with the same shape, clamped to [0, 1].
    """
    if ldmks.ndim != 3 or ldmks.shape[-1] != 2:
        raise ValueError(f"Expected ldmks (T, K, 2), got {tuple(ldmks.shape)}")

    out = ldmks.clone()
    t, k, _ = out.shape
    invalid = (out < 0).any(dim=-1)

    for ki in range(k):
        for c in range(2):
            ch = out[:, ki, c].clone()
            bad = invalid[:, ki]
            if bad.all():
                ch[:] = 0.5
                out[:, ki, c] = ch
                continue
            if not bad.any():
                continue

            ch2 = ch.clone()
            last = None
            for i in range(t):
                if not bad[i]:
                    last = ch[i].item()
                    ch2[i] = ch[i]
                elif last is not None:
                    ch2[i] = last
            last = None
            for i in range(t - 1, -1, -1):
                if not bad[i]:
                    last = ch2[i].item()
                elif last is not None:
                    ch2[i] = last
                elif ch2[i] < 0:
                    ch2[i] = 0.5
            out[:, ki, c] = ch2

    still = (out < 0).any(dim=-1)
    if still.any():
        out[still] = 0.5
    return out.clamp(0.0, 1.0)
