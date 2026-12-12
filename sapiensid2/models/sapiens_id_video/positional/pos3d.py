import torch


def build_sincos_temporal_pos(num_frames, dim, temperature=10000, dtype=torch.float32):
    if dim % 2 != 0:
        raise ValueError(f"dim must be even for temporal sincos, got {dim}")
    t = torch.arange(num_frames, dtype=dtype).unsqueeze(1)
    omega = torch.arange(dim // 2, dtype=dtype)
    omega = omega / max((dim // 2 - 1), 1)
    omega = 1.0 / (temperature ** omega)
    out = t * omega.unsqueeze(0)
    pos = torch.cat([out.sin(), out.cos()], dim=1)
    return pos


def add_temporal_pos(pos_embs, temporal_pos, mode):
    """
    pos_embs: (B, T, L, C), temporal_pos: (N, C) stored table (often N == temporal_pos_num_frames).

    Always uses the **first T** rows only: ``temporal_pos[:T]`` broadcast to frames, so the
    table may be longer than the current clip (``N > T``) without shape mismatch. Requires
    ``N >= T``; if not, increase ``head.temporal_pos_num_frames`` (e.g. to match
    ``VIDEO_EVAL_MAX_FRAMES``) or shorten the input sequence.
    """
    if mode == "2d_repeat":
        return pos_embs
    if mode != "3d":
        raise ValueError(f"Unknown mode: {mode}")
    if temporal_pos is None:
        raise ValueError("temporal_pos must be provided when mode=3d")
    t = pos_embs.size(1)
    table = temporal_pos.to(device=pos_embs.device, dtype=pos_embs.dtype)
    n = table.size(0)
    if n < t:
        raise ValueError(
            f"temporal_pos has {n} rows but sequence length is {t}. "
            "Use temporal_pos[:T] requires N >= T — increase head.temporal_pos_num_frames "
            "(e.g. match VIDEO_EVAL_MAX_FRAMES) or reduce T."
        )
    te = table[:t]
    return pos_embs + te.view(1, t, 1, -1)
