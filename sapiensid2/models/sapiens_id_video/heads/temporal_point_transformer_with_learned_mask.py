import os
from functools import partial

import pandas as pd
import torch
import torch.nn.functional as F

from ...sapiens_id.heads.point_transformer_with_learned_mask_v2 import (
    PointTransformerHeadWithLearnedMaskV2,
)
from ..positional import add_temporal_pos, build_sincos_temporal_pos


class TemporalPointTransformerHeadWithLearnedMask(PointTransformerHeadWithLearnedMaskV2):
    """
    Same parameters / tensor names as `PointTransformerHeadWithLearnedMaskV2` (image model head),
    with a small temporal pooling stage applied *before* `flatten_feature`.

    This keeps checkpoint compatibility for `net.head.*` while still using multi-frame tensors
    `(B, T, ...)` during video eval/training.
    """

    def __init__(self, head_config):
        # Construct identical weights to the image head.
        super().__init__(head_config)

        self.temporal_window_size = int(getattr(head_config, "temporal_window_size", 3))
        self.temporal_causal = bool(getattr(head_config, "temporal_causal", False))
        self.temporal_stride = int(getattr(head_config, "temporal_stride", 1))
        self.temporal_pool = getattr(head_config, "temporal_pool", "mean")
        self.pos_mode = getattr(head_config, "pos_mode", "2d_repeat")
        self.temporal_pos_type = getattr(head_config, "temporal_pos_type", "learned")
        self.temporal_pos_num_frames = int(getattr(head_config, "temporal_pos_num_frames", 128))

        if self.pos_mode == "3d":
            if self.temporal_pos_type == "learned":
                self.temporal_pos_embed = torch.nn.Parameter(
                    torch.randn(self.temporal_pos_num_frames, self.head_config.emb_dim)
                )
                torch.nn.init.normal_(self.temporal_pos_embed, std=0.02)
            elif self.temporal_pos_type == "sincos":
                self.register_buffer(
                    "temporal_pos_embed",
                    build_sincos_temporal_pos(self.temporal_pos_num_frames, self.head_config.emb_dim),
                    persistent=False,
                )
            else:
                raise ValueError(
                    f"Unknown temporal_pos_type: {self.temporal_pos_type} (expected learned|sincos)"
                )
        else:
            self.temporal_pos_embed = None

    def _window_indices(self, t, t_size):
        r = self.temporal_window_size // 2
        if self.temporal_causal:
            start = max(0, t - self.temporal_window_size + 1)
            end = t + 1
        else:
            start = max(0, t - r)
            end = min(t_size, t + r + 1)
        return list(range(start, end, self.temporal_stride))

    def _temporal_pool_features(self, features_btpc, missing_bt_p):
        # features_btpc: (B, T, P, C), missing_bt_p: (B, T, P)
        if self.temporal_pool == "mean":
            valid = (~missing_bt_p).float().unsqueeze(-1)
            summed = (features_btpc * valid).sum(dim=1)
            denom = valid.sum(dim=1).clamp(min=1.0)
            return summed / denom, missing_bt_p.all(dim=1)
        if self.temporal_pool == "max":
            masked = features_btpc.masked_fill(missing_bt_p.unsqueeze(-1), float("-inf"))
            pooled = masked.max(dim=1).values
            pooled[~torch.isfinite(pooled)] = 0
            return pooled, missing_bt_p.all(dim=1)
        raise ValueError(f"Unknown temporal_pool: {self.temporal_pool}")

    def forward(
        self,
        x,
        x_mask_ids_keep,
        pos_embs,
        keypoint_embs,
        return_intermediate=False,
        ldmks=None,
        record_reader_indices=None,
        *args,
        **kwargs,
    ):
        # Image path: (B, L, C) only. Do not use x.ndim == 4 here: a single-frame video
        # tensor is (B, 1, L, C) and must use the temporal loop below, otherwise
        # keypoint_embs stays (B, 1, C, K) and v2's transpose/unsqueeze/repeat breaks.
        if x.ndim == 3:
            return super().forward(
                x,
                x_mask_ids_keep,
                pos_embs,
                keypoint_embs,
                return_intermediate=return_intermediate,
                ldmks=ldmks,
                record_reader_indices=record_reader_indices,
                *args,
                **kwargs,
            )

        # Video path: (B, T, L, C)
        bsz, t_size, seq_len, emb_dim = x.shape
        _, _, pos_seq_len, pos_emb_dim = pos_embs.shape
        if pos_emb_dim != emb_dim:
            raise RuntimeError(
                f"pos_embs emb_dim {pos_emb_dim} != x emb_dim {emb_dim}: "
                f"x={tuple(x.shape)} pos_embs={tuple(pos_embs.shape)}"
            )
        if pos_seq_len not in (seq_len, seq_len - 1):
            raise RuntimeError(
                f"Unexpected per-frame seq lengths x={seq_len} pos={pos_seq_len} "
                f"(expected pos == x or pos == x-1)"
            )

        if self.pos_mode == "3d":
            # add_temporal_pos uses only temporal_pos_embed[:T] (first T frames); table may be longer than T.
            pos_embs = add_temporal_pos(pos_embs, self.temporal_pos_embed, self.pos_mode)
        elif self.pos_mode != "2d_repeat":
            raise ValueError(f"Unknown pos_mode: {self.pos_mode}")

        per_t_intermediate = []
        for t in range(t_size):
            idxs = self._window_indices(t, t_size)
            x_frames = x[:, idxs]
            pos_w = pos_embs[:, idxs].reshape(bsz, -1, emb_dim)
            lp = pos_w.size(1)
            # Align concat sequence length to `pos_w` for MultiheadDiffAttn (key/src_len == value length).
            # Prefer full per-frame tokens when already equal; else drop one leading token per frame (CLS+patches vs patches);
            # else allow a single global CLS (image head strips it when Lx == Lp + 1).
            x_w_full = x_frames.reshape(bsz, -1, emb_dim)
            x_w_noprefix = x_frames[:, :, 1:, :].reshape(bsz, -1, emb_dim)
            if x_w_full.size(1) == lp:
                x_w = x_w_full
            elif x_w_noprefix.size(1) == lp:
                x_w = x_w_noprefix
            elif x_w_full.size(1) == lp + 1:
                x_w = x_w_full
            else:
                w = len(idxs)
                raise RuntimeError(
                    "Temporal head cannot align windowed `x` to `pos_embs` for attention. "
                    f"window={idxs} (len={w}), x_w_full={tuple(x_w_full.shape)}, "
                    f"x_w_noprefix={tuple(x_w_noprefix.shape)}, pos_w={tuple(pos_w.shape)}. "
                    "Expected per-frame patch counts to match between backbone tokens and pos embeddings."
                )
            kp_w = keypoint_embs[:, t]
            lmk_w = ldmks[:, t] if ldmks is not None else None

            _, inter_t = super().forward(
                x_w,
                x_mask_ids_keep,
                pos_w,
                kp_w,
                return_intermediate=True,
                ldmks=lmk_w,
                record_reader_indices=record_reader_indices,
                *args,
                **kwargs,
            )
            per_t_intermediate.append(inter_t)

        # Pool intermediate `features` (pre-flatten) across time, then reuse the image head's tail.
        features_stack = torch.stack([inter[0] for inter in per_t_intermediate], dim=1)  # (B,T,P,C)
        miss_stack = torch.stack([inter[1] for inter in per_t_intermediate], dim=1)  # (B,T,P)

        features, missing_all = self._temporal_pool_features(features_stack, miss_stack)

        if self.training and record_reader_indices is not None:
            data_selector = F.one_hot(record_reader_indices, self.n_dataset).float()
            mask = torch.matmul(data_selector, self.learned_mask.sigmoid())
        else:
            assert not self.training, "Only support inference time mask for non-training"
            if self.dataset_name == "avg":
                mask = self.learned_mask.sigmoid().mean(0).unsqueeze(0).repeat(bsz, 1)
            else:
                mask_idx = self.data_name_to_idx(self.dataset_name)
                mask = self.learned_mask.sigmoid()[mask_idx].unsqueeze(0).repeat(bsz, 1)
        features = features * mask.unsqueeze(2)

        out = self.flatten_feature(features.flatten(1, 2))

        if return_intermediate:
            return out, (features, missing_all)
        return out

    def save_mask(self, mask, output_dir, dataset_name, epoch, step):
        df = pd.DataFrame(
            mask,
            index=[f"part_{i}" for i in range(mask.shape[0])],
            columns=[f"epoch{epoch}_step{step}"],
        )
        save_path = os.path.join(output_dir, "head_mask_result", f"mask_{dataset_name}.csv")
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        if os.path.exists(save_path):
            prev = pd.read_csv(save_path, index_col=0)
            if f"epoch{epoch}_step{step}" not in prev.columns:
                df = pd.concat([prev, df], axis=1)
                df.to_csv(save_path)
        else:
            df.to_csv(save_path)
