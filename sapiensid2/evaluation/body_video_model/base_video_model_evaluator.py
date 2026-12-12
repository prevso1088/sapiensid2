"""
Base evaluator: sequence-level embeddings from SapiensVideoModel (temporal head), with aligner keypoints.
Additive-only: does not replace frame-mean or image evaluators.
"""

from abc import ABC, abstractmethod
import os

import torch
from tqdm import tqdm

try:
    from ..base_evaluator import BaseEvaluator
    from .keypoint_time_interpolate import interpolate_missing_keypoints_temporal
except ImportError:
    from base_evaluator import BaseEvaluator
    from keypoint_time_interpolate import interpolate_missing_keypoints_temporal


def _call_aligner(aligner, frames_bchw: torch.Tensor):
    """Support KeypointPredictor-style (kps, fg) and legacy 6-tuple face aligners."""
    frames_bchw = frames_bchw.to(aligner.device)
    try:
        out = aligner(frames_bchw, padding_ratio_override=None)
    except TypeError:
        out = aligner(frames_bchw)
    if isinstance(out, tuple) and len(out) == 2:
        kps, fg = out
        return kps, fg
    if isinstance(out, tuple) and len(out) == 6:
        _a, orig_pred_ldmks, _b, _c, _d, _e = out
        return orig_pred_ldmks, None
    raise TypeError(f"Unexpected aligner output: {type(out)} len={len(out) if isinstance(out, tuple) else 'n/a'}")


class BodyVideoModelSequenceEvaluator(BaseEvaluator, ABC):
    """Shared sequence extraction for temporal video models (DataLoader batch_size=1, T variable)."""

    aligner_chunk_size: int = 16

    def __init__(self, name, fabric, batch_size, num_workers):
        super().__init__(name, fabric, batch_size)
        self.num_workers = num_workers
        # Global OOM guard for all temporal video-model evaluators (CCVID/CCPG).
        self.global_max_video_frames = int(os.environ.get("VIDEO_EVAL_MAX_FRAMES", "0"))

    @abstractmethod
    def _make_sequence_dataloader(self, flip_images: bool):
        """Return a DataLoader yielding batches with 'pixel_values' and 'index' (sequence id)."""
        raise NotImplementedError

    def _parse_batch(self, batch):
        pv = batch["pixel_values"]
        if pv.ndim == 5:
            pv = pv.squeeze(0)
        idx = int(batch["index"].flatten()[0].item())
        return pv, idx

    def _limit_sequence_frames(self, pixel_values_tc_hw: torch.Tensor) -> torch.Tensor:
        """Subclass hook for optional per-dataset frame limiting (default: no-op)."""
        max_frames = self.global_max_video_frames
        t = int(pixel_values_tc_hw.shape[0])
        if max_frames <= 0 or t <= max_frames:
            return pixel_values_tc_hw
        idx = torch.linspace(
            0,
            t - 1,
            steps=max_frames,
            dtype=torch.float32,
            device=pixel_values_tc_hw.device,
        )
        idx = idx.round().to(dtype=torch.long)
        return pixel_values_tc_hw.index_select(dim=0, index=idx)

    @torch.no_grad()
    def _probe_feat_dim(self, pipeline, flip_images: bool):
        dl = self._make_sequence_dataloader(flip_images=flip_images)
        batch = next(iter(dl))
        pv, _ = self._parse_batch(batch)
        if pv.shape[0] > 1:
            pv = pv[:1]
        feat = self._forward_video_sequence(pipeline, pv, flip_images)
        return int(feat.shape[-1])

    @torch.no_grad()
    def _forward_video_sequence(self, pipeline, pixel_values_tc_hw: torch.Tensor, flip_images: bool) -> torch.Tensor:
        """
        Args:
            pixel_values_tc_hw: (T, C, H, W) CPU tensor (already transformed).
        Returns:
            (1, D) feature tensor on CPU.
        """
        device = self.fabric.device
        x = self._limit_sequence_frames(pixel_values_tc_hw)
        if x.ndim != 4 or x.shape[0] < 1:
            raise ValueError(f"Expected non-empty (T,C,H,W) sequence, got {tuple(x.shape)}")
        if flip_images:
            x = torch.flip(x, dims=[3])
        x = x.to(device, non_blocking=True).float()

        aligner = getattr(pipeline, "aligner", None)
        model = pipeline.model
        if aligner is None:
            raise RuntimeError(
                "Video-model sequence eval requires a pipeline with an aligner "
                "(e.g. infer_aligner_keypoint_model_local_patch_pipeline) to estimate per-frame keypoints."
            )

        t = x.shape[0]
        ldmk_parts = []
        fg_parts = []
        chunk = self.aligner_chunk_size
        for s in range(0, t, chunk):
            xc = x[s : s + chunk]
            kps, fg = _call_aligner(aligner, xc)
            ldmk_parts.append(kps.float().cpu())
            if fg is not None:
                fg_parts.append(fg.cpu())

        ldmks = torch.cat(ldmk_parts, dim=0)
        if ldmks.ndim != 3:
            raise ValueError(f"Expected aligner keypoints (T, K, 2), got {tuple(ldmks.shape)}")
        ldmks = interpolate_missing_keypoints_temporal(ldmks).to(device)

        foreground_masks = None
        if fg_parts:
            fg = torch.cat(fg_parts, dim=0).to(device)
            if fg.ndim == 3:
                foreground_masks = fg.unsqueeze(0)
            elif fg.ndim == 4:
                foreground_masks = fg
            else:
                raise ValueError(f"Unexpected foreground mask shape {tuple(fg.shape)}")

        video = x.unsqueeze(0)
        ldmks_b = ldmks.unsqueeze(0)
        if foreground_masks is not None:
            out = model(video, ldmks=ldmks_b, foreground_masks=foreground_masks)
        else:
            out = model(video, ldmks=ldmks_b)

        if isinstance(out, tuple):
            out = out[0]
        if out.ndim == 1:
            out = out.unsqueeze(0)
        return out.cpu().detach()

    @torch.no_grad()
    def extract(self, pipeline, flip_images: bool = False):
        dataloader = self._make_sequence_dataloader(flip_images=flip_images)

        all_features = []
        all_index = []
        feat_dim = None

        if len(dataloader) == 0:
            feat_dim = self._probe_feat_dim(pipeline, flip_images)
        else:
            for batch in tqdm(
                dataloader,
                total=len(dataloader),
                desc=f"{self.name} video-model extract",
                disable=self.fabric.local_rank != 0,
            ):
                pv, idx = self._parse_batch(batch)
                feat = self._forward_video_sequence(pipeline, pv, flip_images)
                if feat_dim is None:
                    feat_dim = int(feat.shape[1])
                all_features.append(feat)
                all_index.append(torch.tensor([idx], dtype=torch.long))

        if len(all_features) == 0:
            assert feat_dim is not None
            per_gpu_collection = {
                "index": torch.zeros(0, dtype=torch.long),
                "features": torch.zeros(0, feat_dim),
            }
        else:
            per_gpu_collection = {
                "index": torch.cat(all_index, dim=0),
                "features": torch.cat(all_features, dim=0),
            }

        collection = self.gather_collection(method="cpu", per_gpu_collection=per_gpu_collection)
        return collection

    def evaluate_from_shards(self, shard_dirs, num_ranks):
        collection = self.merge_shards(shard_dirs, 1, num_ranks)
        collection_flip = self.merge_shards(shard_dirs, 2, num_ranks)
        result = self.compute_metric(collection, collection_flip)
        self.log(result, 0, 0, 0)
        return result

    @torch.no_grad()
    def evaluate(self, pipeline, epoch=0, step=0, n_images_seen=0):
        pipeline.eval()
        collection = self.extract(pipeline, flip_images=False)
        collection_flip = self.extract(pipeline, flip_images=True)
        if getattr(self.fabric, 'only_ranks', None) is not None:
            return {}  # shard run: outputs saved, metrics come from eval.py --merge_shards
        if self.fabric.local_rank == 0:
            result = self.compute_metric(collection, collection_flip)
            self.log(result, epoch, step, n_images_seen)
        else:
            result = {}
        return result
