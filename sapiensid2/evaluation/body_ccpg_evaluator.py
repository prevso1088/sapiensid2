import tempfile
import glob
import os
import pickle

import numpy as np
import torch
from tqdm import tqdm

try:
    from .base_evaluator import BaseEvaluator
    from .body_ccpg.dataset import CCPGSequenceDataset, _numpy_video_to_pil_frames
    from .body_ccpg.evaluate import evaluate_ccpg
except ImportError:
    from base_evaluator import BaseEvaluator
    from body_ccpg.dataset import CCPGSequenceDataset, _numpy_video_to_pil_frames
    from body_ccpg.evaluate import evaluate_ccpg


def _subject_in_ccpg_test_split(subject_str):
    """CCPG test split: IDs 100–199 (training uses 000–099). Folder names are zero-padded, e.g. 100, 199."""
    try:
        sid = int(str(subject_str), 10)
    except ValueError:
        return False
    return 100 <= sid <= 199


def _build_manifest(data_root):
    pattern = os.path.join(os.path.abspath(data_root), "**", "*-aligned-rgbs.pkl")
    paths = sorted(glob.glob(pattern, recursive=True))
    manifest = []
    for p in paths:
        rel = os.path.relpath(p, os.path.abspath(data_root))
        parts = rel.split(os.sep)
        if len(parts) < 4:
            continue
        subject = parts[0]
        if not _subject_in_ccpg_test_split(subject):
            continue
        seq_type = parts[1]
        view = parts[2]
        manifest.append(
            {
                "path": p,
                "label": subject,
                "seq_type": seq_type,
                "view": view,
            }
        )
    return manifest


class BodyCCPGEvaluator(BaseEvaluator):
    """CCPG test eval: subjects 100–199 only; one embedding per *-aligned-rgbs.pkl (Tx3xHxW). Retrieval: cosine distance on L2-normalized embeddings (same as other body datasets)."""

    def __init__(
        self,
        name,
        data_path,
        transform,
        fabric,
        batch_size,
        num_workers,
    ):
        super().__init__(name, fabric, batch_size)
        self.name = name
        self.data_path = os.path.abspath(data_path)
        self.transform = transform
        self.num_workers = num_workers

        runname = os.getcwd().split("/")[-1]
        if hasattr(self.fabric, "loggers") and len(self.fabric.loggers) > 0 and hasattr(
            self.fabric.loggers[0], "root_dir"
        ):
            runname = runname + "_" + self.fabric.loggers[0].root_dir.split("/")[-1]
        cache_dir = os.path.join(tempfile.gettempdir(), "sapiensid2_eval", runname, "ccpg_eval")
        os.makedirs(cache_dir, exist_ok=True)
        manifest_path = os.path.join(cache_dir, "ccpg_manifest.pt")

        if self.fabric.local_rank == 0:
            manifest = _build_manifest(self.data_path)
            torch.save(manifest, manifest_path)
        self.fabric.barrier()
        self.manifest = torch.load(manifest_path, map_location="cpu")
        self._manifest_path = manifest_path

    def integrity_check(self, eval_color_space, pipeline_color_space):
        assert eval_color_space == pipeline_color_space

    def _forward_sequence(self, pipeline, pixel_values):
        """pixel_values: (T, C, H, W) on CPU or device; chunk size is self.batch_size (frames per forward)."""
        device = self.fabric.device
        t = pixel_values.shape[0]
        feats = []
        for start in range(0, t, self.batch_size):
            chunk = pixel_values[start : start + self.batch_size].to(
                device, non_blocking=True
            ).float()
            feats.append(pipeline(chunk).cpu().detach())
        feat = torch.cat(feats, dim=0).mean(dim=0, keepdim=True)
        return feat

    @torch.no_grad()
    def _probe_feat_dim(self, pipeline, flip_images):
        item = self.manifest[0]
        with open(item["path"], "rb") as f:
            raw = pickle.load(f)
        arr = raw if isinstance(raw, np.ndarray) else np.asarray(raw)
        frames = _numpy_video_to_pil_frames(arr)
        t = self.transform(frames[0]).unsqueeze(0).float()
        if flip_images:
            t = torch.flip(t, dims=[3])
        t = t.to(self.fabric.device)
        return int(pipeline(t).shape[1])

    @torch.no_grad()
    def evaluate(self, pipeline, epoch=0, step=0, n_images_seen=0):
        pipeline.eval()
        collection = self.extract(pipeline, flip_images=False)
        collection_flip = self.extract(pipeline, flip_images=True)
        if self.fabric.local_rank == 0:
            result = self.compute_metric(collection, collection_flip)
            self.log(result, epoch, step, n_images_seen)
        else:
            result = {}
        return result

    def extract(self, pipeline, flip_images=False):
        manifest = self.manifest
        n = len(manifest)
        if n == 0:
            raise ValueError(
                f"No *-aligned-rgbs.pkl found under {self.data_path}. "
                "Check data_root and path in the eval config."
            )
        if self.is_debug_run():
            manifest = manifest[:20]

        dataset = CCPGSequenceDataset(manifest, self.transform, flip_images=flip_images)
        dataloader = self.fabric.setup_dataloader_from_dataset(
            dataset,
            is_train=False,
            batch_size=1,
            num_workers=self.num_workers,
            collate_fn=None,
        )

        all_features = []
        all_index = []
        feat_dim = None

        if len(dataloader) == 0:
            feat_dim = self._probe_feat_dim(pipeline, flip_images)
        else:
            for batch in tqdm(
                dataloader,
                total=len(dataloader),
                desc="CCPG extract",
                disable=self.fabric.local_rank != 0,
            ):
                pixel_values = batch["pixel_values"].squeeze(0)
                idx_t = batch["index"]
                idx = int(idx_t.flatten()[0].item())
                feat = self._forward_sequence(pipeline, pixel_values)
                if feat_dim is None:
                    feat_dim = int(feat.shape[1])
                all_features.append(feat.cpu().detach())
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

    def compute_metric(self, collection, collection_flip):
        if self.is_debug_run():
            return {"debug_skip": 0.0}

        emb = collection["features"] + collection_flip["features"]
        emb = emb / emb.norm(dim=1, keepdim=True)
        emb = emb.cpu().numpy()
        idx = collection["index"].cpu().numpy().astype(np.int64)
        manifest = self.manifest
        labels = np.array([manifest[i]["label"] for i in idx])
        seq_types = np.array([manifest[i]["seq_type"] for i in idx])
        views = np.array([manifest[i]["view"] for i in idx])

        return evaluate_ccpg(emb, labels, seq_types, views, dataset="CCPG")
