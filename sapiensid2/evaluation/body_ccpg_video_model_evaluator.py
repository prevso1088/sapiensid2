import tempfile
"""CCPG evaluation with temporal SapiensID (sequence embedding, no frame mean). Additive eval type only."""

import os

import numpy as np
import torch

try:
    from .body_ccpg.dataset import CCPGSequenceDataset
    from .body_ccpg.evaluate import evaluate_ccpg
    from .body_ccpg_evaluator import _build_manifest
    from .body_video_model.base_video_model_evaluator import BodyVideoModelSequenceEvaluator
except ImportError:
    from body_ccpg.dataset import CCPGSequenceDataset
    from body_ccpg.evaluate import evaluate_ccpg
    from body_ccpg_evaluator import _build_manifest
    from body_video_model.base_video_model_evaluator import BodyVideoModelSequenceEvaluator


class BodyCCPGVideoModelEvaluator(BodyVideoModelSequenceEvaluator):
    """CCPG PKL sequences; subjects 100–199; sequence embedding from temporal model."""

    def __init__(self, name, data_path, transform, fabric, batch_size, num_workers):
        super().__init__(name, fabric, batch_size, num_workers)
        self.data_path = os.path.abspath(data_path)
        self.transform = transform

        runname = os.getcwd().split("/")[-1]
        if hasattr(self.fabric, "loggers") and len(self.fabric.loggers) > 0 and hasattr(
            self.fabric.loggers[0], "root_dir"
        ):
            runname = runname + "_" + self.fabric.loggers[0].root_dir.split("/")[-1]
        cache_dir = os.path.join(tempfile.gettempdir(), "sapiensid2_eval", runname, "ccpg_video_model")
        os.makedirs(cache_dir, exist_ok=True)
        manifest_path = os.path.join(cache_dir, "ccpg_manifest.pt")

        if self.fabric.local_rank == 0:
            manifest = _build_manifest(self.data_path)
            torch.save(manifest, manifest_path)
        self.fabric.barrier()
        self.manifest = torch.load(manifest_path, map_location="cpu")

    def integrity_check(self, eval_color_space, pipeline_color_space):
        assert eval_color_space == pipeline_color_space

    def _make_sequence_dataloader(self, flip_images: bool):
        manifest = self.manifest
        if len(manifest) == 0:
            raise ValueError(
                f"No *-aligned-rgbs.pkl found under {self.data_path}. "
                "Check data_root and path in the eval config."
            )
        if self.is_debug_run():
            manifest = manifest[:20]
        ds = CCPGSequenceDataset(manifest, self.transform, flip_images=flip_images)
        return self.fabric.setup_dataloader_from_dataset(
            ds,
            is_train=False,
            batch_size=1,
            num_workers=self.num_workers,
            collate_fn=None,
        )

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
