import tempfile
"""CCVID evaluation with temporal SapiensID (sequence embedding, no frame mean). Additive eval type only."""

import os
from collections import defaultdict

import numpy as np
import torch
from datasets import Dataset
from torch.utils.data import Dataset as TorchDataset

try:
    from .body_ccvid_vid.evaluate import evaluate
    from .body_video_model.base_video_model_evaluator import BodyVideoModelSequenceEvaluator
except ImportError:
    from body_ccvid_vid.evaluate import evaluate
    from body_video_model.base_video_model_evaluator import BodyVideoModelSequenceEvaluator


def _build_ccvid_track_manifest(hf_ds: Dataset):
    """One entry per track; rows sorted by dataset 'index' column (protocol order within track)."""
    n = len(hf_ds)
    row_indices_field = hf_ds["index"]
    track_ids = hf_ds["track_id"]
    by_track = defaultdict(list)
    for row in range(n):
        by_track[int(track_ids[row])].append(row)
    manifest = []
    for tid in sorted(by_track.keys(), key=lambda t: min(row_indices_field[r] for r in by_track[t])):
        rows = sorted(by_track[tid], key=lambda r: row_indices_field[r])
        r0 = rows[0]
        manifest.append(
            {
                "track_id": tid,
                "row_indices": rows,
                "pid": int(hf_ds[r0]["pid"]),
                "camid": int(hf_ds[r0]["camid"]),
                "clothes_id": int(hf_ds[r0]["clothes_id"]),
                "path": hf_ds[r0]["path"],
            }
        )
    return manifest


class CCVIDTrackSequenceDataset(TorchDataset):
    def __init__(self, hf_ds, manifest, transform, flip_images: bool = False):
        self.hf_ds = hf_ds
        self.manifest = manifest
        self.transform = transform
        self.flip_images = flip_images

    def __len__(self):
        return len(self.manifest)

    def __getitem__(self, i):
        m = self.manifest[i]
        frames = []
        for r in m["row_indices"]:
            ex = self.hf_ds[r]
            im = ex["image"].convert("RGB")
            frames.append(self.transform(im))
        pixel_values = torch.stack(frames, dim=0).to(memory_format=torch.contiguous_format).float()
        if self.flip_images:
            pixel_values = torch.flip(pixel_values, dims=[3])
        return {"pixel_values": pixel_values, "index": i}


class BodyCCVIDVideoModelEvaluator(BodyVideoModelSequenceEvaluator):
    """CCVID video tracks with direct sequence embeddings from the temporal model."""

    def __init__(self, name, data_path, transform, fabric, batch_size, num_workers):
        super().__init__(name, fabric, batch_size, num_workers)
        self.data_path = data_path
        self.transform = transform

        runname = os.getcwd().split("/")[-1]
        if hasattr(self.fabric, "loggers") and len(self.fabric.loggers) > 0 and hasattr(
            self.fabric.loggers[0], "root_dir"
        ):
            runname = runname + "_" + self.fabric.loggers[0].root_dir.split("/")[-1]
        cache_dir = os.path.join(tempfile.gettempdir(), "sapiensid2_eval", runname, "ccvid_vid_video_model")
        os.makedirs(cache_dir, exist_ok=True)
        manifest_path = os.path.join(cache_dir, "track_manifest.pt")

        if self.fabric.local_rank == 0:
            hf_ds = Dataset.load_from_disk(data_path)
            manifest = _build_ccvid_track_manifest(hf_ds)
            torch.save(manifest, manifest_path)
        self.fabric.barrier()
        self.sequence_manifest = torch.load(manifest_path, map_location="cpu")
        self._hf_ds = None
        self.meta = torch.load(os.path.join(data_path, "metadata.pt"))

    def integrity_check(self, eval_color_space, pipeline_color_space):
        assert eval_color_space == pipeline_color_space

    def _get_hf_ds(self):
        if self._hf_ds is None:
            self._hf_ds = Dataset.load_from_disk(self.data_path)
        return self._hf_ds

    def _make_sequence_dataloader(self, flip_images: bool):
        manifest = self.sequence_manifest
        if self.is_debug_run():
            manifest = manifest[:20]
        ds = CCVIDTrackSequenceDataset(self._get_hf_ds(), manifest, self.transform, flip_images=flip_images)
        return self.fabric.setup_dataloader_from_dataset(
            ds,
            is_train=False,
            batch_size=1,
            num_workers=self.num_workers,
            collate_fn=None,
        )

    def compute_metric(self, collection, collection_flip):
        if self.is_debug_run():
            print("Debug run, skipping metric computation")
            ranks = [1, 5, 20]
            return {k: 0.0 for k in ["rank-{}".format(r) for r in ranks]}

        embeddings = collection["features"] + collection_flip["features"]
        embeddings = embeddings / embeddings.norm(dim=1, keepdim=True)
        embeddings = embeddings.cpu().detach()

        idx = collection["index"].cpu().numpy().astype(np.int64)
        manifest = self.sequence_manifest
        pids = []
        camids = []
        clothes_ids = []
        image_paths = []
        for i in idx:
            m = manifest[int(i)]
            pids.append(m["pid"])
            camids.append(m["camid"])
            clothes_ids.append(m["clothes_id"])
            image_paths.append(m["path"])

        pids = torch.tensor(pids, dtype=torch.int64)
        camids = torch.tensor(camids, dtype=torch.int64)
        clothes_ids = torch.tensor(clothes_ids, dtype=torch.int64)

        save_path = os.environ.get("SAVE_TRACK_EMBEDDINGS", "")
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            track_ids = [int(manifest[int(i)]["track_id"]) for i in idx]
            frame_paths = []
            hf_ds = self._get_hf_ds()
            path_col = hf_ds["path"]
            for i in idx:
                rows = manifest[int(i)]["row_indices"]
                frame_paths.append([str(path_col[r]) for r in rows])
            torch.save(
                {
                    "embeddings": embeddings.cpu(),
                    "track_id": track_ids,
                    "pid": pids,
                    "camid": camids,
                    "clothes_id": clothes_ids,
                    "frame_paths": frame_paths,
                },
                save_path,
            )
            print(f"Saved track embeddings to {save_path}")

        return evaluate(
            embeddings=embeddings,
            image_paths=image_paths,
            pids=pids,
            camids=camids,
            clothes_ids=clothes_ids,
            meta=self.meta,
        )
