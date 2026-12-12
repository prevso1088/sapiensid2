from datasets import Dataset
import torch
from functools import partial
from .base_evaluator import BaseEvaluator
from .verifications.verification import evaluate
from .error_analysis import (
    best_acc_threshold,
    build_error_mining_config,
    save_pair_figure,
    save_pair_figure_from_data,
)
import sklearn
from tqdm import tqdm
import numpy as np
import os

def preprocess_transform(examples, image_transforms):
    images = [image.convert("RGB") for image in examples['image']]
    images = [image_transforms(image) for image in images]
    examples["pixel_values"] = images
    return examples


def collate_fn(examples):
    pixel_values = torch.stack([example["pixel_values"] for example in examples])
    pixel_values = pixel_values.to(memory_format=torch.contiguous_format).float()

    indexes = torch.tensor([example["index"] for example in examples], dtype=torch.int)
    is_sames = torch.tensor([example["is_same"] for example in examples], dtype=torch.bool)
    image_paths = [example.get("path", "") for example in examples]

    return {
        "pixel_values": pixel_values,
        "index": indexes,
        "is_same": is_sames,
        "image_paths": image_paths,
    }


class VerificationEvaluator(BaseEvaluator):
    def __init__(self, name, data_path, transform, fabric, batch_size, num_workers, error_mining_config=None):
        super().__init__(name, fabric, batch_size)
        self.name = name
        self.data_path = data_path
        dataset = Dataset.load_from_disk(data_path)
        preprocess = partial(preprocess_transform, image_transforms=transform)
        dataset = dataset.with_transform(preprocess)
        self.dataloader = fabric.setup_dataloader_from_dataset(dataset,
                                                               is_train=False,
                                                               batch_size=batch_size,
                                                               num_workers=num_workers,
                                                               collate_fn=collate_fn)
        default_output_dir = fabric.loggers[0].root_dir if hasattr(fabric, "loggers") and fabric.loggers else os.getcwd()
        self.error_mining_config = build_error_mining_config(error_mining_config, default_output_dir, f"{name}_verification")


    def integrity_check(self, eval_color_space, pipeline_color_space):
        assert eval_color_space == pipeline_color_space


    @torch.no_grad()
    def evaluate(self, pipeline, epoch=0, step=0, n_images_seen=0):
        pipeline.eval()
        collection = self.extract(pipeline)
        collection_flip = self.extract(pipeline, flip_images=True)
        if self.fabric.local_rank == 0:
            result = self.compute_metric(collection, collection_flip)
            self.log(result, epoch, step, n_images_seen)
        else:
            result = {}
        return result


    def extract(self, pipeline, flip_images=False):
        all_features = []
        all_is_sames = []
        all_index = []
        all_image_paths = []
        all_images = []
        for batch_idx, batch in tqdm(enumerate(self.dataloader), total=len(self.dataloader),
                                     desc=f'Verification {self.name}',
                                     disable=self.fabric.local_rank != 0):
            batch = self.complete_batch(batch)  # needed for last batch to be gather compatible

            if self.is_debug_run():
                if batch_idx > 10:
                    break

            images = batch['pixel_values']
            is_sames = batch['is_same']
            index = batch['index']
            image_paths = batch["image_paths"]

            if flip_images:
                images = torch.flip(images, dims=[3])
            features = pipeline(images)
            all_features.append(features.cpu().detach())
            all_is_sames.append(is_sames.cpu().detach())
            all_index.append(index.cpu().detach())
            all_image_paths.extend(image_paths)
            # Keep image tensors only for non-flipped pass when mining is enabled.
            if self.error_mining_config.get("enabled", False) and not flip_images:
                all_images.append(images.cpu().detach())

        # aggregate across all gpus
        per_gpu_collection = {
            "index": torch.cat(all_index, dim=0),
            "is_same": torch.cat(all_is_sames, dim=0),
            "features": torch.cat(all_features, dim=0),
            "image_paths": all_image_paths,
        }
        if self.error_mining_config.get("enabled", False) and not flip_images and all_images:
            per_gpu_collection["images"] = torch.cat(all_images, dim=0)

        # cpu based gathering just in case we have a lot of data
        collection = self.gather_collection(method='cpu', per_gpu_collection=per_gpu_collection)
        return collection


    def compute_metric(self, collection, collection_flip):
        if self.is_debug_run():
            print('Debug run, skipping metric computation')
            return {'acc': 0, 'std': 0}

        embeddings = (collection['features'] + collection_flip['features']).numpy()
        embeddings = sklearn.preprocessing.normalize(embeddings)
        issame_list = collection['is_same'].numpy()[::2]
        _, _, accuracy, val, val_std, far = evaluate(embeddings, issame_list, nrof_folds=10)
        accuracy = accuracy * 100
        acc, std = np.mean(accuracy), np.std(accuracy)
        result = {'acc': acc, 'std': std}
        self._save_false_positive_pairs(collection, collection_flip)
        return result

    def _save_false_positive_pairs(self, collection, collection_flip):
        cfg = self.error_mining_config
        if not cfg.get("enabled", False):
            return

        image_paths = collection.get("image_paths", [])
        images = collection.get("images", None)
        num_image_paths = len(image_paths) if image_paths is not None else 0
        first_path = str(image_paths[0]) if num_image_paths > 0 else ""
        has_valid_paths = not (num_image_paths == 0 or first_path == "")
        has_images = images is not None and len(images) > 0
        if not has_valid_paths and not has_images:
            print(f"[{self.name}] Error mining skipped: image and paths are unavailable in dataset.")
            return

        embeddings = (collection['features'] + collection_flip['features']).numpy()
        embeddings = sklearn.preprocessing.normalize(embeddings)
        embeddings1 = embeddings[0::2]
        embeddings2 = embeddings[1::2]
        actual_issame = collection['is_same'].numpy()[::2].astype(bool)

        dist = np.sum(np.square(embeddings1 - embeddings2), axis=1)
        threshold, best_acc = best_acc_threshold(dist, actual_issame)
        predicted_issame = dist < threshold
        false_positive_indices = np.where(np.logical_and(predicted_issame, np.logical_not(actual_issame)))[0]

        if false_positive_indices.size == 0:
            print(f"[{self.name}] Error mining: no false positives found.")
            return

        ranked = false_positive_indices[np.argsort(dist[false_positive_indices])]
        max_pairs = int(cfg.get("max_pairs", 100))
        ranked = ranked[:max_pairs]

        output_dir = cfg.get("output_dir")
        os.makedirs(output_dir, exist_ok=True)
        for rank, pair_idx in enumerate(ranked):
            left_idx = pair_idx * 2
            right_idx = left_idx + 1
            left_path = str(image_paths[left_idx]) if has_valid_paths else ""
            right_path = str(image_paths[right_idx]) if has_valid_paths else ""
            out_path = os.path.join(
                output_dir,
                f"fp_{rank:04d}_pair_{pair_idx:06d}_dist_{dist[pair_idx]:.4f}.png",
            )
            detail_lines = [
                f"pair_index={pair_idx}",
                f"distance={dist[pair_idx]:.4f}, threshold={threshold:.4f}, best_acc={best_acc * 100:.2f}%",
                f"actual_is_same={bool(actual_issame[pair_idx])}, predicted_is_same={bool(predicted_issame[pair_idx])}",
                f"left_path={left_path}",
                f"right_path={right_path}",
            ]
            if has_valid_paths:
                save_pair_figure(
                    left_image_path=left_path,
                    right_image_path=right_path,
                    output_path=out_path,
                    title=f"{self.name} verification false positive",
                    left_caption="Left (pair image A)",
                    right_caption="Right (pair image B)",
                    detail_lines=detail_lines,
                )
            else:
                save_pair_figure_from_data(
                    left_image_data=images[left_idx],
                    right_image_data=images[right_idx],
                    output_path=out_path,
                    title=f"{self.name} verification false positive",
                    left_caption="Left (pair image A)",
                    right_caption="Right (pair image B)",
                    detail_lines=detail_lines,
                )

        print(f"[{self.name}] Error mining: saved {len(ranked)} false-positive verification pairs to {output_dir}")

