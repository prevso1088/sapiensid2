"""Inference pipelines: image -> 4096-d embedding, video track -> 4096-d embedding.

`ImagePipeline` is the evaluation path used for all image benchmarks in the paper
(`infer_aligner_model_patchaug_pipeline` in the original code base). `VideoPipeline` feeds a whole
track to the K-SAH temporal head (CCVID / CCPG in the paper).
"""
import torch
from transformers.modeling_outputs import ModelOutput

from .data.patch_augmenter import PatchAugmenterEval
from .evaluation.body_video_model.keypoint_time_interpolate import interpolate_missing_keypoints_temporal


class ImagePipeline:

    def __init__(self, model, aligner, mask_name='webbody'):
        self.model = model
        self.aligner = aligner
        self.eval_augmenter = PatchAugmenterEval(model.config.eval_augmenter)
        self.color_space = model.config.color_space
        self._theta_cache = {}
        self.set_mask(mask_name)
        self.eval()

    def set_mask(self, mask_name):
        """Select the row of the head's learned part mask (the paper uses 'webbody' for every benchmark)."""
        self.model.net.head.set_dataset_name(mask_name)

    def integrity_check(self, dataset_color_space):
        assert dataset_color_space == self.model.config.color_space

    def make_test_transform(self):
        return self.model.make_test_transform()

    def create_dense_crop_theta(self, input_tensors):
        input_shape = tuple(input_tensors[0].shape)
        if input_shape in self._theta_cache:
            thetas = self._theta_cache[input_shape]
        else:
            aug_result = self.eval_augmenter.augment_gpu(input_tensors[0:1])
            thetas = aug_result['thetas']
            self._theta_cache[input_shape] = thetas
        return thetas

    @torch.no_grad()
    def __call__(self, batch):
        """batch: (B, 3, 384, 384) tensor from `make_test_transform()`. Returns (B, 4096) un-normalized features."""
        input_tensor = batch.to(self.device)
        ref_thetas = self.create_dense_crop_theta(input_tensor).to(self.device)
        out_height, out_width = self.eval_augmenter._patch_size
        inner_bs = 16
        input_tensor_splits = input_tensor.split(inner_bs)
        feats = []
        for _input_tensor in input_tensor_splits:
            repeated_inputs = _input_tensor.unsqueeze(1).repeat(1, len(ref_thetas), 1, 1, 1)
            repeated_thetas = ref_thetas.unsqueeze(0).repeat(len(_input_tensor), 1, 1, 1)
            _inputs = repeated_inputs.view(-1, *repeated_inputs.shape[2:])
            _thetas = repeated_thetas.view(-1, *repeated_thetas.shape[2:])
            patches = self.eval_augmenter.grid_sample_from_theta(_inputs, _thetas, out_height, out_width)

            keypoints, foreground_masks = self.aligner(patches)

            patch_feat = self.get_feature(self.model(patches, foreground_masks=foreground_masks, ldmks=keypoints))
            patch_feat = patch_feat.view(len(_input_tensor), len(ref_thetas), -1)
            feat = patch_feat.mean(1)
            feats.append(feat)
        feats = torch.cat(feats, dim=0)
        return feats

    def get_feature(self, output):
        if isinstance(output, ModelOutput):
            return output['pooler_output']
        return output

    @property
    def device(self):
        return next(self.model.parameters()).device

    def eval(self):
        self.model.eval()
        if self.aligner:
            self.aligner.eval()


class VideoPipeline:
    """Track embedding with the K-SAH temporal head. Exposes `.model` and `.aligner` for the video evaluators."""

    aligner_chunk_size = 16

    def __init__(self, model, aligner, mask_name='webbody'):
        self.model = model
        self.aligner = aligner
        self.color_space = model.config.color_space
        self.set_mask(mask_name)
        self.eval()

    def set_mask(self, mask_name):
        self.model.net.head.set_dataset_name(mask_name)

    def integrity_check(self, dataset_color_space):
        assert dataset_color_space == self.model.config.color_space

    def make_test_transform(self):
        return self.model.make_test_transform()

    @property
    def device(self):
        return next(self.model.parameters()).device

    @torch.no_grad()
    def __call__(self, frames):
        """frames: (T, 3, 384, 384) tensor of one track from `make_test_transform()`. Returns (1, 4096)."""
        x = frames.to(self.device).float()
        ldmk_parts, fg_parts = [], []
        for s in range(0, x.shape[0], self.aligner_chunk_size):
            kps, fg = self.aligner(x[s:s + self.aligner_chunk_size])
            ldmk_parts.append(kps.float().cpu())
            fg_parts.append(fg.cpu())
        ldmks = interpolate_missing_keypoints_temporal(torch.cat(ldmk_parts, dim=0)).to(self.device)
        foreground_masks = torch.cat(fg_parts, dim=0).to(self.device).unsqueeze(0)
        out = self.model(x.unsqueeze(0), ldmks=ldmks.unsqueeze(0), foreground_masks=foreground_masks)
        if isinstance(out, tuple):
            out = out[0]
        return out

    def eval(self):
        self.model.eval()
        if self.aligner:
            self.aligner.eval()


def build_pipeline(model, aligner, mask_name='webbody'):
    if model.config.name == 'mrm_video':
        return VideoPipeline(model, aligner, mask_name)
    return ImagePipeline(model, aligner, mask_name)
