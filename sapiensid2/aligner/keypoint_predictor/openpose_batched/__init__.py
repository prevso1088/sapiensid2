# Openpose
# Original from CMU https://github.com/CMU-Perceptual-Computing-Lab/openpose
# 2nd Edited by https://github.com/Hzzone/pytorch-openpose
# 3rd Edited by ControlNet
# 4th Edited by ControlNet (added face and correct hands)
# 5th Edited by ControlNet (Improved JSON serialization/deserialization, and lots of bug fixs)
# This preprocessor is licensed by CMU for non-commercial use only.
# Code via https://github.com/huggingface/controlnet_aux (Apache License 2.0); the OpenPose model is under the
# CMU OpenPose licence (non-commercial research only). See THIRD_PARTY_NOTICES.md. Modified: batched inference.
from .open_pose.body import Body
from .open_pose import PoseResult, BodyResult, Keypoint
from .open_pose.img_utils import HWC3, resize_image
import time
import numpy as np
import torch
from .result_formater import format_body_result, make_pose_result, select_best_pose
from .batch_helper import body_call_batch
import torch.nn as nn

def infer_batch(unnorm_images_rgb, body_model):
    '''
    unnorm_images_rgb: tensor[B, 3, H, W] in range [0.0, 1.0]
    body_model: nn.Module
    '''
    if unnorm_images_rgb.shape[2] == unnorm_images_rgb.shape[3]:
        input_images = torch.nn.functional.interpolate(unnorm_images_rgb, 
                                                    size=(512, 512), 
                                                    mode='bilinear', 
                                                    align_corners=False)
    else:
        # it doesn't need to be squared. but not tested yet. 
        # to make it work, just keep aspect ratio and resize to max(H, W) = 512
        raise NotImplementedError("Only support square image")

    input_images_bgr = input_images.flip(1)
    candidates, subsets = body_call_batch(body_model, input_images_bgr)
    all_results = []
    for candidate, subset in zip(candidates, subsets):
        bodies = format_body_result(candidate, subset)
        results = make_pose_result(bodies, input_images_bgr.shape[-2:], include_hand=False, include_face=False)
        best_pose = select_best_pose(results)
        all_results.append(best_pose)

    return all_results

class OpenPoseDetectorBatched(nn.Module):
    def __init__(self, body_model_path):
        # body_model_path: body_pose_model.pth (e.g. from the Hugging Face repo lllyasviel/Annotators)
        super().__init__()
        self.body_model = Body(body_model_path).model
        self.body_model.eval()

    def forward(self, unnorm_images_rgb):
        return infer_batch(unnorm_images_rgb, self.body_model)
    
    def kp_to_np(self, kp):
        return np.array([kp.x, kp.y])

    def keypoints_to_np(self, keypoints):
        return np.array([self.kp_to_np(kp) if kp is not None else np.array([-1,-1]) for kp in keypoints])

    def pose_results_to_keypoints_np(self, pose_results):
        return np.array([self.keypoints_to_np(pose_result.body.keypoints) for pose_result in pose_results])

