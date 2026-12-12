"""Count FLOPs (and, on a GPU, measure latency) of SapiensID 2.0 for one image / one track.

FLOPs are counted with torch.utils.flop_counter.FlopCounterMode on the real forward pass (aligner keypoints,
dynamic patching, KP-RPE, backbone, SAH head). Reported as GFLOPs = 1e9 FLOPs where one multiply-add = 2 FLOPs
(FlopCounterMode convention). The number of tokens depends on the image (foreground-dependent dynamic
patching), so we report mean / min / max over the given images.

Not counted by FlopCounterMode: element-wise ops, normalisation, softmax, gather / grid_sample, and the
non-network parts of OpenPose (peak finding, part association, which run on CPU/numpy).

    python tools/measure_flops_latency.py --images 'samples/*.jpg' --weights_dir weights
    python tools/measure_flops_latency.py --images 'samples/*.jpg' --weights_dir weights --latency --device cuda
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sapiensid2 import build_aligner, build_model, build_pipeline, load_config, load_weights  # noqa: E402
from sapiensid2.config import repo_path  # noqa: E402


def count_flops(fn):
    with FlopCounterMode(display=False) as counter:
        fn()
    return counter.get_total_flops(), {str(k): v for k, v in counter.get_flop_counts().get('Global', {}).items()}


def stats(values):
    v = np.array(values, dtype=np.float64) / 1e9
    return {'mean': round(float(v.mean()), 3), 'min': round(float(v.min()), 3), 'max': round(float(v.max()), 3)}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--images', required=True, help="glob of person images, e.g. 'samples/*.jpg'")
    parser.add_argument('--weights_dir', default=repo_path('weights'))
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--window', type=int, default=3, help='temporal window T for the K-SAH measurement')
    parser.add_argument('--latency', action='store_true', help='also time the forward pass (meaningful on GPU only)')
    parser.add_argument('--fp16', action='store_true', help='latency in fp16 autocast')
    parser.add_argument('--out', default='')
    args = parser.parse_args()
    torch.manual_seed(0)

    paths = sorted(glob.glob(args.images))
    assert paths, f'no images match {args.images}'
    aligner_cfg = load_config(repo_path('configs', 'aligner', 'keypoint_detector_v1.yaml'), weights_dir=args.weights_dir)
    weights = os.path.join(args.weights_dir, 'sapiensid2.safetensors')

    mc = load_config(repo_path('configs', 'model', 'sapiensid2.yaml'))
    model = build_model(mc)
    load_weights(model, weights)
    model.to(args.device)
    aligner = build_aligner(aligner_cfg, mc).to(args.device)
    aligner.cache = None  # no keypoint caching while measuring
    pipeline = build_pipeline(model, aligner)
    transform = model.make_test_transform()

    res = {'n_images': len(paths), 'aligner': [], 'openpose': [], 'face_detector': [], 'model': [],
           'n_tokens': [], 'model_breakdown_first_image': None}
    for i, p in enumerate(paths):
        x = transform(Image.open(p).convert('RGB')).unsqueeze(0).to(args.device)
        thetas = pipeline.create_dense_crop_theta(x).to(args.device)
        patch = pipeline.eval_augmenter.grid_sample_from_theta(x, thetas, 384, 384)
        f_al, _ = count_flops(lambda: aligner(patch))
        unnorm = torch.clip(patch * aligner.rgb_std.to(patch.device) + aligner.rgb_mean.to(patch.device), 0, 1)
        f_op, _ = count_flops(lambda: aligner.open_pose_det(unnorm))
        kps, fg = aligner(patch)
        f_model, breakdown = count_flops(lambda: model(patch, foreground_masks=fg, ldmks=kps))
        _, out_backbone, _ = model(patch, foreground_masks=fg, ldmks=kps, return_intermediate=True)
        res['aligner'].append(f_al)
        res['openpose'].append(f_op)
        res['face_detector'].append(f_al - f_op)
        res['model'].append(f_model)
        res['n_tokens'].append(int(out_backbone[3].shape[1]))  # ids_keep: patch tokens entering the ViT
        if i == 0:
            res['model_breakdown_first_image'] = {k: round(v / 1e9, 3) for k, v in breakdown.items()}

    summary = {
        'GFLOPs_model_per_image': stats(res['model']),
        'GFLOPs_aligner_per_image': stats(res['aligner']),
        'GFLOPs_openpose_network': stats(res['openpose']),
        'GFLOPs_face_detector': stats(res['face_detector']),
        'GFLOPs_model_plus_aligner': stats(np.array(res['model']) + np.array(res['aligner'])),
        'patch_tokens': {'mean': float(np.mean(res['n_tokens'])), 'min': int(np.min(res['n_tokens'])), 'max': int(np.max(res['n_tokens']))},
        'model_op_breakdown_first_image_GFLOPs': res['model_breakdown_first_image'],
        'n_images': len(paths),
    }

    # temporal head: one track of T frames (frames = the given images, in order)
    vc = load_config(repo_path('configs', 'model', 'sapiensid2_temporal.yaml'))
    vc.head.temporal_window_size = args.window
    vmodel = build_model(vc)
    load_weights(vmodel, weights)
    vmodel.to(args.device)
    vmodel.net.head.set_dataset_name('webbody')
    n_frames = min(len(paths), 8)
    frames = torch.stack([transform(Image.open(p).convert('RGB')) for p in paths[:n_frames]]).to(args.device)
    kps, fg = aligner(frames)
    f_video, _ = count_flops(lambda: vmodel(frames.unsqueeze(0), ldmks=kps.unsqueeze(0), foreground_masks=fg.unsqueeze(0)))
    model.net.head.set_dataset_name('webbody')
    f_frames = sum(count_flops(lambda: model(frames[j:j + 1], foreground_masks=fg[j:j + 1], ldmks=kps[j:j + 1]))[0]
                   for j in range(n_frames))
    summary[f'temporal_T{args.window}'] = {
        'n_frames': n_frames,
        'GFLOPs_track_total': round(f_video / 1e9, 3),
        'GFLOPs_per_frame': round(f_video / 1e9 / n_frames, 3),
        'GFLOPs_per_frame_image_model_same_frames': round(f_frames / 1e9 / n_frames, 3),
    }

    if args.latency:
        if args.device == 'cpu':
            print('WARNING: latency on CPU is not comparable to the paper (H100, batch 1).')
        dtype_ctx = torch.autocast('cuda', dtype=torch.float16) if args.fp16 else torch.autocast('cuda', enabled=False)
        x = transform(Image.open(paths[0]).convert('RGB')).unsqueeze(0).to(args.device)

        def timed(fn, n=50, warmup=10):
            for _ in range(warmup):
                fn()
            if args.device.startswith('cuda'):
                torch.cuda.synchronize()
            t = time.perf_counter()
            for _ in range(n):
                fn()
            if args.device.startswith('cuda'):
                torch.cuda.synchronize()
            return (time.perf_counter() - t) / n * 1000

        with dtype_ctx:
            kps, fg = aligner(x)
            summary['latency_ms_model_only'] = round(timed(lambda: model(x, foreground_masks=fg, ldmks=kps)), 2)
            summary['latency_ms_aligner_plus_model'] = round(timed(lambda: pipeline(x)), 2)
        summary['latency_setting'] = {'device': torch.cuda.get_device_name() if args.device.startswith('cuda') else 'cpu',
                                      'batch': 1, 'fp16': args.fp16}

    print(json.dumps(summary, indent=1))
    if args.out:
        with open(args.out, 'w') as f:
            json.dump(summary, f, indent=1)


if __name__ == '__main__':
    main()
