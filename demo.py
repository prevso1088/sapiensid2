"""Compare two person images, or two video tracks, with SapiensID 2.0.

    python demo.py --a person1.jpg --b person2.jpg
    python demo.py --a 'track1/*.jpg' --b 'track2/*.jpg' --video
"""
import argparse
import glob

import torch
import torch.nn.functional as F
from PIL import Image

from sapiensid2 import build_aligner, build_model, build_pipeline, load_config, load_weights
from sapiensid2.config import repo_path


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--a', required=True, help='image path, or a glob of frames with --video')
    parser.add_argument('--b', required=True)
    parser.add_argument('--video', action='store_true', help='treat --a/--b as frame globs and use the K-SAH temporal head')
    parser.add_argument('--weights_dir', default=repo_path('weights'))
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    torch.manual_seed(0)  # inference draws random tie-breakers in the dynamic patcher

    cfg = load_config(repo_path('configs', 'model', 'sapiensid2_temporal.yaml' if args.video else 'sapiensid2.yaml'))
    model = build_model(cfg)
    load_weights(model, f'{args.weights_dir}/sapiensid2.safetensors')
    aligner = build_aligner(load_config(repo_path('configs', 'aligner', 'keypoint_detector_v1.yaml'),
                                        weights_dir=args.weights_dir), cfg)
    pipeline = build_pipeline(model.to(args.device), aligner.to(args.device))
    transform = pipeline.make_test_transform()

    def embed(spec):
        paths = sorted(glob.glob(spec)) if args.video else [spec]
        x = torch.stack([transform(Image.open(p).convert('RGB')) for p in paths])
        feats = pipeline(x) + pipeline(torch.flip(x, dims=[3]))  # flip TTA as in the evaluation
        return F.normalize(feats.mean(0, keepdim=True) if not args.video else feats, dim=1)

    sim = (embed(args.a) * embed(args.b)).sum().item()
    print(f'cosine similarity: {sim:.4f}')


if __name__ == '__main__':
    main()
