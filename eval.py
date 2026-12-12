"""Evaluate SapiensID 2.0 on the benchmarks reported in the paper.

Example (image benchmarks of Tab. 2):
    python eval.py --eval configs/eval/body_reid.yaml --data_root /data/sapiensid2_eval \
        --weights_dir weights --output results/body_reid

See README.md for all benchmarks and docs/reproducibility.md for the batching note (--emulate_ranks).
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch

from sapiensid2 import build_aligner, build_model, build_pipeline, load_config, load_weights
from sapiensid2.config import repo_path
from sapiensid2.evaluation import SingleProcessRuntime, get_evaluator_by_name

# One process holds all emulated ranks' loaders; the default 'file_descriptor' strategy exhausts `ulimit -n 1024`.
torch.multiprocessing.set_sharing_strategy('file_system')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--eval', required=True, help='evaluation config, e.g. configs/eval/body_reid.yaml')
    parser.add_argument('--data_root', required=True, help='root folder of the prepared evaluation sets')
    parser.add_argument('--weights_dir', default=repo_path('weights'), help='folder with sapiensid2.safetensors and aligner/')
    parser.add_argument('--weights', default='', help='model weights (default: <weights_dir>/sapiensid2.safetensors)')
    parser.add_argument('--model', default='', help='model config (default: from the eval config)')
    parser.add_argument('--aligner', default=repo_path('configs', 'aligner', 'keypoint_detector_v1.yaml'))
    parser.add_argument('--temporal_window_size', type=int, default=None, help='override T of the K-SAH head')
    parser.add_argument('--mask', default='webbody', help="row of the head's learned part mask (paper: webbody)")
    parser.add_argument('--emulate_ranks', type=int, default=None,
                        help='reproduce the batches of N DDP processes (default: from the eval config)')
    parser.add_argument('--max_video_frames', type=int, default=128,
                        help='video evaluators: uniformly subsample longer tracks to this many frames (0 = all)')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--num_workers', type=int, default=None)
    parser.add_argument('--seed', type=int, default=2222)
    parser.add_argument('--output', default='results')
    parser.add_argument('--only_ranks', default='',
                        help='video evaluators: compute only these emulated ranks (e.g. "0" or "1,2") and save them '
                             'to <output>/shards; combine with --merge_shards. Splits one run over several GPUs.')
    parser.add_argument('--merge_shards', nargs='+', default=None,
                        help='video evaluators: compute metrics from the shard folders of --only_ranks runs')
    args = parser.parse_args()

    torch.set_float32_matmul_precision('high')  # as in the original evaluation (TF32 on Ampere/Hopper)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    os.environ['VIDEO_EVAL_MAX_FRAMES'] = str(args.max_video_frames)  # read by the video evaluators
    eval_config = load_config(args.eval, data_root=args.data_root)
    model_config_path = args.model or repo_path(eval_config.model_config)
    model_config = load_config(model_config_path)
    if args.temporal_window_size is not None:
        model_config.head.temporal_window_size = args.temporal_window_size

    emulate_ranks = args.emulate_ranks if args.emulate_ranks is not None else eval_config.get('emulate_ranks', 1)
    if args.merge_shards:
        return merge(args, eval_config, model_config_path, emulate_ranks)

    model = build_model(model_config)
    weights = args.weights or os.path.join(args.weights_dir, 'sapiensid2.safetensors')
    print(load_weights(model, weights))
    aligner = build_aligner(load_config(args.aligner, weights_dir=args.weights_dir), model_config)
    model.to(args.device)
    aligner.to(args.device)
    pipeline = build_pipeline(model, aligner, mask_name=args.mask)

    only_ranks = [int(r) for r in args.only_ranks.split(',')] if args.only_ranks else None
    runtime = SingleProcessRuntime(device=args.device, emulate_ranks=emulate_ranks, only_ranks=only_ranks,
                                   shard_dir=os.path.join(args.output, 'shards') if only_ranks else None)
    os.makedirs(args.output, exist_ok=True)

    all_result = {}
    for name, info in eval_config.evaluations.items():
        num_workers = info.num_workers if args.num_workers is None else args.num_workers
        evaluator = get_evaluator_by_name(eval_type=info.evaluation_type, name=name, eval_data_path=info.path,
                                          transform=pipeline.make_test_transform(), fabric=runtime,
                                          batch_size=info.batch_size, num_workers=num_workers)
        evaluator.integrity_check(info.color_space, pipeline.color_space)
        print(f'Evaluating {name}')
        result = evaluator.evaluate(pipeline)
        print(name, result)
        all_result.update({f'{name}/{k}': float(v) for k, v in result.items()})

    write_outputs(args, all_result, model_config_path, emulate_ranks)


def merge(args, eval_config, model_config_path, emulate_ranks):
    runtime = SingleProcessRuntime(device='cpu', emulate_ranks=emulate_ranks)
    os.makedirs(args.output, exist_ok=True)
    all_result = {}
    for name, info in eval_config.evaluations.items():
        evaluator = get_evaluator_by_name(eval_type=info.evaluation_type, name=name, eval_data_path=info.path,
                                          transform=None, fabric=runtime, batch_size=info.batch_size,
                                          num_workers=info.num_workers)
        assert hasattr(evaluator, 'evaluate_from_shards'), f'{name}: shard merge supports video evaluators only'
        result = evaluator.evaluate_from_shards([os.path.join(d, 'shards') for d in args.merge_shards], emulate_ranks)
        print(name, result)
        all_result.update({f'{name}/{k}': float(v) for k, v in result.items()})
    write_outputs(args, all_result, model_config_path, emulate_ranks)


def write_outputs(args, all_result, model_config_path, emulate_ranks):
    pd.DataFrame(pd.Series(all_result), columns=['val']).to_csv(os.path.join(args.output, 'results.csv'))
    run_info = dict(vars(args), model_config=model_config_path, emulate_ranks=emulate_ranks,
                    torch=torch.__version__, cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name() if torch.cuda.is_available() and 'cuda' in args.device else None)
    with open(os.path.join(args.output, 'run_info.json'), 'w') as f:
        json.dump(run_info, f, indent=1)
    print(json.dumps(all_result, indent=1))


if __name__ == '__main__':
    main()
