"""Export the network weights of a training checkpoint (model.pt) to safetensors and verify them.

Keeps every tensor of the network state_dict (backbone, patch embedding, KPRPE, head incl. the
`flatten_feature` projection that produces the 4096-d embedding). Optimizer, scheduler, pipeline
and Partial-FC classifier files are training-only and are not read.

    python tools/export_checkpoint.py --src /path/to/checkpoints/best/model.pt --out weights/sapiensid2.safetensors
"""
import argparse
import hashlib
import os
import sys

import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sapiensid2 import build_model, load_config  # noqa: E402
from sapiensid2.config import repo_path  # noqa: E402


def sha256sum(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--src', required=True, help='training checkpoint model.pt')
    parser.add_argument('--out', required=True, help='output .safetensors path')
    parser.add_argument('--fp16_copy', action='store_true', help='also write an fp16 copy next to --out')
    args = parser.parse_args()

    src = torch.load(args.src, map_location='cpu', weights_only=True)
    state_dict = {k: v.detach().clone().contiguous() for k, v in src.items() if isinstance(v, torch.Tensor)}
    dropped = [k for k, v in src.items() if not isinstance(v, torch.Tensor)]
    dtypes = sorted({str(v.dtype) for v in state_dict.values()})
    n_params = sum(v.numel() for v in state_dict.values())
    print(f'{len(state_dict)} tensors, {n_params / 1e6:.2f}M values, dtypes {dtypes}, non-tensor entries dropped: {dropped}')

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    save_file(state_dict, args.out, metadata={'format': 'pt', 'model': 'SapiensID 2.0'})

    # 1) every tensor equals the original
    reloaded = load_file(args.out, device='cpu')
    assert reloaded.keys() == state_dict.keys(), 'key mismatch after export'
    for k, v in state_dict.items():
        r = reloaded[k]
        assert r.dtype == v.dtype and r.shape == v.shape and torch.equal(r, v), f'tensor mismatch: {k}'
    print('all tensors identical to the source checkpoint')

    # 2) the release model loads it with strict=True
    for cfg in ['sapiensid2.yaml', 'sapiensid2_temporal.yaml']:
        model = build_model(load_config(repo_path('configs', 'model', cfg)))
        result = model.load_state_dict(reloaded, strict=True)
        print(f'{cfg}: strict load ok (missing={list(result.missing_keys)}, unexpected={list(result.unexpected_keys)})')

    digest = sha256sum(args.out)
    with open(args.out + '.sha256', 'w') as f:
        f.write(f'{digest}  {os.path.basename(args.out)}\n')
    print(f'{args.out}  {os.path.getsize(args.out) / 1e9:.3f} GB  sha256 {digest}')

    if args.fp16_copy:
        out16 = args.out.replace('.safetensors', '_fp16.safetensors')
        save_file({k: (v.half() if v.is_floating_point() else v) for k, v in state_dict.items()}, out16,
                  metadata={'format': 'pt', 'model': 'SapiensID 2.0 (fp16 copy)'})
        digest16 = sha256sum(out16)
        with open(out16 + '.sha256', 'w') as f:
            f.write(f'{digest16}  {os.path.basename(out16)}\n')
        print(f'{out16}  sha256 {digest16}')


if __name__ == '__main__':
    main()
