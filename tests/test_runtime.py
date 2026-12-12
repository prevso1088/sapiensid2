"""The single-process rank emulation must give the same batches, RNG streams and gathered order as N DDP processes."""
import os
import sys

import numpy as np
import torch
from torch.utils.data.distributed import DistributedSampler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sapiensid2.evaluation.base_evaluator import (BaseEvaluator, flatten_first_two_dims,  # noqa: E402
                                                  flatten_first_two_dims_numpy)
from sapiensid2.evaluation.runtime import SingleProcessRuntime  # noqa: E402


class _DS(torch.utils.data.Dataset):
    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return {'index': i, 'path': f'img{i}'}


def _collate(ex):
    return {'index': torch.tensor([e['index'] for e in ex]), 'path': [e['path'] for e in ex]}


def _features(batch_index):
    # a feature that depends on the batch (like the real model) and on the RNG stream
    return batch_index.float().unsqueeze(1) * 0 + batch_index.float().mean() + torch.rand(len(batch_index), 1)


def _reference(n, bs, ranks, seed):
    """What the original multi-process code computes: one process per rank, then the 'cpu' gather."""
    per_rank = []
    for r in range(ranks):
        torch.manual_seed(seed)
        idx = list(iter(DistributedSampler(_DS(n), num_replicas=ranks, rank=r, shuffle=False)))
        feats, inds, paths = [], [], []
        for i in range(0, len(idx), bs):
            b = idx[i:i + bs]
            b = b + [b[-1]] * (bs - len(b))  # complete_batch
            t = torch.tensor(b)
            feats.append(_features(t)); inds.append(t); paths += [f'img{j}' for j in b]
        per_rank.append({'index': torch.cat(inds), 'features': torch.cat(feats), 'path': paths})
    out = {}
    for k in per_rank[0]:
        vals = [c[k] for c in per_rank]
        if isinstance(vals[0], list):
            out[k] = flatten_first_two_dims_numpy(np.array(vals).transpose(1, 0))
        else:
            out[k] = flatten_first_two_dims(torch.stack(vals, dim=1))
    return out


def test_emulated_ranks_match_ddp():
    n, bs, ranks, seed = 101, 8, 7, 2222
    torch.manual_seed(seed)
    rt = SingleProcessRuntime(device='cpu', emulate_ranks=ranks)

    class E(BaseEvaluator):
        pass
    ev = E('t', rt, bs)
    loader = rt.setup_dataloader_from_dataset(_DS(n), False, bs, 0, collate_fn=_collate)
    feats, inds, paths = [], [], []
    for batch in loader:
        batch = ev.complete_batch(batch)
        feats.append(_features(batch['index'])); inds.append(batch['index']); paths += list(batch['path'])
    got = ev.gather_collection('cpu', {'index': torch.cat(inds), 'features': torch.cat(feats), 'path': paths})
    ref = ev.remove_duplicates(_reference(n, bs, ranks, seed))
    assert torch.equal(got['index'], ref['index'])
    assert torch.equal(got['features'], ref['features'])
    assert list(got['path']) == list(ref['path'])


def _run(n, bs, ranks, seed, only_ranks=None, shard_dir=None, n_gathers=2):
    torch.manual_seed(seed)
    rt = SingleProcessRuntime(device='cpu', emulate_ranks=ranks, only_ranks=only_ranks, shard_dir=shard_dir)

    class E(BaseEvaluator):
        pass
    ev = E('t', rt, bs)
    out = []
    for _ in range(n_gathers):  # e.g. normal + flipped pass; RNG streams carry over between them
        loader = rt.setup_dataloader_from_dataset(_DS(n), False, bs, 0, collate_fn=_collate)
        feats, inds = [], []
        for batch in loader:
            batch = ev.complete_batch(batch)
            feats.append(_features(batch['index'])); inds.append(batch['index'])
        out.append(ev.gather_collection('cpu', {'index': torch.cat(inds), 'features': torch.cat(feats)}))
    return ev, out


def test_shards_merge_to_single_process():
    import tempfile
    n, bs, ranks, seed = 101, 1, 3, 2222
    _, full = _run(n, bs, ranks, seed)
    with tempfile.TemporaryDirectory() as tmp:
        dirs = []
        for k, part in enumerate([[0], [1, 2]]):
            d = os.path.join(tmp, str(k)); dirs.append(d)
            _run(n, bs, ranks, seed, only_ranks=part, shard_dir=d)
        ev, _ = _run(n, bs, ranks, seed, n_gathers=0)
        for g in (1, 2):
            merged = ev.merge_shards(dirs, g, ranks)
            assert torch.equal(merged['index'], full[g - 1]['index'])
            assert torch.equal(merged['features'], full[g - 1]['features'])


if __name__ == '__main__':
    test_emulated_ranks_match_ddp()
    test_shards_merge_to_single_process()
    print('OK')
