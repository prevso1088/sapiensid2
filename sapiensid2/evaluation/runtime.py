"""Single-process stand-in for the Lightning Fabric object the evaluators were written against.

`emulate_ranks=N` reproduces on one device what N DDP processes computed in the original evaluation:

* batches: rank r gets dataset indices r, r+N, ... (DistributedSampler, shuffle=False, with its padding),
  cut into batches of `batch_size`; features are gathered in the same interleaved order;
* random numbers: each emulated rank keeps its own generator state, starting from the seed and carried over
  from one evaluator to the next, like a separate process would.

Both matter because inference is not batch-independent (see docs/reproducibility.md): the dynamic patcher
keeps max(#foreground tokens) of the batch and breaks ties with `rand_like`, and the face-landmark detector
of the aligner uses batch-statistics BatchNorm. The paper's image benchmarks used N=7.

`only_ranks` + `shard_dir` split one emulated run over several processes/GPUs: each process computes only the
listed ranks and saves their outputs to `shard_dir`; `eval.py --merge_shards` combines them. Every rank starts
from the same seeded state either way, so the merged result equals the single-process one.
"""
import torch
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler


class _EmulatedRankBatchSampler:
    def __init__(self, dataset, batch_size, num_ranks, only_ranks=None):
        self.batches, self.ranks = [], []
        for rank in (range(num_ranks) if only_ranks is None else only_ranks):
            sampler = DistributedSampler(dataset, num_replicas=num_ranks, rank=rank, shuffle=False, drop_last=False)
            indices = list(iter(sampler))
            for i in range(0, len(indices), batch_size):
                self.batches.append(indices[i:i + batch_size])
                self.ranks.append(rank)

    def __iter__(self):
        return iter(self.batches)

    def __len__(self):
        return len(self.batches)


class _RankSwitchingLoader:
    """Iterates a DataLoader built on _EmulatedRankBatchSampler and swaps in each rank's RNG state."""

    def __init__(self, loader, ranks, runtime):
        self.loader, self.ranks, self.runtime = loader, ranks, runtime

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        for rank, batch in zip(self.ranks, self.loader):
            self.runtime.switch_rank(rank)
            yield batch
        self.runtime.switch_rank(None)


class SingleProcessRuntime:
    local_rank = 0
    global_rank = 0
    world_size = 1

    def __init__(self, device='cuda', seed=2048, emulate_ranks=1, only_ranks=None, shard_dir=None):
        self.device = torch.device(device)
        self.seed = seed
        self.emulate_ranks = int(emulate_ranks)
        self.only_ranks = None if only_ranks is None else sorted(int(r) for r in only_ranks)
        self.shard_dir = shard_dir
        if self.only_ranks is not None:
            assert shard_dir, 'only_ranks needs shard_dir'
            assert all(0 <= r < self.emulate_ranks for r in self.only_ranks)
        self.loggers = []
        self.logged = {}
        # every emulated process starts from the same (already seeded) generator state
        initial = self._get_rng()
        self._rng_states = {r: initial for r in range(self.emulate_ranks)}
        self._current_rank = None

    def _get_rng(self):
        cpu = torch.get_rng_state()
        cuda = torch.cuda.get_rng_state(self.device) if self.device.type == 'cuda' else None
        return cpu, cuda

    def _set_rng(self, state):
        cpu, cuda = state
        torch.set_rng_state(cpu)
        if cuda is not None:
            torch.cuda.set_rng_state(cuda, self.device)

    def switch_rank(self, rank):
        if rank == self._current_rank:
            return
        if self._current_rank is not None:
            self._rng_states[self._current_rank] = self._get_rng()
        if rank is not None:
            self._set_rng(self._rng_states[rank])
        self._current_rank = rank

    def barrier(self):
        pass

    def log_dict(self, metrics):
        self.logged.update(metrics)

    def setup_dataloader_from_dataset(self, dataset, is_train, batch_size, num_workers, collate_fn=None):
        assert not is_train, 'evaluation only'
        if self.emulate_ranks > 1:
            batch_sampler = _EmulatedRankBatchSampler(dataset, batch_size, self.emulate_ranks, self.only_ranks)
            loader = DataLoader(dataset, batch_sampler=batch_sampler, num_workers=num_workers,
                                collate_fn=collate_fn, pin_memory=False)
            return _RankSwitchingLoader(loader, batch_sampler.ranks, self)
        return DataLoader(dataset, batch_size=batch_size, num_workers=num_workers, shuffle=False,
                          drop_last=False, collate_fn=collate_fn, pin_memory=False)
