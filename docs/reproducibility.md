# Reproducibility notes

SapiensID 2.0 inference is **not batch-independent and not RNG-free**. This is a property of the released model
code (inherited from SapiensID), not of this port, and the paper numbers were produced with it. Three sources:

1. **Dynamic patcher, random tie-breaking.** At inference `masked_sampling` keeps `max(#foreground tokens)` over
   the *batch* and orders tokens with `argsort(bg_mask + rand_like(bg_mask) * 0.001)`
   (`sapiensid2/models/sapiens_id/patching/dynamic_patching_utils.py`). Images with fewer foreground tokens than
   the batch maximum get randomly chosen extra tokens. Two seeds give per-image cosine similarity of about 0.99.
2. **Face-landmark detector in train-mode BatchNorm.** `KeypointPredictor.eval()` overrides `nn.Module.eval()`
   and never switches the face detector to eval mode, so its BatchNorm layers use batch statistics (and update
   their running buffers). In proper eval mode the shipped detector weights find almost no faces (0 of 16 on an
   LTCC sample, vs. 13 of 16 in train mode), so the train-mode behaviour is what the model was trained and
   evaluated with. Consequence: an image's face keypoints depend on the other images in its aligner batch
   (the pipeline runs the aligner on chunks of 16).
3. **DDP layout.** The paper's image benchmarks were run with 7 processes (`DistributedSampler`, batch 32 per
   process, last batch padded by repeating the last image), each with its own RNG stream seeded with 2222 and
   carried through the evaluators in a fixed order.

`eval.py --emulate_ranks N` (default from the eval config) reproduces 3. on one device: the same batches, one
RNG state per emulated process carried across evaluators, and the same gather order
(`sapiensid2/evaluation/runtime.py`, verified by `tests/test_runtime.py`). For bit-exact reproduction also keep
the evaluator order of `configs/eval/body_reid.yaml` (it includes DeepChange and frame-level CCVID, which the
paper does not report, because they were part of the original run).

Video evaluations are slow on one device (CCVID with K-SAH: about 6.5 h on an H100, CPU-bound). They can be
split over several GPUs without changing the result: run each emulated rank (or group of ranks) as its own
process with `--only_ranks`, then compute the metrics with `--merge_shards`:

```bash
for r in 0 1 2; do
  CUDA_VISIBLE_DEVICES=$r python eval.py --eval configs/eval/ccvid_temporal.yaml --data_root $DATA_ROOT \
      --only_ranks $r --output out/rank$r &
done; wait
python eval.py --eval configs/eval/ccvid_temporal.yaml --data_root $DATA_ROOT \
    --merge_shards out/rank0 out/rank1 out/rank2 --output out/merged
```
Every emulated rank starts from the same seeded state, so the merged result equals the single-process one
(`tests/test_runtime.py`). Supported for the video evaluators (CCVID, CCPG).

CUDA and CPU random streams differ, so exact reproduction needs a GPU. Results on a different GPU type, or with
a different number of emulated ranks, are expected to differ slightly from the paper (typically within a few
tenths of a point; to be quantified).

The paper's CCVID numbers (Tab. 1/4) came from a 3-process run (`configs/eval/ccvid_temporal.yaml`,
`emulate_ranks: 3`). For CCPG (Tab. 1) the original run is not yet identified.
