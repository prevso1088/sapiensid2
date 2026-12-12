# SapiensID 2.0

Official code for **SapiensID 2.0** (NeurIPS 2026): whole-body person recognition from images and video tracks.
Includes pretrained models, the keypoint aligner, data preparation for each benchmark, and single- and
multi-GPU evaluation.

Code and model weights are released under [CC BY-NC-SA 4.0](LICENSE). Third-party components keep their own licences
(`THIRD_PARTY_NOTICES.md`); the OpenPose body model used by the keypoint aligner is licensed by CMU for
**non-commercial research only**.

## Install

```bash
conda create -n sapiensid2 python=3.10 && conda activate sapiensid2
pip install -r requirements.txt
```

## Weights

```
weights/
  sapiensid2.safetensors           # SapiensID 2.0 (411.5M parameters, fp32)
  aligner/dfa_mobilenetv4_medium.pth   # face-landmark detector of the aligner
```

The model is on Hugging Face at [prevso1088/sapiensid2](https://huggingface.co/prevso1088/sapiensid2):

```bash
wget -P weights https://huggingface.co/prevso1088/sapiensid2/resolve/main/sapiensid2.safetensors
```

The face-landmark detector of the aligner comes from [SapiensID](https://github.com/mk-minchul/sapiensid)
(CC BY-NC 4.0):

```bash
mkdir -p weights/aligner
wget -O weights/aligner/dfa_mobilenetv4_medium.pth \
  https://github.com/mk-minchul/sapiensid/raw/a8d8011117db23f20c7ade3bc38e8075810ac886/tasks/sapiensID/src/aligners/keypoint_predictor/pretrained_models/aligners/dfa_mobilenetv4_medium/mobilenetv4_Final.pth
```

SHA-256: `sapiensid2.safetensors` `c87a4c16d907feed4298cf83c4dcbc8c94216d449468d3e618e15cea9be4401e`,
`dfa_mobilenetv4_medium.pth` `4df259094e4742c3695b8e697d845da8aae7f5d34b6449b97ddc1688d2abc6b3`.
The OpenPose body weights are fetched automatically from `lllyasviel/Annotators` (pinned revision) on first use.

## Quick start

```bash
python demo.py --a person1.jpg --b person2.jpg                       # image vs image
python demo.py --a 'track1/*.jpg' --b 'track2/*.jpg' --video          # track vs track (K-SAH, T=3)
```

```python
from sapiensid2 import load_config, build_model, load_weights, build_aligner, build_pipeline
cfg = load_config('configs/model/sapiensid2.yaml')
model = build_model(cfg); load_weights(model, 'weights/sapiensid2.safetensors')
aligner = build_aligner(load_config('configs/aligner/keypoint_detector_v1.yaml', weights_dir='weights'), cfg)
pipeline = build_pipeline(model.cuda(), aligner.cuda())
x = pipeline.make_test_transform()(pil_image).unsqueeze(0)
feature = pipeline(x)   # (1, 4096); L2-normalise before cosine similarity
```

## Evaluation

Prepare the benchmarks as described in `docs/datasets.md`, then

```bash
DATA_ROOT=/path/to/eval_sets bash scripts/eval_all.sh
# or one config:
python eval.py --eval configs/eval/body_reid.yaml --data_root $DATA_ROOT --output results/body_reid
python eval.py --eval configs/eval/ccvid_temporal.yaml --temporal_window_size 5 --data_root $DATA_ROOT
```

| Benchmark | Metric | Paper | This repo |
|---|---|---|---|
| CCVID general / CC (K-SAH, T=3) | top-1 / mAP | 95.66 / 85.00, 88.63 / 78.05 | 95.66 / 85.00, 88.63 / 78.05 |
| CCPG CL / UP / DN / BG | rank-1 | 60.8 / 60.8 / 86.4 / 91.6 | 60.70 / 60.66 / 86.47 / 91.64 |
| LTCC general / CC | top-1 / mAP | 77.08 / 42.39, 50.26 / 24.28 | 77.08 / 42.41, 50.26 / 24.29 |
| PRCC SC / CC | top-1 / mAP | 100.00 / 99.01, 87.19 / 81.32 | 100.00 / 99.01, 87.21 / 81.32 |
| Market1501 | top-1 / mAP | 86.94 / 67.15 | 86.94 / 67.17 |
| MSMT17 | top-1 / mAP | 67.72 / 30.32 | 67.69 / 30.31 |
| CCDA | top-1 / mAP | 66.97 / 73.06 | 67.13 / 73.17 |
| Celeb-ReID | top-1 / mAP | 93.64 / 73.87 | 93.64 / 73.87 |
| WebBody test (images not public) | top-1 / mAP | 78.44 / 55.03 | 78.46 / 55.04 |
| LFW / CPLFW / CFP-FP / CALFW / AgeDB-30 | acc. | 99.85 / 95.28 / 99.14 / 95.93 / 98.07 | 99.85 / 95.23 / 99.14 / 95.93 / 98.10 |

Produced on one NVIDIA H100 with `scripts/eval_all.sh` (seed 2222, emulated ranks as in `configs/eval/*.yaml`).
Differences of up to 0.16 come from batch- and seed-dependent tie-breaking inherited from SapiensID
(`docs/reproducibility.md`). Check your prepared data first with `python tools/check_pack.py --data_root $DATA_ROOT`.

Inference depends on the batch and on the random seed (inherited from SapiensID); `eval.py` reproduces the
batching of the original multi-GPU runs. Read `docs/reproducibility.md` before comparing numbers.

## Cost

Per 384×384 image, batch 1 (FLOPs counted with `torch.utils.flop_counter`, 1 MAC = 2 FLOPs; 48 LTCC/PRCC/Market
images): SapiensID 2.0 network 50.8 GFLOPs on average (27.9–58.0, the token count depends on the foreground),
keypoint aligner 72.3 GFLOPs (OpenPose 71.4 + face detector 0.9). `tools/measure_flops_latency.py`.

## Tests

```bash
python tests/test_runtime.py                       # DDP-batch emulation
```

## Citation

```bibtex
@inproceedings{your_quirky_key,
  title     = {SapiensID 2.0: Aligning Human Recognition Foundation Models with Human Perception},
  author    = {Su, Yiyang and Zhu, Jie and Liu, Feng and Jain, Anil and Liu, Xiaoming},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```
