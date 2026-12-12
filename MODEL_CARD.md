# Model card — SapiensID 2.0

DRAFT (2026-11-02). Items marked TODO need the authors.

## Model
- **What it is:** a whole-body human recognition model. Input: an RGB image (or a video tracklet) of one person,
  plus keypoints from the bundled aligner (OpenPose body + face landmarks, 19 keypoints). Output: a 4096-d
  identity embedding; compare embeddings with cosine similarity.
- **Architecture:** 24-layer ViT (width 512, 63.1M parameters) with RetinaPatch and keypoint relative positional
  encoding, semantic attention head (SAH) for images and K-SAH for video (temporal window T=3 by default).
  411.5M parameters in total (335.6M in the head's flattening layers).
- **Checkpoint:** `sapiensid2.safetensors`, SHA-256 `c87a4c16d907feed4298cf83c4dcbc8c94216d449468d3e618e15cea9be4401e`.
- **Training data:** WebBody, constructed as in SapiensID (web images labelled by face similarity, plus public body
  re-identification training sets), with soft-biometric targets distilled from Qwen2.5-VL-7B-Instruct descriptions.
  Training used static images only.
- **Paper:** SapiensID 2.0: Aligning Human Recognition Foundation Models with Human Perception, NeurIPS 2026.

## Intended use
Research on face recognition, person re-identification and gait recognition: benchmarking, analysis, and as a
baseline or feature extractor for academic work, on data collected with the consent or legal basis required in
your jurisdiction.

## Out-of-scope use
- Identifying, tracking or profiling people without their consent or a legal basis (e.g. mass surveillance of
  public spaces, covert tracking across cameras).
- Any decision with legal or similarly significant effects on a person (law enforcement, immigration, employment,
  credit, housing) without independent human verification.
- Inferring sensitive attributes (gender, race, age, health) from the embedding. The model is trained to align its
  embedding with such attributes; it is not a classifier for them and must not be used as one.
- Commercial use (CC BY-NC-SA 4.0 licence).

## Evaluation (zero-shot, no dataset-specific fine-tuning)
Paper values; this repository reproduces them (see `docs/reproducibility.md`, README results table).

| Benchmark | Metric | Result |
|---|---|---|
| CCVID general / clothing-change (K-SAH, T=3) | top-1 / mAP | 95.66 / 85.00, 88.63 / 78.05 |
| CCPG CL / UP / DN / BG (RGB) | rank-1 | 60.8 / 60.8 / 86.4 / 91.6 |
| LTCC general / CC | top-1 / mAP | 77.08 / 42.39, 50.26 / 24.28 |
| PRCC SC / CC | top-1 / mAP | 100.00 / 99.01, 87.19 / 81.32 |
| Market1501 | top-1 / mAP | 86.94 / 67.15 |
| MSMT17 | top-1 / mAP | 67.72 / 30.32 |
| CCDA | top-1 / mAP | 66.97 / 73.06 |
| Celeb-ReID | top-1 / mAP | 93.64 / 73.87 |
| LFW / CPLFW / CFP-FP / CALFW / AgeDB-30 | verification acc. | 99.85 / 95.28 / 99.14 / 95.93 / 98.07 |

TODO: keep this table in sync with the camera-ready Tab. 1–3.

## Limitations and risks
- **Demographic bias.** WebBody is web-collected and its demographic composition has not been audited; accuracy
  across gender, age and skin tone has not been measured. Soft-biometric targets come from an MLLM, whose labels can
  be wrong or biased (e.g. gender or age misjudged, attributes hallucinated for occluded body parts); the model may
  inherit these errors. TODO: link the label-verification results once available.
- **Short-term, same-clothing re-identification** is weaker than specialised models (e.g. Market1501, MSMT17);
  the model relies less on clothing by design.
- **Video.** K-SAH is applied at inference only. On CCVID and CCPG, a window of T=1 (per-frame features averaged
  over the tracklet) performs the same as T=3–7.
- **Inference is batch- and seed-dependent** (inherited from SapiensID): the number of kept patch tokens depends on
  the batch, ties are broken randomly, and the aligner's face detector uses batch statistics. Per-image embeddings
  of the same image vary by about 0.01 in cosine similarity across batches. See `docs/reproducibility.md`.
- **Third-party components.** The OpenPose body weights are licensed by CMU for non-commercial research only and are
  downloaded at runtime, not redistributed.

## Licence
Code and weights: CC BY-NC-SA 4.0 (`LICENSE`). Third-party components: see `THIRD_PARTY_NOTICES.md`.

## Contact
TODO
