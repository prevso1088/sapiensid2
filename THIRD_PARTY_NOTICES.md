# Third-party notices

This repository contains code adapted from the projects below. The repository is licensed under CC BY-NC-SA 4.0
(`LICENSE`); the terms below apply to the listed files in addition. Copyright lines marked *(verify)* still have to be checked against the upstream repository
before publication.

| Component | Files in this repo | Upstream | Licence |
|---|---|---|---|
| Face ViT backbone, KP-RPE, DFA face aligner | `sapiensid2/models/sapiens_id/backbones/vit_face/`, `sapiensid2/models/sapiens_id/rpe/`, `sapiensid2/aligner/keypoint_predictor/face_detector/dfa/` | https://github.com/mk-minchul/CVLface — Copyright (c) 2022 Minchul Kim | MIT |
| SapiensID model code (MRM wrapper, dynamic patching, keypoint preprocessing, SAH head, pipeline) | `sapiensid2/models/sapiens_id/`, `sapiensid2/data/`, `sapiensid2/pipeline.py` | SapiensID, https://github.com/mk-minchul/sapiensid | CC BY-NC 4.0 (upstream public repo); final terms pending the authors |
| iRPE (relative position encoding; `dist.py`, parts of `kprpe_shared.py`) | `sapiensid2/models/sapiens_id/rpe/RPE/KPRPE/` | https://github.com/microsoft/Cream/tree/main/iRPE — Copyright (c) Microsoft Corporation | MIT |
| Differential attention (`MultiheadDiffAttn`, `RMSNorm`) | `sapiensid2/models/sapiens_id/heads/multihead_diffattn.py` | https://github.com/microsoft/unilm/tree/master/Diff-Transformer — Copyright (c) Microsoft Corporation | MIT |
| 2-D sin-cos position embedding | `sapiensid2/models/sapiens_id/preproc_backbone.py` | https://github.com/lucidrains/vit-pytorch — Copyright (c) 2020 Phil Wang *(verify)* | MIT |
| MobileNetV4 | `sapiensid2/aligner/keypoint_predictor/face_detector/dfa/models/mobilenet_v4.py` | https://github.com/jaiwei98/MobileNetV4-pytorch — Copyright (c) 2024 jaiwei98 *(verify)* | MIT |
| RetinaFace heads, prior boxes, box utilities | `sapiensid2/aligner/keypoint_predictor/face_detector/dfa/{models/net.py,models/retinaface.py,config.py,layers/,utils/box_utils.py}` | https://github.com/biubug6/Pytorch_Retinaface — Copyright (c) 2019 biubug6; https://github.com/Hakuyume/chainer-ssd *(verify)* | MIT |
| DFA MobileNetV4 face-landmark detector weights | not included; downloaded to `weights/aligner/dfa_mobilenetv4_medium.pth` (see README) | https://github.com/mk-minchul/sapiensid @ `a8d8011` (`mobilenetv4_Final.pth`), Minchul Kim et al. | CC BY-NC 4.0 |
| OpenPose body estimator (batched port) | `sapiensid2/aligner/keypoint_predictor/openpose_batched/` | CMU OpenPose → Hzzone/pytorch-openpose → lllyasviel/ControlNet → https://github.com/huggingface/controlnet_aux | Code: Apache License 2.0 (controlnet_aux). **Model: CMU OpenPose licence, non-commercial research use only, no redistribution.** The weights are not included; they are downloaded from `lllyasviel/Annotators` at a pinned revision. |
| ReID CMC / mAP (`compute_ap_cmc`, `evaluate`, `evaluate_with_clothes`) | `sapiensid2/evaluation/body_*/metric*.py` | https://github.com/guxinqian/Simple-CCReID (`tools/eval_metrics.py`), building on https://github.com/layumi/Person_reID_baseline_pytorch (Copyright (c) 2018 Zhedong Zheng, MIT) | Apache License 2.0 — files modified (batched/GPU implementation, per-benchmark protocols) |
| Face verification protocol | `sapiensid2/evaluation/verifications/verification.py` | https://github.com/deepinsight/insightface (`recognition/arcface_torch/eval/verification.py`), based on https://github.com/davidsandberg/facenet (Copyright (c) 2016 David Sandberg) | MIT (code only; insightface models are not used) |
| Dataset label/split logic for LTCC, PRCC, DeepChange, CCVID (incl. `_recombination_for_testset`) | `tools/prepare_{ltcc,prcc,deepchange,ccvid}.py` | https://github.com/guxinqian/Simple-CCReID (`data/datasets/*.py`) | Apache License 2.0 — re-implemented/modified (CLI, order manifests, HF pack writer) |
| CCPG RGB/silhouette pretreatment (resize + pad to 256x128 / 64x44) | `tools/prepare_ccpg.py` | OpenGait/BigGait `datasets/pretreatment_rgb.py`, `pretreatment_ccpg_sils.py` (authors' local fork; upstream https://github.com/ShiqiYu/OpenGait) | No LICENSE file upstream; README: academic use only *(verify)* |
| CCPG evaluation protocol | `sapiensid2/evaluation/body_ccpg/` | https://github.com/ShiqiYu/OpenGait @ `f754f6f` | No LICENSE file; README: **academic use only, no commercial use**. See `sapiensid2/evaluation/body_ccpg/NOTICE`. |

## MIT License (text)

Applies to the MIT-licensed components above, each with its own copyright line.

```
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Apache License 2.0

Simple-CCReID and controlnet_aux are licensed under the Apache License, Version 2.0
(https://www.apache.org/licenses/LICENSE-2.0); the full text is in `licenses/Apache-2.0.txt`. Neither upstream
repository ships a NOTICE file. Modified files carry a header saying so.

## CMU OpenPose

The OpenPose model is licensed by Carnegie Mellon University for non-commercial research use only and may not
be redistributed. Using the keypoint aligner of this repository means accepting those terms; see
https://github.com/CMU-Perceptual-Computing-Lab/openpose/blob/master/LICENSE.
