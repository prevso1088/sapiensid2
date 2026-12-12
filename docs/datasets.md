# Evaluation data

We do not redistribute any dataset. Obtain each one from its owners under their terms, then convert it with the
`tools/prepare_<dataset>.py` scripts below into one folder, the `--data_root` of `eval.py`. Do not share the
converted packs either: they contain the original images.

## Layout under `--data_root`

| Folder | Format | Benchmark |
|---|---|---|
| `ltcc_test`, `prcc_test`, `market_1501_test`, `msmt17_test`, `CelebReID_test`, `ccda_test`, `deepchange_test`, `ccvid_test`, `webbody_test/webbody_test_25` | Hugging Face `datasets` folder (`Dataset.save_to_disk`) with columns `image`, `index`, `path`, `pid`, `camid`, `clothes_id`, plus `metadata.pt` (`full_meta_data_label`: query / gallery / query_same / query_diff) | image ReID (Tab. 2) |
| `ccvid_vid_test` | same, one row per frame of each 16-frame clip, extra column `track_id` | CCVID (temporal, Tab. 1) |
| `CCPG-end2end-pkl-pad_and_resize` | OpenGait layout `<subject>/<seq_type>/<view>/<view>-aligned-rgbs.pkl` (T×3×256×128 uint8) | CCPG (Tab. 1) |
| `facerec_val/{lfw,agedb_30,cfp_fp,cplfw,calfw}` | HF dataset of image pairs (rows `2i`, `2i+1` = pair `i`) with `image`, `index`, `is_same` | face verification (Tab. 3) |

Images are stored decoded and re-encoded as PNG (lossless), never resized or cropped; CCPG frames are resized and
padded to 256×128 as in OpenGait.

## Why the row order matters

SapiensID 2.0 inference depends on the batch (see `docs/reproducibility.md`), so the paper numbers are reproduced
only if every pack lists the images in exactly the order we used. The converters re-create that order:

* where the original packs used a deterministic rule (sorted file names, order of an official list file), the
  converter implements the rule;
* where the original order came from an unsorted `glob` (file-system dependent: PRCC, Market-1501, Celeb-reID,
  WebBody), the order is pinned by `tools/manifests/<pack>.txt.gz`, the `path` column of our pack in row order
  (file names only, no image data). The converter refuses to run if a file is missing from the manifest or vice
  versa.

`metadata.pt` stores path strings of the machine on which the packs were first built
(`/ssd2/data/body/personReID/...`). They are labels only and never opened; the converters write the same strings
by default so that `metadata.pt` is identical. `--meta_root <prefix>` changes them without affecting the metrics.

## Checking a prepared data root

```bash
python tools/check_pack.py --data_root $DATA_ROOT            # rows, label columns, order, metadata.pt (seconds)
python tools/check_pack.py --data_root $DATA_ROOT --pixels   # also every decoded image (minutes)
```

It compares against `tools/manifests/fingerprints.json`, computed from the packs used for the paper. Image *bytes*
are not compared (PNG encoding varies with the Pillow/zlib version); decoded pixels are. JPEG decoding can vary with
the libjpeg version; if only `pixels` mismatches, check the Pillow / OpenCV version first (we used Pillow 12.0.0,
opencv-python 4.11.0.86, datasets 2.14.5).

The original packs also contain `shapes.csv`, `kps_22_xyn.csv`, `complete_kp_22.txt` and `kp_vis/` (keypoint
statistics from later analysis). The evaluators do not read them and the converters do not write them.

## Per benchmark

Verification was run on 2026-11-02 (CPU only). The rebuilt HF packs were even byte-identical in their image
cells; the `.arrow`/`metadata.pt` files differ only in `dataset_info.json` bookkeeping and pickle layout.

Status: **exact** = the converter was run on the raw release on our machine and the output matched the paper pack
in row count, row order, `index/path/pid/camid/clothes_id` (or `is_same`), `metadata.pt` (`repr` identical) and
the decoded pixels of every image (CCPG: every array). **unverified** = the raw source was not available to us.

All commands write to `$DATA_ROOT`; add `--num_proc N` to use more processes.

### LTCC — exact
* Source: Qian et al., "Long-Term Cloth-Changing Person Re-identification", ACCV 2020.
  https://naiq.github.io/LTCC_Perosn_ReID.html (request by e-mail with the signed agreement). Research use only;
  do not redistribute.
* Raw layout: `LTCC_ReID/{query,test,train,info}/`, `<pid>_<cloth>_c<cam>_<frame>.png`.
* `python tools/prepare_ltcc.py --src /path/to/LTCC_ReID --out $DATA_ROOT`
* Labels as Simple-CCReID `LTCC._process_dir_test` (sorted files; camid = cam − 1; clothes relabelled over the
  test set).

### PRCC — exact (order manifest)
* Source: Yang et al., "Person Re-identification by Contour Sketch under Moderate Clothing Change", TPAMI 2019.
  Download link from the authors (the Google Drive link listed by Simple-CCReID:
  https://drive.google.com/file/d/1yTYawRm4ap3M-j0PjLQJ--xmZHseFDLz/view). Research use only.
* Raw layout: `prcc/rgb/test/{A,B,C}/<pid>/*.jpg` (A = gallery, B = same clothes, C = changed clothes).
* `python tools/prepare_prcc.py --src /path/to/prcc --out $DATA_ROOT`
* Labels as Simple-CCReID `PRCC._process_dir_test`, including `gallery_idx` (10 single-shot samplings,
  `random.seed(3)`), which depends on the gallery order and therefore on the manifest.

### Market-1501 — exact (order manifest)
* Source: Zheng et al., "Scalable Person Re-identification: A Benchmark", ICCV 2015, `Market-1501-v15.09.15.zip`
  from the authors' project page (https://zheng-lab-anu.github.io/Project/project_reid.html; check current
  availability). Research use only.
* Raw layout: `Market-1501-v15.09.15/{query,bounding_box_test}/<pid>_c<cam>s<seq>_<frame>_<box>.jpg`.
* `python tools/prepare_market1501.py --src /path/to/Market-1501-v15.09.15 --out $DATA_ROOT`
* Junk images (`-1_*`) dropped, distractors (`0000_*`) kept; camid = cam − 1; clothes_id = −1.

### MSMT17 — exact
* Source: Wei et al., "Person Transfer GAN to Bridge Domain Gap for Person Re-Identification", CVPR 2018.
  `MSMT17_V1` (not V2), on request with a signed agreement: https://www.pkuvmc.com/dataset.html.
  Non-commercial research only; no redistribution.
* Raw layout: `MSMT17_V1/{test/<pid>/*.jpg, list_query.txt, list_gallery.txt}`.
* `python tools/prepare_msmt17.py --src /path/to/MSMT17_V1 --out $DATA_ROOT`
* Rows in list-file order; camid = the camera field of the file name (not shifted).

### Celeb-reID — exact (order manifest)
* Source: Huang et al., "Celebrities-ReID: A Benchmark for Clothes Variation in Long-Term Person
  Re-Identification", IJCNN 2019. https://github.com/Huang-3/Celeb-reID (download links in the README). Images
  are web images of celebrities; research use only.
* Raw layout: `Celeb-reID/{query,gallery,train}/<id>_<n>_<x>.jpg` (use `Celeb-reID`, not `Celeb-reID-light`).
* `python tools/prepare_celebreid.py --src /path/to/Celeb-reID --out $DATA_ROOT`
* The `pid` column is a string ending in `/<id>` (the evaluator parses the trailing id); camid = clothes_id = −1.

### CCDA — exact (source to be confirmed by the authors)
* Source: **TODO (authors)** — we found only a repackaged `CCDA.zip` (`CCDA/{query,gallery,train}/`) on our
  machines; add the official link, citation and terms here before release.
* Raw layout: `CCDA/{query,gallery}/<id>_<n>_<x>.jpg` (1455 query, 100 gallery images).
* `python tools/prepare_ccda.py --src /path/to/CCDA --out $DATA_ROOT`
* Quirk kept from the original pack: camid = (first digit of the second file-name field) − 1 and clothes_id = 1 for
  every image. The camid enters the same-camera filter of the metric, so do not "fix" it if you want the paper
  numbers.

### DeepChange — exact
* Source: Xu et al., "DeepChange: A Long-Term Person Re-Identification Benchmark with Clothes Change", ICCV 2023.
  https://github.com/PengBoXiangShang/deepchange (request form). Non-commercial research only.
* Raw layout: `DeepChange/{test-set-query,test-set-gallery}/*.jpg` and `test-set-{query,gallery}-bbox.txt`
  (unzip `test-set-*.zip` first).
* `python tools/prepare_deepchange.py --src /path/to/DeepChange --out $DATA_ROOT`
* Labels as Simple-CCReID `DeepChange` (list order; camid = tracklet id; clothes = person + date). Only used in
  the `body_reid` run order (it is evaluated, not reported).

### CCVID (frame-level `ccvid_test` and temporal `ccvid_vid_test`) — exact
* Source: Gu et al., "Clothes-Changing Person Re-identification with RGB Modality Only", CVPR 2022 (CAL).
  Download links in https://github.com/guxinqian/Simple-CCReID. Research use only.
* Raw layout: `CCVID/{query.txt,gallery.txt,session1,session2,session3}/<pid>_<cam>/<frame>.jpg`.
* `python tools/prepare_ccvid.py --src /path/to/CCVID --out $DATA_ROOT` (writes both packs; `--which image|video`)
* Labels as Simple-CCReID `CCVID`; clips from `_recombination_for_testset(seq_len=16, stride=4)`.

### CCPG — exact (test subjects 100–199)
* Source: Li et al., "An In-Depth Exploration of Person Re-Identification and Gait Recognition in
  Cloth-Changing Conditions", CVPR 2023. https://github.com/BNU-IVC/CCPG — not public; request access with the
  signed agreement. Do not redistribute.
* Raw layout: `CCPG_D_MASK_FACE_SHOE/<subject>/<seq_type>/<view>/*.jpg` (the RGB release with face and shoes
  masked); optionally `CCPG_G_SIL/` for silhouettes.
* `python tools/prepare_ccpg.py --src /path/to/CCPG_D_MASK_FACE_SHOE --out $DATA_ROOT --subjects 100-199`
  (drop `--subjects` to convert all 200 subjects; `--sil_src /path/to/CCPG_G_SIL` also writes
  `*-aligned-sils.pkl`, which the evaluator does not read).
* Same resize/pad as the OpenGait/BigGait pretreatment script that built our pickles (OpenCV read, height 256,
  centre pad/crop to 128 wide, BGR→RGB).
  Non-image files are skipped (our copy of the release has an empty `185/U0_D0/10_0/output_video.mp4`).
  Verified on the 8178 `*-aligned-rgbs.pkl` of subjects 100–199 (every array identical); `*-ratios.pkl` and
  silhouettes are written but were not compared (not used by the evaluator).

### WebBody test (`webbody_test/webbody_test_25`) — exact (order manifest), data not public
* WebBody is the authors' web-collected dataset (SapiensID). The test images (`webbody_test_25`: 4000 subjects,
  48341 probe and 48283 gallery 384×384 crops) are not on a public download page. **TODO (authors):** state how
  (or whether) the test images can be requested; until then this row of Tab. 2 cannot be reproduced by third
  parties.
* Raw layout: `webbody_test_25/{probes,gallery}/<subject>/<n>_<image id>.jpg`.
* `python tools/prepare_webbody.py --src /path/to/webbody_test_25 --out $DATA_ROOT`

### Face verification (LFW, AgeDB-30, CFP-FP, CPLFW, CALFW) — lfw / agedb_30 / cfp_fp exact, cplfw / calfw unverified
* Sources: LFW (Huang et al. 2007, http://vis-www.cs.umass.edu/lfw/), AgeDB (Moschoglou et al. 2017),
  CFP (Sengupta et al. 2016, http://www.cfpw.io/), CPLFW / CALFW (Zheng & Deng, http://whdeng.cn/CPLFW,
  http://whdeng.cn/CALFW). Each has its own research-only terms.
* We use the standard 112×112 aligned `.bin` files distributed with the InsightFace training sets (InsightFace
  dataset zoo, https://github.com/deepinsight/insightface/tree/master/recognition/_datasets_; e.g. `faces_emore`
  contains all five; `ms1m-retinaface-t1` contains `lfw`, `cfp_fp`, `agedb_30`).
* `python tools/prepare_facerec_val.py --src /folder/with/bins --out $DATA_ROOT`
* lfw / agedb_30 / cfp_fp: converted from `ms1m-retinaface-t1/*.bin` and matched exactly. cplfw / calfw: no
  `.bin` was on our machines; the converter is the same code path, and `tools/check_pack.py --pixels` tells you
  whether your `.bin` gives the paper pack (`is_same` is stored as int64 for these two, as in our packs).
  The packs we used came from the CVLface evaluation toolkit (https://github.com/mk-minchul/CVLface,
  `docs/pages/eval_datasets.md`, password on request), which is an alternative source.

## Provenance of the original packs (for maintainers)

The scripts that wrote the HF packs themselves were not found (they were built on another machine in 2024). The
label logic of LTCC, PRCC, DeepChange and CCVID matches Simple-CCReID's dataset classes
(https://github.com/guxinqian/Simple-CCReID, Apache-2.0) exactly; Market-1501, MSMT17, Celeb-reID, CCDA, WebBody
and the face sets were reconstructed from the packs and then checked as above. The CCPG pickles were written by
`datasets/pretreatment_rgb.py` of the authors' BigGait/OpenGait fork. The manifests were generated from the
`path` column of the paper packs.
