# CCPG evaluation protocol ported from OpenGait (https://github.com/ShiqiYu/OpenGait, commit f754f6f).
# OpenGait states that its code is for academic purposes only and may not be used commercially.
# Kept isolated in this sub-package; see NOTICE in this folder and THIRD_PARTY_NOTICES.md.
"""
CCPG evaluation protocol from OpenGait opengait/evaluation/evaluator.py evaluate_CCPG
(commit f754f6f3831e9f83bb28f4e2f63dd43d8bcf9dc4), adapted for 2D sequence embeddings.
"""

import numpy as np

from .metric import cuda_dist_2d, de_diag, evaluate_many

# Cosine distance (1 - similarity) on L2-normalized features; same convention as other body ReID evaluators.
PAIRWISE_METRIC = "cos"


def evaluate_ccpg(
    feature,
    label,
    seq_type,
    view,
    dataset="CCPG",
):
    """
    feature: (N, D) float32 embeddings (one per sequence).
    label: length-N subject id (str or int).
    seq_type: length-N sequence type folder name, e.g. U0_D0_BG.
    view: length-N view folder name, e.g. 03_0 (normalized to 03 like OpenGait).
    """
    label = np.array(label)
    view = [str(v).split("_")[0] for v in view]
    view_np = np.array(view)
    view_list = list(set(view))
    view_list.sort()

    view_num = len(view_list)

    probe_seq_dict = {
        "CCPG": [["U0_D0_BG", "U0_D0"], ["U3_D3"], ["U1_D0"], ["U0_D0_BG"]]
    }
    gallery_seq_dict = {
        "CCPG": [["U1_D1", "U2_D2", "U3_D3"], ["U0_D3"], ["U1_D1"], ["U0_D0"]]
    }
    if dataset not in probe_seq_dict or dataset not in gallery_seq_dict:
        raise KeyError("DataSet %s hasn't been supported !" % dataset)

    num_rank = 5
    acc = np.zeros([len(probe_seq_dict[dataset]), view_num, view_num, num_rank]) - 1.0

    ap_save = []
    cmc_save = []
    minp = []
    for p, probe_seq in enumerate(probe_seq_dict[dataset]):
        gallery_seq = gallery_seq_dict[dataset][p]
        gseq_mask = np.isin(seq_type, gallery_seq)
        gallery_x = feature[gseq_mask, :]
        gallery_y = label[gseq_mask]
        gallery_view = view_np[gseq_mask]

        pseq_mask = np.isin(seq_type, probe_seq)
        probe_x = feature[pseq_mask, :]
        probe_y = label[pseq_mask]
        probe_view = view_np[pseq_mask]

        distmat = cuda_dist_2d(probe_x, gallery_x, metric=PAIRWISE_METRIC).cpu().numpy()
        cmc, ap, inp = evaluate_many(distmat, probe_y, gallery_y, probe_view, gallery_view)
        ap_save.append(ap)
        cmc_save.append(cmc[0])
        minp.append(inp)

    results = {}
    names = ["CL", "UP", "DN", "BG"]
    for i, name in enumerate(names):
        results[f"{name}_rank1_exclude_identical_view"] = float(cmc_save[i] * 100)
        results[f"{name}_mAP_exclude_identical_view"] = float(ap_save[i] * 100)
        results[f"{name}_mINP_exclude_identical_view"] = float(minp[i] * 100)

    for p, probe_seq in enumerate(probe_seq_dict[dataset]):
        gallery_seq = gallery_seq_dict[dataset][p]
        for v1, probe_view in enumerate(view_list):
            for v2, gallery_view in enumerate(view_list):
                gseq_mask = np.isin(seq_type, gallery_seq) & np.isin(view_np, [gallery_view])
                gallery_x = feature[gseq_mask, :]
                gallery_y = label[gseq_mask]

                pseq_mask = np.isin(seq_type, probe_seq) & np.isin(view_np, [probe_view])
                probe_x = feature[pseq_mask, :]
                probe_y = label[pseq_mask]

                dist = cuda_dist_2d(probe_x, gallery_x, metric=PAIRWISE_METRIC)
                idx = dist.sort(1)[1].cpu().numpy()
                acc[p, v1, v2, :] = np.round(
                    np.sum(
                        np.cumsum(
                            np.reshape(probe_y, [-1, 1]) == gallery_y[idx[:, 0:num_rank]],
                            1,
                        )
                        > 0,
                        0,
                    )
                    * 100
                    / dist.shape[0],
                    2,
                )

    for i in range(1):
        for j, name in enumerate(names):
            results[f"{name}_rank1_include_identical_view_mean"] = float(np.mean(acc[j, :, :, i]))
            results[f"{name}_rank1_exclude_identical_view_de_diag"] = float(
                de_diag(acc[j, :, :, i])
            )

    return results
