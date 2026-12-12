# CCPG evaluation protocol ported from OpenGait (https://github.com/ShiqiYu/OpenGait, commit f754f6f).
# OpenGait states that its code is for academic purposes only and may not be used commercially.
# Kept isolated in this sub-package; see NOTICE in this folder and THIRD_PARTY_NOTICES.md.
"""CCPG retrieval helpers. Pairwise scoring uses cosine distance (see evaluate.PAIRWISE_METRIC) on L2-normalized embeddings, consistent with other body ReID evaluators."""

import numpy as np
import torch
import torch.nn.functional as F


def de_diag(acc, each_angle=False):
    """Exclude identical-view cases: mean over probe views of off-diagonal gallery accuracy."""
    dividend = acc.shape[1] - 1.0
    result = np.sum(acc - np.diag(np.diag(acc)), 1) / dividend
    if not each_angle:
        result = np.mean(result)
    return result


def cuda_dist_2d(x, y, metric="cos", device=None):
    """Pairwise distance between two (N, D) numpy arrays. Smaller is more similar. Default cos for CCPG."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_t = torch.from_numpy(np.asarray(x, dtype=np.float32)).to(device)
    y_t = torch.from_numpy(np.asarray(y, dtype=np.float32)).to(device)
    if metric == "cos":
        x_t = F.normalize(x_t, p=2, dim=1)
        y_t = F.normalize(y_t, p=2, dim=1)
        return 1.0 - torch.mm(x_t, y_t.t())
    # Euclidean (same ordering as on L2-normalized vectors as cosine when both normalized)
    xx = (x_t**2).sum(1, keepdim=True)
    yy = (y_t**2).sum(1, keepdim=True).t()
    d = xx + yy - 2.0 * torch.mm(x_t, y_t.t())
    return torch.sqrt(torch.clamp(d, min=0.0))


def evaluate_many(distmat, q_pids, g_pids, q_camids, g_camids, max_rank=50):
    """OpenGait opengait/evaluation/metric.evaluate_many (ported for numpy 2D distmat)."""
    num_q, num_g = distmat.shape
    if num_g < max_rank:
        max_rank = num_g
    indices = np.argsort(distmat, axis=1)
    matches = (g_pids[indices] == q_pids[:, np.newaxis]).astype(np.int32)

    all_cmc = []
    all_AP = []
    all_INP = []
    num_valid_q = 0.0
    for q_idx in range(num_q):
        q_pid = q_pids[q_idx]
        q_camid = q_camids[q_idx]

        order = indices[q_idx]
        remove = (g_pids[order] == q_pid) & (g_camids[order] == q_camid)
        keep = np.invert(remove)

        orig_cmc = matches[q_idx][keep]
        if not np.any(orig_cmc):
            continue

        cmc = orig_cmc.cumsum()
        pos_idx = np.where(orig_cmc == 1)
        max_pos_idx = np.max(pos_idx)
        inp = cmc[max_pos_idx] / (max_pos_idx + 1.0)
        all_INP.append(inp)

        cmc[cmc > 1] = 1
        all_cmc.append(cmc[:max_rank])
        num_valid_q += 1.0

        num_rel = orig_cmc.sum()
        tmp_cmc = orig_cmc.cumsum()
        tmp_cmc = [x / (i + 1.0) for i, x in enumerate(tmp_cmc)]
        tmp_cmc = np.asarray(tmp_cmc) * orig_cmc
        AP = tmp_cmc.sum() / num_rel
        all_AP.append(AP)

    assert num_valid_q > 0, "Error: all query identities do not appear in gallery"

    all_cmc = np.asarray(all_cmc).astype(np.float32)
    all_cmc = all_cmc.sum(0) / num_valid_q
    mAP = np.mean(all_AP)
    mINP = np.mean(all_INP)
    return all_cmc, mAP, mINP
