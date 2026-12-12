import os
import numpy as np
import torch
import time
from ..error_analysis import save_pair_figure, save_pair_figure_from_data
try:
    import metric
except:
    from . import metric

def evaluate(
        embeddings,
        image_paths,
        images,
        pids,
        camids,
        clothes_ids,
        meta,
        error_mining_config=None,
):
    
    query_index = [i for i, x in enumerate(meta['full_meta_data_label']) if x == 'query']
    gallery_index = [i for i, x in enumerate(meta['full_meta_data_label']) if x == 'gallery']
    print('Number of query: ', len(query_index))
    print('Number of gallery: ', len(gallery_index))
    assert len(embeddings) == len(query_index) + len(gallery_index)

    qf = embeddings[query_index]
    gf = embeddings[gallery_index]
    q_pids = pids[query_index]
    g_pids = pids[gallery_index]
    q_camids = camids[query_index]
    g_camids = camids[gallery_index]
    q_clothes_ids = clothes_ids[query_index]
    g_clothes_ids = clothes_ids[gallery_index]

    # Compute distance matrix between query and gallery
    m, n = qf.size(0), gf.size(0)
    distmat = torch.zeros((m,n))
    qf, gf = qf.to('cuda' if torch.cuda.is_available() else 'cpu'), gf.to('cuda' if torch.cuda.is_available() else 'cpu')
    # Cosine similarity
    for i in range(m):
        distmat[i] = (- torch.mm(qf[i:i+1], gf.t())).cpu()
    distmat = distmat.numpy()
    q_pids, q_camids, q_clothes_ids = q_pids.numpy(), q_camids.numpy(), q_clothes_ids.numpy()
    g_pids, g_camids, g_clothes_ids = g_pids.numpy(), g_camids.numpy(), g_clothes_ids.numpy()
    q_image_paths = [image_paths[i] for i in query_index]
    g_image_paths = [image_paths[i] for i in gallery_index]
    q_images = images[query_index] if images is not None else None
    g_images = images[gallery_index] if images is not None else None

    results = {}

    # cmc, mAP = metric.evaluate(distmat, q_pids, g_pids, q_camids, g_camids)
    from .metric_gpu import evaluate as evaluate_gpu
    cmc, mAP = evaluate_gpu(distmat, q_pids, g_pids, q_camids, g_camids)
    results['overall_top1'] = cmc[0]
    results['overall_top5'] = cmc[4]
    results['overall_top10'] = cmc[9]
    results['overall_top20'] = cmc[19]
    results['overall_mAP'] = mAP

    # multiply by 100
    for k, v in results.items():
        results[k] = v * 100

    _save_retrieval_false_positives(
        distmat=distmat,
        q_pids=q_pids,
        g_pids=g_pids,
        q_camids=q_camids,
        g_camids=g_camids,
        q_image_paths=q_image_paths,
        g_image_paths=g_image_paths,
        q_images=q_images,
        g_images=g_images,
        cfg=error_mining_config,
    )

    return results


def _save_retrieval_false_positives(
    distmat,
    q_pids,
    g_pids,
    q_camids,
    g_camids,
    q_image_paths,
    g_image_paths,
    q_images,
    g_images,
    cfg,
):
    if cfg is None or not cfg.get("enabled", False):
        return

    max_pairs = int(cfg.get("max_pairs", 100))
    output_dir = cfg.get("output_dir", "")
    if not output_dir:
        print("Error mining (Market1501): skipped (missing output_dir).")
        return
    os.makedirs(output_dir, exist_ok=True)

    candidates = []
    for q_idx in range(distmat.shape[0]):
        sorted_gallery = np.argsort(distmat[q_idx])
        for g_idx in sorted_gallery:
            same_pid = g_pids[g_idx] == q_pids[q_idx]
            same_cam = g_camids[g_idx] == q_camids[q_idx]
            if same_pid and same_cam:
                continue  # junk in standard reID evaluation
            is_false_positive = g_pids[g_idx] != q_pids[q_idx]
            if is_false_positive:
                candidates.append((q_idx, int(g_idx), float(distmat[q_idx, g_idx])))
            break

    if not candidates:
        print(f"Error mining (Market1501): no top-1 false positives found (num_query={distmat.shape[0]}).")
        return

    candidates.sort(key=lambda x: x[2])  # most similar mistakes first
    candidates = candidates[:max_pairs]
    saved = 0
    failed = 0
    for rank, (q_idx, g_idx, score) in enumerate(candidates):
        q_path = str(q_image_paths[q_idx]) if len(q_image_paths) > q_idx else ""
        g_path = str(g_image_paths[g_idx]) if len(g_image_paths) > g_idx else ""
        out_path = os.path.join(
            output_dir,
            f"fp_{rank:04d}_query_{q_idx:05d}_gallery_{g_idx:05d}_dist_{score:.4f}.png",
        )
        detail_lines = [
            f"query_index={q_idx}, gallery_index={g_idx}",
            f"distance={score:.4f}",
            f"query_pid={int(q_pids[q_idx])}, gallery_pid={int(g_pids[g_idx])}",
            f"query_camid={int(q_camids[q_idx])}, gallery_camid={int(g_camids[g_idx])}",
            f"query_path={q_path}",
            f"gallery_path={g_path}",
        ]
        saved_ok = False
        if q_path and g_path:
            saved_ok = save_pair_figure(
                left_image_path=q_path,
                right_image_path=g_path,
                output_path=out_path,
                title="Market1501 retrieval false positive (top-1)",
                left_caption="Probe (query)",
                right_caption="Top-1 retrieved gallery",
                detail_lines=detail_lines,
            )
        if (not saved_ok) and (q_images is not None) and (g_images is not None):
            saved_ok = save_pair_figure_from_data(
                left_image_data=q_images[q_idx],
                right_image_data=g_images[g_idx],
                output_path=out_path,
                title="Market1501 retrieval false positive (top-1)",
                left_caption="Probe (query)",
                right_caption="Top-1 retrieved gallery",
                detail_lines=detail_lines,
            )
        saved += int(saved_ok)
        failed += int(not saved_ok)
    summary_path = os.path.join(output_dir, "summary.txt")
    with open(summary_path, "w") as f:
        f.write(f"num_queries={distmat.shape[0]}\n")
        f.write(f"num_candidates={len(candidates)}\n")
        f.write(f"saved={saved}\n")
        f.write(f"failed={failed}\n")
    print(f"Error mining (Market1501): saved {saved}/{len(candidates)} pairs to {output_dir} (failed={failed})")