import os
import numpy as np
import torch
try:
    import metric
except:
    from . import metric
from ..error_analysis import save_pair_figure, save_pair_figure_from_data

def evaluate(
        embeddings,
        image_paths,
        images,
        pids,
        camids,
        clothes_ids,
        meta,
        save_artifacts_path,
        error_mining_config=None,
):
    
    query_same_index = [i for i, x in enumerate(meta['full_meta_data_label']) if x == 'query_same']
    query_diff_index = [i for i, x in enumerate(meta['full_meta_data_label']) if x == 'query_diff']
    gallery_index = [i for i, x in enumerate(meta['full_meta_data_label']) if x == 'gallery']
    print('Number of query same: ', len(query_same_index))
    print('Number of query diff: ', len(query_diff_index))
    print('Number of gallery: ', len(gallery_index))
    assert len(embeddings) == len(query_same_index) + len(query_diff_index) + len(gallery_index)

    qsf = embeddings[query_same_index]
    qdf = embeddings[query_diff_index]
    gf = embeddings[gallery_index]
    qs_pids = pids[query_same_index]
    qd_pids = pids[query_diff_index]
    g_pids = pids[gallery_index]
    qs_camids = camids[query_same_index]
    qd_camids = camids[query_diff_index]
    g_camids = camids[gallery_index]
    qs_clothes_ids = clothes_ids[query_same_index]
    qd_clothes_ids = clothes_ids[query_diff_index]
    g_clothes_ids = clothes_ids[gallery_index]

    m, n, k = qsf.size(0), qdf.size(0), gf.size(0)
    distmat_same = torch.zeros((m, k))
    distmat_diff = torch.zeros((n, k))
    qsf, qdf, gf = qsf.to('cuda' if torch.cuda.is_available() else 'cpu'), qdf.to('cuda' if torch.cuda.is_available() else 'cpu'), gf.to('cuda' if torch.cuda.is_available() else 'cpu')
    # Cosine similarity
    for i in range(m):
        distmat_same[i] = (- torch.mm(qsf[i:i+1], gf.t())).cpu()
    for i in range(n):
        distmat_diff[i] = (- torch.mm(qdf[i:i+1], gf.t())).cpu()
    distmat_same = distmat_same.numpy()
    distmat_diff = distmat_diff.numpy()
    qs_image_paths = [image_paths[i] for i in query_same_index]
    qd_image_paths = [image_paths[i] for i in query_diff_index]
    g_image_paths = [image_paths[i] for i in gallery_index]
    qs_images = images[query_same_index] if images is not None else None
    qd_images = images[query_diff_index] if images is not None else None
    g_images = images[gallery_index] if images is not None else None

    if save_artifacts_path:
        to_save = {}
        to_save['distmat_same'] = distmat_same
        to_save['q_pids'] = qs_pids
        to_save['g_pids'] = g_pids
        to_save['q_camids'] = qs_camids
        to_save['g_camids'] = g_camids
        to_save['distmat_diff'] = distmat_diff
        to_save['qd_pids'] = qd_pids
        to_save['g_pids'] = g_pids
        to_save['qd_camids'] = qd_camids
        to_save['g_camids'] = g_camids
        os.makedirs(os.path.dirname(save_artifacts_path), exist_ok=True)
        torch.save(to_save, save_artifacts_path)

    results = {}

    # cmc, mAP = metric.evaluate(distmat_same, qs_pids, g_pids, qs_camids, g_camids)
    from .metric_gpu import evaluate as evaluate_gpu
    cmc, mAP = evaluate_gpu(distmat_same, qs_pids, g_pids, qs_camids, g_camids)
    results['same_clothes_top1'] = cmc[0]
    results['same_clothes_top5'] = cmc[4]
    results['same_clothes_top10'] = cmc[9]
    results['same_clothes_top20'] = cmc[19]
    results['same_clothes_mAP'] = mAP

    # cmc, mAP = metric.evaluate(distmat_diff, qd_pids, g_pids, qd_camids, g_camids)
    cmc, mAP = evaluate_gpu(distmat_diff, qd_pids, g_pids, qd_camids, g_camids)
    results['diff_clothes_top1'] = cmc[0]
    results['diff_clothes_top5'] = cmc[4]
    results['diff_clothes_top10'] = cmc[9]
    results['diff_clothes_top20'] = cmc[19]
    results['diff_clothes_mAP'] = mAP

    # multiply by 100
    for k, v in results.items():
        results[k] = v * 100
        
    _save_retrieval_false_positives(
        distmat=distmat_same,
        tag="same_clothes",
        q_pids=qs_pids.numpy(),
        g_pids=g_pids.numpy(),
        q_camids=qs_camids.numpy(),
        g_camids=g_camids.numpy(),
        q_image_paths=qs_image_paths,
        g_image_paths=g_image_paths,
        q_images=qs_images,
        g_images=g_images,
        cfg=error_mining_config,
    )
    _save_retrieval_false_positives(
        distmat=distmat_diff,
        tag="diff_clothes",
        q_pids=qd_pids.numpy(),
        g_pids=g_pids.numpy(),
        q_camids=qd_camids.numpy(),
        g_camids=g_camids.numpy(),
        q_image_paths=qd_image_paths,
        g_image_paths=g_image_paths,
        q_images=qd_images,
        g_images=g_images,
        cfg=error_mining_config,
    )

    return results


def _save_retrieval_false_positives(
    distmat,
    tag,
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
    if not q_image_paths or not g_image_paths:
        print(f"Error mining (PRCC/{tag}): skipped (missing image paths).")
        return

    max_pairs = int(cfg.get("max_pairs", 100))
    output_dir = cfg.get("output_dir", "")
    if not output_dir:
        print(f"Error mining (PRCC/{tag}): skipped (missing output_dir).")
        return
    output_dir = os.path.join(output_dir, f"prcc_{tag}")
    os.makedirs(output_dir, exist_ok=True)

    candidates = []
    for q_idx in range(distmat.shape[0]):
        sorted_gallery = np.argsort(distmat[q_idx])
        for g_idx in sorted_gallery:
            same_pid = g_pids[g_idx] == q_pids[q_idx]
            same_cam = g_camids[g_idx] == q_camids[q_idx]
            if same_pid and same_cam:
                continue  # junk
            is_false_positive = g_pids[g_idx] != q_pids[q_idx]
            if is_false_positive:
                candidates.append((q_idx, int(g_idx), float(distmat[q_idx, g_idx])))
            break

    if not candidates:
        print(f"Error mining (PRCC/{tag}): no top-1 false positives found.")
        return

    candidates.sort(key=lambda x: x[2])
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
                title=f"PRCC retrieval false positive (top-1) [{tag}]",
                left_caption="Probe (query)",
                right_caption="Top-1 retrieved gallery",
                detail_lines=detail_lines,
            )
        if (not saved_ok) and (q_images is not None) and (g_images is not None):
            saved_ok = save_pair_figure_from_data(
                left_image_data=q_images[q_idx],
                right_image_data=g_images[g_idx],
                output_path=out_path,
                title=f"PRCC retrieval false positive (top-1) [{tag}]",
                left_caption="Probe (query)",
                right_caption="Top-1 retrieved gallery",
                detail_lines=detail_lines,
            )
        saved += int(saved_ok)
        failed += int(not saved_ok)
    summary_path = os.path.join(output_dir, "summary.txt")
    with open(summary_path, "w") as f:
        f.write(f"tag={tag}\n")
        f.write(f"num_queries={distmat.shape[0]}\n")
        f.write(f"num_candidates={len(candidates)}\n")
        f.write(f"saved={saved}\n")
        f.write(f"failed={failed}\n")
    print(f"Error mining (PRCC/{tag}): saved {saved}/{len(candidates)} pairs to {output_dir} (failed={failed})")