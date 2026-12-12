"""Build ``<out>/prcc_test`` from the official PRCC release.

--src: the ``prcc`` folder (contains ``rgb/test/{A,B,C}/<pid>/*.jpg``).

Labels follow Simple-CCReID ``data/datasets/prcc.py`` (``PRCC._process_dir_test``; Apache-2.0,
https://github.com/guxinqian/Simple-CCReID), which built the original pack: gallery = camera A, query_same =
B, query_diff = C; pid = folder id; camid A/B/C = 0/1/2; clothes_id = 2*label (A, B) or 2*label+1 (C), label =
rank of the pid among the sorted ``A`` folders; ``gallery_idx`` = 10 single-shot gallery samplings with
``random.seed(3)``. The original listed files with an unsorted ``glob``, so the row order is pinned by
``tools/manifests/prcc_test.txt.gz``.

Portions adapted from Simple-CCReID (Apache License 2.0, see THIRD_PARTY_NOTICES.md); modified for this release.
"""
import os
import random

import _prep_common as C


def main():
    args = C.base_parser(__doc__, 'prcc_test').parse_args()
    meta_root = args.meta_root or C.LEGACY_REID_ROOT + '/prcc'
    manifest = C.load_manifest(args.pack_name, args.no_manifest)
    test = os.path.join(args.src, 'rgb', 'test')
    pid_container = sorted(int(os.path.basename(d)) for d in C.glob.glob(os.path.join(test, 'A', '*')))
    pid2label = {p: i for i, p in enumerate(pid_container)}
    cam2label = {'A': 0, 'B': 1, 'C': 2}
    by_cam = {}
    for cam in ['A', 'B', 'C']:
        files = C.glob_files(os.path.join(test, cam, '*', '*.jpg'))
        files = C.order_by_manifest(files, lambda x: C.rel(x, args.src), manifest)
        rows = []
        for x in files:
            pid = int(os.path.basename(os.path.dirname(x)))
            cid = pid2label[pid] * 2 + (1 if cam == 'C' else 0)
            rows.append({'abs_path': x, 'path': C.rel(x, args.src), 'pid': pid, 'camid': cam2label[cam],
                         'clothes_id': cid})
        by_cam[cam] = rows
    gallery, query_same, query_diff = by_cam['A'], by_cam['B'], by_cam['C']

    pid2imgidx = {}
    for idx, r in enumerate(gallery):
        pid2imgidx.setdefault(r['pid'], []).append(idx)
    gallery_idx = {}
    random.seed(3)
    for idx in range(10):
        gallery_idx[idx] = [random.choice(pid2imgidx[pid]) for pid in pid2imgidx]

    rows = query_same + query_diff + gallery
    C.check_manifest_complete(rows, manifest)
    meta = C.reid_meta([('query_same', query_same), ('query_diff', query_diff), ('gallery', gallery)],
                       lambda r: meta_root + '/' + r['path'], num_pids=len(pid_container),
                       extra={'num_clothes': 2 * len(pid_container), 'gallery_idx': gallery_idx})
    C.write_pack(rows, meta, C.out_dir_for(args), ['path', 'pid', 'camid', 'clothes_id'],
                 {'path': 'string', 'pid': 'int64', 'camid': 'int64', 'clothes_id': 'int64'},
                 args.num_proc, args.labels_only)


if __name__ == '__main__':
    main()
