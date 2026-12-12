"""Build ``<out>/ccda_test`` from the CCDA release.

--src: the ``CCDA`` folder (contains ``query/`` and ``gallery/`` with ``<id>_<cam>_<x>.jpg``).

Labels (reconstructed from the original pack; the script that built it was not found): sorted file names,
query then gallery; pid = rank of ``<id>`` in order of first appearance (query first, then gallery);
camid = (first digit of the second file-name field) - 1, e.g. ``13_10_1.jpg`` -> 0, ``13_23_0.jpg`` -> 1 (a quirk of
the original builder, kept so the camera filter of the metric behaves the same); clothes_id = 1 for every image;
``path`` = ``CCDA/<split>/<file>``.
"""
import os

import _prep_common as C


def main():
    args = C.base_parser(__doc__, 'ccda_test').parse_args()
    meta_root = args.meta_root or C.LEGACY_REID_ROOT
    files = {d: sorted(C.glob_files(os.path.join(args.src, d, '*.jpg'))) for d in ['query', 'gallery']}
    pid2label = {}
    for d in ['query', 'gallery']:
        for x in files[d]:
            pid2label.setdefault(os.path.basename(x).split('_')[0], len(pid2label))

    def row(x):
        f = os.path.basename(x).split('_')
        return {'abs_path': x, 'path': 'CCDA/' + C.rel(x, args.src), 'pid': pid2label[f[0]],
                'camid': int(f[1][0]) - 1, 'clothes_id': 1}

    query, gallery = [row(x) for x in files['query']], [row(x) for x in files['gallery']]
    meta = C.reid_meta([('query', query), ('gallery', gallery)], lambda r: meta_root + '/' + r['path'],
                       num_pids=len(pid2label))
    C.write_pack(query + gallery, meta, C.out_dir_for(args), ['path', 'pid', 'camid', 'clothes_id'],
                 {'path': 'string', 'pid': 'int64', 'camid': 'int64', 'clothes_id': 'int64'},
                 args.num_proc, args.labels_only)


if __name__ == '__main__':
    main()
