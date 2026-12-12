"""Build ``<out>/CelebReID_test`` from the official Celeb-reID release.

--src: the ``Celeb-reID`` folder (contains ``query/`` and ``gallery/`` with ``<id>_<n>_<x>.jpg``).

Labels (reconstructed from the original pack; the script that built it was not found): the ``pid`` column is a
string ``celeb_<meta_root>/Celeb-reID/<split>/<id>`` (the evaluator uses only the trailing ``<id>``), camid =
clothes_id = -1, ``path`` = ``Celeb-reID/<split>/<file>``; ``num_pids`` = number of distinct ids. The
original listed files with an unsorted ``glob``, so the row order is pinned by
``tools/manifests/CelebReID_test.txt.gz``.
"""
import os

import _prep_common as C


def main():
    args = C.base_parser(__doc__, 'CelebReID_test').parse_args()
    meta_root = args.meta_root or C.LEGACY_REID_ROOT
    manifest = C.load_manifest(args.pack_name, args.no_manifest)

    def split(d):
        rows = []
        for x in C.glob_files(os.path.join(args.src, d, '*.jpg')):
            path = 'Celeb-reID/' + C.rel(x, args.src)
            pid = 'celeb_' + meta_root + '/Celeb-reID/' + d + '/' + os.path.basename(x).split('_')[0]
            rows.append({'abs_path': x, 'path': path, 'pid': pid, 'camid': -1, 'clothes_id': -1})
        return C.order_by_manifest(rows, lambda r: r['path'], manifest)

    query, gallery = split('query'), split('gallery')
    rows = query + gallery
    C.check_manifest_complete(rows, manifest)
    num_pids = len({r['pid'].split('/')[-1] for r in rows})
    meta = C.reid_meta([('query', query), ('gallery', gallery)], lambda r: meta_root + '/' + r['path'], num_pids)
    C.write_pack(rows, meta, C.out_dir_for(args), ['path', 'pid', 'camid', 'clothes_id'],
                 {'path': 'string', 'pid': 'string', 'camid': 'int64', 'clothes_id': 'int64'},
                 args.num_proc, args.labels_only)


if __name__ == '__main__':
    main()
