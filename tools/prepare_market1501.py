"""Build ``<out>/market_1501_test`` from the official Market-1501 release.

--src: the ``Market-1501-v15.09.15`` folder (contains ``query/`` and ``bounding_box_test/``).

Labels (reconstructed from the original pack; the script that built it was not found): pid = the 4-digit id
(distractors ``0000`` kept, junk ``-1`` dropped), camid = c - 1, clothes_id = -1; ``num_pids`` = #query ids +
#gallery ids. The original listed files with an unsorted ``glob``, so the row order is pinned by
``tools/manifests/market_1501_test.txt.gz``.
"""
import os
import re

import _prep_common as C


def main():
    args = C.base_parser(__doc__, 'market_1501_test').parse_args()
    meta_root = args.meta_root or C.LEGACY_REID_ROOT + '/Market-1501-v15.09.15'
    manifest = C.load_manifest(args.pack_name, args.no_manifest)
    pat = re.compile(r'([-\d]+)_c(\d)')

    def split(d):
        rows = []
        for x in C.glob_files(os.path.join(args.src, d, '*.jpg')):
            pid, cam = map(int, pat.search(os.path.basename(x)).groups())
            if pid == -1:
                continue
            rows.append({'abs_path': x, 'path': C.rel(x, args.src), 'pid': pid, 'camid': cam - 1,
                         'clothes_id': -1})
        return C.order_by_manifest(rows, lambda r: r['path'], manifest)

    query, gallery = split('query'), split('bounding_box_test')
    rows = query + gallery
    C.check_manifest_complete(rows, manifest)
    num_pids = len({r['pid'] for r in query}) + len({r['pid'] for r in gallery})
    meta = C.reid_meta([('query', query), ('gallery', gallery)], lambda r: meta_root + '/' + r['path'], num_pids)
    C.write_pack(rows, meta, C.out_dir_for(args), ['path', 'pid', 'camid', 'clothes_id'],
                 {'path': 'string', 'pid': 'int64', 'camid': 'int64', 'clothes_id': 'int64'},
                 args.num_proc, args.labels_only)


if __name__ == '__main__':
    main()
