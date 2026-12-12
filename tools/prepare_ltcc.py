"""Build ``<out>/ltcc_test`` from the official LTCC release.

--src: the ``LTCC_ReID`` folder (contains ``query/`` and ``test/`` with ``<pid>_<cloth>_c<cam>_<frame>.png``).

Labels and order follow Simple-CCReID ``data/datasets/ltcc.py`` (``LTCC._process_dir_test``; Apache-2.0,
https://github.com/guxinqian/Simple-CCReID), which built the original pack: sorted file names, pid = original id,
camid = cam - 1, clothes_id = index of ``<pid>_<cloth>`` among all sorted test clothes.

Portions adapted from Simple-CCReID (Apache License 2.0, see THIRD_PARTY_NOTICES.md); modified for this release.
"""
import os
import re

import _prep_common as C


def main():
    args = C.base_parser(__doc__, 'ltcc_test').parse_args()
    meta_root = args.meta_root or C.LEGACY_REID_ROOT + '/LTCC_ReID'
    q = sorted(C.glob_files(os.path.join(args.src, 'query', '*.png')))
    g = sorted(C.glob_files(os.path.join(args.src, 'test', '*.png')))
    p1 = re.compile(r'(\d+)_(\d+)_c(\d+)')
    p2 = re.compile(r'(\w+)_c')
    clothes = sorted({p2.search(os.path.basename(x)).group(1) for x in q + g})
    pids = {int(p1.search(os.path.basename(x)).group(1)) for x in q + g}
    c2l = {c: i for i, c in enumerate(clothes)}

    def row(x):
        b = os.path.basename(x)
        pid, _, cam = map(int, p1.search(b).groups())
        return {'abs_path': x, 'path': C.rel(x, args.src), 'pid': pid, 'camid': cam - 1,
                'clothes_id': c2l[p2.search(b).group(1)]}

    query, gallery = [row(x) for x in q], [row(x) for x in g]
    meta = C.reid_meta([('query', query), ('gallery', gallery)], lambda r: meta_root + '/' + r['path'],
                       num_pids=len(pids), extra={'num_clothes': len(clothes)})
    C.write_pack(query + gallery, meta, C.out_dir_for(args), ['path', 'pid', 'camid', 'clothes_id'],
                 {'path': 'string', 'pid': 'int64', 'camid': 'int64', 'clothes_id': 'int64'},
                 args.num_proc, args.labels_only)


if __name__ == '__main__':
    main()
