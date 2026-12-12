"""Build ``<out>/deepchange_test`` from the official DeepChange release.

--src: the ``DeepChange`` folder (contains ``test-set-query/``, ``test-set-gallery/`` and
``test-set-{query,gallery}-bbox.txt``; unzip ``test-set-*.zip`` first if needed).

Labels follow Simple-CCReID ``data/datasets/deepchange.py`` (Apache-2.0, https://github.com/guxinqian/Simple-CCReID),
which built the original pack: rows in the order of the ``*-bbox.txt`` lists; pid = the ``p<id>`` number (not
relabelled), camid = the tracklet id from the list (DeepChange protocol), clothes_id = index of
``p<id>`` + date among the sorted test clothes; ``path`` = ``DeepChange/<split>/<file>``.

Portions adapted from Simple-CCReID (Apache License 2.0, see THIRD_PARTY_NOTICES.md); modified for this release.
"""
import os

import _prep_common as C


def names(src, f):
    with open(os.path.join(src, f)) as fh:
        return [l.rstrip() for l in fh if l.strip()]


def main():
    args = C.base_parser(__doc__, 'deepchange_test').parse_args()
    meta_root = args.meta_root or C.LEGACY_REID_ROOT
    qn, gn = names(args.src, 'test-set-query-bbox.txt'), names(args.src, 'test-set-gallery-bbox.txt')
    pids, clothes = set(), set()
    for n in qn + gn:
        p = n.split('.')[0].split('_')
        pids.add(int(p[0][1:]))
        clothes.add(p[0] + p[2])
    c2l = {c: i for i, c in enumerate(sorted(clothes))}

    def rows(d, lst):
        out = []
        for n in lst:
            fname, tracklet = n.split(',')[0], int(n.split(',')[1])
            p = n.split('.')[0].split('_')
            path = 'DeepChange/' + d + '/' + fname
            out.append({'abs_path': os.path.join(args.src, d, fname), 'path': path, 'pid': int(p[0][1:]),
                        'camid': tracklet, 'clothes_id': c2l[p[0] + p[2]]})
        return out

    query, gallery = rows('test-set-query', qn), rows('test-set-gallery', gn)
    meta = C.reid_meta([('query', query), ('gallery', gallery)], lambda r: meta_root + '/' + r['path'],
                       num_pids=len(pids), extra={'num_clothes': len(clothes)})
    C.write_pack(query + gallery, meta, C.out_dir_for(args), ['path', 'pid', 'camid', 'clothes_id'],
                 {'path': 'string', 'pid': 'int64', 'camid': 'int64', 'clothes_id': 'int64'},
                 args.num_proc, args.labels_only)


if __name__ == '__main__':
    main()
