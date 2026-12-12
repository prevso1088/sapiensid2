"""Build ``<out>/msmt17_test`` from the official MSMT17 (V1) release.

--src: the ``MSMT17_V1`` folder (contains ``test/``, ``list_query.txt``, ``list_gallery.txt``).

Labels (reconstructed from the original pack; the script that built it was not found): rows in the order of
``list_query.txt`` then ``list_gallery.txt``; pid = the list label, camid = the 2-digit camera field of the file
name (not shifted), clothes_id = -1; ``num_pids`` = #query ids + #gallery ids.
"""
import os

import _prep_common as C


def read_list(src, name):
    rows = []
    with open(os.path.join(src, name)) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            p, pid = line.split()
            path = 'test/' + p
            rows.append({'abs_path': os.path.join(src, path), 'path': path, 'pid': int(pid),
                         'camid': int(os.path.basename(p).split('_')[2]), 'clothes_id': -1})
    return rows


def main():
    args = C.base_parser(__doc__, 'msmt17_test').parse_args()
    meta_root = args.meta_root or C.LEGACY_REID_ROOT + '/MSMT17_V1'
    query, gallery = read_list(args.src, 'list_query.txt'), read_list(args.src, 'list_gallery.txt')
    num_pids = len({r['pid'] for r in query}) + len({r['pid'] for r in gallery})
    meta = C.reid_meta([('query', query), ('gallery', gallery)], lambda r: meta_root + '/' + r['path'], num_pids)
    C.write_pack(query + gallery, meta, C.out_dir_for(args), ['path', 'pid', 'camid', 'clothes_id'],
                 {'path': 'string', 'pid': 'int64', 'camid': 'int64', 'clothes_id': 'int64'},
                 args.num_proc, args.labels_only)


if __name__ == '__main__':
    main()
