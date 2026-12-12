"""Build ``<out>/webbody_test/webbody_test_25`` from the WebBody test image folder.

--src: the ``webbody_test_25`` image folder with ``probes/<subject>/<n>_<image id>.jpg`` and
``gallery/<subject>/<n>_<image id>.jpg`` (384x384 crops, 4000 subjects). WebBody is the authors' web-collected
dataset; it is not on a public download page (see docs/datasets.md).

Labels (reconstructed from the original pack; the script that built it was not found): probes then gallery;
pid = rank of the subject folder in the probe order (the gallery uses the same mapping), camid = clothes_id =
-1; ``num_pids`` = #probe subjects + #gallery subjects. The original order came from an unsorted directory
listing, so it is pinned by ``tools/manifests/webbody_test__webbody_test_25.txt.gz``.
"""
import os

import _prep_common as C

LEGACY_META_ROOT = '/ssd2/data/body/validation_sets/webbody_test_25'


def main():
    args = C.base_parser(__doc__, 'webbody_test/webbody_test_25').parse_args()
    meta_root = args.meta_root or LEGACY_META_ROOT
    manifest = C.load_manifest(args.pack_name, args.no_manifest)
    files = {d: C.order_by_manifest(C.glob_files(os.path.join(args.src, d, '*', '*.jpg')),
                                    lambda x: C.rel(x, args.src), manifest) for d in ['probes', 'gallery']}
    pid2label = {}
    for x in files['probes']:
        pid2label.setdefault(os.path.basename(os.path.dirname(x)), len(pid2label))

    def row(x):
        return {'abs_path': x, 'path': C.rel(x, args.src), 'pid': pid2label[os.path.basename(os.path.dirname(x))],
                'camid': -1, 'clothes_id': -1}

    query, gallery = [row(x) for x in files['probes']], [row(x) for x in files['gallery']]
    rows = query + gallery
    C.check_manifest_complete(rows, manifest)
    num_pids = len({r['pid'] for r in query}) + len({r['pid'] for r in gallery})
    meta = C.reid_meta([('query', query), ('gallery', gallery)], lambda r: meta_root + '/' + r['path'], num_pids)
    C.write_pack(rows, meta, C.out_dir_for(args), ['path', 'pid', 'camid', 'clothes_id'],
                 {'path': 'string', 'pid': 'int64', 'camid': 'int64', 'clothes_id': 'int64'},
                 args.num_proc, args.labels_only)


if __name__ == '__main__':
    main()
