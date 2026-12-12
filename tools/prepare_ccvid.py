"""Build ``<out>/ccvid_test`` (frame-level, Tab. 2-style image eval) and ``<out>/ccvid_vid_test`` (clips, temporal
eval) from the official CCVID release.

--src: the ``CCVID`` folder (contains ``query.txt``, ``gallery.txt`` and ``session{1,2,3}/<pid>_<cam>/*.jpg``).

Labels follow Simple-CCReID ``data/datasets/ccvid.py`` (Apache-2.0, https://github.com/guxinqian/Simple-CCReID),
which built the original packs: tracklets in the order of ``query.txt`` then ``gallery.txt``, frames sorted;
pid = original id, camid = cam (+12 for session3), clothes_id = index of ``<pid>_<clothes label>`` among the sorted
query+gallery clothes. ``ccvid_test`` has one row per frame. ``ccvid_vid_test`` has one row per frame of every
16-frame clip from ``CCVID._recombination_for_testset(seq_len=16, stride=4)`` (frames can repeat because of loop
padding), with ``track_id`` = clip index; ``path`` = ``CCVID/<session>/<tracklet>/<frame>``.

--which selects the packs (default both); ``--pack_name`` is ignored, use ``--image_pack_name/--video_pack_name``.

Portions adapted from Simple-CCReID (Apache License 2.0, see THIRD_PARTY_NOTICES.md); modified for this release.
"""
import math
import os

import _prep_common as C


def read_tracklets(src, list_name, clothes2label):
    out = []
    with open(os.path.join(src, list_name)) as f:
        for line in f:
            if not line.strip():
                continue
            tpath, pid, clabel = line.rstrip().split()
            frames = sorted(C.glob.glob(os.path.join(src, tpath, '*')))
            session, cam = tpath.split('/')[0], tpath.split('_')[1]
            camid = int(cam) + 12 if session == 'session3' else int(cam)
            out.append((frames, int(pid), camid, clothes2label['{}_{}'.format(pid, clabel)]))
    return out


def clothes2label_test(src):
    clothes = set()
    pids = set()
    for name in ['query.txt', 'gallery.txt']:
        with open(os.path.join(src, name)) as f:
            for line in f:
                if line.strip():
                    tpath, pid, clabel = line.rstrip().split()
                    pids.add(pid)
                    clothes.add('{}_{}'.format(pid, clabel))
    return {c: i for i, c in enumerate(sorted(clothes))}, len(pids)


def recombine(dataset, seq_len=16, stride=4):
    """Verbatim logic of Simple-CCReID CCVID._recombination_for_testset."""
    new = []
    for img_paths, pid, camid, clothes_id in dataset:
        start = len(new)
        for i in range(len(img_paths) // (seq_len * stride)):
            for j in range(stride):
                b = i * (seq_len * stride) + j
                e = (i + 1) * (seq_len * stride)
                clip = img_paths[b:e:stride]
                assert len(clip) == seq_len
                new.append((clip, pid, camid, clothes_id))
        if len(img_paths) % (seq_len * stride) != 0:
            new_stride = (len(img_paths) % (seq_len * stride)) // seq_len
            for i in range(new_stride):
                b = len(img_paths) // (seq_len * stride) * (seq_len * stride) + i
                e = len(img_paths) // (seq_len * stride) * (seq_len * stride) + seq_len * new_stride
                clip = img_paths[b:e:new_stride]
                assert len(clip) == seq_len
                new.append((clip, pid, camid, clothes_id))
            if len(img_paths) % seq_len != 0:
                clip = img_paths[len(img_paths) // seq_len * seq_len:]
                while len(clip) < seq_len:
                    for index in clip:
                        if len(clip) >= seq_len:
                            break
                        clip.append(index)
                assert len(clip) == seq_len
                new.append((clip, pid, camid, clothes_id))
        assert len(new) - start == math.ceil(len(img_paths) / seq_len)
    return new


def main():
    p = C.base_parser(__doc__, 'ccvid_test')
    p.add_argument('--which', choices=['both', 'image', 'video'], default='both')
    p.add_argument('--image_pack_name', default='ccvid_test')
    p.add_argument('--video_pack_name', default='ccvid_vid_test')
    args = p.parse_args()
    meta_root = args.meta_root or C.LEGACY_REID_ROOT
    src = os.path.abspath(args.src)
    c2l, num_pids = clothes2label_test(src)
    query = read_tracklets(src, 'query.txt', c2l)
    gallery = read_tracklets(src, 'gallery.txt', c2l)
    relp = lambda x: 'CCVID/' + C.rel(x, src)
    cols = {'path': 'string', 'pid': 'int64', 'camid': 'int64', 'clothes_id': 'int64'}

    if args.which in ('both', 'image'):
        def frames(tracklets):
            return [{'abs_path': x, 'path': relp(x), 'pid': pid, 'camid': cam, 'clothes_id': cid}
                    for fr, pid, cam, cid in tracklets for x in fr]
        q, g = frames(query), frames(gallery)
        meta = C.reid_meta([('query', q), ('gallery', g)], lambda r: meta_root + '/' + r['path'], num_pids)
        args.pack_name = args.image_pack_name
        C.write_pack(q + g, meta, C.out_dir_for(args), list(cols), cols, args.num_proc, args.labels_only)

    if args.which in ('both', 'video'):
        rq, rg = recombine(query), recombine(gallery)
        clips = rq + rg
        rows, full = [], []
        for t, (clip, pid, cam, cid) in enumerate(clips):
            for x in clip:
                rows.append({'abs_path': x, 'track_id': t, 'path': relp(x), 'pid': pid, 'camid': cam,
                             'clothes_id': cid})
                full.append((meta_root + '/' + relp(x), t, pid, cam, cid, t))
        mp = lambda clip: [meta_root + '/' + relp(x) for x in clip]
        meta = {'full_meta_data': full,
                'full_meta_data_label': ['query'] * len(rq) + ['gallery'] * len(rg),
                'query': [(mp(c[0]), c[1], c[2], c[3]) for c in rq],
                'gallery': [(mp(c[0]), c[1], c[2], c[3]) for c in rg],
                'num_pids': num_pids, 'num_query': len(rq), 'num_gallery': len(rg)}
        args.pack_name = args.video_pack_name
        C.write_pack(rows, meta, C.out_dir_for(args), ['track_id'] + list(cols), dict(cols, track_id='int64'),
                     args.num_proc, args.labels_only)


if __name__ == '__main__':
    main()
