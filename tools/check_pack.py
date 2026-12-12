"""Check prepared evaluation packs against the fingerprints of the packs used for the paper.

    python tools/check_pack.py --data_root <data_root>                 # labels + order + metadata (fast)
    python tools/check_pack.py --data_root <data_root> --pixels        # also every decoded image (slow)
    python tools/check_pack.py --data_root <data_root> --packs ltcc_test prcc_test

Fingerprints (``tools/manifests/fingerprints.json``):
  rows      number of rows
  labels    sha256 over the label columns in row order (path/pid/camid/clothes_id[/track_id], or index/is_same)
  meta      sha256 of ``repr(torch.load(metadata.pt))`` (insertion order, tuples vs lists and values all count)
  pixels    sha256 over the per-row md5 of the decoded RGB image (shape + bytes), in row order
For CCPG: ``files`` (number of ``*-aligned-rgbs.pkl`` of subjects 100-199) and ``pixels`` (sha256 over the
sorted relative paths + md5 of each array's shape/dtype/bytes).

Image bytes are not compared: PNG encoding can differ between Pillow/zlib versions while the pixels are the same.
JPEG decoding can differ between libjpeg versions; if only ``pixels`` mismatches, compare Pillow versions first.
``--write`` (maintainers) recomputes the fingerprints from the given data root.
"""
import argparse
import glob
import hashlib
import json
import os
import pickle
from multiprocessing import Pool

import numpy as np

FP_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'manifests', 'fingerprints.json')
REID_PACKS = ['ltcc_test', 'prcc_test', 'market_1501_test', 'msmt17_test', 'CelebReID_test', 'ccda_test',
              'deepchange_test', 'ccvid_test', 'ccvid_vid_test', 'webbody_test/webbody_test_25']
FACE_PACKS = ['facerec_val/' + n for n in ['lfw', 'agedb_30', 'cfp_fp', 'cplfw', 'calfw']]
CCPG = 'CCPG-end2end-pkl-pad_and_resize'


def _sha(lines):
    h = hashlib.sha256()
    for l in lines:
        h.update((l + '\n').encode())
    return h.hexdigest()


def _px_range(args):
    path, lo, hi = args
    import io
    from datasets import Dataset
    from PIL import Image
    tab = Dataset.load_from_disk(path).data.table.column('image')
    out = []
    for i in range(lo, hi):
        cell = tab[i].as_py()
        a = np.asarray(Image.open(io.BytesIO(cell['bytes'])).convert('RGB'))
        out.append(hashlib.md5(str(a.shape).encode() + a.tobytes()).hexdigest())
    return out


def hf_fingerprint(path, pixels, num_proc):
    import torch
    from datasets import Dataset
    ds = Dataset.load_from_disk(path)
    cols = [c for c in ds.column_names if c != 'image']
    sub = ds.select_columns(cols)
    data = {c: sub[c] for c in cols}
    if 'is_same' in cols:
        key = ['index', 'is_same']
    else:
        key = [c for c in ['track_id', 'path', 'pid', 'camid', 'clothes_id'] if c in cols]
        assert data['index'] == list(range(len(ds)))
    fp = {'rows': len(ds), 'columns': cols,
          'labels': _sha('\t'.join(str(data[c][i]) for c in key) for i in range(len(ds)))}
    mp = os.path.join(path, 'metadata.pt')
    if os.path.exists(mp):
        fp['meta'] = hashlib.sha256(repr(torch.load(mp)).encode()).hexdigest()
    if pixels:
        step = max(1, (len(ds) + num_proc * 4 - 1) // (num_proc * 4))
        with Pool(num_proc) as pool:
            parts = pool.map(_px_range, [(path, lo, min(len(ds), lo + step)) for lo in range(0, len(ds), step)])
        fp['pixels'] = _sha(h for part in parts for h in part)
    return fp


def _pkl_md5(f):
    with open(f, 'rb') as fh:
        a = np.asarray(pickle.load(fh))
    return hashlib.md5(f'{a.shape}{a.dtype}'.encode() + a.tobytes()).hexdigest()


def ccpg_fingerprint(path, pixels, num_proc):
    files = sorted(f for f in glob.glob(os.path.join(path, '**', '*-aligned-rgbs.pkl'), recursive=True)
                   if 100 <= int(os.path.relpath(f, path).split(os.sep)[0]) <= 199)
    rels = [os.path.relpath(f, path).replace(os.sep, '/') for f in files]
    fp = {'files': len(files), 'paths': _sha(rels)}
    if pixels:
        with Pool(num_proc) as pool:
            md5s = pool.map(_pkl_md5, files, chunksize=8)
        fp['pixels'] = _sha(r + '\t' + m for r, m in zip(rels, md5s))
    return fp


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data_root', required=True)
    p.add_argument('--packs', nargs='+', default=REID_PACKS + FACE_PACKS + [CCPG])
    p.add_argument('--pixels', action='store_true')
    p.add_argument('--num_proc', type=int, default=8)
    p.add_argument('--write', action='store_true', help='(maintainers) store the computed fingerprints')
    args = p.parse_args()
    ref = json.load(open(FP_FILE)) if os.path.exists(FP_FILE) else {}
    ok = True
    for name in args.packs:
        path = os.path.join(args.data_root, name)
        if not os.path.exists(path):
            print(f'{name:32s} MISSING ({path})')
            continue
        fp = (ccpg_fingerprint if name == CCPG else hf_fingerprint)(path, args.pixels, args.num_proc)
        if args.write:
            ref[name] = dict(ref.get(name, {}), **fp)
            print(f'{name:32s} recorded {fp}')
            continue
        exp = ref.get(name)
        if exp is None:
            print(f'{name:32s} no reference fingerprint')
            continue
        bad = [k for k in fp if k in exp and fp[k] != exp[k]]
        ok &= not bad
        checked = [k for k in fp if k in exp]
        print(f'{name:32s} {"OK" if not bad else "MISMATCH " + ",".join(bad)}  (checked: {",".join(checked)})')
    if args.write:
        os.makedirs(os.path.dirname(FP_FILE), exist_ok=True)
        with open(FP_FILE, 'w') as f:
            json.dump(ref, f, indent=1, sort_keys=True)
    raise SystemExit(0 if ok else 1)


if __name__ == '__main__':
    main()
