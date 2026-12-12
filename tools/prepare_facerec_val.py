"""Build ``<out>/facerec_val/{lfw,agedb_30,cfp_fp,cplfw,calfw}`` from InsightFace-style ``.bin`` files.

--src: folder with any of ``lfw.bin agedb_30.bin cfp_fp.bin cplfw.bin calfw.bin`` (the 112x112 aligned
validation files shipped with the InsightFace / AdaFace training sets, e.g. ``faces_emore``,
``ms1m-retinaface-t1`` or ``faces_webface_112x112``).

A ``.bin`` is ``pickle((list_of_encoded_images, issame_list))`` with images ordered pair-wise
(``2*i, 2*i+1`` = pair ``i``). Each image becomes one row: ``image`` (decoded RGB, stored as PNG), ``index`` =
row number, ``is_same`` = ``issame_list[row // 2]``. ``is_same`` is ``bool`` for lfw/agedb_30/cfp_fp and
``int64`` for cplfw/calfw, matching the released packs (the evaluator treats both the same).
"""
import argparse
import io
import os
import pickle
import shutil

INT_LABEL = {'cplfw', 'calfw'}
ALL = ['lfw', 'agedb_30', 'cfp_fp', 'cplfw', 'calfw']


def _gen(shards, bin_path, dtype):
    from PIL import Image
    with open(bin_path, 'rb') as f:
        bins, issame = pickle.load(f, encoding='bytes')
    for lo, hi in shards:
        for i in range(lo, hi):
            img = Image.open(io.BytesIO(bytes(bins[i]))).convert('RGB')
            s = bool(issame[i // 2])
            yield {'image': img, 'index': i, 'is_same': int(s) if dtype == 'int64' else s}


def convert(name, bin_path, out_dir, num_proc):
    from datasets import Dataset, Features, Image as HFImage, Value
    with open(bin_path, 'rb') as f:
        bins, issame = pickle.load(f, encoding='bytes')
    n = len(bins)
    assert n == 2 * len(issame), (n, len(issame))
    del bins
    dtype = 'int64' if name in INT_LABEL else 'bool'
    step = (n + num_proc * 8 - 1) // (num_proc * 8)
    shards = [(lo, min(n, lo + step)) for lo in range(0, n, step)]
    feats = Features({'image': HFImage(), 'index': Value('int64'), 'is_same': Value(dtype)})
    cache = out_dir.rstrip('/') + '.hf_cache'
    try:
        ds = Dataset.from_generator(_gen, features=feats, cache_dir=cache,
                                    gen_kwargs={'shards': shards, 'bin_path': bin_path, 'dtype': dtype},
                                    num_proc=num_proc if num_proc > 1 else None)
        assert ds['index'] == list(range(n))
        ds.save_to_disk(out_dir, num_shards=1)
    finally:
        shutil.rmtree(cache, ignore_errors=True)
    print(f'{name}: {n} images / {n // 2} pairs -> {out_dir}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--src', required=True)
    p.add_argument('--out', required=True, help='data root; packs go to <out>/facerec_val/<name>')
    p.add_argument('--names', nargs='+', default=ALL, choices=ALL)
    p.add_argument('--num_proc', type=int, default=8)
    p.add_argument('--overwrite', action='store_true')
    args = p.parse_args()
    for name in args.names:
        b = os.path.join(args.src, name + '.bin')
        if not os.path.exists(b):
            print(f'skip {name}: {b} not found')
            continue
        out = os.path.join(args.out, 'facerec_val', name)
        if os.path.exists(out) and os.listdir(out) and not args.overwrite:
            raise SystemExit(f'{out} exists; pass --overwrite')
        convert(name, b, out, args.num_proc)


if __name__ == '__main__':
    main()
