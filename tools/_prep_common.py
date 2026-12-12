"""Shared helpers for the ``tools/prepare_<dataset>.py`` converters.

Every image-ReID converter produces the layout read by ``sapiensid2/evaluation/body_*_evaluator.py``:

    <out>/<pack_name>/
        data-00000-of-00001.arrow, dataset_info.json, state.json   # datasets.Dataset.save_to_disk
        metadata.pt                                                  # dict, see build_meta()

Row order matters: SapiensID 2.0 inference is batch-dependent (see docs/reproducibility.md), so a pack must list
the images in exactly the order used for the paper. Where the original packs followed a deterministic rule
(sorted file names, the order of an official list file) the converters re-implement that rule. Where the
original order came from an unsorted ``glob``/``os.listdir`` (file-system dependent), the order is pinned by a
manifest in ``tools/manifests/<pack_name>.txt.gz`` (one ``path`` value per row, no image data).

The original ``metadata.pt`` files store absolute paths of the machine they were built on, e.g.
``/ssd2/data/body/personReID/LTCC_ReID/query/001_1_c11_015833.png``. These strings are labels only (the
evaluators use ``full_meta_data_label`` and the ``pid/camid/clothes_id`` columns, never open the paths), but to
reproduce ``metadata.pt`` exactly we write the same strings by default. ``--meta_root`` changes the prefix.
"""
import argparse
import glob
import gzip
import hashlib
import io
import json
import os
import shutil
import sys

LEGACY_REID_ROOT = '/ssd2/data/body/personReID'  # label prefix of the original metadata.pt files (never accessed)
MANIFEST_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'manifests')


# ----------------------------------------------------------------------------------------------------------------
# CLI

def base_parser(description, default_pack_name):
    p = argparse.ArgumentParser(description=description,
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--src', required=True, help='folder of the official release (see docs/datasets.md)')
    p.add_argument('--out', required=True, help='data root; the pack is written to <out>/<pack_name>')
    p.add_argument('--pack_name', default=default_pack_name)
    p.add_argument('--meta_root', default=None,
                   help='prefix for the path strings stored in metadata.pt (default: the original prefix, which '
                        'reproduces the released metadata.pt exactly; the strings are never opened)')
    p.add_argument('--num_proc', type=int, default=8, help='processes for image encoding')
    p.add_argument('--labels_only', action='store_true',
                   help='write metadata.pt and rows.tsv only (no images); for a quick check of order and labels')
    p.add_argument('--no_manifest', action='store_true',
                   help='ignore tools/manifests/<pack_name>.txt.gz and use sorted order (will NOT reproduce the '
                        'paper order for datasets that need a manifest)')
    p.add_argument('--overwrite', action='store_true')
    return p


def out_dir_for(args):
    out = os.path.join(args.out, args.pack_name)
    if os.path.exists(out) and os.listdir(out) and not args.overwrite:
        sys.exit(f'{out} exists and is not empty; pass --overwrite to replace it')
    return out


# ----------------------------------------------------------------------------------------------------------------
# ordering

def load_manifest(pack_name, disabled=False):
    """Return {path_value: position} from tools/manifests/<pack_name>.txt.gz, or None."""
    if disabled:
        return None
    f = os.path.join(MANIFEST_DIR, pack_name.replace('/', '__') + '.txt.gz')
    if not os.path.exists(f):
        return None
    with gzip.open(f, 'rt', encoding='utf-8') as fh:
        lines = [l.rstrip('\n') for l in fh]
    pos = {}
    for i, l in enumerate(lines):
        pos.setdefault(l, i)  # a value can repeat (e.g. padded clips); the first position orders it
    print(f'[order] using manifest {os.path.relpath(f)} ({len(lines)} rows)')
    return pos


def order_by_manifest(items, key, manifest):
    """Sort ``items`` by manifest position of ``key(item)``; without a manifest sort by ``key``."""
    if manifest is None:
        return sorted(items, key=key)
    missing = [key(x) for x in items if key(x) not in manifest]
    if missing:
        raise SystemExit(f'{len(missing)} files are not in the order manifest, e.g. {missing[:3]}. '
                         'Is --src the unmodified official release?')
    return sorted(items, key=lambda x: manifest[key(x)])


def check_manifest_complete(rows, manifest):
    if manifest is None:
        return
    have = set(r['path'] for r in rows)
    lost = [k for k in manifest if k not in have]
    if lost:
        raise SystemExit(f'{len(lost)} files listed in the order manifest were not found under --src, '
                         f'e.g. {lost[:3]}')


def rel(path, root):
    return os.path.relpath(path, root).replace(os.sep, '/')


def glob_files(pattern):
    return [p for p in glob.glob(pattern) if os.path.isfile(p)]


# ----------------------------------------------------------------------------------------------------------------
# writing

def _gen(chunks, columns):
    from PIL import Image
    for chunk in chunks:
        for r in chunk:
            with Image.open(r['abs_path']) as im:
                img = im.convert('RGB')  # drops the file format -> stored as PNG (lossless), as in the originals
            ex = {'image': img}
            for c in columns:
                ex[c] = r[c]
            yield ex


def write_pack(rows, meta, out_dir, columns, dtypes, num_proc=8, labels_only=False):
    """rows: list of dicts with 'abs_path' and every name in ``columns`` (``index`` is added here).

    columns: column names after ``image``/``index`` in pack order, e.g. ['path', 'pid', 'camid', 'clothes_id'].
    dtypes:  datasets dtype per column ('int64' / 'string').
    """
    import torch
    for i, r in enumerate(rows):
        r['index'] = i
    columns = ['index'] + [c for c in columns if c != 'index']
    dtypes = dict(dtypes, index='int64')
    os.makedirs(out_dir, exist_ok=True)
    torch.save(meta, os.path.join(out_dir, 'metadata.pt'))
    with open(os.path.join(out_dir, 'rows.tsv' if labels_only else '.rows.tsv'), 'w') as f:
        f.write('\t'.join(columns) + '\n')
        for r in rows:
            f.write('\t'.join(str(r[c]) for c in columns) + '\n')
    if labels_only:
        print(f'[labels_only] wrote {len(rows)} rows to {out_dir}/rows.tsv and metadata.pt')
        return
    os.remove(os.path.join(out_dir, '.rows.tsv'))

    from datasets import Dataset, Features, Image as HFImage, Value
    features = Features({'image': HFImage(), **{c: Value(dtypes[c]) for c in columns}})
    n_chunks = max(1, num_proc) * 16
    step = (len(rows) + n_chunks - 1) // n_chunks
    chunks = [rows[i:i + step] for i in range(0, len(rows), step)]
    cache = out_dir.rstrip('/') + '.hf_cache'
    try:
        ds = Dataset.from_generator(_gen, features=features, cache_dir=cache,
                                    gen_kwargs={'chunks': chunks, 'columns': tuple(columns)},
                                    num_proc=num_proc if num_proc > 1 else None)
        assert len(ds) == len(rows)
        assert ds['index'] == list(range(len(rows))), 'row order changed while writing'
        ds.save_to_disk(out_dir, num_shards=1)
    finally:
        shutil.rmtree(cache, ignore_errors=True)
    print(f'wrote {len(rows)} rows to {out_dir}')


def reid_meta(splits, meta_path, num_pids, extra=None):
    """Original metadata.pt layout for image ReID packs.

    splits: list of (label, rows) in pack order; meta_path(row) -> stored path string.
    """
    meta = {'full_meta_data': [], 'full_meta_data_label': []}
    per_split = {}
    for label, rows in splits:
        tup = [(meta_path(r), r['pid'], r['camid'], r['clothes_id']) for r in rows]
        per_split[label] = tup
        meta['full_meta_data'] += tup
        meta['full_meta_data_label'] += [label] * len(rows)
    meta.update(per_split)
    meta['num_pids'] = num_pids
    for label, rows in splits:
        meta[f'num_{label}'] = len(rows)
    if extra:
        meta.update(extra)
    return meta


# ----------------------------------------------------------------------------------------------------------------
# fingerprints (used by tools/check_pack.py)

def label_digest(path_list, pid, camid, clothes):
    h = hashlib.sha256()
    for row in zip(path_list, pid, camid, clothes):
        h.update(('\t'.join(map(str, row)) + '\n').encode())
    return h.hexdigest()
