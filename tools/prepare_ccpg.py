"""Build ``<out>/CCPG-end2end-pkl-pad_and_resize`` (OpenGait end-to-end layout) from the official CCPG release.

--src: the RGB folder of the CCPG release, ``CCPG_D_MASK_FACE_SHOE`` (``<subject>/<seq type>/<view>/*.jpg``).
--sil_src (optional): the silhouette folder ``CCPG_G_SIL``; only needed if you also want ``*-aligned-sils.pkl``
(not read by the SapiensID 2.0 evaluator).

Port of the scripts that built the original pickles (BigGait/OpenGait-style pretreatment,
``datasets/pretreatment_rgb.py`` and ``datasets/pretreatment_ccpg_sils.py`` of the authors' BigGait fork): for each
``<subject>/<type>/<view>`` (sorted), image files sorted by name are read with OpenCV, resized to height 256 keeping the
aspect ratio, centre-padded/cropped to 256x128, converted BGR->RGB and stacked as ``T x 3 x 256 x 128`` uint8 in
``<view>-aligned-rgbs.pkl``; ``<view>-ratios.pkl`` holds the per-frame width/height ratios. Silhouettes: grayscale,
64x44, ``T x 64 x 44`` in ``<view>-aligned-sils.pkl``.

The evaluator only reads subjects 100-199 (``--subjects 100-199`` writes just those).
"""
import argparse
import os
import pickle
from multiprocessing import Pool

import cv2
import numpy as np

IMG_EXT = ('.jpg', '.jpeg', '.png')


def frames(d):
    """Sorted image files of a sequence folder (the release contains a stray empty output_video.mp4 in
    185/U0_D0/10_0, which the original pickles do not include)."""
    return [f for f in sorted(os.listdir(d)) if f.lower().endswith(IMG_EXT)]


def resize_with_padding(img, target_size):
    h, w = img.shape[:2]
    th, tw = target_size
    r = cv2.resize(img, (int(w * th / h), th))
    if r.ndim == 2:
        r = r[..., None]
    out = np.zeros((th, tw, r.shape[2]), dtype=np.uint8)
    x = (tw - r.shape[1]) // 2
    if x < 0:
        x = abs(x)
        out = r[:, x:x + tw, :]
    else:
        out[:, x:x + r.shape[1]] = r
    return out


def rgb_job(src, dst, sid):
    for ty in sorted(os.listdir(os.path.join(src, sid))):
        for vi in sorted(os.listdir(os.path.join(src, sid, ty))):
            d = os.path.join(src, sid, ty, vi)
            imgs, ratios = [], []
            for f in frames(d):
                img = cv2.imread(os.path.join(d, f))
                if img is None:
                    raise RuntimeError(f'cannot read {os.path.join(d, f)}')
                ratios.append(img.shape[1] / img.shape[0])
                imgs.append(np.transpose(cv2.cvtColor(resize_with_padding(img, (256, 128)), cv2.COLOR_BGR2RGB),
                                         (2, 0, 1)))
            if not imgs:
                continue
            o = os.path.join(dst, sid, ty, vi)
            os.makedirs(o, exist_ok=True)
            with open(os.path.join(o, vi + '-aligned-rgbs.pkl'), 'wb') as fh:
                pickle.dump(np.asarray(imgs), fh)
            with open(os.path.join(o, vi + '-ratios.pkl'), 'wb') as fh:
                pickle.dump(np.asarray(ratios), fh)
    return sid


def sil_job(src, dst, sid):
    for ty in sorted(os.listdir(os.path.join(src, sid))):
        for vi in sorted(os.listdir(os.path.join(src, sid, ty))):
            d = os.path.join(src, sid, ty, vi)
            imgs = []
            for f in frames(d):
                img = cv2.imread(os.path.join(d, f), cv2.IMREAD_GRAYSCALE)[..., None]
                imgs.append(np.transpose(resize_with_padding(img, (64, 44)), (2, 0, 1)))
            if not imgs:
                continue
            o = os.path.join(dst, sid, ty, vi)
            os.makedirs(o, exist_ok=True)
            with open(os.path.join(o, vi + '-aligned-sils.pkl'), 'wb') as fh:
                pickle.dump(np.asarray(imgs)[:, 0, :, :], fh)
    return sid


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--src', required=True, help='CCPG_D_MASK_FACE_SHOE folder')
    p.add_argument('--out', required=True, help='data root')
    p.add_argument('--pack_name', default='CCPG-end2end-pkl-pad_and_resize')
    p.add_argument('--sil_src', default=None, help='CCPG_G_SIL folder (optional)')
    p.add_argument('--subjects', default=None, help='e.g. 100-199 (default: all)')
    p.add_argument('--num_proc', type=int, default=8)
    args = p.parse_args()
    dst = os.path.join(args.out, args.pack_name)
    sids = sorted(os.listdir(args.src))
    if args.subjects:
        lo, hi = map(int, args.subjects.split('-'))
        sids = [s for s in sids if lo <= int(s) <= hi]
    jobs = [(rgb_job, args.src, s) for s in sids]
    if args.sil_src:
        jobs += [(sil_job, args.sil_src, s) for s in sids if os.path.isdir(os.path.join(args.sil_src, s))]
    with Pool(args.num_proc) as pool:
        for r in pool.starmap(_run, [(f, s, dst, sid) for f, s, sid in jobs]):
            print('done', r, flush=True)


def _run(f, src, dst, sid):
    return f(src, dst, sid)


if __name__ == '__main__':
    main()
