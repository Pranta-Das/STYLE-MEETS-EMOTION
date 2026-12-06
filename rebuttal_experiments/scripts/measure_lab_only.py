#!/usr/bin/env python3
"""Colour Adoption of the post-render LAB transfer ALONE (reviewer 629A).

629A asks for "results for LAB transfer alone and for the proposed method
without LAB transfer", to separate the contribution of 3D stylization from
image-space post-processing. The `noLAB` arm answers the second half; this
script answers the first.

No rendering is needed: the LAB transfer is a post-process, so applying it to
the pipeline's own UNSTYLISED renders, with no 3D stylization whatsoever,
isolates exactly what the filter contributes. It is applied with the pipeline's
own `_transfer_frame` at the configured strength, masked to the rendered
foreground, using the style's tracked head-crop statistics.

Two protocols are reported:
  table2  -- MTCNN face crop, neutral only, n=126; comparable to Table 2 (50.1%)
  bigrun  -- whole-render statistics over all 7 emotions, n=882; comparable to
             the 69.9% figure quoted in the abstract

Usage:  lam_env/bin/python rebuttal_experiments/scripts/measure_lab_only.py [strength]
"""
import os, sys, glob, json, warnings, importlib.util

warnings.filterwarnings("ignore")
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(REPO)

import numpy as np
import cv2
import torch
from PIL import Image
from facenet_pytorch import MTCNN
from skimage.metrics import structural_similarity as ssim_fn
import lpips as lpips_lib

_sp = importlib.util.spec_from_file_location("_ct", "lam/stylization/color_transfer.py")
ct = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(ct)

STRENGTH = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
DEV = "cpu"
TRACK = "tracking_output/export"
E = ["anger", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
CONT = [os.path.splitext(os.path.basename(p))[0] for p in sorted(glob.glob("new_input_image/*"))]
STYLES = sorted(glob.glob("new-style-image/*"))[:7]
ROOT = "exps/images/bigrun"

mt = MTCNN(keep_all=False, device=DEV)
loss_fn = lpips_lib.LPIPS(net="alex").to(DEV)
CACHE = "/tmp/rebuttal_crop_labonly"
os.makedirs(CACHE, exist_ok=True)


def load(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)


def tracked(p):
    n = os.path.splitext(os.path.basename(p))[0]
    i = os.path.join(TRACK, n, "images", "00000_00.png")
    return i if os.path.exists(i) else p


def fg_mask(rgb):
    """Renders composite onto white, so non-white is the rendered head."""
    return (rgb.min(axis=2) < 245).astype(np.float32)


def apply_filter(unstyled_rgb, smean, sstd):
    return ct._transfer_frame(unstyled_rgb, smean, sstd, STRENGTH, mask=fg_mask(unstyled_rgb))


# ---------------- whole-render protocol (the abstract's 69.9%) ----------------
def whole_stats(rgb):
    m, s = ct._lab_stats(rgb, None, True)
    return np.concatenate([m, s])


print(f"LAB transfer alone, strength={STRENGTH}\n")
print("bigrun protocol (whole render, all 7 emotions)")
full_882, lab_882 = [], []
for i, spath in enumerate(STYLES):
    srgb = load(tracked(spath))
    smean, sstd = ct._lab_stats(srgb, None, True)
    sl = np.concatenate([smean, sstd])
    for e in E:
        for cid in CONT:
            pu = f"{ROOT}/unstyled/{e}/{cid}/stylized_preview.png"
            ps = f"{ROOT}/styled/s{i}/{e}/{cid}/stylized_preview.png"
            if not (os.path.exists(pu) and os.path.exists(ps)):
                continue
            u = load(pu)
            gap = np.linalg.norm(whole_stats(u) - sl)
            full_882.append(1 - np.linalg.norm(whole_stats(load(ps)) - sl) / (gap + 1e-9))
            lab_882.append(1 - np.linalg.norm(whole_stats(apply_filter(u, smean, sstd)) - sl) / (gap + 1e-9))
    print(f"  s{i}: n={len(full_882)}", flush=True)
print(f"  full method      {100*np.mean(full_882):.1f}%")
print(f"  LAB filter alone {100*np.mean(lab_882):.1f}%   (n={len(full_882)})\n")


# ---------------- Table-2 protocol (face crop, neutral, n=126) ----------------
def facelab_img(rgb, tag):
    out = f"{CACHE}/{tag}.png"
    if not os.path.exists(out):
        im = Image.fromarray(rgb)
        boxes, _ = mt.detect(im)
        if boxes is None:
            w, h = im.size
            s = int(min(w, h) * 0.6)
            box = ((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)
        else:
            x1, y1, x2, y2 = boxes[0]
            bw, bh, m = x2 - x1, y2 - y1, 0.35
            box = (max(0, x1 - m * bw), max(0, y1 - m * bh),
                   min(im.size[0], x2 + m * bw), min(im.size[1], y2 + m * bh))
        im.crop(box).resize((224, 224), Image.LANCZOS).save(out)
    a = np.asarray(Image.open(out).convert("RGB"), dtype=np.uint8)
    lab = cv2.cvtColor(a, cv2.COLOR_RGB2LAB).astype(np.float32).reshape(-1, 3)
    return np.concatenate([lab.mean(0), lab.std(0)])


def rs(a, s=256):
    return np.asarray(Image.fromarray(a).resize((s, s), Image.LANCZOS), dtype=np.uint8)


def to_t(a):
    return torch.from_numpy(a).permute(2, 0, 1)[None].float().to(DEV) / 127.5 - 1.0


print("Table-2 protocol (MTCNN face crop, neutral only)")
R = {k: [] for k in ["adopt", "psnr", "ssim", "lpips"]}
for i, spath in enumerate(STYLES):
    srgb = load(tracked(spath))
    smean, sstd = ct._lab_stats(srgb, None, True)
    sl = facelab_img(srgb, f"style_{i}")
    for cid in CONT:
        pu = f"{ROOT}/unstyled/neutral/{cid}/stylized_preview.png"
        if not os.path.exists(pu):
            continue
        u = load(pu)
        lab = apply_filter(u, smean, sstd)
        du = np.linalg.norm(facelab_img(u, f"u_{cid}") - sl)
        ds = np.linalg.norm(facelab_img(lab, f"lab_{i}_{cid}") - sl)
        R["adopt"].append(1 - ds / (du + 1e-9))
        A, B = rs(u), rs(lab)
        mse = float(((A.astype(np.float32) - B.astype(np.float32)) ** 2).mean())
        R["psnr"].append(10 * np.log10(255.0 ** 2 / max(mse, 1e-8)))
        R["ssim"].append(ssim_fn(A, B, channel_axis=2, data_range=255))
        with torch.no_grad():
            R["lpips"].append(float(loss_fn(to_t(A), to_t(B)).item()))
    print(f"  s{i}: n={len(R['adopt'])}", flush=True)
f = lambda k: float(np.mean(R[k]))
print(f"  LAB filter alone {100*f('adopt'):.1f}%   LPIPS {f('lpips'):.3f}   "
      f"SSIM {f('ssim'):.3f}   PSNR {f('psnr'):.2f}   (n={len(R['adopt'])})")

os.makedirs("rebuttal_experiments/results", exist_ok=True)
json.dump({k: [float(x) for x in v] for k, v in R.items()} | {"strength": STRENGTH},
          open("rebuttal_experiments/results/adoption_lab_only_table2.json", "w"))
json.dump({"full": [float(x) for x in full_882], "lab_only": [float(x) for x in lab_882],
           "strength": STRENGTH},
          open("rebuttal_experiments/results/adoption_lab_only_bigrun.json", "w"))
print("  wrote rebuttal_experiments/results/adoption_lab_only_{table2,bigrun}.json")
