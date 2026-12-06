#!/usr/bin/env python3
"""Score one stylization arm under the paper's Table-2 protocol.

Protocol (identical to score_style_4way.py, which produced Table 2): MTCNN face
crop with 0.35 margin, resized to 224x224; Colour Adoption is LAB mean/std
gap-closure measured against the style reference's tracked head crop, relative
to the pipeline's OWN unstylised render of the same identity:

    adoption = 1 - ||lab(styled) - lab(style)|| / ||lab(unstyled) - lab(style)||

PSNR/SSIM/LPIPS and FaceNet identity are likewise computed against that same
unstylised render, so every arm is paired per (style, identity).

Arms:
  full   -- the submitted system (reproduces Table 2: 50.1% / 0.282 / 0.585)
  noLAB  -- style_strength=0.0: 3D stylization with the post-render LAB
            transfer removed (reviewer 629A)
  lg0    -- style_geometry_strength=0.0: appearance-only stylization, no FLAME
            identity-shape transfer (reviewer 0708)

Usage:  lam_env/bin/python rebuttal_experiments/scripts/score_adoption_arm.py <arm>
"""
import os, sys, glob, json, warnings, importlib.util

warnings.filterwarnings("ignore")
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(REPO)

import numpy as np
import cv2
import torch
from PIL import Image
from facenet_pytorch import MTCNN, InceptionResnetV1
from skimage.metrics import structural_similarity as ssim_fn
import lpips as lpips_lib

_sp = importlib.util.spec_from_file_location("_ct", "lam/stylization/color_transfer.py")
_ct = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(_ct)

ARMS = {
    "full":  "exps/images/bigrun/styled/s{si}/neutral/{cid}/stylized_preview.png",
    "noLAB": "exps/images/rebuttal/noLAB/s{si}/neutral/{cid}/stylized_preview.png",
    "lg0":   "exps/images/rebuttal/lg0/s{si}/neutral/{cid}/stylized_preview.png",
}
UNSTYLED = "exps/images/bigrun/unstyled/neutral/{cid}/stylized_preview.png"
TRACK = "tracking_output/export"
DEV = "cpu"

arm = sys.argv[1] if len(sys.argv) > 1 else sys.exit(__doc__)
if arm not in ARMS:
    sys.exit(f"unknown arm {arm!r}; expected one of {list(ARMS)}")

CONT = [os.path.splitext(os.path.basename(p))[0] for p in sorted(glob.glob("new_input_image/*"))]
STYLES = sorted(glob.glob("new-style-image/*"))[:7]

mt = MTCNN(keep_all=False, device=DEV)
fnet = InceptionResnetV1(pretrained="vggface2").eval().to(DEV)
loss_fn = lpips_lib.LPIPS(net="alex").to(DEV)
CACHE = f"/tmp/rebuttal_crop_{arm}"
os.makedirs(CACHE, exist_ok=True)


def crop(path, tag):
    """MTCNN face crop, 0.35 margin, 224x224 -- exactly score_style_4way.py."""
    out = f"{CACHE}/{tag}.png"
    if not os.path.exists(out):
        im = Image.open(path).convert("RGB")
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
    return np.asarray(Image.open(out).convert("RGB"), dtype=np.uint8)


def facelab(path, tag):
    lab = cv2.cvtColor(crop(path, tag), cv2.COLOR_RGB2LAB).astype(np.float32).reshape(-1, 3)
    return np.concatenate([lab.mean(0), lab.std(0)])


@torch.no_grad()
def identity(path, tag):
    a = crop(path, tag).astype(np.float32)
    t = torch.from_numpy(a).permute(2, 0, 1)[None].to(DEV) / 127.5 - 1.0
    t = torch.nn.functional.interpolate(t, size=(160, 160), mode="bilinear", align_corners=False)
    e = fnet(t)[0]
    return (e / e.norm()).cpu().numpy()


def tracked(path):
    """The style's tracked head crop -- the statistics the pipeline matches."""
    n = os.path.splitext(os.path.basename(path))[0]
    p = os.path.join(TRACK, n, "images", "00000_00.png")
    return p if os.path.exists(p) else path


def arr(path, s=256):
    return np.asarray(Image.open(path).convert("RGB").resize((s, s), Image.LANCZOS), dtype=np.uint8)


def to_t(a):
    return torch.from_numpy(a).permute(2, 0, 1)[None].float().to(DEV) / 127.5 - 1.0


R = {k: [] for k in ["adopt", "psnr", "ssim", "lpips", "idsim"]}
for si, spath in enumerate(STYLES):
    sl = facelab(tracked(spath), f"style_{si}")
    for cid in CONT:
        ps = ARMS[arm].format(si=si, cid=cid)
        pu = UNSTYLED.format(cid=cid)
        if not (os.path.exists(ps) and os.path.exists(pu)):
            continue
        du = np.linalg.norm(facelab(pu, f"u_{cid}") - sl)
        ds = np.linalg.norm(facelab(ps, f"s_{si}_{cid}") - sl)
        R["adopt"].append(1 - ds / (du + 1e-9))
        R["idsim"].append(float(identity(ps, f"s_{si}_{cid}") @ identity(pu, f"u_{cid}")))
        A, B = arr(pu), arr(ps)
        mse = float(((A.astype(np.float32) - B.astype(np.float32)) ** 2).mean())
        R["psnr"].append(10 * np.log10(255.0 ** 2 / max(mse, 1e-8)))
        R["ssim"].append(ssim_fn(A, B, channel_axis=2, data_range=255))
        with torch.no_grad():
            R["lpips"].append(float(loss_fn(to_t(A), to_t(B)).item()))
    print(f"  s{si}: n={len(R['adopt'])}", flush=True)

mean = lambda k: float(np.mean(R[k]))
print(f"\nARM {arm}  n={len(R['adopt'])}")
print(f"  adoption {100*mean('adopt'):.1f}%   LPIPS {mean('lpips'):.3f}   "
      f"SSIM {mean('ssim'):.3f}   PSNR {mean('psnr'):.2f}   FaceNet-id {mean('idsim'):.3f}")

out = os.path.join("rebuttal_experiments", "results", f"adoption_arm_{arm}.json")
json.dump({k: [float(x) for x in v] for k, v in R.items()}, open(out, "w"))
print(f"  wrote {out}")
