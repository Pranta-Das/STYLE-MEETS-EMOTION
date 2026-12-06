#!/usr/bin/env python3
"""Statistics for the rebuttal experiments: paired tests and confidence intervals.

Reviewers 04E7, 5FFF and 629A all asked for statistical support rather than bare
means, so every comparison here is PAIRED -- the arms share identities, styles,
emotions and seed, and differ by exactly one flag.

  * Colour Adoption: paired bootstrap CIs on the per-render differences
    (adoption is a continuous per-render quantity).
  * EmoAcc: exact McNemar on the per-render binary correctness votes, plus
    Wilson confidence intervals for each arm (accuracy is binomial, so a t-test
    would be the wrong instrument).

Usage:  python3 rebuttal_experiments/scripts/compute_stats.py
"""
import os, json, math, random, statistics as st

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(REPO, "rebuttal_experiments", "results")
E = ["anger", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
random.seed(0)


def load(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else None


def boot_ci(d, B=20000):
    n = len(d)
    m = sorted(st.mean(random.choices(d, k=n)) for _ in range(B))
    return m[int(0.025 * B)], m[int(0.975 * B)]


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return 100 * (c - h), 100 * (c + h)


def mcnemar(a, b):
    """Exact two-sided McNemar on paired binary outcomes."""
    b01 = sum(1 for x, y in zip(a, b) if x and not y)
    b10 = sum(1 for x, y in zip(a, b) if y and not x)
    nd = b01 + b10
    if nd == 0:
        return b01, b10, 1.0
    p = 2 * sum(math.comb(nd, i) for i in range(min(b01, b10) + 1)) / 2 ** nd
    return b01, b10, min(1.0, p)


# ----------------------------- colour adoption -----------------------------
print("=" * 72)
print("COLOUR ADOPTION DECOMPOSITION  (Table-2 protocol, neutral, n=126)")
print("=" * 72)
arms = {k: load(f"adoption_arm_{k}.json") for k in ["full", "noLAB", "lg0"]}
lab2 = load("adoption_lab_only_table2.json")

rows = []
if arms["full"]:
    rows.append(("Ours, full (paper Table 2)", arms["full"]))
if arms["noLAB"]:
    rows.append(("Ours, 3D only (LAB off)", arms["noLAB"]))
if lab2:
    rows.append(("LAB filter alone (no 3D)", {k: v for k, v in lab2.items() if k != "strength"}))
if arms["lg0"]:
    rows.append(("Appearance only (lambda_g=0)", arms["lg0"]))

print(f"{'arm':30s}{'adoption':>10s}{'95% CI':>18s}{'LPIPS':>8s}{'SSIM':>8s}{'FaceNet-id':>12s}")
print("-" * 86)
for name, r in rows:
    lo, hi = boot_ci(r["adopt"])
    idsim = f"{st.mean(r['idsim']):.3f}" if "idsim" in r else "--"
    print(f"{name:30s}{100*st.mean(r['adopt']):9.1f}%  [{100*lo:5.1f}, {100*hi:5.1f}]"
          f"{st.mean(r['lpips']):8.3f}{st.mean(r['ssim']):8.3f}{idsim:>12s}")

# 2D stylization baselines, from the paper's own Table-2 run
s4 = os.path.join(REPO, "style_4way.json")
if os.path.exists(s4):
    base = json.load(open(s4))
    print()
    for k in ["StyTR-2", "AdaAttN", "JoJoGAN"]:
        if k in base:
            lo, hi = boot_ci(base[k]["adopt"])
            print(f"{k+' (2D baseline)':30s}{100*st.mean(base[k]['adopt']):9.1f}%  "
                  f"[{100*lo:5.1f}, {100*hi:5.1f}]{st.mean(base[k]['lpips']):8.3f}"
                  f"{st.mean(base[k]['ssim']):8.3f}{'--':>12s}")


def paired(a, b, label, scale=100, unit="pp"):
    d = [x - y for x, y in zip(a, b)]
    lo, hi = boot_ci(d)
    t = st.mean(d) / (st.stdev(d) / math.sqrt(len(d)))
    sig = "significant" if lo * hi > 0 else "n.s."
    print(f"  {label:38s}{scale*st.mean(d):+8.2f} {unit}  "
          f"[{scale*lo:+.2f}, {scale*hi:+.2f}]  t={t:+.2f}  {sig}")


print("\npaired differences (bootstrap, n=126)")
if arms["full"] and arms["noLAB"]:
    paired(arms["full"]["adopt"], arms["noLAB"]["adopt"], "full - noLAB (filter contributes)")
if arms["full"] and lab2:
    paired(arms["full"]["adopt"], lab2["adopt"], "full - LAB-only (3D contributes)")
if arms["noLAB"] and os.path.exists(s4):
    for k in ["StyTR-2", "AdaAttN", "JoJoGAN"]:
        if k in base:
            paired(arms["noLAB"]["adopt"], base[k]["adopt"], f"noLAB - {k}")

print("\nlambda_g ablation (reviewer 0708)")
if arms["full"] and arms["lg0"]:
    paired(arms["full"]["adopt"], arms["lg0"]["adopt"], "adoption, lambda_g=1 minus 0")
    paired(arms["full"]["idsim"], arms["lg0"]["idsim"], "FaceNet identity, lambda_g=1 minus 0", 1, "  ")

# ------------------------- sequential-composition --------------------------
votes = load("emotion_three_arm_votes.json")
if votes:
    print()
    print("=" * 72)
    print("SEQUENTIAL vs COMPOSED EMOTION CONTROL  (n=98 paired)")
    print("=" * 72)

    def vec(arm, judge):
        out = []
        for e in E:
            out += [bool(x) for x in votes[arm][e][judge]]
        return out

    for judge, lab in [("feat", "py-feat (INDEPENDENT -- reportable)"),
                       ("vit", "ViT (the refinement's own objective -- circular)")]:
        print(f"\n{lab}")
        for a in votes:
            v = vec(a, judge)
            lo, hi = wilson(sum(v), len(v))
            print(f"  {a:12s}{100*sum(v)/len(v):6.1f}%   95% CI [{lo:.1f}, {hi:.1f}]")
        c, s = vec("composed", judge), vec("sequential", judge)
        b01, b10, p = mcnemar(c, s)
        print(f"  composed vs sequential: {100*(sum(c)-sum(s))/len(c):+.1f} pp, "
              f"discordant {b01}/{b10}, exact McNemar p={p:.4f}")

    print("\nper-class, py-feat, composed vs sequential (14 identities per class)")
    for e in E:
        c = [bool(x) for x in votes["composed"][e]["feat"]]
        s = [bool(x) for x in votes["sequential"][e]["feat"]]
        print(f"  {e:9s} composed {sum(c):2d}/14   sequential {sum(s):2d}/14   "
              f"{100*(sum(c)-sum(s))/14:+5.0f} pp")
