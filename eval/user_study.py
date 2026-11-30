"""Analyse the measured user study (two sessions) and the label quality of the exported dataset.

Session 1 (learning the tool): only the aggregate table survived (the project was deleted by accident);
its numbers are entered below from the analyze_sessions.py output.
Session 2 (practised): full per-image log in eval/results/user_study/session2_sessions.csv.
The first 40 rows are the first pass (one session per image, mode switched every 5 images);
the last 2 rows are the review step that fixed two missed objects.

Label quality: the COCO export of session 2 is compared with the African Wildlife ground truth.

  python eval/user_study.py --csv eval/results/user_study/session2_sessions.csv \
      --coco Wildlife_study_3_coco.zip --gt data/datasets/african-wildlife/labels/test
"""
import argparse
import io
import json
import os
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from common import greedy_match

SERIES = {"manual": "#eb6834", "assisted": "#2a78d6"}
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.facecolor": SURF, "figure.facecolor": SURF, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
                     "legend.frameon": False})
SESSION1 = {"manual": {"images": 29, "objects": 35, "s_per_obj": 44.12, "median_s_per_obj": 40.75, "act_per_obj": 3.52},
            "assisted": {"images": 20, "objects": 31, "s_per_obj": 6.07, "median_s_per_obj": 5.77, "act_per_obj": 0.78},
            "saving_pct": 86.2, "mwu_U": 563, "p": "<0.001"}
NAMES = ["buffalo", "elephant", "rhino", "zebra"]


def label_quality(coco_zip, gt_dir):
    z = zipfile.ZipFile(coco_zip)
    d = json.load(io.TextIOWrapper(z.open("annotations/instances.json")))
    cats = {c["id"]: c["name"] for c in d["categories"]}
    imgs = sorted(d["images"], key=lambda i: i["id"])
    res = {m: dict(gt=0, correct=0, wrong=0, missed=0, extra=0, ious=[]) for m in ("manual", "assisted")}
    for k, im in enumerate(imgs):
        mode = "manual" if (k // 5) % 2 == 0 else "assisted"
        W, H = im["width"], im["height"]; g = []
        for line in open(os.path.join(gt_dir, os.path.splitext(im["file_name"])[0] + ".txt")).read().split("\n"):
            v = line.split()
            if len(v) >= 5:
                cx, cy, w, h = map(float, v[1:5]); g.append((int(v[0]), (cx - w / 2) * W, (cy - h / 2) * H, w * W, h * H))
        p = [(NAMES.index(cats[a["category_id"]]), *a["bbox"], 1.0) for a in d["annotations"] if a["image_id"] == im["id"]]
        m, ug, up = greedy_match(g, p, 0.5)
        ok = [x for x in m if g[x[0]][0] == p[x[1]][0]]
        r = res[mode]; r["gt"] += len(g); r["correct"] += len(ok); r["wrong"] += len(m) - len(ok)
        r["missed"] += len(ug); r["extra"] += len(up); r["ious"] += [x[2] for x in ok]
    for r in res.values():
        r["mean_iou"] = float(np.mean(r.pop("ious")))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="eval/results/user_study/session2_sessions.csv")
    ap.add_argument("--coco", default=None)
    ap.add_argument("--gt", default="data/datasets/african-wildlife/labels/test")
    ap.add_argument("--out", default="eval/results/user_study")
    a = ap.parse_args()
    df = pd.read_csv(a.csv)
    first, review = df.iloc[:40].copy(), df.iloc[40:]
    first["block"] = np.arange(len(first)) // 5 + 1
    s2 = {}
    for mode, g in first.groupby("mode"):
        f = g[g.n_final > 0]
        s2[mode] = {"images": len(g), "objects": int(g.n_final.sum()), "time_s": float(g.duration_s.sum()),
                    "s_per_obj": float(g.duration_s.sum() / g.n_final.sum()),
                    "median_s_per_obj": float((f.duration_s / f.n_final).median()),
                    "median_s_per_img": float(g.duration_s.median()),
                    "act_per_obj": float(g.n_actions.sum() / g.n_final.sum()),
                    "created": int(g.n_created.sum()), "edited": int(g.n_edited.sum()),
                    "deleted": int(g.n_deleted.sum()), "accepted_unchanged": int(g.n_accepted.sum()),
                    "suggestions": int(g.n_suggestions.sum())}
    f = first[first.n_final > 0]
    u, p = mannwhitneyu((f.duration_s / f.n_final)[f["mode"] == "manual"], (f.duration_s / f.n_final)[f["mode"] == "assisted"],
                        alternative="greater")
    s2["saving_pct"] = 100 * (1 - s2["assisted"]["s_per_obj"] / s2["manual"]["s_per_obj"])
    s2["mwu_U"], s2["p"] = float(u), float(p)
    # assisted incl. review step (2 objects found later)
    t = s2["assisted"]["time_s"] + review.duration_s.sum()
    o = s2["assisted"]["objects"] + 2
    s2["assisted_incl_review_s_per_obj"] = t / o
    s2["saving_incl_review_pct"] = 100 * (1 - (t / o) / s2["manual"]["s_per_obj"])
    blocks = first.groupby(["block", "mode"]).agg(t=("duration_s", "sum"), o=("n_final", "sum")).reset_index()
    blocks["s_per_obj"] = blocks.t / blocks.o
    out = {"session1": SESSION1, "session2": s2, "blocks": blocks.to_dict("records")}
    if a.coco and os.path.exists(a.coco):
        out["label_quality"] = label_quality(a.coco, a.gt)
    os.makedirs(a.out, exist_ok=True)
    json.dump(out, open(os.path.join(a.out, "user_study.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "blocks"}, indent=1))

    # ---- figure
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.25, 1]})
    for mode in ("manual", "assisted"):
        b = blocks[blocks["mode"] == mode]
        ax[0].plot(b.block, b.s_per_obj, "o-", color=SERIES[mode], lw=2, ms=8,
                   label="Manual" if mode == "manual" else "AI-assisted")
        for x, y in zip(b.block, b.s_per_obj):
            ax[0].text(x, y + 1.2, f"{y:.0f}", ha="center", fontsize=8, color=INK)
    ax[0].set_xticks(range(1, 9), [f"{5*i-4}–{5*i}" for i in range(1, 9)], fontsize=8)
    ax[0].set_xlabel("Images (block of 5)"); ax[0].set_ylabel("Seconds per object"); ax[0].set_ylim(0, 45)
    ax[0].set_title("Session 2: time per object, block by block", loc="left", fontsize=10, fontweight="bold")
    ax[0].legend(loc="upper right")
    x = np.arange(2); w = 0.36
    man = [SESSION1["manual"]["s_per_obj"], s2["manual"]["s_per_obj"]]
    ass = [SESSION1["assisted"]["s_per_obj"], s2["assisted"]["s_per_obj"]]
    ax[1].bar(x - w / 2, man, w - 0.03, color=SERIES["manual"], label="Manual")
    ax[1].bar(x + w / 2, ass, w - 0.03, color=SERIES["assisted"], label="AI-assisted")
    for xi, m_, a_, sv in zip(x, man, ass, [SESSION1["saving_pct"], s2["saving_pct"]]):
        ax[1].text(xi - w / 2, m_ + 0.8, f"{m_:.1f}", ha="center", fontsize=8.5, color=INK)
        ax[1].text(xi + w / 2, a_ + 0.8, f"{a_:.1f}", ha="center", fontsize=8.5, color=INK)
        ax[1].text(xi, max(m_, a_) + 5, f"−{sv:.0f} %", ha="center", fontsize=9.5, fontweight="bold", color=INK)
    ax[1].set_xticks(x, ["Session 1\n(learning the tool)", "Session 2\n(practised, careful review)"], fontsize=8.5)
    ax[1].set_ylabel("Seconds per object (pooled)"); ax[1].set_ylim(0, 55); ax[1].grid(axis="x", visible=False)
    ax[1].set_title("Both sessions", loc="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "fig_user_study.png"), dpi=160)
    print("figure ->", os.path.join(a.out, "fig_user_study.png"))


if __name__ == "__main__":
    main()
