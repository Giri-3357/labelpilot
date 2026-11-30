"""Figure for report §5.5: per-class AP50 on the construction-safety test split, COCO model vs fine-tuned."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = sys.argv[1] if len(sys.argv) > 1 else "results/safety"
d = json.load(open(os.path.join(R, "detector_metrics.json")))
names = d["classes"]
models = [("yolo11m", "YOLO11m (COCO pretrained)", "#9a9890"), ("safety_yolo11s", "YOLO11s fine-tuned (ours)", "#2a78d6")]
fig, ax = plt.subplots(figsize=(8, 3.4))
x = np.arange(len(names) + 1); w = 0.38
for k, (tag, label, col) in enumerate(models):
    m = d["models"][tag]
    vals = [m["per_class_AP50"][n] for n in names] + [m["mAP50"]]
    xs = x + (k - 0.5) * w
    ax.bar(xs, vals, w - 0.03, color=col, label=label)
    if tag == "safety_yolo11s":
        for xi, v in zip(xs, vals):
            ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", fontsize=8)
ax.set_xticks(x, [n.replace("_", " ") for n in names] + ["mAP@.5"])
ax.set_ylim(0, 1.08); ax.set_ylabel("AP@.5")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.grid(axis="y", color="#e6e5e0"); ax.set_axisbelow(True)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
ax.set_title(f"Construction-site safety – test split ({d['n_images']} images, {d['n_objects']} objects)", loc="left",
             fontsize=10, fontweight="bold")
fig.tight_layout(); fig.savefig(os.path.join(R, "fig_safety_ap.png"), dpi=160)
print("ok")
