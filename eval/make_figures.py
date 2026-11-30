"""Create the report figures from eval/results/*.json."""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# categorical slots in fixed order (validated reference palette), recessive chrome
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.facecolor": SURF, "figure.facecolor": SURF, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
                     "axes.titlecolor": INK, "axes.titleweight": "bold", "legend.frameon": False})
PRETTY = {"yolo11m": "YOLO11m (COCO pretrained)", "yolo11s": "YOLO11s (COCO pretrained)",
          "yolo11m_labelmap": "YOLO11m + label map", "wildlife_yolo11s": "YOLO11s fine-tuned (ours)"}


def bars(ax, groups, series, values, ylabel, fmt="{:.2f}", label_last=True):
    n = len(series); w = 0.8 / n; x = np.arange(len(groups))
    for i, (s, v) in enumerate(zip(series, values)):
        xs = x + (i - (n - 1) / 2) * w
        ax.bar(xs, v, w - 0.03, color=SERIES[i % len(SERIES)], label=s)
        if label_last and i == n - 1:
            for xi, vi in zip(xs, v):
                ax.text(xi, vi + 0.01 * max(1, ax.get_ylim()[1]), fmt.format(vi), ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(x, groups); ax.set_ylabel(ylabel); ax.grid(axis="x", visible=False)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--results", default="results"); a = ap.parse_args()
    R = a.results
    det = json.load(open(os.path.join(R, "detector_metrics.json")))
    order = [m for m in ["yolo11m", "yolo11m_labelmap", "wildlife_yolo11s"] if m in det["models"]]
    names = det["classes"]
    # 1) per-class AP50
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.set_ylim(0, 1.1)
    bars(ax, names + ["mAP@.5", "mAP@.5:.95"], [PRETTY.get(m, m) for m in order],
         [[det["models"][m]["per_class_AP50"][c] for c in names] + [det["models"][m]["mAP50"], det["models"][m]["mAP50_95"]] for m in order],
         "Average precision")
    ax.set_title(f"Detector quality on African Wildlife test split ({det['n_images']} images, {det['n_objects']} objects)", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    fig.tight_layout(); fig.savefig(os.path.join(R, "fig_detector_ap.png"), dpi=160); plt.close(fig)

    # 2) effort simulation
    ef = json.load(open(os.path.join(R, "effort_simulation.json")))
    em = [m for m in order if m in ef["models"]]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, scen, title in ((axs[0], "fast_manual_7s", "Manual baseline 7 s/box (fast)"),
                            (axs[1], "traditional_34.5s", "Manual baseline 34.5 s/box (traditional)")):
        vals = [ef["models"][em[0]][scen]["sec_per_object_manual"]] + [ef["models"][m][scen]["sec_per_object_assisted"] for m in em]
        labels = ["Manual"] + [PRETTY.get(m, m).replace(" (COCO pretrained)", "\npretrained").replace(" fine-tuned (ours)", "\nfine-tuned").replace(" + label map", "\n+ label map") for m in em]
        cols = ["#9a9890"] + SERIES[:len(em)]
        ax.bar(range(len(vals)), vals, 0.6, color=cols)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.1f}s", ha="center", va="bottom", fontsize=8.5, color=INK)
        ax.set_xticks(range(len(vals)), labels, fontsize=8.5); ax.set_title(title, loc="left", fontsize=10)
        ax.set_ylabel("Estimated seconds per object"); ax.grid(axis="x", visible=False)
    fig.suptitle("Simulated annotation effort: manual vs AI-assisted (test split)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(); fig.savefig(os.path.join(R, "fig_effort.png"), dpi=160); plt.close(fig)

    # 3) SAM
    sm = json.load(open(os.path.join(R, "sam_metrics.json")))
    rec = sm["records"]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
    bins = np.linspace(0, 1, 21)
    axs[0].hist([r["sloppy_box_iou"] for r in rec], bins, color=SERIES[1], alpha=.85, label="rough box (no SAM)", rwidth=.9)
    axs[0].hist([r["sam_box_iou"] for r in rec], bins, color=SERIES[0], alpha=.85, label="rough box → SAM", rwidth=.9)
    axs[0].set_xlabel("IoU with ground-truth box"); axs[0].set_ylabel("objects"); axs[0].legend(loc="upper left")
    axs[0].set_title("Smart box tightens rough boxes", loc="left", fontsize=10)
    pc = sm["summary"]["per_class"]; cl = list(pc)
    bars(axs[1], cl, ["one click", "rough box → SAM"], [[pc[c]["click_iou"] for c in cl], [pc[c]["sam_box_iou"] for c in cl]], "mean IoU")
    axs[1].set_ylim(0, 1.05); axs[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2); axs[1].set_title("Per class", loc="left", fontsize=10)
    fig.suptitle(f"MobileSAM interactive segmentation ({sm['summary']['n_objects']} objects)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(); fig.savefig(os.path.join(R, "fig_sam.png"), dpi=160); plt.close(fig)
    print("figures written to", R)


if __name__ == "__main__":
    main()
