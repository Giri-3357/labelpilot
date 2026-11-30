"""Figure + table for the generalisation experiment (eval/evaluate_few_shot.py -> few_shot.json).

  python eval/make_generalization_figure.py   # -> eval/results/generalization/fig_generalization.png, .md
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "results", "generalization")
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]   # validated categorical order (as make_figures.py)
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.facecolor": SURF, "figure.facecolor": SURF, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
                     "axes.titlecolor": INK, "axes.titleweight": "bold", "legend.frameon": False})
ORDER = ["medical pills", "document signatures", "brain MRI tumours", "african wildlife", "construction safety"]


def mean(runs, key):
    v = [r[key] if key != "f1" else r["op"]["f1"] for r in runs]
    return float(np.mean(v)), float(np.std(v))


def main():
    res = json.load(open(os.path.join(OUT, "few_shot.json")))
    names = [n for n in ORDER if n in res] + [n for n in res if n not in ORDER]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, key, title in ((axes[0], "mAP50", "Suggestion quality (mAP@.5)"),
                           (axes[1], "f1", "F1 at the app's threshold")):
        for i, n in enumerate(names):
            runs = res[n]["runs"]
            pts = []
            for tag, k in [("text", 0), ("visual", 1), ("visual", 5), ("visual", 10)]:
                if f"{tag}|{k}" in runs:
                    pts.append((k, *mean(runs[f"{tag}|{k}"], key)))
            if not pts:
                continue
            k, m, s = map(np.array, zip(*pts))
            c = SERIES[i % len(SERIES)]
            ax.plot(k, m, "-o", color=c, lw=2, ms=6, label=n, markeredgecolor=SURF, markeredgewidth=1.5)
            ax.fill_between(k, m - s, m + s, color=c, alpha=0.12, lw=0)
            tr = sorted((int(t.split("|")[1]), mean(r, key)[0]) for t, r in runs.items() if t.startswith("trained|"))
            if tr:
                ax.plot([t[0] for t in tr], [t[1] for t in tr], "s--", color=c, lw=1.5, ms=6, alpha=0.9,
                        markeredgecolor=SURF, markeredgewidth=1.5)
        ax.set_xscale("symlog", linthresh=1)
        has_tr = any(t.startswith("trained|") for n in names for t in res[n]["runs"])
        ticks = [0, 1, 5, 10] + ([25, 50] if has_tr else [])
        ax.set_xticks(ticks)
        ax.set_xticklabels(["0\n(names only)"] + [str(t) for t in ticks[1:]])
        ax.set_xlim(-0.2, 60 if has_tr else 12)
        ax.set_ylim(0, 1)
        ax.set_xlabel("labelled images in the project")
        ax.set_title(title, loc="left")
    axes[0].legend(loc="lower right", fontsize=8.5)
    fig.text(0.01, 0.01, "solid = open-vocabulary model, no training (k = 0: label names only; k ≥ 1: your boxes as visual "
             "examples, mean ± sd of 3 random draws)" + ("   dashed = model trained in the app on k images" if any(
                 t.startswith("trained|") for n in names for t in res[n]["runs"]) else ""),
             fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(OUT, "fig_generalization.png"), dpi=160)

    tr_cols = sorted({t for n in names for t in res[n]["runs"] if t.startswith("trained|")},
                     key=lambda t: int(t.split("|")[1]))
    hdr = ["Domain (classes)", "Eval images / objects", "names only (0)", "1 labelled", "5 labelled", "10 labelled"] + \
          [f"trained {t.split('|')[1]}" for t in tr_cols]
    lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for n in names:
        r = res[n]
        cells = [f"{n} ({', '.join(r['classes'])})", f"{r['n_images']} / {r['n_objects']}"]
        for t in ["text|0", "visual|1", "visual|5", "visual|10"] + tr_cols:
            if t in r["runs"]:
                m, _ = mean(r["runs"][t], "mAP50")
                f, _ = mean(r["runs"][t], "f1")
                cells.append(f"{m:.2f} / {f:.2f}")
            else:
                cells.append("–")
        lines.append("| " + " | ".join(cells) + " |")
    md = "*Cells: mAP@.5 / F1 at the app's threshold.*\n\n" + "\n".join(lines) + "\n"
    open(os.path.join(OUT, "generalization.md"), "w").write(md)
    print(md)


if __name__ == "__main__":
    main()
