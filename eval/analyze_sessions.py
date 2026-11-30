"""Analyse the real timing log recorded by the app (Project page -> sessions.csv,
or straight from the SQLite database).

Every time a user presses "Done & next" the app stores: mode (manual / assisted),
seconds spent on the image, number of editing actions, objects in the result,
accepted / edited / deleted AI suggestions.

Outputs summary table, Mann-Whitney U test (time per object, manual vs assisted)
and a box plot.

Example:
  python eval/analyze_sessions.py --csv sessions_project1.csv
  python eval/analyze_sessions.py --db data/labelpilot.db --project 1
"""
import argparse
import json
import os
import sqlite3

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import mannwhitneyu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv")
    ap.add_argument("--db")
    ap.add_argument("--project", type=int)
    ap.add_argument("--out", default="eval/results")
    a = ap.parse_args()
    if a.csv:
        df = pd.read_csv(a.csv)
    else:
        con = sqlite3.connect(a.db)
        q = "SELECT s.* FROM sessions s JOIN images i ON i.id=s.image_id" + (" WHERE i.project_id=?" if a.project else "")
        df = pd.read_sql(q, con, params=(a.project,) if a.project else None)
    df = df[df.n_final > 0].copy()
    df["sec_per_object"] = df.duration_s / df.n_final
    df["actions_per_object"] = df.n_actions / df.n_final
    g = df.groupby("mode").agg(images=("image_id", "count"), objects=("n_final", "sum"),
                               total_s=("duration_s", "sum"), median_s_per_image=("duration_s", "median"),
                               mean_s_per_object=("sec_per_object", "mean"),
                               median_s_per_object=("sec_per_object", "median"),
                               mean_actions_per_object=("actions_per_object", "mean"),
                               accepted=("n_accepted", "sum"), suggestions=("n_suggestions", "sum"),
                               edited=("n_edited", "sum"), deleted=("n_deleted", "sum"))
    g["pooled_s_per_object"] = g.total_s / g.objects
    g["acceptance_rate"] = g.accepted / g.suggestions.replace(0, float("nan"))
    print(g.round(2).T.to_string())
    out = {"summary": json.loads(g.round(4).to_json(orient="index"))}
    if {"manual", "assisted"} <= set(df["mode"]):
        m = df[df["mode"] == "manual"].sec_per_object; s = df[df["mode"] == "assisted"].sec_per_object
        u, p = mannwhitneyu(m, s, alternative="greater")
        saving = 100 * (1 - g.loc["assisted", "pooled_s_per_object"] / g.loc["manual", "pooled_s_per_object"])
        out["time_saving_pct"] = float(saving)
        out["mann_whitney"] = {"U": float(u), "p_value_manual_slower": float(p)}
        print(f"\nTime saved per object: {saving:.1f}%   (Mann-Whitney U={u:.0f}, one-sided p={p:.4f})")
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
        for k, (col, lab) in enumerate((("sec_per_object", "seconds per object"), ("actions_per_object", "actions per object"))):
            ax[k].boxplot([df[df["mode"] == "manual"][col], df[df["mode"] == "assisted"][col]], tick_labels=["manual", "AI-assisted"])
            ax[k].set_ylabel(lab); ax[k].grid(axis="y", alpha=.3)
        fig.suptitle("Measured annotation effort (LabelPilot session log)")
        fig.tight_layout()
        os.makedirs(a.out, exist_ok=True)
        fig.savefig(os.path.join(a.out, "sessions_boxplot.png"), dpi=150)
    os.makedirs(a.out, exist_ok=True)
    json.dump(out, open(os.path.join(a.out, "sessions_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
