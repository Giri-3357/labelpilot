"""Choose the suggestion threshold on the VALIDATION split (never on test).
Uses preds_*.json from evaluate_detector.py run with --split val.

  python eval/evaluate_detector.py --data DATA --split val --models weights/wildlife_yolo11s.pt --out eval/results/val
  python eval/threshold_sweep.py --data DATA --split val --preds eval/results/val/preds_wildlife_yolo11s.json
"""
import argparse
import json
import os

from common import load_yolo_dataset
from evaluate_detector import operating_point
from simulate_effort import simulate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--split", default="val")
    ap.add_argument("--preds", required=True); ap.add_argument("--p-sam", type=float, default=0.637)
    ap.add_argument("--out", default="eval/results")
    a = ap.parse_args()
    _, items = load_yolo_dataset(a.data, a.split)
    d = json.load(open(a.preds)); bp = dict(zip(d["images"], d["preds"]))
    items = [i for i in items if i["path"] in bp]; preds = [bp[i["path"]] for i in items]
    rows, best = [], None
    for c in [0.15, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.65]:
        op, _ = operating_point(items, preds, conf=c)
        r = simulate(items, preds, a.p_sam, 7.0, conf=c)
        rows.append({"conf": c, "precision": op["precision"], "recall": op["recall"], "f1": op["f1"],
                     "sec_per_object": r["sec_per_object_assisted"], "time_saving_pct_7s": r["time_saving_pct"]})
        if best is None or op["f1"] > best["f1"]:
            best = rows[-1]
    md = ["| conf | precision | recall | F1 | sim. s/object | time saved (7 s baseline) |", "|---|---|---|---|---|---|"]
    md += [f"| {r['conf']:.2f} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} | {r['sec_per_object']:.2f} | {r['time_saving_pct_7s']:.1f}% |" for r in rows]
    tag = os.path.basename(a.preds)[6:-5]
    os.makedirs(a.out, exist_ok=True)
    open(os.path.join(a.out, f"threshold_sweep_{tag}_{a.split}.md"), "w").write("\n".join(md) + f"\n\nBest F1 at conf = {best['conf']}\n")
    print("\n".join(md)); print("best F1 at conf", best["conf"])


if __name__ == "__main__":
    main()
