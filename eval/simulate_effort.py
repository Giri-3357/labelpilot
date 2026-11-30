"""Simulated annotation effort: manual vs. AI-assisted, using ground truth.

For every image, we compare what a user must do to reach the ground truth:

  manual   : draw every object                                   -> n_gt * T_DRAW
  assisted : start from the detector's suggestions (conf >= 0.40, the app default), then
             * suggestion matches GT (IoU>=0.85, right class) -> verify/accept   T_VERIFY
             * matches with 0.5<=IoU<0.85, right class        -> adjust box      T_ADJUST
             * matches but wrong class                        -> relabel         T_VERIFY + T_RELABEL (+adjust if loose)
             * false positive                                 -> delete          T_DELETE
             * missed GT                                      -> SAM smart click (if it yields IoU>=0.75,
                                                                 probability p from evaluate_sam) else draw
Counts actions (clicks/drags/keys) as well as estimated seconds.

Timing constants (seconds) – the two literature values are cited, the rest are our assumptions and
can be overridden on the command line. Real measured times from the app (sessions.csv) are analysed
separately by analyze_sessions.py and are the primary evidence.
  T_DRAW_TRADITIONAL = 34.5  Su et al. 2012 via Papadopoulos et al. 2017 (ILSVRC protocol incl. quality control)
  T_DRAW_FAST        = 7.0   Papadopoulos et al. 2017 (extreme clicking) – used as a conservative manual baseline
  T_VERIFY           = 1.6   Papadopoulos et al. 2016 (box verification)
  T_ADJUST = 4.0, T_RELABEL = 1.5, T_DELETE = 1.6, T_SAM_CLICK = 2.6  (assumptions)

Example:
  python eval/simulate_effort.py --data data/african-wildlife/african-wildlife.yaml --split test \
     --preds eval/results/preds_yolo11m.json eval/results/preds_wildlife_yolo11s.json --sam eval/results/sam_metrics.json
"""
import argparse
import json
import os

import numpy as np

from common import greedy_match, load_yolo_dataset

T = dict(DRAW_FAST=7.0, DRAW_TRADITIONAL=34.5, VERIFY=1.6, ADJUST=4.0, RELABEL=1.5, DELETE=1.6, SAM_CLICK=2.6)
ACT = dict(DRAW=2, VERIFY=0, ADJUST=1, RELABEL=1, DELETE=1, SAM_CLICK=1, CLASS_PICK=1)


def simulate(items, preds, p_sam, draw_t, conf=0.25, tight=0.85):
    tot = dict(manual_t=0.0, assisted_t=0.0, manual_a=0, assisted_a=0, accepted=0, adjusted=0,
               relabeled=0, deleted=0, drawn=0, sam=0, n_gt=0)
    for it, ps in zip(items, preds):
        gts = it["boxes"]; ps = [p for p in ps if p[5] >= conf]
        n = len(gts); tot["n_gt"] += n
        tot["manual_t"] += n * draw_t
        tot["manual_a"] += n * (ACT["DRAW"] + ACT["CLASS_PICK"])
        m, ug, up = greedy_match(gts, ps, 0.5)
        t = 0.0; a = 0
        for gi, pi, v in m:
            right = gts[gi][0] == ps[pi][0]
            if right and v >= tight:
                t += T["VERIFY"]; tot["accepted"] += 1
            elif right:
                t += T["VERIFY"] + T["ADJUST"]; a += ACT["ADJUST"]; tot["adjusted"] += 1
            else:
                t += T["VERIFY"] + T["RELABEL"] + (T["ADJUST"] if v < tight else 0)
                a += ACT["RELABEL"] + (ACT["ADJUST"] if v < tight else 0); tot["relabeled"] += 1
        t += len(up) * T["DELETE"]; a += len(up) * ACT["DELETE"]; tot["deleted"] += len(up)
        # missed objects: SAM click succeeds with probability p_sam, otherwise draw by hand
        for _ in ug:
            t += p_sam * T["SAM_CLICK"] + (1 - p_sam) * (T["SAM_CLICK"] + draw_t)
            a += ACT["SAM_CLICK"] + ACT["CLASS_PICK"] + (1 - p_sam) * ACT["DRAW"]
            tot["sam"] += p_sam; tot["drawn"] += 1 - p_sam
        if ps:
            a += 1  # one "accept all" key press per image
        tot["assisted_t"] += t; tot["assisted_a"] += a
    tot["time_saving_pct"] = 100 * (1 - tot["assisted_t"] / tot["manual_t"]) if tot["manual_t"] else 0
    tot["action_saving_pct"] = 100 * (1 - tot["assisted_a"] / tot["manual_a"]) if tot["manual_a"] else 0
    tot["sec_per_object_manual"] = tot["manual_t"] / max(1, tot["n_gt"])
    tot["sec_per_object_assisted"] = tot["assisted_t"] / max(1, tot["n_gt"])
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--preds", nargs="+", required=True, help="preds_*.json written by evaluate_detector.py")
    ap.add_argument("--sam", default=None, help="sam_metrics.json from evaluate_sam.py")
    ap.add_argument("--conf", type=float, default=0.40, help="suggestion threshold (app default)")
    ap.add_argument("--out", default="eval/results")
    for k, v in T.items():
        ap.add_argument(f"--t-{k.lower().replace('_', '-')}", type=float, default=v)
    a = ap.parse_args()
    for k in T:
        T[k] = getattr(a, f"t_{k.lower()}")
    names, items = load_yolo_dataset(a.data, a.split)
    p_sam = 0.0
    if a.sam and os.path.exists(a.sam):
        p_sam = json.load(open(a.sam))["summary"]["smart_click"]["share_iou_ge_0.75"]
    res = {"constants": T, "p_sam_click_success": p_sam, "conf": a.conf, "models": {}}
    rows = []
    for pf in a.preds:
        d = json.load(open(pf))
        by_path = dict(zip(d["images"], d["preds"]))
        sel = [it for it in items if it["path"] in by_path]
        preds = [by_path[it["path"]] for it in sel]
        tag = os.path.basename(pf)[6:-5]
        res["models"][tag] = {}
        for scen, dt in (("fast_manual_7s", T["DRAW_FAST"]), ("traditional_34.5s", T["DRAW_TRADITIONAL"])):
            r = simulate(sel, preds, p_sam, dt, conf=a.conf)
            res["models"][tag][scen] = r
            rows.append(f"| {tag} | {scen} | {r['sec_per_object_manual']:.1f} | {r['sec_per_object_assisted']:.1f} | "
                        f"{r['time_saving_pct']:.1f}% | {r['manual_a'] / r['n_gt']:.2f} | {r['assisted_a'] / r['n_gt']:.2f} | "
                        f"{r['action_saving_pct']:.1f}% | {r['accepted']}/{r['adjusted']}/{r['relabeled']}/{r['deleted']}/{r['sam'] + r['drawn']:.0f} |")
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "effort_simulation.json"), "w"), indent=1)
    md = ["| Model | Manual baseline | s/obj manual | s/obj assisted | time saved | actions/obj manual | actions/obj assisted | actions saved | accepted/adjusted/relabelled/deleted FP/missed |",
          "|---|---|---|---|---|---|---|---|---|"] + rows
    open(os.path.join(a.out, "effort_simulation.md"), "w").write("\n".join(md) + "\n")
    print(f"p(SAM click IoU>=0.75) = {p_sam:.3f}")
    print("\n".join(md))


if __name__ == "__main__":
    main()
