"""Evaluate the interactive SAM tools against ground-truth boxes.

Two simulated user interactions per ground-truth object:
  1. Smart click  – one positive click at the box centre (what a user does with tool S).
  2. Smart box    – a sloppy, quickly drawn box (each edge jittered by up to ±15 % of the
                    object size) that SAM snaps to the object (tool R). The baseline is the
                    IoU of the sloppy box itself, i.e. what the user would get without SAM.
Metric: IoU between the bounding box of SAM's mask and the GT box.

Example:
  python eval/evaluate_sam.py --data data/african-wildlife/african-wildlife.yaml --split test --limit 60
"""
import argparse
import json
import os
import time

import cv2
import numpy as np

from common import iou_xywh, load_yolo_dataset


def mask_bbox(mask):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--sam", default="weights/mobile_sam.pt")
    ap.add_argument("--limit", type=int, default=60)
    ap.add_argument("--jitter", type=float, default=0.15)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="eval/results")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from ultralytics.models.sam import Predictor as SAMPredictor
    rng = np.random.default_rng(a.seed)
    names, items = load_yolo_dataset(a.data, a.split, a.limit)
    sam = SAMPredictor(overrides=dict(conf=0.25, task="segment", mode="predict", imgsz=1024, model=a.sam,
                                      save=False, verbose=False, device=a.device))
    rec = []
    t_embed = t_dec = 0.0; n_dec = 0
    for it in items:
        if not it["boxes"]:
            continue
        img = cv2.imread(it["path"]); H, W = img.shape[:2]
        t0 = time.perf_counter(); sam.reset_image(); sam.set_image(img); t_embed += time.perf_counter() - t0
        for c, x, y, w, h in it["boxes"]:
            gt = [x, y, w, h]
            # 1) centre click
            t0 = time.perf_counter()
            r = sam(points=[[[x + w / 2, y + h / 2]]], labels=[[1]])[0]
            t_dec += time.perf_counter() - t0; n_dec += 1
            bb = mask_bbox(r.masks.data[0].cpu().numpy() > 0.5) if r.masks is not None and len(r.masks.data) else None
            click_iou = iou_xywh(bb, gt) if bb else 0.0
            # 2) sloppy box -> SAM
            j = rng.uniform(-a.jitter, a.jitter, 4)
            x1 = np.clip(x + j[0] * w, 0, W - 1); y1 = np.clip(y + j[1] * h, 0, H - 1)
            x2 = np.clip(x + w + j[2] * w, x1 + 2, W); y2 = np.clip(y + h + j[3] * h, y1 + 2, H)
            sloppy = [x1, y1, x2 - x1, y2 - y1]
            r = sam(bboxes=[[x1, y1, x2, y2]])[0]
            bb2 = mask_bbox(r.masks.data[0].cpu().numpy() > 0.5) if r.masks is not None and len(r.masks.data) else None
            rec.append({"image": os.path.basename(it["path"]), "class": names[c],
                        "rel_size": (w * h) / (W * H),
                        "click_iou": click_iou,
                        "sloppy_box_iou": iou_xywh(sloppy, gt),
                        "sam_box_iou": iou_xywh(bb2, gt) if bb2 else 0.0})
    click = np.array([r["click_iou"] for r in rec]); sl = np.array([r["sloppy_box_iou"] for r in rec])
    sb = np.array([r["sam_box_iou"] for r in rec])
    per_class = {}
    for n in names:
        sel = [r for r in rec if r["class"] == n]
        if sel:
            per_class[n] = {"n": len(sel), "click_iou": float(np.mean([r["click_iou"] for r in sel])),
                            "sam_box_iou": float(np.mean([r["sam_box_iou"] for r in sel]))}
    summary = {
        "n_objects": len(rec), "n_images": len(items), "jitter": a.jitter,
        "smart_click": {"mean_iou": float(click.mean()), "median_iou": float(np.median(click)),
                        "share_iou_ge_0.5": float((click >= 0.5).mean()), "share_iou_ge_0.75": float((click >= 0.75).mean())},
        "sloppy_box_without_sam": {"mean_iou": float(sl.mean()), "share_iou_ge_0.75": float((sl >= 0.75).mean())},
        "smart_box_with_sam": {"mean_iou": float(sb.mean()), "share_iou_ge_0.75": float((sb >= 0.75).mean())},
        "per_class": per_class,
        "timing_s": {"embedding_per_image": t_embed / max(1, len(items)), "decoder_per_prompt": t_dec / max(1, n_dec)},
        "worst_click_cases": sorted(rec, key=lambda r: r["click_iou"])[:8],
    }
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "sam_metrics.json"), "w") as f:
        json.dump({"summary": summary, "records": rec}, f, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "worst_click_cases"}, indent=1))


if __name__ == "__main__":
    main()
