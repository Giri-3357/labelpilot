"""Zero-shot evaluation of the open-vocabulary detector (YOLOE) on datasets it was never trained on.

The model only gets the dataset's class names as text prompts - exactly what the app does with a
project's label list - so this measures how well the AI assistance generalises to new image domains
and new classes *before any labelling or training*.

  python eval/evaluate_open_vocab.py \
      --data data/datasets/medical-pills/data.yaml --split val \
      --models weights/yoloe-11s-seg.pt --out eval/results/open_vocab

Prompt overrides (like the app's label map) can be given as JSON: --prompts '{"no helmet": "no_helmet"}'.
Writes open_vocab_metrics.json (merged across runs, one entry per dataset+model) and a markdown table.
"""
import argparse
import json
import os
import time

import numpy as np

from common import load_yolo_dataset
from evaluate_detector import coco_eval, operating_point


def prompts_for(names, extra=None):
    """Same rule as the app (backend/app/main.py::_prompts): class name with _/- -> space, plus synonyms."""
    p = {n.replace("_", " ").replace("-", " ").strip(): n for n in names}
    p.update(extra or {})
    return p


def predict_all(model_path, items, names, prompts, device="cpu", imgsz=640):
    from ultralytics import YOLOE
    model = YOLOE(model_path)
    texts = list(prompts)
    model.set_classes(texts)
    cls_of = {i: names.index(prompts[t]) for i, t in enumerate(texts)}
    preds, t = [], 0.0
    for it in items:
        t0 = time.perf_counter()
        r = model.predict(it["path"], conf=0.001, iou=0.6, imgsz=imgsz, device=device, verbose=False, max_det=100)[0]
        t += time.perf_counter() - t0
        out = []
        for b in r.boxes:
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            out.append((cls_of[int(b.cls)], x1, y1, x2 - x1, y2 - y1, float(b.conf)))
        out.sort(key=lambda p: -p[5])
        preds.append(out)
    return preds, t / max(1, len(items))


def best_threshold(items, preds, grid=np.arange(0.05, 0.61, 0.05)):
    rows = [(round(float(c), 2), operating_point(items, preds, conf=c)[0]["f1"]) for c in grid]
    return max(rows, key=lambda r: r[1]), rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--name", default=None, help="dataset name used in the table")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--prompts", default=None, help="extra prompts JSON {text: class}")
    ap.add_argument("--conf", type=float, default=0.25, help="operating threshold used in the app for open-vocab")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="eval/results/open_vocab")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    names, items = load_yolo_dataset(a.data, a.split, a.limit)
    ds = a.name or os.path.basename(os.path.dirname(os.path.abspath(a.data)))
    n_obj = sum(len(i["boxes"]) for i in items)
    prompts = prompts_for(names, json.loads(a.prompts) if a.prompts else None)
    print(f"{ds}: {len(items)} images, {n_obj} objects, prompts={list(prompts)}")
    mpath = os.path.join(a.out, "open_vocab_metrics.json")
    report = json.load(open(mpath)) if os.path.exists(mpath) else {}
    for mp in a.models:
        tag = os.path.splitext(os.path.basename(mp))[0]
        preds, sec = predict_all(mp, items, names, prompts, a.device)
        ce = coco_eval(names, items, preds)
        op, _ = operating_point(items, preds, conf=a.conf)
        (bc, bf1), sweep = best_threshold(items, preds)
        report[f"{ds}|{tag}"] = {"dataset": ds, "model": tag, "split": a.split, "n_images": len(items),
                                 "n_objects": n_obj, "classes": names, "prompts": prompts, **ce,
                                 "operating_point": op, "best_conf": bc, "best_f1": bf1, "sweep": sweep,
                                 "sec_per_image": sec}
        print(f"== {tag}: mAP50={ce['mAP50']:.3f} mAP50-95={ce['mAP50_95']:.3f} "
              f"P/R/F1@{a.conf}={op['precision']:.2f}/{op['recall']:.2f}/{op['f1']:.2f} "
              f"best F1 {bf1:.2f}@{bc}  {sec:.2f}s/img  " +
              ", ".join(f"{k}:{v:.2f}" for k, v in ce["per_class_AP50"].items()))
        json.dump(report, open(mpath, "w"), indent=1)
    lines = ["| Dataset | Model | Images | Objects | mAP@.5 | mAP@.5:.95 | P | R | F1 | s/img |", "|---" * 10 + "|"]
    for k, m in report.items():
        op = m["operating_point"]
        lines.append(f"| {m['dataset']} | {m['model']} | {m['n_images']} | {m['n_objects']} | {m['mAP50']:.3f} | "
                     f"{m['mAP50_95']:.3f} | {op['precision']:.2f} | {op['recall']:.2f} | {op['f1']:.2f} | {m['sec_per_image']:.2f} |")
    open(os.path.join(a.out, "open_vocab_metrics.md"), "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
