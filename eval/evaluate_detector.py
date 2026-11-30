"""Evaluate one or more detection models on a YOLO-format dataset.

Metrics (COCO protocol via pycocotools):
  * mAP@[.5:.95], mAP@.5, per-class AP@.5
  * at the app's operating threshold (conf=0.40, chosen on the val split): precision, recall, F1 and the
    mean IoU of true-positive boxes (how tight the suggested boxes are)
Also saves failure-case images (missed objects / false positives / wrong class).

Example:
  python eval/evaluate_detector.py --data data/african-wildlife/african-wildlife.yaml --split test \
      --models weights/yolo11m.pt weights/wildlife_yolo11s.pt --out eval/results
"""
import argparse
import contextlib
import io
import json
import os
import time

import cv2
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from common import greedy_match, load_yolo_dataset, map_model_names, to_coco_gt


def predict_all(model_path, items, names, imgsz, device, tta=False, label_map=None):
    from ultralytics import YOLO
    model = YOLO(model_path)
    if not imgsz:  # native training resolution, as in the app
        v = (getattr(model, "ckpt", None) or {}).get("train_args", {}).get("imgsz", 640)
        imgsz = int(v[0] if isinstance(v, (list, tuple)) else v)
    idmap = map_model_names(model.names, names, label_map)
    preds, t = [], 0.0
    for it in items:
        t0 = time.perf_counter()
        r = model.predict(it["path"], conf=0.001, iou=0.6, imgsz=imgsz, device=device, verbose=False,
                          augment=tta, max_det=100)[0]
        t += time.perf_counter() - t0
        out = []
        for b in r.boxes:
            c = int(b.cls)
            if c not in idmap:
                continue  # class the dataset does not have (e.g. 'person' for a wildlife set)
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            out.append((idmap[c], x1, y1, x2 - x1, y2 - y1, float(b.conf)))
        out.sort(key=lambda p: -p[5])
        preds.append(out)
    return preds, idmap, t / max(1, len(items))


def coco_eval(names, items, preds):
    gt = to_coco_gt(names, items)
    with contextlib.redirect_stdout(io.StringIO()):
        cg = COCO(); cg.dataset = gt; cg.createIndex()
        dets = [{"image_id": i, "category_id": p[0], "bbox": list(p[1:5]), "score": p[5]}
                for i, ps in enumerate(preds) for p in ps]
        if not dets:
            return {"mAP50_95": 0.0, "mAP50": 0.0, "per_class_AP50": {n: 0.0 for n in names}}
        cd = cg.loadRes(dets)
        E = COCOeval(cg, cd, "bbox"); E.evaluate(); E.accumulate(); E.summarize()
    prec = E.eval["precision"]  # [T, R, K, A, M]
    per_class = {}
    for k, n in enumerate(names):
        p = prec[0, :, k, 0, -1]
        p = p[p > -1]
        per_class[n] = float(p.mean()) if p.size else float("nan")
    return {"mAP50_95": float(E.stats[0]), "mAP50": float(E.stats[1]), "per_class_AP50": per_class}


def operating_point(items, preds, conf=0.25, thr=0.5):
    tp = fp = fn = wrong_cls = 0
    ious, per_image = [], []
    for it, ps in zip(items, preds):
        ps = [p for p in ps if p[5] >= conf]
        m, ug, up = greedy_match(it["boxes"], ps, thr, class_aware=False)
        ok = [(g, p, v) for g, p, v in m if it["boxes"][g][0] == ps[p][0]]
        bad = len(m) - len(ok)
        tp += len(ok); wrong_cls += bad; fn += len(ug) + bad; fp += len(up) + bad
        ious += [v for _, _, v in ok]
        per_image.append({"path": it["path"], "missed": len(ug), "fp": len(up), "wrong_class": bad, "n_gt": len(it["boxes"])})
    P = tp / (tp + fp) if tp + fp else 0.0
    R = tp / (tp + fn) if tp + fn else 0.0
    return {"conf": conf, "tp": tp, "fp": fp, "fn": fn, "wrong_class": wrong_cls,
            "precision": P, "recall": R, "f1": 2 * P * R / (P + R) if P + R else 0.0,
            "mean_iou_tp": float(np.mean(ious)) if ious else 0.0,
            "iou_ge_0.75": float(np.mean(np.array(ious) >= 0.75)) if ious else 0.0}, per_image


def save_failures(items, preds, names, per_image, out_dir, conf=0.25, k=8):
    os.makedirs(out_dir, exist_ok=True)
    worst = sorted(range(len(items)), key=lambda i: -(per_image[i]["missed"] + per_image[i]["fp"] + per_image[i]["wrong_class"]))[:k]
    saved = []
    for i in worst:
        pi = per_image[i]
        if pi["missed"] + pi["fp"] + pi["wrong_class"] == 0:
            continue
        img = cv2.imread(items[i]["path"])
        for c, x, y, w, h in items[i]["boxes"]:
            cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), (0, 200, 0), 2)
            cv2.putText(img, f"GT {names[c]}", (int(x), int(y) + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 0), 2)
        for c, x, y, w, h, s in preds[i]:
            if s < conf:
                continue
            cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), (0, 0, 255), 2)
            cv2.putText(img, f"{names[c]} {s:.2f}", (int(x), max(12, int(y) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
        fn = os.path.join(out_dir, f"fail_{i:03d}_{os.path.basename(items[i]['path']).replace(' ', '_')}")
        cv2.imwrite(fn, img)
        saved.append({**pi, "file": fn})
    return saved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--imgsz", type=int, default=0, help="0 = native training size of each model")
    ap.add_argument("--conf", type=float, default=0.40, help="operating threshold used in the app")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--label-map", default=None, help='JSON, e.g. \'{"cow": "buffalo"}\' (applied to all models)')
    ap.add_argument("--tag-suffix", default="")
    ap.add_argument("--out", default="eval/results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    names, items = load_yolo_dataset(a.data, a.split, a.limit)
    n_obj = sum(len(i["boxes"]) for i in items)
    print(f"dataset: {len(items)} images, {n_obj} objects, classes={names}")
    report = {"dataset": a.data, "split": a.split, "n_images": len(items), "n_objects": n_obj, "classes": names, "models": {}}
    for mp in a.models:
        tag = os.path.splitext(os.path.basename(mp))[0] + ("_tta" if a.tta else "") + a.tag_suffix
        lm = json.loads(a.label_map) if a.label_map else None
        preds, idmap, sec = predict_all(mp, items, names, a.imgsz, a.device, a.tta, lm)
        ce = coco_eval(names, items, preds)
        op, per_img = operating_point(items, preds, conf=a.conf)
        fails = save_failures(items, preds, names, per_img, os.path.join(a.out, f"failures_{tag}"), conf=a.conf)
        covered = sorted({names[v] for v in idmap.values()})
        sub = [ce["per_class_AP50"][c] for c in covered]
        report["models"][tag] = {**ce, "operating_point": op, "sec_per_image": sec,
                                 "classes_known_to_model": covered,
                                 "mAP50_known_classes": float(np.mean(sub)) if sub else 0.0,
                                 "failure_examples": fails}
        with open(os.path.join(a.out, f"preds_{tag}.json"), "w") as f:
            json.dump({"images": [it["path"] for it in items], "preds": preds}, f)
        print(f"\n== {tag}  ({sec:.2f} s/img, knows {covered})")
        print(f"mAP50-95={ce['mAP50_95']:.3f}  mAP50={ce['mAP50']:.3f}  per-class AP50=" +
              ", ".join(f"{k}:{v:.3f}" for k, v in ce["per_class_AP50"].items()))
        print(f"@conf {a.conf}: P={op['precision']:.3f} R={op['recall']:.3f} F1={op['f1']:.3f} meanIoU(TP)={op['mean_iou_tp']:.3f} wrong-class={op['wrong_class']}")
    mpath = os.path.join(a.out, "detector_metrics.json")
    if os.path.exists(mpath):  # merge with earlier runs so several invocations build one table
        old = json.load(open(mpath))
        if old.get("dataset") == report["dataset"] and old.get("split") == report["split"]:
            old["models"].update(report["models"]); report = old
    with open(mpath, "w") as f:
        json.dump(report, f, indent=1)
    # markdown table
    lines = ["| Model | mAP@.5:.95 | mAP@.5 | " + " | ".join(f"AP50 {n}" for n in names) +
             f" | P@{a.conf} | R@{a.conf} | F1 | mean IoU (TP) | s/img |",
             "|" + "---|" * (8 + len(names))]
    for tag, m in report["models"].items():
        op = m["operating_point"]
        lines.append(f"| {tag} | {m['mAP50_95']:.3f} | {m['mAP50']:.3f} | " +
                     " | ".join(f"{m['per_class_AP50'][n]:.3f}" for n in names) +
                     f" | {op['precision']:.3f} | {op['recall']:.3f} | {op['f1']:.3f} | {op['mean_iou_tp']:.3f} | {m['sec_per_image']:.2f} |")
    open(os.path.join(a.out, "detector_metrics.md"), "w").write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
