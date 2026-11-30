"""How fast does the AI assistance adapt to a NEW domain? (report §5.6)

For datasets the system has never been trained on, compare suggestion quality after labelling k images:
  * text   (k = 0) : zero-shot, the open-vocabulary model only knows the class names
  * visual (k = 1, 5, 10): the boxes of the first k labelled images are used as visual prompts
                     (what the app does automatically once the user has labelled images - no training)
  * trained (k = 10, 25, 50): in-app fine-tuning of YOLO11s on k labelled images (eval/evaluate_few_shot.py --train)

The code path is the app's own (backend/app/ai.py), so this measures what the user gets.

  python eval/evaluate_few_shot.py --data data/datasets/medical-pills/data.yaml --split val --name pills
"""
import argparse
import json
import math
import os
import random
import shutil
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from backend.app import ai  # noqa: E402
from common import load_yolo_dataset  # noqa: E402
from evaluate_detector import coco_eval, operating_point  # noqa: E402
from evaluate_open_vocab import best_threshold, prompts_for  # noqa: E402


def examples_from(items, names, prompts, k):
    """Visual prompts from the first k labelled training images, as the app builds them."""
    inv = {c: t for t, c in prompts.items()}
    ex = {}
    for it in items[:k]:
        per = {}
        for c, x, y, w, h in it["boxes"]:
            per.setdefault(names[c], []).append([x, y, x + w, y + h])
        for cname, boxes in per.items():
            ex.setdefault(inv[cname], []).append((it["path"], boxes))
    return ex


def predict_ov(model, items, names, prompts, examples, text_weight=None):
    ai._ov_prompts.clear()
    texts = list(prompts)
    preds, t = [], 0.0
    for it in items:
        t0 = time.perf_counter()
        dets = ai.detect(it["path"], model, conf=0.001, iou=0.6, imgsz=640, prompts=texts, examples=examples,
                           text_weight=text_weight)
        t += time.perf_counter() - t0
        out = [(names.index(prompts[d["label"]]), *d["bbox"], d["score"]) for d in dets]
        preds.append(sorted(out, key=lambda p: -p[5])[:100])
    return preds, t / max(1, len(items))


def app_filter(preds, conf=0.20, rel=0.3, floor=0.01):
    """The app's adaptive threshold for text-only (zero-shot) suggestions (backend/app/main.py::_run_detector)."""
    out = []
    for ps in preds:
        top = max((p[5] for p in ps), default=0.0)
        thr = min(conf, max(floor, rel * top))
        out.append([p for p in ps if p[5] >= thr])
    return out


def train_k(items, names, k, epochs, imgsz, workdir):
    """Fine-tune YOLO11s on k labelled images (80/20 split like the app) and return the weights."""
    from ultralytics import YOLO
    root = os.path.join(workdir, f"k{k}")
    shutil.rmtree(root, ignore_errors=True)
    sub = items[:k]
    n_val = max(1, round(0.2 * k))
    for split, rows in (("val", sub[:n_val]), ("train", sub[n_val:])):
        os.makedirs(os.path.join(root, "images", split)); os.makedirs(os.path.join(root, "labels", split))
        for i, it in enumerate(rows):
            stem = f"{i}_{os.path.splitext(os.path.basename(it['path']))[0]}"
            shutil.copy(it["path"], os.path.join(root, "images", split, stem + os.path.splitext(it["path"])[1]))
            with open(os.path.join(root, "labels", split, stem + ".txt"), "w") as f:
                f.write("\n".join(f"{c} {(x + w / 2) / it['width']:.6f} {(y + h / 2) / it['height']:.6f} "
                                  f"{w / it['width']:.6f} {h / it['height']:.6f}" for c, x, y, w, h in it["boxes"]))
    yml = os.path.join(root, "data.yaml")
    with open(yml, "w") as f:
        f.write(f"path: {root}\ntrain: images/train\nval: images/val\nnames: {json.dumps(dict(enumerate(names)))}\n")
    from backend.app.train import MIN_STEPS, BATCH  # same step budget as the app's training job
    epochs = max(epochs, math.ceil(MIN_STEPS / max(1, math.ceil((k - n_val) / BATCH))))
    YOLO(ai._weight_path("yolo11s.pt")).train(data=yml, epochs=epochs, imgsz=imgsz, batch=BATCH, device=ai.DEVICE,
                                              workers=0, project=root, name="run", exist_ok=True, plots=False,
                                              verbose=False, patience=epochs, cos_lr=True)
    return os.path.join(root, "run", "weights", "best.pt")


def predict_closed(weights, items, imgsz):
    from ultralytics import YOLO
    m = YOLO(weights)
    preds, t = [], 0.0
    for it in items:
        t0 = time.perf_counter()
        r = m.predict(it["path"], conf=0.001, iou=0.6, imgsz=imgsz, device=ai.DEVICE, verbose=False, max_det=100)[0]
        t += time.perf_counter() - t0
        preds.append([(int(b.cls), *(lambda q: (q[0], q[1], q[2] - q[0], q[3] - q[1]))(b.xyxy[0].tolist()),
                       float(b.conf)) for b in r.boxes])
    return preds, t / max(1, len(items))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test", help="evaluation split")
    ap.add_argument("--pool-split", default="train", help="split the 'labelled' images come from")
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="yoloe-26s-seg.pt")
    ap.add_argument("--shots", default="0,1,5,10")
    ap.add_argument("--train-shots", default="", help="e.g. 10,25,50 (CPU: a few minutes each)")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--limit", type=int, default=None, help="random subset of the evaluation split")
    ap.add_argument("--seeds", type=int, default=3, help="different random draws of the k labelled images")
    ap.add_argument("--text-weight", default=None, help='blend text into visual prompts: a number or "auto"')
    ap.add_argument("--tag", default="visual", help="name of the visual-prompt variant in the results")
    ap.add_argument("--out", default="eval/results/generalization")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    names, items = load_yolo_dataset(a.data, a.split)
    random.Random(0).shuffle(items)
    items = items[:a.limit] if a.limit else items
    _, pool = load_yolo_dataset(a.data, a.pool_split)
    pool = [p for p in pool if p["boxes"]]
    prompts = prompts_for(names)
    n_obj = sum(len(i["boxes"]) for i in items)
    print(f"{a.name}: eval {len(items)} images / {n_obj} objects, pool {len(pool)} images, classes {names}")
    mpath = os.path.join(a.out, "few_shot.json")
    res = json.load(open(mpath)) if os.path.exists(mpath) else {}
    entry = res.setdefault(a.name, {"runs": {}})
    entry.update({"n_images": len(items), "n_objects": n_obj, "classes": names, "split": a.split})
    rows = entry["runs"]

    def record(tag, k, seed, preds, sec):
        ce = coco_eval(names, items, preds)
        (bc, bf1), _ = best_threshold(items, preds)
        # F1 at the threshold the app actually uses for this kind of suggestion
        if tag == "text":
            op, _ = operating_point(items, app_filter(preds, conf=0.20), conf=0.0)
        else:
            op, _ = operating_point(items, preds, conf=0.40 if tag == "trained" else 0.20)
        rows.setdefault(f"{tag}|{k}", []).append({"seed": seed, "mAP50": ce["mAP50"], "mAP50_95": ce["mAP50_95"],
                                                  "per_class_AP50": ce["per_class_AP50"], "best_f1": bf1,
                                                  "best_conf": bc, "op": op, "sec_per_image": sec})
        print(f"  {tag:7s} k={k:<3d} seed={seed}  mAP50={ce['mAP50']:.3f}  mAP50-95={ce['mAP50_95']:.3f}  "
              f"best F1={bf1:.2f}@{bc}  {sec:.2f}s/img", flush=True)
        json.dump(res, open(mpath, "w"), indent=1)

    for k in [int(x) for x in a.shots.split(",") if x != ""]:
        rows.pop(f"{'text' if k == 0 else a.tag}|{k}", None)
        for seed in range(1 if k == 0 else a.seeds):
            pl = pool[:]
            random.Random(100 + seed).shuffle(pl)
            ex = examples_from(pl, names, prompts, k) if k else None
            tw = None if a.text_weight is None else (a.text_weight if a.text_weight == "auto" else float(a.text_weight))
            preds, sec = predict_ov(a.model, items, names, prompts, ex, tw)
            record("text" if k == 0 else a.tag, k, seed, preds, sec)
    work = tempfile.mkdtemp(prefix="fewshot_")
    for k in [int(x) for x in a.train_shots.split(",") if x]:
        rows.pop(f"trained|{k}", None)
        pl = pool[:]
        random.Random(100).shuffle(pl)
        w = train_k(pl, names, k, a.epochs, a.imgsz, work)
        preds, sec = predict_closed(w, items, a.imgsz)
        record("trained", k, 0, preds, sec)
    shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
