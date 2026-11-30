"""In-app training: fine-tune a detector on the labels of one project (runs in a background thread).

The user labels a few images (with zero-shot suggestions, SAM and manual tools), presses "Train", and
the app turns the project's annotations into a YOLO dataset, fine-tunes a small YOLO11 model and puts the
result into the model drop-down as  <project>_p<id>.pt . From then on suggestions come from a model that
knows exactly the project's classes - the loop that makes the AI improve as the user works.
"""
import json
import math
import os
import random
import re
import shutil
import threading
import time

from . import ai
from .db import DATA_DIR, connect, row_to_dict

TRAIN_DIR = os.path.join(DATA_DIR, "training")
MIN_IMAGES = 5
BATCH = 8
MIN_STEPS = int(os.environ.get("TRAIN_MIN_STEPS", "300"))
_jobs = {}            # project id -> status dict
_lock = threading.Lock()


def model_name(project):
    slug = re.sub(r"[^a-z0-9]+", "_", project["name"].lower()).strip("_")[:30] or "project"
    return f"{slug}_p{project['id']}.pt"


def status(pid):
    with _lock:
        if pid in _jobs:
            return dict(_jobs[pid])
    p = os.path.join(TRAIN_DIR, f"p{pid}", "status.json")
    if os.path.exists(p):
        try:
            st = json.load(open(p))
            if st.get("state") in ("preparing", "training"):  # the app was restarted during training
                st["state"] = "interrupted"
            return st
        except Exception:
            pass
    return {"state": "idle"}


def _set(pid, **kw):
    with _lock:
        _jobs.setdefault(pid, {}).update(kw)
        st = dict(_jobs[pid])
    os.makedirs(os.path.join(TRAIN_DIR, f"p{pid}"), exist_ok=True)
    with open(os.path.join(TRAIN_DIR, f"p{pid}", "status.json"), "w") as f:
        json.dump(st, f)


def labelled_images(pid):
    """Images that count as ground truth: marked 'done', or annotated (in progress) if nothing is done."""
    with connect() as c:
        rows = [dict(r) for r in c.execute(
            """SELECT i.*, COUNT(a.id) AS n FROM images i LEFT JOIN annotations a ON a.image_id=i.id
               WHERE i.project_id=? GROUP BY i.id""", (pid,))]
    done = [r for r in rows if r["status"] == "done"]
    return done if len(done) >= MIN_IMAGES else [r for r in rows if r["status"] == "done" or r["n"] > 0]


def build_dataset(project, images, val_frac=0.2, seed=0):
    """Write the project's annotations as a YOLO dataset (80/20 split) and return data.yaml."""
    root = os.path.join(TRAIN_DIR, f"p{project['id']}", "dataset")
    shutil.rmtree(root, ignore_errors=True)
    classes = project["classes"]
    idx = {c: i for i, c in enumerate(classes)}
    imgs = sorted(images, key=lambda r: r["id"])
    random.Random(seed).shuffle(imgs)
    n_val = max(1, int(round(len(imgs) * val_frac)))
    splits = {"val": imgs[:n_val], "train": imgs[n_val:]}
    n_boxes = 0
    for split, rows in splits.items():
        os.makedirs(os.path.join(root, "images", split), exist_ok=True)
        os.makedirs(os.path.join(root, "labels", split), exist_ok=True)
        for r in rows:
            stem = f"{r['id']}_{os.path.splitext(r['filename'])[0]}"
            ext = os.path.splitext(r["path"])[1]
            dst = os.path.join(root, "images", split, stem + ext)
            try:
                os.link(r["path"], dst)
            except OSError:
                shutil.copy(r["path"], dst)
            with connect() as c:
                anns = [row_to_dict(a, ("bbox", "points")) for a in
                        c.execute("SELECT * FROM annotations WHERE image_id=?", (r["id"],))]
            W, H = float(r["width"]), float(r["height"])
            lines = []
            for a in anns:
                if a["label"] not in idx:
                    continue
                x, y, w, h = a["bbox"]
                lines.append(f"{idx[a['label']]} {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}")
            n_boxes += len(lines)
            with open(os.path.join(root, "labels", split, stem + ".txt"), "w") as f:
                f.write("\n".join(lines))
    yaml_path = os.path.join(root, "data.yaml")
    with open(yaml_path, "w") as f:
        f.write(f"path: {root}\ntrain: images/train\nval: images/val\nnames:\n")
        for i, c in enumerate(classes):
            f.write(f"  {i}: {json.dumps(c)}\n")
    return yaml_path, len(splits["train"]), len(splits["val"]), n_boxes


def _run(project, base, epochs, imgsz):
    pid = project["id"]
    try:
        from ultralytics import YOLO
        images = labelled_images(pid)
        data, n_tr, n_va, n_box = build_dataset(project, images)
        # tiny datasets give one batch per epoch, so 30 epochs would be only 30 gradient steps: guarantee a minimum
        # number of steps (in the generalisation experiment 30 epochs on 8 images gave mAP@.5 0.06)
        epochs = max(epochs, math.ceil(MIN_STEPS / max(1, math.ceil(n_tr / BATCH))))
        _set(pid, state="training", n_train=n_tr, n_val=n_va, n_boxes=n_box, epoch=0, epochs=epochs)
        model = YOLO(ai._weight_path(base))

        def on_epoch(trainer):
            m = getattr(trainer, "metrics", {}) or {}
            _set(pid, epoch=min(trainer.epoch + 1, epochs),
                 mAP50=round(float(m.get("metrics/mAP50(B)", 0) or 0), 3),
                 mAP50_95=round(float(m.get("metrics/mAP50-95(B)", 0) or 0), 3))
        model.add_callback("on_fit_epoch_end", on_epoch)
        run_dir = os.path.join(TRAIN_DIR, f"p{pid}", "runs")
        model.train(data=data, epochs=epochs, imgsz=imgsz, batch=BATCH, device=ai.DEVICE, workers=0,
                    project=run_dir, name="train", exist_ok=True, plots=False, verbose=False,
                    patience=epochs, cos_lr=True)  # no early stopping: the validation split is tiny and noisy
        best = os.path.join(run_dir, "train", "weights", "best.pt")
        name = model_name(project)
        shutil.copy(best, os.path.join(ai.WEIGHTS_DIR, name))
        ai.forget_detector(name)
        _set(pid, state="done", model=name, finished=time.time())
    except Exception as e:  # pragma: no cover
        _set(pid, state="error", error=str(e)[:500])


def start(project, base="yolo11s.pt", epochs=30, imgsz=640):
    pid = project["id"]
    if not project["classes"]:
        raise ValueError("define the project's classes first")
    if status(pid).get("state") in ("preparing", "training"):
        raise ValueError("a training run for this project is already running")
    n = len(labelled_images(pid))
    if n < MIN_IMAGES:
        raise ValueError(f"label at least {MIN_IMAGES} images first (currently {n})")
    with _lock:
        _jobs[pid] = {}
    _set(pid, state="preparing", base=base, epochs=epochs, imgsz=imgsz, n_images=n, started=time.time(), epoch=0)
    threading.Thread(target=_run, args=(project, base, epochs, imgsz), daemon=True).start()
    return status(pid)
