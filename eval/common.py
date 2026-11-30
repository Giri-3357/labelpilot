"""Shared helpers for the evaluation scripts: YOLO-format dataset loading,
COCO conversion, IoU and greedy matching."""
import glob
import os

import numpy as np
import yaml
from PIL import Image

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def load_yolo_dataset(data_yaml, split="test", limit=None):
    """Return (class_names, items) where items = [{path, width, height, boxes:[(cls, x, y, w, h) px]}]."""
    with open(data_yaml) as f:
        cfg = yaml.safe_load(f)
    root = cfg.get("path", os.path.dirname(data_yaml))
    if not os.path.isabs(root):
        root = os.path.join(os.path.dirname(os.path.abspath(data_yaml)), root)
        if not os.path.isdir(root):
            root = os.path.dirname(os.path.abspath(data_yaml))
    names = cfg["names"]
    names = [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)
    img_dir = os.path.join(root, cfg.get(split, f"images/{split}"))
    paths = sorted(p for p in glob.glob(os.path.join(img_dir, "*")) if p.lower().endswith(IMG_EXT))
    if limit:
        paths = paths[:limit]
    items = []
    for p in paths:
        lbl = p.replace(f"{os.sep}images{os.sep}", f"{os.sep}labels{os.sep}")
        lbl = os.path.splitext(lbl)[0] + ".txt"
        W, H = Image.open(p).size
        boxes = []
        if os.path.exists(lbl):
            for line in open(lbl).read().strip().splitlines():
                v = line.split()
                if len(v) < 5:
                    continue
                c = int(v[0])
                if len(v) == 5:
                    cx, cy, w, h = map(float, v[1:5])
                else:  # polygon label -> bbox
                    xy = np.array(list(map(float, v[1:]))).reshape(-1, 2)
                    x0, y0 = xy.min(0); x1, y1 = xy.max(0)
                    cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
                boxes.append((c, (cx - w / 2) * W, (cy - h / 2) * H, w * W, h * H))
        items.append({"path": p, "width": W, "height": H, "boxes": boxes})
    return names, items


def iou_xywh(a, b):
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def greedy_match(gts, preds, thr=0.5, class_aware=False):
    """gts: [(cls, x,y,w,h)], preds: [(cls, x,y,w,h, score)] sorted by score desc.
    Returns list of (gt_idx, pred_idx, iou) and the unmatched indices."""
    pairs = []
    for gi, g in enumerate(gts):
        for pi, p in enumerate(preds):
            if class_aware and g[0] != p[0]:
                continue
            v = iou_xywh(g[1:5], p[1:5])
            if v >= thr:
                pairs.append((v, gi, pi))
    pairs.sort(reverse=True)
    used_g, used_p, matches = set(), set(), []
    for v, gi, pi in pairs:
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi); used_p.add(pi); matches.append((gi, pi, v))
    return matches, [i for i in range(len(gts)) if i not in used_g], [i for i in range(len(preds)) if i not in used_p]


def to_coco_gt(names, items):
    gt = {"images": [], "annotations": [], "categories": [{"id": i, "name": n} for i, n in enumerate(names)]}
    aid = 1
    for iid, it in enumerate(items):
        gt["images"].append({"id": iid, "width": it["width"], "height": it["height"], "file_name": os.path.basename(it["path"])})
        for c, x, y, w, h in it["boxes"]:
            gt["annotations"].append({"id": aid, "image_id": iid, "category_id": c, "bbox": [x, y, w, h],
                                      "area": w * h, "iscrowd": 0})
            aid += 1
    return gt


def map_model_names(model_names, dataset_names, label_map=None):
    """model class id -> dataset class id, matched by (case-insensitive) name,
    optionally through a label map {model_label: dataset_label} (same as the app's project label map)."""
    ds = {n.lower(): i for i, n in enumerate(dataset_names)}
    lm = {k.lower(): v.lower() for k, v in (label_map or {}).items()}
    out = {}
    for k, v in model_names.items():
        v = lm.get(v.lower(), v.lower())
        if v in ds:
            out[int(k)] = ds[v]
    return out
