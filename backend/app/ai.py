"""AI model service: object detection for pre-labelling and MobileSAM for click / box-prompted
segmentation.

Two kinds of detectors are supported:
  * closed-set YOLO11 models (COCO-pretrained or fine-tuned) - fast and accurate for the classes they know;
  * an open-vocabulary model (YOLOE) that takes the *project's own label names* as text prompts, so it
    suggests boxes and outlines for classes it was never trained on (pill, signature, tumor, ...).

Models are loaded lazily and cached. SAM image embeddings are cached per image,
so the expensive encoder runs once and every further click only runs the light
mask decoder (~0.1 s on CPU).
"""
import glob
import json
import os
import threading
from collections import OrderedDict

import cv2
import numpy as np

WEIGHTS_DIR = os.environ.get("WEIGHTS_DIR", os.path.join(os.path.dirname(__file__), "..", "..", "weights"))
DEFAULT_DET = os.environ.get("DEFAULT_DET_MODEL", "yolo11m.pt")
SAM_WEIGHTS = os.environ.get("SAM_MODEL", "mobile_sam.pt")
DEVICE = os.environ.get("DEVICE", "cpu")
OPEN_VOCAB = os.environ.get("OPEN_VOCAB_MODEL", "yoloe-26s-seg.pt")
_tw = os.environ.get("TEXT_WEIGHT", "auto")  # auto: text weight 1/(1 + number of example images)
TEXT_WEIGHT = _tw if _tw == "auto" else float(_tw)   # blend of text and visual prompt (report §5.6)

# let Ultralytics find helper weights (e.g. the YOLOE text encoder mobileclip_blt.ts) in weights/
try:
    from ultralytics.utils import SETTINGS
    SETTINGS["weights_dir"] = os.path.abspath(WEIGHTS_DIR)
except Exception:  # pragma: no cover
    pass

_det_models = {}
_det_lock = threading.Lock()
_sam = None
_sam_lock = threading.Lock()
_sam_cache_key = None


def _weight_path(name):
    p = os.path.join(WEIGHTS_DIR, name)
    return p if os.path.exists(p) else name  # fall back to Ultralytics auto-download


def list_detection_models():
    files = sorted(os.path.basename(p) for p in glob.glob(os.path.join(WEIGHTS_DIR, "*.pt")))
    files = [f for f in files if "sam" not in f.lower()]
    if DEFAULT_DET not in files:
        files.insert(0, DEFAULT_DET)
    if OPEN_VOCAB and OPEN_VOCAB not in files:
        files.append(OPEN_VOCAB)
    return files


def is_open_vocab(name):
    n = (name or DEFAULT_DET).lower()
    return "yoloe" in n or "world" in n


def get_detector(name=None):
    name = name or DEFAULT_DET
    with _det_lock:
        if name not in _det_models:
            if is_open_vocab(name):
                from ultralytics import YOLOE
                _det_models[name] = YOLOE(_weight_path(name))
            else:
                from ultralytics import YOLO
                _det_models[name] = YOLO(_weight_path(name))
        return _det_models[name]


def forget_detector(name):
    """Drop a cached model (after its weight file was replaced by a new training run)."""
    with _det_lock:
        _det_models.pop(name, None)


def model_classes(name):
    """Class names a detection model can predict; None = open vocabulary (any text prompt)."""
    if is_open_vocab(name):
        return None
    return list(get_detector(name).names.values())


_ov_prompts = {}   # open-vocab model name -> key of the prompt set currently loaded into the head
_vp_cache = OrderedDict()  # (model, image path, boxes) -> visual embedding of one class in one image
_vp_predictors = {}


def _vp_predictor(name, model):
    """Ultralytics' visual-prompt predictor, used only to turn example boxes into an embedding."""
    if name not in _vp_predictors:
        from ultralytics.models.yolo.yoloe import YOLOEVPDetectPredictor, YOLOEVPSegPredictor
        cls = YOLOEVPSegPredictor if getattr(model, "task", "detect") == "segment" else YOLOEVPDetectPredictor
        p = cls(overrides=dict(task=model.task, mode="predict", save=False, batch=1, verbose=False, device=DEVICE))
        p.setup_model(model=model.model, verbose=False)
        p.model.names = {0: "object0"}
        _vp_predictors[name] = p
    return _vp_predictors[name]


def _image_embeddings(name, model, path, per_class):
    """Visual embeddings of several classes in one image (one forward pass, cached).
    per_class: {text: [[x1,y1,x2,y2], ...]} -> {text: tensor(D)}."""
    key = (name, path, json.dumps(per_class, sort_keys=True))
    if key not in _vp_cache:
        texts = sorted(per_class)
        boxes = [b for t in texts for b in per_class[t]]
        cls = [i for i, t in enumerate(texts) for _ in per_class[t]]
        pred = _vp_predictor(name, model)
        pred.set_prompts({"bboxes": np.array(boxes, dtype=np.float32), "cls": np.array(cls, dtype=int)})
        e = pred.get_vpe(path)[0].detach().float().cpu()          # (n_classes_in_image, D)
        _vp_cache[key] = {t: e[i] for i, t in enumerate(texts)}
        if len(_vp_cache) > 2000:
            _vp_cache.popitem(last=False)
    return _vp_cache[key]


def _visual_embeddings(name, model, examples):
    """Mean visual embedding per class. examples: {text: [(image_path, boxes), ...]} -> {text: tensor(D)}."""
    by_image = {}
    for t, lst in examples.items():
        for path, boxes in lst:
            by_image.setdefault(path, {})[t] = boxes
    acc = {}
    for path, per_class in by_image.items():
        for t, e in _image_embeddings(name, model, path, per_class).items():
            acc.setdefault(t, []).append(e)
    out = {}
    for t, lst in acc.items():
        import torch
        e = torch.stack(lst).mean(0)
        out[t] = e / e.norm()
    return out


def _set_prompts(name, model, prompts, examples=None, text_weight=0.0):
    """Load the class prompts into the open-vocabulary head (kept until the prompt set changes).
    prompts: list of class texts. examples: {text: [(image_path, boxes), ...]} - classes with labelled
    examples use their *visual* embedding (few-shot, learned from the user's own boxes), optionally mixed
    with the text embedding; classes without examples use the text embedding (zero-shot)."""
    examples = {k: v for k, v in (examples or {}).items() if v and k in prompts}
    key = (tuple(prompts), json.dumps(examples, sort_keys=True), text_weight)
    if _ov_prompts.get(name) == key:
        return
    if not examples:
        model.set_classes(list(prompts))
    else:
        import torch
        txt = model.get_text_pe(list(prompts))[0].float().cpu()      # (nc, D), L2-normalised
        vis = _visual_embeddings(name, model, examples)
        rows = []
        for i, t in enumerate(prompts):
            if t in vis:
                v = vis[t]
                w = 1.0 / (1 + len(examples[t])) if text_weight == "auto" else float(text_weight)
                if w > 0:  # blend with the text embedding: trust the name more while there are few examples
                    v = (1 - w) * v + w * txt[i]
                    v = v / v.norm()
                rows.append(v)
            else:
                rows.append(txt[i])
        model.set_classes(list(prompts), torch.stack(rows)[None])
    _ov_prompts[name] = key


def native_imgsz(model):
    """Input size the model was trained at (fine-tuned models are most accurate at that size)."""
    try:
        v = (getattr(model, "ckpt", None) or {}).get("train_args", {}).get("imgsz") or model.overrides.get("imgsz")
        return int(v[0] if isinstance(v, (list, tuple)) else v)
    except Exception:
        return 640


def simplify_polygon(xy, epsilon_ratio=0.004):
    """Douglas-Peucker simplification of a polygon given as an (N, 2) array."""
    pts = np.asarray(xy, dtype=np.float32).reshape(-1, 1, 2)
    if len(pts) < 3:
        return None
    eps = epsilon_ratio * cv2.arcLength(pts, True)
    approx = cv2.approxPolyDP(pts, eps, True).reshape(-1, 2)
    return [[round(float(x), 1), round(float(y), 1)] for x, y in approx] if len(approx) >= 3 else None


def is_segmentation_model(name=None):
    return getattr(get_detector(name), "task", "detect") == "segment"


def detect(image_path, model_name=None, conf=0.40, iou=0.5, tta=False, imgsz=None, prompts=None, examples=None,
           text_weight=None):
    """Run a detector and return a list of {label, bbox[x,y,w,h], score[, polygon]}.
    Segmentation models (task 'segment') also return each instance's outline as a polygon.
    imgsz=None -> the model's native training resolution.
    prompts: text prompts for an open-vocabulary model (the project's label names); ignored otherwise.
    examples: {prompt: [(image_path, [[x1,y1,x2,y2],...]), ...]} labelled boxes used as visual prompts."""
    model_name = model_name or DEFAULT_DET
    model = get_detector(model_name)
    imgsz = imgsz or native_imgsz(model)
    with _det_lock:
        if is_open_vocab(model_name):
            if not prompts:
                return []
            _set_prompts(model_name, model, prompts, examples, TEXT_WEIGHT if text_weight is None else text_weight)
            tta = False  # not supported by YOLOE
        res = model.predict(image_path, conf=conf, iou=iou, augment=tta, imgsz=imgsz,
                            device=DEVICE, verbose=False, retina_masks=True)[0]
    polys = res.masks.xy if getattr(res, "masks", None) is not None else None
    out = []
    names = res.names
    for i, b in enumerate(res.boxes):
        x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].tolist()]
        d = {
            "label": names[int(b.cls)],
            "bbox": [round(x1, 1), round(y1, 1), round(x2 - x1, 1), round(y2 - y1, 1)],
            "score": round(float(b.conf), 4),
        }
        if polys is not None and i < len(polys):
            poly = simplify_polygon(polys[i])
            if poly:
                d["polygon"] = poly
        out.append(d)
    return out


# ---------------------------------------------------------------- SAM
def _get_sam():
    global _sam
    if _sam is None:
        from ultralytics.models.sam import Predictor as SAMPredictor
        _sam = SAMPredictor(overrides=dict(conf=0.25, task="segment", mode="predict", imgsz=1024,
                                           model=_weight_path(SAM_WEIGHTS), save=False,
                                           verbose=False, device=DEVICE))
    return _sam


def mask_to_polygon(mask, epsilon_ratio=0.0025):
    """Largest external contour of a binary mask, simplified with Douglas-Peucker."""
    mask = mask.astype(np.uint8)
    # close tiny holes / noise so we get one clean outline
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None
    c = max(contours, key=cv2.contourArea)
    eps = epsilon_ratio * cv2.arcLength(c, True)
    approx = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
    if len(approx) < 3:
        return None, None
    x, y, w, h = cv2.boundingRect(c)
    return approx.tolist(), [float(x), float(y), float(w), float(h)]


def segment(image_id, image_path, points=None, labels=None, box=None):
    """Prompted segmentation.
    points: [[x,y],...] with labels 1 (foreground) / 0 (background); box: [x1,y1,x2,y2].
    Returns {polygon, bbox, area} or None.
    """
    global _sam_cache_key
    with _sam_lock:
        sam = _get_sam()
        if _sam_cache_key != image_id:
            img = cv2.imread(image_path)
            sam.reset_image()
            sam.set_image(img)
            _sam_cache_key = image_id
        kwargs = {}
        if points:
            kwargs["points"] = [points]          # nested => one object, many points
            kwargs["labels"] = [labels or [1] * len(points)]
        if box:
            kwargs["bboxes"] = [box]
        if not kwargs:
            return None
        res = sam(**kwargs)[0]
    if res.masks is None or len(res.masks.data) == 0:
        return None
    masks = res.masks.data.cpu().numpy()
    mask = masks[int(np.argmax(masks.reshape(len(masks), -1).sum(1)))] if len(masks) > 1 else masks[0]
    poly, bbox = mask_to_polygon(mask > 0.5)
    if poly is None:
        return None
    return {"polygon": poly, "bbox": bbox, "area": int(mask.sum())}


def warmup():
    try:
        get_detector()
    except Exception as e:  # pragma: no cover
        print("detector warmup failed:", e)
