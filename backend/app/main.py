"""LabelPilot - AI-assisted image annotation platform (FastAPI backend)."""
import json
import os
import threading
import uuid
from typing import List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile, Query
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image as PILImage, ImageOps
from pydantic import BaseModel, Field

from . import ai, train
from .db import DATA_DIR, connect, init_db, row_to_dict
from .export import export_zip

IMAGES_DIR = os.path.join(DATA_DIR, "images")
FRONTEND_DIR = os.environ.get("FRONTEND_DIR", os.path.join(os.path.dirname(__file__), "..", "..", "frontend"))
OPEN_VOCAB_CONF = float(os.environ.get("OPEN_VOCAB_CONF", "0.20"))  # chosen on validation splits (report §5.6)
ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

app = FastAPI(title="LabelPilot", version="1.0.0",
              description="AI-assisted image annotation (YOLO11 pre-labelling + MobileSAM click-to-segment)")


@app.on_event("startup")
def startup():
    os.makedirs(IMAGES_DIR, exist_ok=True)
    init_db()
    if os.environ.get("WARMUP", "1") == "1":
        threading.Thread(target=ai.warmup, daemon=True).start()


# ------------------------------------------------------------------ schemas
class ProjectIn(BaseModel):
    name: str
    classes: List[str] = []
    label_map: dict = {}


class AnnotationIn(BaseModel):
    label: str
    type: str = "bbox"
    bbox: List[float]
    points: Optional[List[List[float]]] = None
    source: str = "manual"
    score: Optional[float] = None


class SaveIn(BaseModel):
    annotations: List[AnnotationIn]
    status: Optional[str] = None


class PredictIn(BaseModel):
    model: Optional[str] = None
    conf: float = 0.40          # chosen on the validation split: lowest conf within 0.01 of best F1 (report §5.1)
    iou: float = 0.5
    tta: bool = False
    imgsz: Optional[int] = None  # None = model's native training size
    use_examples: bool = True    # open-vocab: learn from the project's labelled boxes (visual prompts)


class TrainIn(BaseModel):
    base: str = "yolo11s.pt"
    epochs: int = Field(30, ge=1, le=300)
    imgsz: int = Field(640, ge=160, le=1600)


class SegmentIn(BaseModel):
    points: Optional[List[List[float]]] = None
    labels: Optional[List[int]] = None
    box: Optional[List[float]] = None


class SessionIn(BaseModel):
    image_id: int
    mode: str = Field(pattern="^(manual|assisted)$")
    duration_s: float
    n_actions: int = 0
    n_created: int = 0
    n_edited: int = 0
    n_deleted: int = 0
    n_accepted: int = 0
    n_suggestions: int = 0
    n_final: int = 0


# ------------------------------------------------------------------ helpers
def _project(pid):
    with connect() as c:
        p = row_to_dict(c.execute("SELECT * FROM projects WHERE id=?", (pid,)).fetchone(), ("classes", "label_map"))
    if not p:
        raise HTTPException(404, "project not found")
    return p


def _image(iid):
    with connect() as c:
        im = row_to_dict(c.execute("SELECT * FROM images WHERE id=?", (iid,)).fetchone())
    if not im:
        raise HTTPException(404, "image not found")
    return im


def _annotations(iid):
    with connect() as c:
        rows = c.execute("SELECT * FROM annotations WHERE image_id=? ORDER BY id", (iid,)).fetchall()
    return [row_to_dict(r, ("bbox", "points")) for r in rows]


def _prompts(project):
    """Text prompts for the open-vocabulary detector -> project class.
    Every class name is a prompt ("no_helmet" -> "no helmet"); label-map entries add synonyms or
    descriptions, e.g. {"bare head": "no_helmet", "hard hat": "helmet"}."""
    out = {}
    for c in project["classes"]:
        out[c.replace("_", " ").replace("-", " ").strip()] = c
    for k, v in project["label_map"].items():
        if k.strip() and (not project["classes"] or v in project["classes"]):
            out[k.strip()] = v
    return out


def _dedupe(dets, thr=0.5):
    """Several prompts (class name + synonyms) can fire on the same object, and the NMS-free YOLOE head can return
    overlapping or nested boxes: class-wise NMS at IoU 0.5, keeping the higher score."""
    def iou(a, b):
        """IoU, or the overlap relative to the smaller box when one box mostly contains the other
        (e.g. a pill box inside a box around the whole blister cell)."""
        ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
        iw, ih = max(0, min(ax2, bx2) - max(a[0], b[0])), max(0, min(ay2, by2) - max(a[1], b[1]))
        inter = iw * ih
        contained = inter / (min(a[2] * a[3], b[2] * b[3]) + 1e-9)
        return 1.0 if contained > 0.85 else inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)
    kept = []
    for d in sorted(dets, key=lambda d: -d["score"]):
        if not any(k["label"] == d["label"] and iou(k["bbox"], d["bbox"]) > thr for k in kept):
            kept.append(d)
    return kept


EXAMPLES_PER_CLASS = int(os.environ.get("EXAMPLES_PER_CLASS", "10"))
ZS_RELATIVE, ZS_FLOOR = 0.3, 0.01   # adaptive threshold for text-only suggestions (chosen in eval, §5.6)


def _examples(project, exclude_image=None, k=EXAMPLES_PER_CLASS):
    """The project's own labelled boxes as visual prompts for the open-vocabulary model:
    {class prompt: [(image_path, [[x1,y1,x2,y2], ...]), ...]} from the k most recent images marked "done"
    (i.e. verified by the user) per class.
    This is how the AI 'learns' a new class from the first few images the user labels - without training."""
    text_of = {c: c.replace("_", " ").replace("-", " ").strip() for c in project["classes"]}
    with connect() as c:
        rows = c.execute("""SELECT i.id, i.path, a.label, a.bbox FROM annotations a JOIN images i ON i.id=a.image_id
                            WHERE i.project_id=? AND i.status='done' AND i.id<>?
                            ORDER BY i.id DESC, a.id""",
                         (project["id"], exclude_image or -1)).fetchall()
    per_image = {}
    for r in rows:
        if r["label"] not in text_of:
            continue
        x, y, w, h = json.loads(r["bbox"])
        if w < 2 or h < 2:
            continue
        per_image.setdefault((r["id"], r["path"]), {}).setdefault(text_of[r["label"]], []).append(
            [round(x, 1), round(y, 1), round(x + w, 1), round(y + h, 1)])
    out = {}
    for (_, path), per_class in per_image.items():
        for t, boxes in per_class.items():
            if len(out.get(t, [])) < k:
                out.setdefault(t, []).append((path, boxes))
    return out


def _run_detector(project, image_path, body, image_id=None, info=None):
    """Run the selected detector and map its labels to the project's classes.
    Returns [{..., label, model_label, mapped}]."""
    model = body.model or ai.DEFAULT_DET
    if ai.is_open_vocab(model):
        prompts = _prompts(project)
        ex = _examples(project, image_id) if body.use_examples else {}
        if info is not None:
            info["examples"] = {prompts.get(t, t): len(v) for t, v in ex.items()}
        dets = ai.detect(image_path, model, min(body.conf, ZS_FLOOR), body.iou, False, body.imgsz,
                         prompts=list(prompts), examples=ex)
        # Text-only (zero-shot) scores for unfamiliar classes are far below the usual scale, so a fixed
        # threshold shows nothing. For those classes keep boxes within ZS_RELATIVE of the image's best
        # text-only score (never stricter than the slider). Raised zero-shot F1 on pills 0.00 -> 0.23,
        # signatures 0.21 -> 0.42, tumours 0.03 -> 0.32, unchanged on wildlife / safety (report §5.6).
        text_only = [d for d in dets if d["label"] not in ex]
        top = max((d["score"] for d in text_only), default=0.0)
        zs_thr = min(body.conf, max(ZS_FLOOR, ZS_RELATIVE * top))
        dets = [d for d in dets if d["score"] >= (body.conf if d["label"] in ex else zs_thr)]
        out = [{**d, "label": prompts.get(d["label"], d["label"]), "model_label": d["label"], "mapped": True,
                **({"zero_shot": True} if d["label"] not in ex else {})} for d in dets]
        return _dedupe(out)
    dets = ai.detect(image_path, model, body.conf, body.iou, body.tta, body.imgsz)
    out = []
    for d in dets:
        label, mapped = _map_label(project, d["label"])
        out.append({**d, "label": label, "model_label": d["label"], "mapped": mapped})
    return out


def _map_label(project, label):
    """Map a model class name to a project class. Returns (label, mapped?)."""
    lm = {k.lower(): v for k, v in project["label_map"].items()}
    if label.lower() in lm:
        return lm[label.lower()], True
    for c in project["classes"]:
        if c.lower() == label.lower():
            return c, True
    return label, not project["classes"]  # no class list => accept everything


# ------------------------------------------------------------------ projects
@app.get("/api/health")
def health():
    return {"status": "ok", "models": ai.list_detection_models(), "sam": ai.SAM_WEIGHTS, "device": ai.DEVICE}


@app.get("/api/models")
def models(project_id: Optional[int] = None):
    """List detectors. With project_id, also report which project classes each model covers and
    recommend one: a closed-set model (fine-tuned / COCO) if it covers *all* classes - it is faster and
    more accurate - otherwise the open-vocabulary model, which works for any label name.
    A model trained in the app for this project wins ties."""
    out = {"detection": ai.list_detection_models(), "default": ai.DEFAULT_DET, "sam": ai.SAM_WEIGHTS,
           "open_vocab": sorted((m for m in ai.list_detection_models() if ai.is_open_vocab(m)),
                                key=lambda m: m != ai.OPEN_VOCAB)}  # configured open-vocab model first
    out["segmentation"] = [m for m in out["detection"] if "seg" in m.lower()]
    out["default_conf"] = {m: (OPEN_VOCAB_CONF if ai.is_open_vocab(m) else 0.40) for m in out["detection"]}
    if project_id:
        project = _project(project_id)
        own = f"_p{project_id}.pt"
        cover, closed_full = {}, []
        for m in out["detection"]:
            try:
                names = ai.model_classes(m)
            except Exception:
                continue
            if names is None:  # open vocabulary: every class name is a text prompt
                cover[m] = list(project["classes"])
                continue
            covered = sorted({_map_label(project, n)[0] for n in names if _map_label(project, n)[1]})
            if project["classes"]:
                covered = [c for c in covered if c in project["classes"]]
            cover[m] = covered
            if project["classes"] and len(covered) == len(project["classes"]):
                closed_full.append(m)
        if closed_full:  # own trained model > default model > any other full-coverage model
            best = sorted(closed_full, key=lambda m: (not m.endswith(own), m != ai.DEFAULT_DET))[0]
        elif project["classes"] and out["open_vocab"]:
            best = out["open_vocab"][0]
        else:
            best = max(cover, key=lambda m: (len(cover[m]), m == ai.DEFAULT_DET)) if cover else None
        out["coverage"] = cover
        out["recommended"] = best or ai.DEFAULT_DET
    return out


@app.get("/api/projects")
def list_projects():
    with connect() as c:
        rows = c.execute("""SELECT p.*, COUNT(i.id) AS n_images,
                            SUM(CASE WHEN i.status='done' THEN 1 ELSE 0 END) AS n_done
                            FROM projects p LEFT JOIN images i ON i.project_id=p.id
                            GROUP BY p.id ORDER BY p.id DESC""").fetchall()
    return [row_to_dict(r, ("classes", "label_map")) for r in rows]


@app.post("/api/projects")
def create_project(p: ProjectIn):
    classes = [c.strip() for c in p.classes if c.strip()]
    with connect() as c:
        cur = c.execute("INSERT INTO projects(name, classes, label_map) VALUES (?,?,?)",
                        (p.name, json.dumps(classes), json.dumps(p.label_map)))
        pid = cur.lastrowid
    return _project(pid)


@app.get("/api/projects/{pid}")
def get_project(pid: int):
    return _project(pid)


@app.put("/api/projects/{pid}")
def update_project(pid: int, p: ProjectIn):
    _project(pid)
    with connect() as c:
        c.execute("UPDATE projects SET name=?, classes=?, label_map=? WHERE id=?",
                  (p.name, json.dumps([x.strip() for x in p.classes if x.strip()]), json.dumps(p.label_map), pid))
    return _project(pid)


@app.delete("/api/projects/{pid}")
def delete_project(pid: int):
    with connect() as c:
        paths = [r["path"] for r in c.execute("SELECT path FROM images WHERE project_id=?", (pid,))]
        c.execute("DELETE FROM projects WHERE id=?", (pid,))
    for p in paths:
        try:
            os.remove(p)
        except OSError:
            pass
    return {"deleted": pid}


# ------------------------------------------------------------------ images
@app.post("/api/projects/{pid}/images")
async def upload_images(pid: int, files: List[UploadFile] = File(...)):
    _project(pid)
    pdir = os.path.join(IMAGES_DIR, str(pid))
    os.makedirs(pdir, exist_ok=True)
    added, skipped = [], []
    with connect() as c:
        existing = {r["filename"] for r in c.execute("SELECT filename FROM images WHERE project_id=?", (pid,))}
    for f in files:
        name = os.path.basename(f.filename or "image.jpg")
        ext = os.path.splitext(name)[1].lower()
        if ext not in ALLOWED_EXT:
            skipped.append(name)
            continue
        if name in existing:
            name = f"{uuid.uuid4().hex[:6]}_{name}"
        path = os.path.join(pdir, name)
        data = await f.read()
        with open(path, "wb") as out:
            out.write(data)
        try:
            img = PILImage.open(path)
            # bake EXIF rotation into the pixels so browser, model and export agree
            fixed = ImageOps.exif_transpose(img)
            if fixed is not img:
                fixed.save(path)
            w, h = fixed.size
        except Exception:
            os.remove(path)
            skipped.append(name)
            continue
        with connect() as c:
            cur = c.execute("INSERT INTO images(project_id, filename, path, width, height) VALUES (?,?,?,?,?)",
                            (pid, name, path, w, h))
            added.append({"id": cur.lastrowid, "filename": name, "width": w, "height": h})
        existing.add(name)
    return {"added": added, "skipped": skipped}


@app.get("/api/projects/{pid}/images")
def list_images(pid: int, order: str = "id"):
    order_sql = {"id": "i.id", "uncertainty": "COALESCE(i.uncertainty, 2) DESC, i.id",
                 "status": "CASE i.status WHEN 'new' THEN 0 WHEN 'in_progress' THEN 1 ELSE 2 END, i.id"}.get(order, "i.id")
    with connect() as c:
        rows = c.execute(f"""SELECT i.id, i.filename, i.width, i.height, i.status, i.uncertainty,
                             COUNT(a.id) AS n_annotations
                             FROM images i LEFT JOIN annotations a ON a.image_id=i.id
                             WHERE i.project_id=? GROUP BY i.id ORDER BY {order_sql}""", (pid,)).fetchall()
    return [dict(r) for r in rows]


@app.get("/api/images/{iid}/file")
def image_file(iid: int):
    return FileResponse(_image(iid)["path"])


@app.delete("/api/images/{iid}")
def delete_image(iid: int):
    im = _image(iid)
    with connect() as c:
        c.execute("DELETE FROM images WHERE id=?", (iid,))
    try:
        os.remove(im["path"])
    except OSError:
        pass
    return {"deleted": iid}


# ------------------------------------------------------------------ annotations
@app.get("/api/images/{iid}/annotations")
def get_annotations(iid: int):
    im = _image(iid)
    return {"image": {k: im[k] for k in ("id", "filename", "width", "height", "status", "project_id")},
            "annotations": _annotations(iid)}


@app.put("/api/images/{iid}/annotations")
def save_annotations(iid: int, body: SaveIn):
    im = _image(iid)
    with connect() as c:
        c.execute("DELETE FROM annotations WHERE image_id=?", (iid,))
        for a in body.annotations:
            x, y, w, h = a.bbox
            # clip to image bounds
            x0, y0 = max(0.0, x), max(0.0, y)
            x1, y1 = min(float(im["width"]), x + w), min(float(im["height"]), y + h)
            if x1 - x0 < 1 or y1 - y0 < 1:
                continue
            c.execute("""INSERT INTO annotations(image_id, label, type, bbox, points, source, score)
                         VALUES (?,?,?,?,?,?,?)""",
                      (iid, a.label, a.type, json.dumps([x0, y0, x1 - x0, y1 - y0]),
                       json.dumps(a.points) if a.points else None, a.source, a.score))
        status = body.status or ("in_progress" if body.annotations else im["status"])
        c.execute("UPDATE images SET status=? WHERE id=?", (status, iid))
    return get_annotations(iid)


# ------------------------------------------------------------------ AI
@app.post("/api/images/{iid}/predict")
def predict(iid: int, body: PredictIn):
    im = _image(iid)
    project = _project(im["project_id"])
    info = {}
    out = _run_detector(project, im["path"], body, iid, info)
    scores = [d["score"] for d in out if d["mapped"]]
    unc = round(1 - sum(scores) / len(scores), 4) if scores else 1.0
    with connect() as c:
        c.execute("UPDATE images SET uncertainty=? WHERE id=?", (unc, iid))
    return {"suggestions": out, "uncertainty": unc, "model": body.model or ai.DEFAULT_DET,
            "examples": info.get("examples", {})}


@app.post("/api/images/{iid}/segment")
def segment(iid: int, body: SegmentIn):
    im = _image(iid)
    r = ai.segment(iid, im["path"], body.points, body.labels, body.box)
    if r is None:
        raise HTTPException(422, "no object found for this prompt")
    return r


@app.post("/api/projects/{pid}/autolabel")
def autolabel(pid: int, body: PredictIn, only_new: bool = True, min_score: Optional[float] = None):
    """Batch pre-label: write confident, mapped detections as annotations for all (new) images.
    Default minimum score: 0.5 for closed-set models, the request's threshold for the open-vocabulary model
    (its scores are on a lower scale)."""
    project = _project(pid)
    if min_score is None:
        min_score = body.conf if ai.is_open_vocab(body.model or ai.DEFAULT_DET) else 0.5
    with connect() as c:
        q = "SELECT * FROM images WHERE project_id=?" + (" AND status='new'" if only_new else "")
        images = [dict(r) for r in c.execute(q, (pid,))]
    n_ann = 0
    for im in images:
        if _annotations(im["id"]):
            continue
        kept, scores = [], []
        for d in _run_detector(project, im["path"], body, im["id"]):
            if d["mapped"]:
                scores.append(d["score"])
                if d["score"] >= min_score:
                    kept.append((d["label"], d))
        unc = round(1 - sum(scores) / len(scores), 4) if scores else 1.0
        with connect() as c:
            for label, d in kept:
                poly = d.get("polygon")
                c.execute("""INSERT INTO annotations(image_id,label,type,bbox,points,source,score)
                             VALUES (?,?,?,?,?,?,?)""", (im["id"], label, "polygon" if poly else "bbox",
                                                         json.dumps(d["bbox"]), json.dumps(poly) if poly else None,
                                                         "yolo", d["score"]))
            c.execute("UPDATE images SET uncertainty=?, status=? WHERE id=?",
                      (unc, "in_progress" if kept else im["status"], im["id"]))
        n_ann += len(kept)
    return {"images_processed": len(images), "annotations_added": n_ann}


# ------------------------------------------------------------------ in-app training
@app.post("/api/projects/{pid}/train")
def start_training(pid: int, body: TrainIn):
    """Fine-tune a detector on this project's labelled images (background job)."""
    try:
        return train.start(_project(pid), body.base, body.epochs, body.imgsz)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/api/projects/{pid}/train")
def training_status(pid: int):
    st = train.status(pid)
    st["n_labelled"] = len(train.labelled_images(pid))
    st["min_images"] = train.MIN_IMAGES
    return st


# ------------------------------------------------------------------ sessions & stats
@app.post("/api/sessions")
def log_session(s: SessionIn):
    _image(s.image_id)
    with connect() as c:
        c.execute("""INSERT INTO sessions(image_id, mode, duration_s, n_actions, n_created, n_edited, n_deleted,
                     n_accepted, n_suggestions, n_final) VALUES (?,?,?,?,?,?,?,?,?,?)""",
                  (s.image_id, s.mode, s.duration_s, s.n_actions, s.n_created, s.n_edited, s.n_deleted,
                   s.n_accepted, s.n_suggestions, s.n_final))
    return {"ok": True}


@app.get("/api/projects/{pid}/stats")
def stats(pid: int):
    _project(pid)
    with connect() as c:
        img = dict(c.execute("""SELECT COUNT(*) n, SUM(status='done') done FROM images WHERE project_id=?""", (pid,)).fetchone())
        src = [dict(r) for r in c.execute("""SELECT a.source, COUNT(*) n FROM annotations a JOIN images i ON i.id=a.image_id
                                             WHERE i.project_id=? GROUP BY a.source""", (pid,))]
        cls = [dict(r) for r in c.execute("""SELECT a.label, COUNT(*) n FROM annotations a JOIN images i ON i.id=a.image_id
                                             WHERE i.project_id=? GROUP BY a.label ORDER BY n DESC""", (pid,))]
        # first labelling session of every image, in labelling order (re-opened images count once)
        timeline = [dict(r) for r in c.execute("""SELECT s.image_id, i.filename, s.mode, s.duration_s, s.n_final,
                    s.n_actions, s.n_accepted, s.n_suggestions, s.created_at
                    FROM sessions s JOIN images i ON i.id=s.image_id
                    WHERE i.project_id=? AND s.id IN (SELECT MIN(id) FROM sessions GROUP BY image_id)
                    ORDER BY s.id""", (pid,))]
        ses = [dict(r) for r in c.execute("""SELECT s.mode, COUNT(*) n_sessions, SUM(s.duration_s) total_s,
                    SUM(s.n_final) objects, SUM(s.n_actions) actions, SUM(s.n_accepted) accepted,
                    SUM(s.n_suggestions) suggestions
                    FROM sessions s JOIN images i ON i.id=s.image_id
                    WHERE i.project_id=? AND s.id IN (SELECT MIN(id) FROM sessions GROUP BY image_id)
                    GROUP BY s.mode""", (pid,))]  # an image re-opened and saved again counts once
    for s in ses:
        s["sec_per_image"] = round(s["total_s"] / s["n_sessions"], 2) if s["n_sessions"] else None
        s["sec_per_object"] = round(s["total_s"] / s["objects"], 2) if s["objects"] else None
        s["actions_per_object"] = round(s["actions"] / s["objects"], 2) if s["objects"] else None
        s["acceptance_rate"] = round(s["accepted"] / s["suggestions"], 3) if s["suggestions"] else None
    by_mode = {s["mode"]: s for s in ses}
    saving = None
    if by_mode.get("manual", {}).get("sec_per_object") and by_mode.get("assisted", {}).get("sec_per_object"):
        m, a = by_mode["manual"]["sec_per_object"], by_mode["assisted"]["sec_per_object"]
        saving = round(100 * (m - a) / m, 1)
    for t in timeline:
        t["sec_per_object"] = round(t["duration_s"] / t["n_final"], 2) if t["n_final"] else None
    n_ann = sum(x["n"] for x in src)
    extra = {"objects_per_image": round(n_ann / img["done"], 2) if img.get("done") else None,
             "labelling_time_s": round(sum(t["duration_s"] for t in timeline), 1)}
    if saving is not None:  # what the whole project would have cost without AI help
        objs = sum(t["n_final"] or 0 for t in timeline)
        extra["time_without_ai_s"] = round(objs * by_mode["manual"]["sec_per_object"], 1)
    return {"images": img, "by_source": src, "by_class": cls, "sessions": ses, "time_saving_pct": saving,
            "timeline": timeline, **extra}


# ------------------------------------------------------------------ export
@app.get("/api/projects/{pid}/export")
def export(pid: int, format: str = Query("coco", pattern="^(coco|yolo|yolo-seg|voc)$"), only_done: bool = False):
    project = _project(pid)
    with connect() as c:
        images = [dict(r) for r in c.execute("SELECT * FROM images WHERE project_id=? ORDER BY id", (pid,))]
    anns = {im["id"]: _annotations(im["id"]) for im in images}
    buf = export_zip(project, images, anns, format, only_done)
    safe = "".join(ch if ch.isalnum() else "_" for ch in project["name"])
    return StreamingResponse(buf, media_type="application/zip",
                             headers={"Content-Disposition": f'attachment; filename="{safe}_{format}.zip"'})


@app.get("/api/projects/{pid}/sessions.csv")
def sessions_csv(pid: int):
    with connect() as c:
        rows = c.execute("""SELECT s.*, i.filename FROM sessions s JOIN images i ON i.id=s.image_id
                            WHERE i.project_id=? ORDER BY s.id""", (pid,)).fetchall()
    cols = ["id", "image_id", "filename", "mode", "duration_s", "n_actions", "n_created", "n_edited",
            "n_deleted", "n_accepted", "n_suggestions", "n_final", "created_at"]
    lines = [",".join(cols)] + [",".join(str(r[k]) for k in cols) for r in rows]
    return StreamingResponse(iter(["\n".join(lines)]), media_type="text/csv",
                             headers={"Content-Disposition": f'attachment; filename="sessions_project{pid}.csv"'})


if os.path.isdir(FRONTEND_DIR):
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
