"""Exporters: COCO JSON, YOLO (detection + segmentation) and Pascal VOC XML.
Every export is a ZIP that contains the images plus the annotations."""
import io
import json
import os
import zipfile
from datetime import datetime
from xml.sax.saxutils import escape


def _class_list(project, annotations_by_image):
    classes = list(project["classes"])
    for anns in annotations_by_image.values():
        for a in anns:
            if a["label"] not in classes:
                classes.append(a["label"])
    return classes


def _poly_area(pts):
    if not pts or len(pts) < 3:
        return None
    s = 0.0
    for i in range(len(pts)):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % len(pts)]
        s += x1 * y2 - x2 * y1
    return abs(s) / 2


def build_coco(project, images, annotations_by_image):
    classes = _class_list(project, annotations_by_image)
    cat_id = {c: i + 1 for i, c in enumerate(classes)}
    coco = {
        "info": {"description": f"{project['name']} - exported with LabelPilot",
                 "date_created": datetime.utcnow().isoformat(), "version": "1.0"},
        "licenses": [],
        "categories": [{"id": cat_id[c], "name": c, "supercategory": "object"} for c in classes],
        "images": [], "annotations": [],
    }
    aid = 1
    for im in images:
        coco["images"].append({"id": im["id"], "file_name": im["filename"],
                               "width": im["width"], "height": im["height"]})
        for a in annotations_by_image.get(im["id"], []):
            x, y, w, h = a["bbox"]
            entry = {"id": aid, "image_id": im["id"], "category_id": cat_id[a["label"]],
                     "bbox": [round(x, 2), round(y, 2), round(w, 2), round(h, 2)],
                     "area": round(w * h, 2), "iscrowd": 0}
            if a["type"] == "polygon" and a.get("points"):
                entry["segmentation"] = [[round(v, 2) for p in a["points"] for v in p]]
                entry["area"] = round(_poly_area(a["points"]) or w * h, 2)
            else:
                entry["segmentation"] = []
            coco["annotations"].append(entry)
            aid += 1
    return coco, classes


def yolo_lines(im, anns, classes, seg=False):
    W, H = im["width"], im["height"]
    lines = []
    for a in anns:
        c = classes.index(a["label"])
        if seg and a["type"] == "polygon" and a.get("points"):
            coords = " ".join(f"{min(max(x / W, 0), 1):.6f} {min(max(y / H, 0), 1):.6f}" for x, y in a["points"])
            lines.append(f"{c} {coords}")
        else:
            x, y, w, h = a["bbox"]
            lines.append(f"{c} {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}")
    return "\n".join(lines)


def voc_xml(im, anns):
    objs = []
    for a in anns:
        x, y, w, h = a["bbox"]
        objs.append(f"""  <object><name>{escape(a['label'])}</name><pose>Unspecified</pose><truncated>0</truncated><difficult>0</difficult>
    <bndbox><xmin>{int(round(x))}</xmin><ymin>{int(round(y))}</ymin><xmax>{int(round(x + w))}</xmax><ymax>{int(round(y + h))}</ymax></bndbox></object>""")
    return f"""<annotation><folder>images</folder><filename>{escape(im['filename'])}</filename>
  <size><width>{im['width']}</width><height>{im['height']}</height><depth>3</depth></size>
{chr(10).join(objs)}
</annotation>"""


def export_zip(project, images, annotations_by_image, fmt="coco", only_done=False):
    if only_done:
        images = [i for i in images if i["status"] == "done"]
    buf = io.BytesIO()
    coco, classes = build_coco(project, images, annotations_by_image)
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for im in images:
            if os.path.exists(im["path"]):
                z.write(im["path"], f"images/{im['filename']}")
        if fmt == "coco":
            z.writestr("annotations/instances.json", json.dumps(coco, indent=1))
        elif fmt in ("yolo", "yolo-seg"):
            for im in images:
                stem = os.path.splitext(im["filename"])[0]
                z.writestr(f"labels/{stem}.txt",
                           yolo_lines(im, annotations_by_image.get(im["id"], []), classes, fmt == "yolo-seg"))
            yaml = "path: .\ntrain: images\nval: images\nnames:\n" + "".join(
                f"  {i}: {c}\n" for i, c in enumerate(classes))
            z.writestr("data.yaml", yaml)
            z.writestr("classes.txt", "\n".join(classes))
        elif fmt == "voc":
            for im in images:
                stem = os.path.splitext(im["filename"])[0]
                z.writestr(f"Annotations/{stem}.xml", voc_xml(im, annotations_by_image.get(im["id"], [])))
        else:
            raise ValueError(f"unknown format {fmt}")
        z.writestr("README.txt", f"Exported from LabelPilot project '{project['name']}' "
                                 f"({len(images)} images, format={fmt}) on {datetime.utcnow():%Y-%m-%d %H:%M} UTC\n")
    buf.seek(0)
    return buf
