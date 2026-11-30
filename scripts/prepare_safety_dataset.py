"""Prepare the construction-site safety dataset used for the second showcase (report §5.5).

Source: Ultralytics Construction-PPE dataset (1,000 photos, 12 classes, AGPL-3.0).
We keep the 5 classes that answer "who is not wearing a helmet or vest?":

    original class        -> LabelPilot class
    Person   (5)          -> 0 person
    helmet   (0)          -> 1 helmet
    no_helmet(6)          -> 2 no_helmet
    vest     (2)          -> 3 vest
    no_vest  (11)         -> 4 no_vest
    (gloves, boots, goggles, their no_* versions and forklift are dropped)

Splits (fixed seed): official val (200 images) -> test; 100 random train images -> val; rest (700) -> train.
Images are downscaled to at most 1024 px (labels are relative, so unchanged) to make CPU training feasible.

  python scripts/prepare_safety_dataset.py            # -> data/datasets/construction-safety/data.yaml
"""
import glob
import io
import os
import random
import urllib.request
import zipfile
from collections import Counter

from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "datasets"))
RAW = os.path.join(ROOT, "construction-ppe")
DST = os.path.join(ROOT, "construction-safety")
URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip"
MAP = {5: 0, 0: 1, 6: 2, 2: 3, 11: 4}
NAMES = ["person", "helmet", "no_helmet", "vest", "no_vest"]

if not os.path.isdir(os.path.join(RAW, "images")):
    os.makedirs(ROOT, exist_ok=True)
    print("downloading", URL, "(620 MB) ...", flush=True)
    zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(URL).read())).extractall(ROOT)

train = sorted(glob.glob(os.path.join(RAW, "images", "train", "*")))
val = sorted(glob.glob(os.path.join(RAW, "images", "val", "*")))
random.seed(0)
random.shuffle(train)
splits = {"train": train[100:], "val": train[:100], "test": val}
counts = {s: Counter() for s in splits}
for s, files in splits.items():
    os.makedirs(os.path.join(DST, "images", s), exist_ok=True)
    os.makedirs(os.path.join(DST, "labels", s), exist_ok=True)
    for f in files:
        stem = os.path.splitext(os.path.basename(f))[0]
        im = Image.open(f).convert("RGB")
        im.thumbnail((1024, 1024))
        im.save(os.path.join(DST, "images", s, stem + ".jpg"), quality=92)
        lbl = os.path.splitext(f.replace(f"{os.sep}images{os.sep}", f"{os.sep}labels{os.sep}"))[0] + ".txt"
        out = []
        if os.path.exists(lbl):
            for line in open(lbl).read().split("\n"):
                v = line.split()
                if len(v) >= 5 and int(v[0]) in MAP:
                    out.append(" ".join([str(MAP[int(v[0])])] + v[1:5]))
                    counts[s][NAMES[MAP[int(v[0])]]] += 1
        open(os.path.join(DST, "labels", s, stem + ".txt"), "w").write("\n".join(out))
with open(os.path.join(DST, "data.yaml"), "w") as fh:
    fh.write(f"path: {DST}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n")
    fh.write("".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))
for s in splits:
    print(f"{s}: {len(splits[s])} images, {dict(counts[s])}")
print("dataset ready:", os.path.join(DST, "data.yaml"))
