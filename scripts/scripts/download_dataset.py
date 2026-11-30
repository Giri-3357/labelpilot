"""Download an evaluation dataset (Ultralytics GitHub releases) into data/datasets/<name>/
and write data.yaml with an absolute path.

  python scripts/download_dataset.py                 # African Wildlife (1,504 images, 4 classes)
  python scripts/prepare_safety_dataset.py           # construction-site safety (5 classes), see that script
"""
import glob
import io
import os
import sys
import urllib.request
import zipfile

NAME = sys.argv[1] if len(sys.argv) > 1 else "african-wildlife"
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "datasets"))
URL = f"https://github.com/ultralytics/assets/releases/download/v0.0.0/{NAME}.zip"
dst = os.path.join(ROOT, NAME)
if not os.path.isdir(os.path.join(dst, "images")):
    os.makedirs(dst, exist_ok=True)
    print("downloading", URL, flush=True)
    zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(URL).read())).extractall(dst)
src = [y for y in glob.glob(os.path.join(dst, "*.yaml")) if not y.endswith("data.yaml")][0]
lines = open(src).read().splitlines()
lines = [f"path: {dst}" if l.startswith("path:") else l for l in lines]
open(os.path.join(dst, "data.yaml"), "w").write("\n".join(lines) + "\n")
print("dataset ready:", os.path.join(dst, "data.yaml"))
