"""Download pretrained weights (Ultralytics GitHub releases) into weights/ if missing.

  yolo11m.pt / yolo11s.pt   COCO-pretrained detectors (yolo11s is also the base for in-app training)
  mobile_sam.pt             MobileSAM for smart click / smart box
  yoloe-26s-seg.pt          open-vocabulary detector + segmenter (text and visual prompts)
  mobileclip2_b.ts          its text encoder (turns label names into prompts), ~250 MB, downloaded once
"""
import os
import urllib.request

W = os.environ.get("WEIGHTS_DIR", os.path.join(os.path.dirname(__file__), "..", "weights"))
BASE = "https://github.com/ultralytics/assets/releases/download/v8.4.0/"
FILES = os.environ.get("WEIGHTS", "yolo11m.pt,yolo11s.pt,mobile_sam.pt,yoloe-26s-seg.pt,mobileclip2_b.ts").split(",")

os.makedirs(W, exist_ok=True)
for f in FILES:
    dst = os.path.join(W, f)
    if os.path.exists(dst) and os.path.getsize(dst) > 1_000_000:
        continue
    print(f"downloading {f} ...", flush=True)
    try:
        urllib.request.urlretrieve(BASE + f, dst + ".part")
        os.replace(dst + ".part", dst)
    except Exception as e:  # app still starts; Ultralytics retries on first use
        print(f"  could not download {f}: {e}")
print("weights ready:", sorted(os.listdir(W)))
