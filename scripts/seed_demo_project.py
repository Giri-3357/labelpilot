"""Create a demo project in a running LabelPilot instance and upload images.

  python scripts/seed_demo_project.py --images data/datasets/african-wildlife/images/test --n 60
  python scripts/seed_demo_project.py --images my_folder --classes cat dog --name "Pets"

Images are picked evenly across the (sorted) folder so every class is represented.
"""
import argparse
import glob
import os

import requests


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--images", required=True)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--name", default="African Wildlife demo")
    ap.add_argument("--classes", nargs="*", default=["buffalo", "elephant", "rhino", "zebra"])
    ap.add_argument("--label-map", default='{"cow": "buffalo"}')
    a = ap.parse_args()
    import json
    files = sorted(p for p in glob.glob(os.path.join(a.images, "*")) if p.lower().endswith((".jpg", ".jpeg", ".png")))
    if a.n and len(files) > a.n:
        step = len(files) / a.n
        files = [files[int(i * step)] for i in range(a.n)]
    p = requests.post(f"{a.url}/api/projects", json={"name": a.name, "classes": a.classes,
                                                     "label_map": json.loads(a.label_map)}).json()
    for i in range(0, len(files), 20):
        chunk = files[i:i + 20]
        r = requests.post(f"{a.url}/api/projects/{p['id']}/images",
                          files=[("files", (os.path.basename(f), open(f, "rb"), "image/jpeg")) for f in chunk])
        r.raise_for_status()
    print(f"project {p['id']} '{a.name}' with {len(files)} images -> {a.url}/#/p/{p['id']}")


if __name__ == "__main__":
    main()
