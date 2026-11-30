"""Fine-tune a YOLO11 detector on a YOLO-format dataset – either a public dataset
or the ZIP exported from LabelPilot ("YOLO (boxes)" format, contains data.yaml).

The resulting best.pt is copied into weights/ so it shows up in the app's model
drop-down (human-in-the-loop: label a few hundred images -> fine-tune -> better
suggestions for the rest).

Example (what we ran for the report):
  python eval/finetune.py --data data/african-wildlife/african-wildlife.yaml \
      --model weights/yolo11s.pt --epochs 10 --imgsz 480 --batch 8 --name wildlife_yolo11s
  python eval/finetune.py --data my_export_yolo.zip --epochs 30
"""
import argparse
import os
import shutil
import tempfile
import zipfile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="data.yaml or a LabelPilot YOLO export .zip")
    ap.add_argument("--model", default="weights/yolo11s.pt")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--imgsz", type=int, default=480)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--name", default="finetuned")
    ap.add_argument("--weights-dir", default="weights")
    a = ap.parse_args()
    from ultralytics import YOLO

    data = a.data
    if data.endswith(".zip"):
        tmp = tempfile.mkdtemp(prefix="lp_ft_")
        zipfile.ZipFile(data).extractall(tmp)
        data = os.path.join(tmp, "data.yaml")
        txt = open(data).read().replace("path: .", f"path: {tmp}")
        open(data, "w").write(txt)

    model = YOLO(a.model)
    model.train(data=data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device, workers=1,
                project="runs", name=a.name, exist_ok=True, cos_lr=True, plots=True)
    best = os.path.join("runs", a.name, "weights", "best.pt")
    if not os.path.exists(best):  # Ultralytics may nest under runs/detect
        best = os.path.join("runs", "detect", a.name, "weights", "best.pt")
    os.makedirs(a.weights_dir, exist_ok=True)
    dst = os.path.join(a.weights_dir, f"{a.name}.pt")
    shutil.copy(best, dst)
    print("saved", dst)


if __name__ == "__main__":
    main()
