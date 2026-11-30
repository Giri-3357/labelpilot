#!/usr/bin/env bash
# Reproduce every number in the report.  Usage:  bash scripts/run_eval.sh [--finetune]
# Inside Docker:  docker compose run --rm labelpilot bash scripts/run_eval.sh
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/download_weights.py
python scripts/download_dataset.py
DATA=data/datasets/african-wildlife/data.yaml
if [[ "${1:-}" == "--finetune" || ! -f weights/wildlife_yolo11s.pt ]]; then
  # ~1.5 h on a 2-core CPU, a few minutes on a GPU (add --device 0)
  python eval/finetune.py --data $DATA --model weights/yolo11s.pt --epochs 10 --imgsz 480 --batch 8 --name wildlife_yolo11s
fi
cd eval
python evaluate_detector.py --data ../$DATA --split test --models ../weights/yolo11m.pt ../weights/yolo11s.pt ../weights/wildlife_yolo11s.pt --out results
python evaluate_detector.py --data ../$DATA --split test --models ../weights/yolo11m.pt --label-map '{"cow":"buffalo","sheep":"buffalo"}' --tag-suffix _labelmap --out results
python evaluate_detector.py --data ../$DATA --split val --models ../weights/wildlife_yolo11s.pt --out results/val
python threshold_sweep.py --data ../$DATA --split val --preds results/val/preds_wildlife_yolo11s.json --out results
python evaluate_sam.py --data ../$DATA --split test --limit 0 --sam ../weights/mobile_sam.pt --out results
python simulate_effort.py --data ../$DATA --split test --sam results/sam_metrics.json --out results \
  --preds results/preds_yolo11m.json results/preds_yolo11m_labelmap.json results/preds_wildlife_yolo11s.json
python make_figures.py --results results
# real user timings (after annotating with the app in both modes):
if [[ -f ../data/labelpilot.db ]]; then python analyze_sessions.py --db ../data/labelpilot.db --out results || true; fi
# second showcase: construction-site safety
cd ..
python scripts/prepare_safety_dataset.py
SAFE=data/datasets/construction-safety/data.yaml
if [[ "${1:-}" == "--finetune" || ! -f weights/safety_yolo11s.pt ]]; then
  python -c "from ultralytics import YOLO; YOLO('weights/yolo11s.pt').train(data='$SAFE', epochs=15, imgsz=512, batch=8, device='cpu', project='runs', name='safety_s512', exist_ok=True, cos_lr=True, seed=0)"
  cp runs/safety_s512/weights/best.pt weights/safety_yolo11s.pt
fi
cd eval
python evaluate_detector.py --data ../$SAFE --split test --models ../weights/yolo11m.pt ../weights/safety_yolo11s.pt --out results/safety
python evaluate_detector.py --data ../$SAFE --split val --models ../weights/safety_yolo11s.pt --out results/safety/val
python threshold_sweep.py --data ../$SAFE --split val --preds results/safety/val/preds_safety_yolo11s.json --out results/safety
python simulate_effort.py --data ../$SAFE --split test --sam results/sam_metrics.json --out results/safety --preds results/safety/preds_yolo11m.json results/safety/preds_safety_yolo11s.json
python make_safety_figure.py results/safety
# generalisation to new image types and new classes (report §5.6)
cd ..
for d in medical-pills signature brain-tumor; do python scripts/download_dataset.py $d; done
cd eval
G="--out results/generalization"
python evaluate_few_shot.py --data ../data/datasets/medical-pills/data.yaml --split val --name "medical pills" --shots 0,1,5,10 $G   # add --train-shots 10,25 to measure in-app training (slow on CPU)
python evaluate_few_shot.py --data ../data/datasets/signature/data.yaml --split val --name "document signatures" --shots 0,1,5,10 $G
python evaluate_few_shot.py --data ../data/datasets/brain-tumor/data.yaml --split val --name "brain MRI tumours" --limit 60 --shots 0,1,5,10 $G
python evaluate_few_shot.py --data ../$DATA --split test --name "african wildlife" --limit 60 --shots 0,1,5,10 $G
python evaluate_few_shot.py --data ../$SAFE --split test --name "construction safety" --limit 60 --shots 0,1,5,10 $G
python make_generalization_figure.py
echo "Done – see eval/results/"
