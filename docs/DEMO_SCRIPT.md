# Demo video script (≈ 5–6 minutes)

Record the browser at 1440×900 or larger (OBS Studio or the Windows Game Bar, `Win+Alt+R`).
Talk over each step in one or two sentences. The message of the video: **any images, your own labels, AI that
adapts to new classes** – then correction and export.

Preparation: `docker compose up -d --build`; download test images once with
`docker compose exec labelpilot python scripts/download_dataset.py medical-pills` (and `signature`).
They appear in `data/datasets/<name>/images/`.

| # | Time | Show | Say |
|---|---|---|---|
| 1 | 0:00 | Terminal: `docker compose up -d` → browser `localhost:8000` | “LabelPilot is a general-purpose annotation tool. It starts with one command; all models run locally.” |
| 2 | 0:20 | Create project *Pharmacy pills* with the label `pill`; upload 6 photos | “Any images, any labels – nothing is hard-coded. ‘pill’ is a class no detector here was trained on.” |
| 3 | 0:45 | Open image 1. Model menu shows `yoloe-26s-seg.pt · open vocabulary ★`; only a few weak suggestions | “The open-vocabulary model only knows the word ‘pill’ – zero-shot, it is unsure.” |
| 4 | 1:05 | Reject all, label the pills with `S` (smart click) and `B`; `Done & next` | **Correction** – “SAM segments any object with one click.” |
| 5 | 1:40 | Image 2: almost all pills suggested; status bar “learned from your labels: pill (1 img)” | “After one labelled image the AI looks for objects like mine – no training. On the test set this raised mAP from 64 % to 92 %.” |
| 6 | 2:00 | `Ctrl+Enter` accept all, drag one handle, `Del` one false box, `Done` | **Model-assisted annotation + correction** |
| 7 | 2:30 | Second domain: project *Documents* with label `signature`, 2 images, same flow | “Same tool, completely different images.” |
| 8 | 3:10 | Pills project page → **🧠 Train model on my labels** → progress line (epoch, mAP) | “After a few images I can train a model just for this project, in the background.” |
| 9 | 3:40 | Case study: open the *Wildlife* project – `wildlife_yolo11s.pt ★` suggests all four animals | “With more data this is where it ends: a fine-tuned model with 95 % mAP on wildlife, 78 % on construction safety.” |
| 10 | 4:10 | Toggle **Manual**, label one image with `B`; project page → effort tiles | “Manual mode disables the AI to measure the saving: 42 % less time per object in my user study.” |
| 11 | 4:40 | Export → COCO; open the ZIP: `images/`, `annotations/instances.json` | **Export** in a standard format |
| 12 | 5:05 | `eval/results/generalization/fig_generalization.png` | “The evaluation scripts reproduce these numbers on five domains.” |
