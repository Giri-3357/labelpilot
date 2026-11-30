# LabelPilot – AI-assisted image annotation

LabelPilot is a **general-purpose** web application for labelling images with bounding boxes and polygons, where
computer-vision models do most of the clicking. It works for **any image domain** (street scenes, medical images,
products, documents, animals, …) and **any label set the user defines per project** – no class is hard-coded.

**How the AI helps with classes it has never seen** (§ *Generalisation* below):

1. **Zero-shot:** an open-vocabulary model (**YOLOE-26**, run locally) reads the project's label names as text prompts
   and suggests boxes *and* outlines for them immediately – e.g. `pill`, `signature`, `tumor`.
2. **Learns from your labels, no training:** every image you mark *done* becomes a visual example. The model embeds
   your boxes and searches for similar objects. On medical pills, suggestions jump from F1 0.07 to **0.86 after one
   labelled image**.
3. **Train on my labels:** after ≥ 5 images, one click fine-tunes a YOLO11 model for the project in the background;
   it then appears in the model menu and is recommended automatically.
4. **SAM smart click / smart box** segments any object, whatever its class.

Other features:

* **YOLO11 pre-labelling** – the detector proposes boxes (or **polygons**, when a segmentation model such as `yolo11s-seg.pt` is selected) as soon as an image opens; accept all with one key,
  click individual suggestions, or batch auto-label a whole project.
* **MobileSAM smart tools** – *smart click* (click an object → polygon/box, add/exclude points to refine) and
  *smart box* (drag a rough box → SAM snaps it to the object outline).
* **Fine-tuned model in the loop** – *Train model on my labels* in the app (or `eval/finetune.py` offline); the new model
  appears in the model drop-down and is preselected for the project.
* **Exports** – COCO JSON, YOLO (boxes or segmentation), Pascal VOC; always zipped together with the images.
* **Built-in effort measurement** – every image is timed and every edit counted, in *Manual* or *AI-assisted*
  mode, so you can compare the two directly (project page + `sessions.csv`).

![a new project with the label "pill": suggestions after one labelled image](docs/screenshots/pills_learned.png)

*A new project with the label `pill` (a class no model here was trained on): after the user labelled one image,
the next image gets 18 suggestions in 0.3 s.*

### How the scope requirements are met

| Requirement | In LabelPilot |
|---|---|
| **Any image domain** | Any JPG/PNG/BMP/WebP/TIFF upload; nothing in the code assumes a dataset. Evaluated on pills, documents, brain MRI, wildlife and construction sites. |
| **User-defined labels** | Each project has its own label list (create, add, rename in the UI); no class name in the source code. Labels drive prompts, model choice, colours, shortcuts and export ids. |
| **AI assistance that generalises** | Zero-shot open-vocabulary suggestions from the label names → learning from the user's done images (visual prompts) → one-click training of a project model; SAM works on any object. |

## Quick start (one command)

```bash
docker compose up --build
# open http://localhost:8000
```

Included fine-tuned weights: `wildlife_yolo11s.pt`, `safety_yolo11s.pt`, `pills_yolo11s.pt`, `signature_yolo11s.pt`,
`tumor_yolo11s.pt` (in `weights/`; each is recommended automatically for projects whose labels it covers).
On first start the container downloads the pretrained weights (`yolo11m.pt`, `yolo11s.pt`, `mobile_sam.pt`,
`yoloe-26s-seg.pt` and its text encoder `mobileclip2_b.ts`, ~400 MB in total, once) into `./weights`. The fine-tuned models `weights/wildlife_yolo11s.pt` and `weights/safety_yolo11s.pt` ship with the repository.
Data (SQLite DB + uploaded images) is kept in `./data`.

Options (environment variables, e.g. in a `.env` file):

| Variable | Default | Meaning |
|---|---|---|
| `DEFAULT_DET_MODEL` | `yolo11m.pt` | detector used when none is selected in the UI (`wildlife_yolo11s.pt` for the wildlife demo) |
| `OPEN_VOCAB_MODEL` | `yoloe-26s-seg.pt` | open-vocabulary model for new classes (`yoloe-26m-seg.pt` / `-l-` are larger, slower) |
| `SAM_MODEL` | `mobile_sam.pt` | `sam_b.pt` / `sam2.1_b.pt` also work (slower, a bit more accurate) |
| `DEVICE` | `cpu` | `cuda:0` for a GPU (build with `--build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu124`) |

### Without Docker

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python scripts/download_weights.py
uvicorn backend.app.main:app --port 8000
```

## Using it

1. **Create a project** with your own labels (e.g. `pill`, or `signature, stamp`, or `buffalo, elephant, rhino, zebra`).
   The app recommends a model per project: a fine-tuned / COCO model if it knows *all* your labels, otherwise the
   open-vocabulary model (marked ★ in the model menu). *Settings → Label map* renames model classes
   (`{"cow": "buffalo"}`) and, for the open-vocabulary model, adds extra text prompts (`{"bare head": "no_helmet"}`).
2. **Upload** images (button or drag-and-drop). Optional: *Auto-label new images* pre-labels everything.
3. **Annotate.** Open an image; suggestions appear as dashed boxes.

   | Key | Action | Key | Action |
   |---|---|---|---|
   | `Space` | run detector | `Ctrl+Enter` | accept all suggestions |
   | click dashed box | accept one suggestion | `Esc` | reject all / cancel |
   | `V` / `B` / `P` | select / box / polygon | `S` / `R` | SAM smart click / smart box |
   | `1`–`9` | class (of selected object) | `Del` | delete selected |
   | `Ctrl+Z` / `Ctrl+Y` | undo / redo | `Enter` | done & next image |
   | wheel / Alt-drag | zoom / pan | `A` / `D` | previous / next |

4. **Let the AI learn.** Press *Done* on verified images: with the open-vocabulary model, their boxes are used as
   visual examples for the next images (checkbox *learn from my labels*). After ≥ 5 done images, press
   **🧠 Train model on my labels** on the project page; progress is shown there, and the finished model is selected
   automatically.
5. **Export** from the project page (COCO, YOLO, YOLO-seg, VOC).
6. **Measure effort:** switch the toolbar to *Manual* (all AI disabled) for some images and *AI-assisted* for
   others. The project page shows seconds/object, actions/object and the time saved; `sessions.csv` has the raw log.

The uncertainty sort (*most uncertain first*) orders images by `1 − mean confidence` of the last prediction –
a simple active-learning queue: label the images the model struggles with first, then fine-tune.

## Architecture

```
Browser (HTML5 canvas, vanilla JS)  ──REST/JSON──►  FastAPI (backend/app/main.py)
   tools, undo, timer, shortcuts                       ├─ db.py      SQLite: projects, images, annotations, sessions
                                                       ├─ ai.py      YOLO11 detectors (closed set, cached per model)
                                                       │             YOLOE-26 open vocabulary: text prompts = labels,
                                                       │               visual prompts = the project's done boxes
                                                       │             MobileSAM predictor (embedding cached per image)
                                                       ├─ train.py   in-app fine-tuning job (background thread)
                                                       └─ export.py  COCO / YOLO / YOLO-seg / VOC → ZIP
```

| Endpoint | Purpose |
|---|---|
| `POST /api/projects`, `GET/PUT/DELETE /api/projects/{id}` | projects, classes, label map |
| `POST /api/projects/{id}/images` | multi-file upload (EXIF rotation normalised) |
| `GET/PUT /api/images/{id}/annotations` | load / save annotations of an image |
| `GET /api/models?project_id=` | models, the classes each covers, recommended model, default threshold |
| `POST /api/images/{id}/predict` | suggestions `{model, conf, iou, tta, use_examples}` |
| `POST /api/images/{id}/segment` | SAM `{points, labels}` or `{box}` → polygon + bbox |
| `POST /api/projects/{id}/autolabel` | batch pre-labelling |
| `POST/GET /api/projects/{id}/train` | start in-app training `{base, epochs, imgsz}` / progress |
| `POST /api/sessions`, `GET /api/projects/{id}/stats`, `GET …/sessions.csv` | effort logging |
| `GET /api/projects/{id}/export?format=coco|yolo|yolo-seg|voc` | ZIP export |

Interactive API docs: <http://localhost:8000/docs>.

## Reproducing the evaluation

```bash
bash scripts/run_eval.sh              # inside Docker: docker compose run --rm labelpilot bash scripts/run_eval.sh
bash scripts/run_eval.sh --finetune   # also re-train the fine-tuned model (~1.5 h CPU, minutes on GPU)
```

This downloads the African Wildlife dataset and writes everything to `eval/results/`:

| Script | Output |
|---|---|
| `eval/finetune.py` | fine-tunes YOLO11s → `weights/wildlife_yolo11s.pt` |
| `eval/finetune_colab.ipynb` | Google Colab (GPU): longer training (50 ep, 640 px) and extra COCO elephant/zebra images; compares all models on the test split |
| `eval/evaluate_detector.py` | mAP@.5:.95, mAP@.5, per-class AP, P/R/F1 and mean IoU at the app's threshold, failure images |
| `eval/threshold_sweep.py` | picks the suggestion threshold on the **validation** split |
| `eval/evaluate_sam.py` | IoU of SAM smart click / smart box vs. ground truth |
| `eval/simulate_effort.py` | simulated seconds and actions per object, manual vs. assisted |
| `eval/analyze_sessions.py` | **measured** times from the app's session log + Mann-Whitney U test + box plot |
| `scripts/prepare_safety_dataset.py` | builds the 5-class construction-safety dataset (700 / 100 / 200 split) |
| `eval/make_safety_figure.py` | per-class AP figure for the safety model |
| `eval/finetune_helmet_colab.ipynb` | Google Colab (GPU): helmet specialist trained on 700 + up to 3,000 extra public hard-hat images, compared on the same 200 test photos |
| `eval/user_study.py` | both study sessions, block-by-block learning curve, label quality of the exported dataset vs ground truth |
| `eval/make_figures.py` | report figures |
| `eval/evaluate_few_shot.py` | **generalisation:** zero-shot → learning from k labelled images → in-app training, on new domains |
| `eval/finetune_new_domains_colab.ipynb` | fine-tunes the pills / signature / tumour detectors on a Colab GPU |
| `eval/evaluate_open_vocab.py` | zero-shot comparison of open-vocabulary model variants |
| `eval/make_generalization_figure.py` | figure + table for the generalisation experiment |

### Generalisation: new image types and new classes (report §5.6)

No model in the system was trained on pills, signatures or tumours. mAP@.5 on held-out images, using only the
general-purpose path (open-vocabulary model + the user's labelled boxes, no training):

| Domain | label name only | after 1 labelled image | after 5 | after 10 |
|---|---|---|---|---|
| Medical pills | 0.64 | **0.93** | 0.93 | 0.93 |
| Document signatures | 0.38 | 0.59 | 0.71 | **0.73** |
| Brain MRI tumours | 0.25 | 0.54 | **0.64** | 0.62 |
| African wildlife | 0.53 | 0.57 | 0.60 | **0.65** |
| Construction safety | 0.50 | 0.52 | **0.67** | 0.64 |

**Stage 3 – a dedicated model.** Fine-tuning YOLO11s on each domain's training images (Colab GPU,
`eval/finetune_new_domains_colab.ipynb`, same test images as above):

| Domain | Training images | Test images | mAP@.5 | mAP@.5:.95 |
|---|---|---|---|---|
| Medical pills (products) | 78 | 23 (399 pills) | **0.996** | 0.782 |
| Document signatures (documents) | 122 | 35 | **1.000** | 0.941 |
| Brain MRI tumours (medical images) | 845 | 121 | **0.992** | 0.738 |
| African wildlife (case study) | 1,052 | 227 | **0.950** | 0.771 |
| Construction safety (case study) | 700 | 200 | **0.781** | 0.583 |

In the app, *Train model on my labels* does the same for any project, in the background.

![generalisation](eval/results/generalization/fig_generalization.png)

### Case study: African Wildlife (test split, 227 images / 375 objects, 2-core CPU)

| | mAP@.5 | mAP@.5:.95 | F1 @ conf 0.40 | sim. time / object (vs 7 s manual) | errors left after “accept all” |
|---|---|---|---|---|---|
| YOLO11m COCO-pretrained | 0.451 | 0.392 | 0.674 | 3.2 s (−54 %) | 46 % |
| YOLO11m + label map `cow→buffalo` | 0.614 | 0.540 | 0.723 | 2.7 s (−61 %) | 37 % |
| **YOLO11s fine-tuned (ours)** | **0.950** | **0.771** | **0.916** | **2.8 s (−60 %)** | **15 %** |

MobileSAM smart box: mean IoU of a rough box rises from 0.76 to 0.85 (boxes with IoU ≥ 0.75: 55 % → 85 %).

**Measured with a real user** (40 images, mode switched every 5 images): AI assistance cut the time per object from
31.7 s to 18.4 s (**−42 %**, Mann-Whitney p < 0.001) for a practised annotator who checked every suggestion
(−86 % in a first session where suggestions were accepted without checking). The exported dataset matched 56/56
ground-truth objects. Details: `eval/user_study.py`, `eval/results/user_study/`.
**Measured on all five domains** (same annotator, manual first, then AI-assisted; two rounds,
`eval/results/user_study/five_domains/`): in the main round, time per object fell from 10.8 to 0.27 s for pills (−97 %),
34.2 to 1.0 s for construction safety (−97 %), 31.0 to 4.0 s for signatures (−87 %), 17.3 to 4.4 s for brain MRI
(−75 %) and 27.8 to 14.6 s for wildlife (−48 %); pooled 20.5 → 1.65 s per object (−92 %; first round −86 %).
Very few images per domain, so these are indicative.

**Case study 2, construction-site safety:** a YOLO11s model fine-tuned on 700 photos flags workers without a
helmet or vest (`person`, `helmet`, `no_helmet`, `vest`, `no_vest`). Test mAP@.5 = 0.78, compared with 0.19 for the
COCO model, which only knows *person*. Prepare the data with `python scripts/prepare_safety_dataset.py`.
A Colab experiment (`eval/finetune_helmet_colab.ipynb`) shows that a 2-class helmet specialist reaches no_helmet AP50 0.71,
while adding 3,000 extra public hard-hat images lowered it to 0.67: in-domain data matters more than quantity.

![safety](docs/screenshots/safety_annotator.png)

Full discussion, failure cases and limitations are in [`docs/REPORT.md`](docs/REPORT.md).

## Credits & licences

* [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) – Jocher & Qiu, 2024 (AGPL-3.0). Pretrained on MS COCO (Lin et al., 2014).
* [MobileSAM](https://github.com/ChaoningZhang/MobileSAM) – Zhang et al., 2023 (Apache-2.0), distilled from
  [Segment Anything](https://github.com/facebookresearch/segment-anything) – Kirillov et al., 2023 (Apache-2.0). Loaded through Ultralytics.
* [African Wildlife dataset](https://docs.ultralytics.com/datasets/detect/african-wildlife/) – Ultralytics (AGPL-3.0).
* FastAPI, Uvicorn, SQLite, Pillow, OpenCV, NumPy, pycocotools, pandas, SciPy, Matplotlib.

The annotation tool itself (UI, canvas editor, backend, exporters, evaluation) is written from scratch – no existing
annotation tool is forked, configured or wrapped, and no hosted AI API is called: all models are downloaded and run
locally (see report §4.5). Because Ultralytics is AGPL-3.0, the repository is distributed under AGPL-3.0.
