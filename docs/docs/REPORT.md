# LabelPilot: a general-purpose, AI-assisted image annotation platform

*AI Vision – SRH Hochschule Heidelberg – Winter 2026/27*

*Author: Giridhar Nalla Reddy · Repository: https://github.com/Giri-3357/labelpilot-AI-VISION · Demo video: Moodle*

---

## 1. Problem and target users

Supervised computer-vision models need thousands of labelled images. Drawing a high-quality bounding box by hand
takes about 34.5 s under the ILSVRC protocol, and still about 7 s with the fastest manual technique, extreme
clicking (Papadopoulos et al., 2017). Polygons take much longer. For a few thousand images with several objects each,
manual labelling becomes the bottleneck of a project.

**Target users:**

* **Students and researchers** who build small and medium datasets for a specific domain (wildlife camera traps,
  lab images, products) and have no labelling budget.
* **ML engineers** who need to bootstrap a dataset for a new class and then improve it iteratively.
* **Domain experts** (e.g. ecologists counting animals) who know *what* is in the image but should not spend their
  time on pixel-exact clicking.

What all of them share: they label a few hundred to a few thousand images of **their own domain** (medical images,
documents, products, street scenes, animals, …) with **their own label set**, usually for classes that no pretrained
model knows, and they need a standard export (COCO / YOLO / VOC) for training.

**Goal:** a general-purpose tool in the spirit of Roboflow: any image domain, labels defined by the user per project
(nothing hard-coded), and AI assistance that **still helps for new image types and new classes**. The human work per
object should shrink to *verifying and correcting*, label quality must stay high, and the saving must be **measured**.

**Design consequence: the AI adapts in three stages**, so it helps from the first image and gets better as the user works:

1. **Zero-shot (0 labelled images):** an open-vocabulary detector receives the project's label names as text prompts.
2. **Learning from the user's labels (≥ 1 image, no training):** the boxes on every image marked *done* are turned into
   visual prompts, so the model looks for "objects like these".
3. **Training (≥ 5 images):** one click fine-tunes a dedicated YOLO11 detector for the project inside the app.

Class-agnostic SAM smart click / smart box works on any object at every stage. African Wildlife and construction safety
serve as **case studies** for stage 3 and for the user study; five domains are used to test generalisation (§5.6).

## 2. Chosen features and why each helps the user

| Feature | User problem it solves | Design decision |
|---|---|---|
| **Project with user-defined class list, colours and hotkeys 1–9** | Every project has its own labels; consistent labels, fast class switching | Labels are stored per project in the database and can be added or renamed at any time; no class name exists in the source code. The class list drives prompts, model choice and export ids |
| **Open-vocabulary suggestions (YOLOE-26)** | New domains have classes no pretrained detector knows (pill, signature, tumour …) | The project's label names are the text prompts, so suggestions (boxes + outlines) appear for any label without training (§4.2) |
| **Learns from the user's labels** (visual prompts) | Zero-shot quality varies by domain; users expect the tool to adapt | Boxes on images marked *done* become visual prompts (mean embedding per class over the last 10 images, blended with the text prompt while examples are few). Pills: mAP@.5 0.64 → 0.93 and F1 0.23 → 0.86 after one labelled image (§5.6) |
| **Train model on my labels** (in-app) | Long projects need a dedicated, fast, accurate model | Background job: project annotations → YOLO dataset (80/20) → fine-tune YOLO11s → `<project>_p<id>.pt` appears in the model menu and is recommended |
| **Multi-upload, drag-and-drop, EXIF normalisation** | Getting data in quickly; phone photos often appear rotated | EXIF rotation is baked into the pixels on upload, so the browser, the model and the export use the same coordinates |
| **YOLO11 pre-labelling (auto on open, `Space`)** | Most objects can be found automatically; the user only verifies | Suggestions are shown as *dashed* boxes and never saved until accepted, so the user stays in control |
| **Accept all / click one / reject (`Ctrl+Enter`, click, `Esc`)** | Verifying should cost one action, not a redraw | Accepting is a single keypress per image |
| **Confidence slider, model selector, TTA** | Different datasets need different precision/recall trade-offs | Lowering the threshold gives more recall; TTA gives more accuracy at 2–3× the time |
| **Automatic model recommendation** | Users don't know which model fits their classes | A closed-set model (project-trained, fine-tuned or COCO) is preselected only if it covers *all* project classes; otherwise the open-vocabulary model |
| **Label map / extra prompts** (`cow → buffalo`, `bare head → no_helmet`) | Generic models use different names; some classes need a clearer description | Maps model classes to project classes without retraining (+0.65 AP50 for buffalo, §5.1); for the open-vocabulary model each key is an additional text prompt |
| **Polygon suggestions from segmentation models** | Outlining objects by hand is the slowest kind of labelling (≈ 79 s per polygon, Lin et al. 2014) | When the selected model is a segmentation model (e.g. `yolo11s-seg.pt`), each suggestion is a polygon (simplified mask outline); accepting it creates a polygon annotation |
| **SAM smart click** (`S`) | Polygons are slow; missed objects must be added | One click → polygon; extra positive/negative clicks refine it. The image embedding is cached, so each extra click takes ~0.1 s |
| **SAM smart box** (`R`) | Hand-drawn boxes are rarely tight | Draw a rough box and SAM snaps it to the object (IoU 0.76 → 0.85, §5.2) |
| **Manual editing** – boxes, polygons, move/resize/vertex drag, undo/redo, zoom/pan | AI is never 100 % right; correction must be fast | Canvas editor written from scratch, with 8 resize handles and per-vertex editing |
| **Batch auto-label** | Large folders | Pre-labels all *new* images with confident detections (score ≥ 0.5) |
| **Active-learning sort** (“most uncertain first”) | Which images should a human look at first? | Uncertainty = 1 − mean confidence of the last prediction |
| **Offline fine-tuning** (`eval/finetune.py`, Colab notebooks) | Longer training runs than the in-app job | Used for the two case-study models (§4.4, §5.5) |
| **Export COCO / YOLO / YOLO-seg / VOC, ZIP with images** | Labels must go straight into training pipelines | All formats are generated from one internal representation; coordinates are clipped to the image |
| **Built-in effort logging, manual vs assisted mode** | The assignment (and real users) need *evidence* | Each “Done” stores the time, actions, created/edited/deleted objects and accepted suggestions. Manual mode disables all AI help |

## 3. System architecture and AI integration

```
┌──────────────────────────── Browser ────────────────────────────┐
│ index.html + app.js (vanilla JS, HTML5 canvas, no build step)    │
│  • project views  • canvas editor (tools, undo, zoom)            │
│  • suggestion layer  • session timer + action counter            │
└───────────────▲──────────────────────────────┬──────────────────┘
                │ JSON / multipart over REST   │
┌───────────────┴──────────────────────────────▼──────────────────┐
│ FastAPI app (backend/app/main.py) – one Docker container        │
│  ├─ db.py       SQLite: projects · images · annotations ·       │
│  │              sessions (effort log)                           │
│  ├─ ai.py       Model service                                   │
│  │   ├─ YOLO11 detectors, loaded lazily, cached per weight file │
│  │   ├─ YOLOE-26 open vocabulary: text prompts = label names,   │
│  │   │   visual prompts = boxes of the project's done images    │
│  │   └─ MobileSAM predictor, image embedding cached per image   │
│  │       → encoder runs once (~1.5 s CPU), each prompt ~0.1 s   │
│  ├─ train.py    in-app fine-tuning job (background thread)      │
│  └─ export.py   COCO / YOLO / YOLO-seg / VOC → ZIP              │
│ volumes: ./data (DB + images)   ./weights (*.pt)                │
└─────────────────────────────────────────────────────────────────┘
```

**How the models are integrated (not run as a separate script):**

1. When an unlabelled image opens in *AI-assisted* mode, the frontend calls `POST /api/images/{id}/predict`. For a
   closed-set YOLO11 model the backend maps model labels to project classes (name match or label map). For the
   open-vocabulary model it builds the prompts from the project: each label name (and label-map key) is a text prompt;
   for each class that already has boxes on *done* images, the boxes of the last 10 such images are encoded into one
   visual embedding (cached per image). It is blended with the class's text embedding with weight 1/(1 + n) for the
   text, n = number of example images, so the label name still counts while there are few examples (§5.6). It returns suggestions with confidences and
   stores the image's uncertainty for the active-learning sort.
2. The suggestions are drawn as a separate, unsaved layer. Accepting one turns it into an annotation with
   `source = yolo`. Editing it afterwards changes the source to `yolo_edited`, which feeds the effort statistics.
3. Smart click / smart box calls `POST /api/images/{id}/segment` with points (+/−) or a box. On the first prompt for
   an image the SAM encoder computes the embedding; later prompts only run the light mask decoder. The mask is turned
   into a polygon (largest contour, morphological closing, Douglas–Peucker simplification at 0.25 % of the perimeter)
   and a tight box.
4. `POST /api/projects/{id}/train` starts a background thread that writes the project's annotations as a YOLO dataset,
   fine-tunes YOLO11s with a progress callback (epoch, validation mAP shown on the project page) and registers the
   weights as `<project>_p<id>.pt`. Small projects give only one batch per epoch, so the number of epochs is raised to
   at least 300 gradient steps and early stopping is disabled (the 20 % validation split is tiny and noisy): in a first
   version, 30 epochs on 8 images produced a useless model (mAP@.5 0.06).
5. Model calls are serialised with locks, so the shared PyTorch models are thread-safe under Uvicorn's worker
   threads. Models load lazily, and the default detector warms up in a background thread at start-up.

**Data model:** an annotation is stored as `label, type (bbox|polygon), bbox [x,y,w,h] px, points, source, score`.
`source` records where an annotation came from (manual / yolo / sam / *_edited), which is what makes the
“AI-made unchanged / corrected” statistics possible.

**Tech-stack justification:** FastAPI has typed request models and automatic OpenAPI docs, and runs the Python ML
stack in-process (no extra model server needed at this scale). SQLite needs no setup and is a single file. The
vanilla-JS canvas keeps the frontend dependency-free and fully under our control (forking an annotation tool is
not allowed). Ultralytics provides YOLO11 and SAM behind one API. Docker Compose gives the one-command start.

## 4. Model choices and fine-tuning

### 4.1 Detector: YOLO11 (Ultralytics)

* **Why YOLO11:** a current real-time detector, pretrained on COCO (80 classes), with good accuracy per CPU
  millisecond. It is easy to fine-tune and exports to standard formats.
* **YOLO11m** (20 M parameters) is the general default (0.42 s/image on a 2-core CPU). **YOLO11s** (9 M) is
  2.8× faster at almost the same accuracy (§5.1), so we use it as the base for fine-tuning.

### 4.2 Open-vocabulary detector for new classes: YOLOE-26s

* **Why open vocabulary:** a closed-set detector can only output its training classes, which contradicts user-defined
  labels. An open-vocabulary detector takes the labels as *input*. YOLOE ("Real-Time Seeing Anything", Wang et al. 2025)
  accepts **text prompts** (encoded by MobileCLIP) and **visual prompts** (example boxes) in one real-time YOLO model, and
  its segmentation head also returns outlines. It is downloaded and run locally like the other models.
* **Alternatives considered:** Grounding DINO and OWLv2 are strong but take several seconds per image on a CPU;
  YOLO-World has no visual prompts. YOLOE runs in about 0.3 s per image on a 2-core CPU.
* **Which YOLOE:** four variants were compared on 30-image subsets of new domains. Text-only results were mixed
  (no variant best everywhere), but with visual prompts **YOLOE-26s** was clearly best (pills mAP@.5 0.93 vs 0.86 for
  YOLOE-11s after one labelled image; signatures 0.53 vs 0.30), as fast as the smallest model, and its text encoder is
  half the size (250 MB vs 570 MB). The large variants were 3× slower without a consistent gain.
* **Text + visual prompts:** replacing the text prompt by the visual embedding of a single image *hurt* familiar
  multi-class domains (construction safety mAP@.5 0.50 → 0.41 after one image), because one image shows few examples
  per class. Blending both (text weight 1/(1 + n)) removed the drop (0.52) and was equal or better on every domain
  tested (signatures after one image 0.43 → 0.59), so it is the default.
* **Thresholds:** text-only scores for unfamiliar classes are far below the usual scale (pill boxes score ≈ 0.03), so
  a fixed threshold shows nothing. For text-only classes the app keeps boxes within 30 % of the image's best score
  (floor 0.01, never stricter than the slider); with visual prompts the scores are calibrated and the default threshold
  is 0.20 (best F1 lay between 0.1 and 0.45 on the validation data, §5.6).

### 4.3 Interactive segmentation: MobileSAM

* **Why SAM:** class-agnostic. It segments *any* object from a click or box, so it also covers classes the detector
  doesn't know (buffalo, rhino), and it gives polygons for free.
* **Why MobileSAM instead of SAM-ViT-H:** a 10 M-parameter image encoder distilled from SAM, which is fast enough on
  a CPU for interactive use (encoder ≈ 1.5 s once per image, decoder ≈ 0.11 s per click). SAM-B and
  SAM 2.1 can be swapped in with `SAM_MODEL`.

### 4.4 Fine-tuning (case study African Wildlife)

The pretrained detector cannot produce *buffalo* or *rhino* (they are not COCO classes), and it labels many
buffaloes as *elephant* (§5.4). We fine-tuned YOLO11s on the **African Wildlife** dataset (Ultralytics; 1,504
images, 4 classes; 1,052 train / 225 val / 227 test):

| Setting | Value |
|---|---|
| Base weights | `yolo11s.pt` (COCO) |
| Epochs / image size / batch | 10 / 480 px / 8 (training curves: `eval/results/finetune_run/results.png`) |
| Optimiser | Ultralytics `auto` (AdamW for short schedules), cosine LR, default augmentations (mosaic, HSV, flip) |
| Hardware / time | 2-core CPU, ≈ 1.4 h (10 epochs) |
| Selection | best epoch on val (mAP@.5:.95 = 0.744 (mAP@.5 = 0.929)) |

All test-split numbers below come from images that were used neither for training nor for model selection.

### 4.5 Own work and third-party components (project rules)

The project follows the course rule: libraries and pretrained models are used as tools, but the system
(logic, pipeline and model work) is built by the author. **No hosted AI service is called.** All models are
downloaded once and run locally inside the Docker container. No existing annotation tool or product
(CVAT, Label Studio, LabelImg, Roboflow, Ultralytics' `auto_annotate` helper, …) is used, configured or wrapped.
Roboflow served only as the reference for the kind of workflow a general-purpose tool should offer.

| Component | Built by the author | Third-party building block |
|---|---|---|
| Web interface: canvas editor, box/polygon tools, handles, undo/redo, zoom, shortcuts, suggestion layer, timer | ✅ `frontend/app.js` (plain JavaScript, no UI framework) | – |
| Backend: REST API, SQLite schema, uploads, label mapping, model recommendation, batch auto-label, active-learning sort | ✅ `backend/app/main.py`, `db.py` | FastAPI, SQLite, Pillow |
| AI integration: lazy model loading and locking, SAM embedding cache, prompt handling, mask → polygon conversion | ✅ `backend/app/ai.py` | PyTorch + Ultralytics (loads and runs the pretrained weights), OpenCV |
| Generalisation logic: prompts from project labels, visual prompts from the user's done images (per-class mean embedding, cache), adaptive zero-shot threshold, model recommendation by class coverage | ✅ `backend/app/ai.py`, `main.py` | YOLOE-26s + MobileCLIP text encoder (pretrained, via Ultralytics) |
| In-app training: dataset builder from the database, background job, progress, model registration | ✅ `backend/app/train.py` | Ultralytics training loop |
| Exporters: COCO, YOLO, YOLO-seg, Pascal VOC | ✅ `backend/app/export.py` | – |
| Effort logging and user study | ✅ session logging, `eval/analyze_sessions.py`, `eval/user_study.py` | pandas, SciPy |
| Evaluation: mAP/IoU, SAM interaction test, effort simulation, threshold selection, failure cases | ✅ `eval/*.py` | pycocotools (COCO mAP), NumPy, Matplotlib |
| Model work: fine-tuning YOLO11s on African Wildlife, choice of input size and threshold on the validation split | ✅ `eval/finetune.py`, training run, analysis | Ultralytics training loop |
| Model work: construction-safety detector (§5.5): class selection, splits, training, error analysis | ✅ `scripts/prepare_safety_dataset.py`, training run, analysis | Ultralytics training loop |
| Generalisation experiment: zero-shot → k labelled images on five domains; fine-tuning of three new-domain detectors | ✅ `eval/evaluate_few_shot.py`, `evaluate_open_vocab.py`, `make_generalization_figure.py`, `finetune_new_domains_colab.ipynb` | Ultralytics training loop (Colab GPU) |
| Pretrained models | – | YOLO11m/s (COCO), YOLOE-26s, MobileCLIP, MobileSAM, cited in §7 |

## 5. Evaluation

Everything in this section is reproduced by `bash scripts/run_eval.sh` (`eval/results/`). §5.1–5.5 study the two
case-study domains in depth (detector quality, SAM, effort and a user study); **§5.6 tests generalisation to new image
types and new classes on five domains.**

### 5.1 Detector quality (test split, 227 images, 375 objects)

*11m/11s COCO = YOLO11m/s pretrained on COCO; 11m + map = with the label map cow → buffalo; 11s tuned = our fine-tuned YOLO11s. P, R, F1 at conf 0.40; IoU = mean IoU of true positives; s/img on a 2-core CPU.*

| Model | mAP .5:.95 | mAP .5 | AP50 buf. | AP50 ele. | AP50 rhi. | AP50 zeb. | P | R | F1 | IoU | s/img |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 11m COCO | 0.392 | 0.451 | 0.000 | 0.820 | 0.000 | 0.984 | 0.745 | 0.616 | 0.674 | 0.917 | 0.42 |
| 11s COCO | 0.379 | 0.443 | 0.000 | 0.782 | 0.000 | 0.989 | 0.755 | 0.608 | 0.674 | 0.912 | 0.15 |
| 11m + map | 0.540 | 0.614 | 0.651 | 0.820 | 0.000 | 0.984 | 0.703 | 0.744 | 0.723 | 0.921 | 0.42 |
| **11s tuned** | 0.771 | 0.950 | 0.976 | 0.955 | 0.935 | 0.935 | 0.929 | 0.904 | 0.916 | 0.895 | 0.09 |

![detector AP](../eval/results/fig_detector_ap.png)

* The COCO-pretrained model is excellent on the two classes it knows (zebra AP50 ≈ 0.98, elephant ≈ 0.82) and
  scores **0 on buffalo and rhino**. The overall mAP@.5 is 0.451.
* The **label map** `cow → buffalo` (a configuration change, no training) raises buffalo AP50 to 0.65 and
  mAP@.5 to 0.614.
* **Fine-tuning** gives mAP@.5 = **0.950** and mAP@.5:.95 = **0.771**, with every class ≥ 0.93 AP50,
  at 0.09 s/image.
* At the app's operating threshold (conf 0.40), the fine-tuned model finds 90 % of all objects with
  93 % precision. Correct suggestions have a mean IoU of 0.89, i.e. they usually need no adjustment.

### 5.2 Interactive segmentation quality (MobileSAM, 375 test objects)

| Interaction | Mean IoU with GT box | Share with IoU ≥ 0.75 |
|---|---|---|
| Rough hand-drawn box (edges ±15 %), **no SAM** | 0.76 | 55 % |
| Same rough box → **SAM smart box** | **0.85** | **85 %** |
| **One** click at the object centre (smart click) | 0.75 (median 0.83) | 64 % |

![SAM](../eval/results/fig_sam.png)

Smart box turns a sloppy 2-second box into a tight one in most cases. A single click is enough for most rhinos,
buffaloes and elephants, while zebras are harder (§5.4).

### 5.3 Effort saved: manual vs AI-assisted

**(a) Simulation over the whole test split** (`eval/simulate_effort.py`). For every image we count the actions
needed to reach the ground truth: accept a correct suggestion (IoU ≥ 0.85), adjust a loose one, relabel a
wrong-class one, delete a false positive, and add a missed object with a SAM click (success probability
0.64 measured in §5.2, otherwise draw it by hand). Time constants: box drawing 7 s (fast, conservative) or
34.5 s (traditional) [Papadopoulos 2017], box verification 1.6 s [Papadopoulos 2016]; adjust 4 s, relabel 1.5 s,
delete 1.6 s and SAM click 2.6 s are our assumptions.

| | s/object vs 7 s manual (saved) | s/object vs 34.5 s manual (saved) | actions/object vs 3.00 (saved) | accepted / adjusted / relabelled / deleted FP / missed | errors left if the user only presses *accept all* |
|---|---|---|---|---|---|
| YOLO11m pretrained | 3.2 s (54 %) | 5.6 s (84 %) | 1.42 (53 %) | 196 / 35 / 52 / 27 / 92 | 171 (46 %) |
| YOLO11m + label map | 2.7 s (61 %) | 3.3 s (91 %) | 1.15 (62 %) | 240 / 39 / 76 / 42 / 20 | 138 (37 %) |
| **YOLO11s fine-tuned** | 2.8 s (60 %) | 3.6 s (89 %) | 1.09 (64 %) | 266 / 73 / 5 / 21 / 31 | 57 (15 %) |

![effort](../eval/results/fig_effort.png)

With the fine-tuned model, an object costs **2.8 s instead of 7 s (60 % less time) even against the
fastest manual baseline**, and 1.09 instead of 3 actions per object (64 % fewer actions). Against
the traditional 34.5 s protocol the saving is 89 %. Even the pretrained model with no training saves
54 %, mostly on the classes it knows.

**Why fine-tuning still matters even when the simulated times look similar:** the label-mapped pretrained model
saves about as much simulated time, because the cost model treats relabelling as cheap. But it needs **76 class
corrections** (every buffalo the user must notice and fix), cannot produce *rhino* at all, and leaves **138 errors**
if the user simply accepts everything. The fine-tuned model leaves **57**. Fewer, smaller corrections mean less
risk of label noise slipping into the dataset, which is the real cost of tired annotators.

**Choice of the suggestion threshold.** On the *validation* split (`eval/results/threshold_sweep_wildlife_yolo11s_val.md`)
F1 is flat between 0.35 and 0.55 (best 0.891 at 0.45). We use the lowest threshold within 0.01 of the best F1, **0.40**,
because a missed object is more expensive for annotation than an extra suggestion: a human easily overlooks a missing
box, while a wrong box is visible and deleted with one key. Also, running the fine-tuned model at its training resolution
(480 px) instead of 640 px raised test mAP@.5 from 0.933 to 0.950 and halved the latency. The app now picks every
model's native resolution automatically.

**(b) Measured with a real user in the app.** The author labelled 40 test images of the African Wildlife
dataset in LabelPilot, twice, in two separate sessions. Each session used a fresh project with the same 40 images.
The mode was switched every 5 images (Manual, AI-assisted, Manual, …), so that each animal class appears in both
modes. The app logged the time, edit actions and resulting objects for every image (`docs/USER_STUDY.md`;
analysis in `eval/analyze_sessions.py` and `eval/user_study.py`).

* **Session 1, learning the tool:** the first real use of the tool. Most AI suggestions were accepted without
  checking. (Only the aggregate results survived: that project was later deleted by accident.)
* **Session 2, practised, careful review:** the same 40 images, a few hours later. Every AI box was checked and
  corrected where needed. The full per-image log is in `eval/results/user_study/session2_sessions.csv`.

| | Session 1 Manual | Session 1 AI-assisted | Session 2 Manual | Session 2 AI-assisted |
|---|---|---|---|---|
| Image sessions / objects | 29 / 35 | 20 / 31 | 20 / 24 | 20 / 36 |
| Seconds per object (pooled) | 44.1 | **6.1** | 31.7 | **18.4** |
| Seconds per object (median per image) | 40.8 | 5.8 | 31.6 | 19.2 |
| Actions per object | 3.52 | 0.78 | 4.58 | 2.08 |
| AI boxes kept unchanged / adjusted | – | 31 / 0 | – | 11 / 18 |
| **Time saved by AI** | | **86 %** | | **42 %** |
| Mann-Whitney U (one-sided, s/object per image) | | U = 563, p < 0.001 | | U = 358, p < 0.001 |

![measured effort, both sessions](../eval/results/user_study/fig_user_study.png)

**Why the two sessions differ.** Manual labelling became faster with practice (44 → 32 s per object). This is a
learning effect, and it means session 1 overstates the saving. AI-assisted labelling became *slower* (6 → 18 s per
object), because in session 2 each suggestion was inspected and 18 of 29 AI boxes were adjusted. In session 1,
everything was accepted unchanged. **Session 2 is the realistic estimate for a careful annotator: AI assistance
saves about 42 % of the time and 55 % of the actions per object.** Session 1 shows the upper bound when the
annotator trusts the model. Including the review step that later fixed two missed objects (§5.3c), session 2
still saves 41 %. Both savings lie between the simulated values for the fast (60 %) and the traditional (89 %)
manual baselines (§5.3a). The block-by-block curve shows that the gap stays in every block, so it is not an
artefact of one block of easy images.

**(d) Measured on all five domains.** To check that the saving is not specific to wildlife, the author labelled
held-out images (validation/test splits) from each domain in the app, first in *Manual* mode, then in *AI-assisted*
mode with the model the app recommends for the project (the fine-tuned domain models of §5.5–5.6). This was done in
two rounds on two days; the second round (29 Nov) is the main result, the first round (28 Nov) is shown for
comparison. Logs: `eval/results/user_study/five_domains/round1|round2/` (`summarize.py`; a re-opened image counts once).

| Domain | Images manual / assisted | Objects manual / assisted | s / object manual | s / object assisted | **Time saved** | Round 1 |
|---|---|---|---|---|---|---|
| Medical pills | 1 / 4 | 18 / 65 | 10.8 | 0.27 | **97 %** | 90 % |
| Construction safety | 2 / 4 | 9 / 27 | 34.2 | 1.04 | **97 %** | 96 % |
| Document signatures | 3 / 3 | 3 / 3 | 31.0 | 4.0 | **87 %** | 79 % |
| Brain MRI tumours | 3 / 3 | 3 / 3 | 17.3 | 4.4 | **75 %** | 66 % |
| African wildlife | 4 / 4 | 4 / 7 | 27.8 | 14.6 | **48 %** | 31 % |
| **Pooled** | 13 / 18 | 37 / 105 | **20.5** | **1.65** | **92 %** | 86 % |

Both rounds show the same ranking: the saving is largest where the model is strong and images contain many similar
objects (pills, safety), and smallest for wildlife, where one assisted image with overlapping animals needed several
corrections and additions (81.5 s, 11 actions; without it 5.2 s per animal), consistent with the herd/occlusion
failure case (§5.4). In the brain MRI domain the model missed a small tumour in round 1, and in round 2 one assisted
box was corrected later when the image was re-opened. The second round is faster in both modes for the AI-assisted
workflow, which partly reflects practice. **Caveats:** a single annotator, very few images per domain, assisted
images always after manual ones (learning effect), and in the pills and safety domains all suggestions were accepted
unchanged within a few seconds, so part of the saving comes from a quick check rather than a thorough one
(automation bias, §5.3c). These numbers complement, not replace, the controlled 40-image study above.

**(c) Label quality of the exported dataset.** The session-2 export (40 images, 62 boxes, COCO) was compared
with the official ground truth:

| | Manual images | AI-assisted images |
|---|---|---|
| Ground-truth objects | 23 | 33 |
| Correctly labelled (right class, IoU ≥ 0.5) | 23 (100 %) | 33 (100 %) |
| Wrong class | 0 | 0 |
| Box tightness: mean IoU with the official box | 0.93 | 0.91 |
| Extra boxes (real background animals the ground truth omits) | 1 | 5 |

On the first pass, the AI-assisted images contained **two missed objects**: an elephant next to a person
(`2 (353).jpg`) and a partly hidden second rhino (`3 (90).jpg`). Manual images had none. Both were found in a
review step and added. This is a typical **automation-bias** effect: annotators check what the model proposed,
but not what it left out. Assisted boxes are about as tight as manual ones (0.91 vs 0.93 IoU). In three herd
images, the annotator labelled six background buffaloes that the official labels miss, so the ground truth is
less complete than the user's labels.

**Measurement limitations:** one annotator, who also built the tool; 40 images per session (56–66 objects);
the same images in both sessions, so session 2 partly benefits from knowing the images; in session 1, nine images
were finished twice (49 logged sessions for 40 images). A study with several independent annotators, randomised
image order and different images per mode would make the result more robust.

### 5.4 Failure cases

Images are in `eval/results/failures_*` (green = ground truth, red = prediction).

1. **Out-of-vocabulary classes (pretrained model).** Buffaloes are detected as *elephant* or *cow*, and rhinos as
   *elephant* or *bear*. That gives 52 wrong-class matches at conf 0.40. Fixed by the label map (partly)
   and by fine-tuning (fully).
2. **Herds and occlusion.** In dense groups (zebra herds, elephant families), overlapping animals are merged into one
   box or missed. This is the main source of the remaining false negatives of the fine-tuned model.
3. **Small and distant animals** at the image border or far away get low confidence and fall under the 0.40 threshold.
   The confidence slider trades this against false positives.
4. **SAM on striped / textured animals.** A single click on a zebra often segments only a group of stripes or the
   body without legs (mean click IoU 0.68 vs 0.86 for rhinos). One more positive click, or the box
   prompt (0.83), fixes it.
5. **SAM “part vs whole” ambiguity.** A click on a head or a tusk sometimes returns only that part. Negative clicks
   and the box prompt resolve it.
6. **Dataset label noise.** A few ground-truth boxes are loose or miss animals. Some “false positives” are actually
   correct, so the reported precision is a lower bound. In the user study, six real background buffaloes in three
   herd images (`1 (199).jpg`, `1 (376).jpg`, `1 (74).jpg`) are missing from the official labels.
7. **Person labelled as an animal.** In session 1, the fine-tuned model labelled a person standing next to a rhino
   as *rhino*. The training set has no "person" class and often shows rangers beside animals, so the model has no
   negative examples for people. The annotator deleted the box (`V`, click, `Del`).
8. **Objects the model misses are easy to overlook.** An elephant partly behind a stone wall next to a person and a
   rhino half hidden behind another rhino received no suggestion. In AI-assisted mode the annotator did not notice
   them on the first pass (§5.3c). The detector's misses are thus passed on to the dataset unless there is a review.
9. **Zero-shot prompts for unfamiliar or negated concepts (open-vocabulary model).** With only the word "pill" the
   model ranks pills well but scores them ≈ 0.03, so they stay invisible at a normal threshold (fixed by the adaptive
   zero-shot threshold and, above all, by one labelled image, §5.6). Text prompts with a negation, such as
   "no helmet", are understood poorly (AP50 0.09 for no_helmet and 0.01 for no_vest zero-shot), because the text encoder represents "helmet" in both;
   a descriptive prompt in the label map ("bare head") or visual examples work better.
10. **Visual prompts from one image can mislead.** For brain MRI tumours and wildlife the first labelled image strongly
   influences the result (mAP@.5 between 0.50 and 0.59, and between 0.51 and 0.66, for three random first images): one example covers only one size and
   brightness of tumour. Quality stabilises with more labelled images, and the in-app training step is the answer for
   such domains.
11. **Workflow error: saving without accepting.** In a first attempt, the user pressed *Done* without accepting the
   dashed suggestions, which saved 40 empty images; it happened again in the pills project. *Done* now warns when
   suggestions are pending (and offers to accept them all) and when an image has no annotations (see §6).

### 5.5 Case study 2: construction-site safety ("who is not wearing a helmet?")

To show that LabelPilot is not tied to wildlife, a second detector was fine-tuned for a real workplace-safety task:
labelling **workers, helmets and safety vests, including violations** (`no_helmet`, `no_vest`). The task is unusual
because the model has to recognise that something is **missing** (a bare head, no vest). The COCO-pretrained model
knows *person*, but has no class for helmets, vests or violations.

| Setting | Value |
|---|---|
| Data | Ultralytics Construction-PPE dataset (1,000 real photos), reduced to 5 classes: `person`, `helmet`, `no_helmet`, `vest`, `no_vest` (`scripts/prepare_safety_dataset.py`) |
| Splits | **700 train** / 100 validation / 200 test images (official val split used as test; images downscaled to ≤ 1,024 px) |
| Model | YOLO11s (COCO) → `weights/safety_yolo11s.pt`, 15 epochs, 512 px, batch 8, cosine LR, 2-core CPU ≈ 1.7 h |
| Validation (best epoch) | mAP@.5 = 0.78, mAP@.5:.95 = 0.60 |

**Test split (200 images, 1,424 objects, never used for training or model selection):**

| Model | mAP@.5:.95 | mAP@.5 | AP50 person | AP50 helmet | AP50 no helmet | AP50 vest | AP50 no vest | P @0.40 | R @0.40 | s/img |
|---|---|---|---|---|---|---|---|---|---|---|
| COCO 11m | 0.166 | 0.194 | 0.97 | 0.00 | 0.00 | 0.00 | 0.00 | 0.98 | 0.30 | 0.43 |
| **Ours (11s)** | 0.583 | 0.781 | 0.94 | 0.81 | 0.59 | 0.90 | 0.67 | 0.94 | 0.78 | 0.10 |

![safety AP](../eval/results/safety/fig_safety_ap.png)

Fine-tuning raises mAP@.5 from **0.19 to 0.78**. The COCO model can only find people
(AP 0.97); helmets, vests and violations are learned entirely from the 700 training images. *Person* (0.94),
*vest* (0.90) and *helmet* (0.81) are detected reliably. The violation classes are harder: *no_vest* 0.67 and
*no_helmet* 0.59. At the app's threshold (0.40), 94 % of suggestions are correct and
78 % of all objects are found. On the validation split, F1 is flat between conf 0.25 and 0.55
(0.85–0.86, `threshold_sweep_safety_yolo11s_val.md`), so the app default 0.40 is kept. For safety audits,
lowering the slider to 0.25 trades a little precision for recall.

![safety in the app](screenshots/safety_annotator.png)

*In LabelPilot: two workers with helmet and vest; the worker in the middle is flagged `no_helmet` and `no_vest`
(dashed = suggestions, 0.1 s on CPU).*

**Effort (simulation, same model as §5.3a):** with the fine-tuned model an object costs 3.3 s
instead of 7 s (−53 %), or 5.3 s instead of 34.5 s
(−84 %), and actions drop from 3.0 to 0.97 per object.

**Does more data help? (helmet specialist, Google Colab GPU, `eval/finetune_helmet_colab.ipynb`)**
To test whether more training images improve the violation class, two helmet-only models (`helmet`, `no_helmet`;
YOLO11s, 40 epochs, 640 px) were trained and compared with the 5-class model on the **same 200 test photos**:

| Model | Training images | AP50 helmet | AP50 no_helmet | AP50-95 helmet | AP50-95 no_helmet | mean AP50 |
|---|---|---|---|---|---|---|
| S5: 5-class model (above), 512 px | 700 | 0.818 | 0.614 | 0.628 | 0.384 | 0.716 |
| **H0: helmet specialist**, 640 px | 700 | **0.881** | **0.712** | **0.708** | **0.428** | **0.796** |
| H1: helmet specialist + extra data, 640 px | 700 + 3,000 | 0.863 | 0.671 | 0.669 | 0.416 | 0.767 |

*(Ultralytics validator on the test split; extra images: Hugging Face `keremberke/hard-hat-detection`,
classes hardhat → helmet, no-hardhat → no_helmet.)*

Specialising on two classes at a higher input resolution (S5 → H0) improves the violation class markedly
(no_helmet AP50 0.61 → 0.71). **Adding 3,000 extra public images (H0 → H1) did not help; it lowered every metric
slightly.** The extra images come from a different distribution (mostly close-up heads, a different labelling
convention) and outnumber the 700 construction-site photos about 4 : 1, so training is pulled away from the
target domain. For annotation assistance, **in-domain data matters more than quantity**. A better use of extra data
would be to cap or weight it, or to label a few hundred more in-domain photos with LabelPilot itself.

**Failure cases.** Most misses are **tiny, distant workers in wide shots** (warehouses, halls, a stadium; see
`eval/results/safety/failures_safety_yolo11s/`). At 512 px input, a helmet there is only a few pixels wide, and
helmet versus bare head becomes guesswork. Training and inference at 1,024 px, which is practical on a GPU, is the
obvious next step. A second source of errors is *no_helmet* on people who wear caps or hoods. Here the label itself is
ambiguous, and the model often reports *helmet* or nothing.

![safety failure cases](../eval/results/safety/fig_safety_failures.jpg)

*Hardest test images (green = ground truth, red = model): many small workers far from the camera.*

### 5.6 Generalisation: new image types and new classes

The tool must help for *any* domain, so the AI assistance was tested on three domains that none of the system's
models was trained for (none of these classes exists in COCO) and on the two case-study domains, using only the
general-purpose path, not the case-study models (`eval/evaluate_few_shot.py`, the app's own code in `backend/app/ai.py`):

* **0 labelled images:** the open-vocabulary model only receives the label names (zero-shot).
* **1 / 5 / 10 labelled images:** the boxes of k images from the *training* split are used as visual prompts, exactly
  what the app does with images the user marked *done*. Three random draws of the k images per setting.

All numbers are measured on held-out images that were never used as examples (validation split for the three new
domains, random 60-image subsets of the test splits for wildlife and safety).

*Cells: mAP@.5 / F1 at the app's threshold (adaptive threshold for names only, 0.20 with examples). Mean of three draws.*

| Domain (classes) | Eval images / objects | names only (0) | 1 labelled | 5 labelled | 10 labelled |
|---|---|---|---|---|---|
| medical pills (pill) | 23 / 399 | 0.64 / 0.23 | 0.93 / 0.86 | 0.93 / 0.86 | 0.93 / 0.86 |
| document signatures (signature) | 35 / 35 | 0.38 / 0.42 | 0.59 / 0.56 | 0.71 / 0.52 | 0.73 / 0.65 |
| brain MRI tumours (tumor) | 60 / 61 | 0.25 / 0.32 | 0.54 / 0.46 | 0.64 / 0.54 | 0.62 / 0.46 |
| african wildlife (buffalo, elephant, rhino, zebra) | 60 / 95 | 0.53 / 0.58 | 0.57 / 0.60 | 0.60 / 0.65 | 0.65 / 0.69 |
| construction safety (person, helmet, no_helmet, vest, no_vest) | 60 / 369 | 0.50 / 0.74 | 0.52 / 0.76 | 0.67 / 0.78 | 0.64 / 0.76 |

![generalisation](../eval/results/generalization/fig_generalization.png)

| Zero-shot (label name only) | After one labelled image |
|---|---|
| ![zero-shot](screenshots/pills_zero_shot.png) | ![learned](screenshots/pills_learned.png) |

*A new project with the label `pill`. Left: zero-shot, four weak suggestions. Right: after the user labelled one
image, 18 suggestions on the next image, most of them correct (0.3 s on CPU).*

**Findings.**

* **The AI helps from the first image in every domain, and adapts quickly.** On medical pills, mAP@.5 rises from
  0.64 to **0.93 after a single labelled image** (F1 0.23 → 0.86). Document signatures go from 0.38 to 0.73 and brain
  MRI tumours from 0.25 to 0.64 within 5–10 images, without any training.
* **Zero-shot quality depends on how familiar the concept is.** Everyday concepts work from the label name alone
  (person AP50 0.97, helmet 0.74 in the safety set), specialised ones barely (tumour 0.25). This is why the second
  stage, learning from the user's own boxes, is essential for a general-purpose tool.
* **Few-shot gains flatten after about five images.** Visual prompts summarise the examples in one embedding per class,
  so more examples add little beyond 5–10 images. From there on the third stage, training a project model, takes over.
* **Stage 3, training, closes the gap.** For the three new domains a YOLO11s detector was fine-tuned on all training
  images on a Colab GPU (`eval/finetune_new_domains_colab.ipynb`; 15 % of the training images held out for model
  selection, tested on the *same* held-out images as above):

  | Domain | Training images | Test images / objects | mAP@.5 | mAP@.5:.95 | Precision | Recall |
  |---|---|---|---|---|---|---|
  | Medical pills (products) | 78 | 23 / 399 | **0.996** | 0.782 | 0.977 | 0.990 |
  | Document signatures (documents) | 122 | 35 / 35 | **1.000** | 0.941 | 0.998 | 1.000 |
  | Brain MRI tumours (medical images) | 845 | 121 / 123 | **0.992** | 0.738 | 0.964 | 0.976 |

  With the case studies (wildlife 0.95, safety 0.78; §5.1, §5.5) every domain thus follows the same path:
  label name only → a few labelled images (0.62–0.93) → a dedicated model (0.78–1.00). The signature and pill test
  sets are small (35 and 23 images), so their near-perfect scores have wide uncertainty; the pill result rests on
  399 objects. These models are placed in `weights/` and are then recommended automatically for any project whose
  labels they cover.
* **Design decisions confirmed by this experiment:** blending text and visual prompts (§4.2), the adaptive zero-shot
  threshold (pills F1 at a fixed threshold: 0.00, adaptive: 0.23), YOLOE-26s instead of YOLOE-11s, and the
  recommendation rule "closed-set model only if it covers all classes, otherwise open vocabulary".

**Limitations of this experiment:** small evaluation sets for signatures (35 images) and pills (23 images, but
399 objects), random subsets for the larger domains, simulated "labelled images" taken from the ground truth instead
of a user's own boxes, and training on the full training splits
measured offline on a GPU rather than through the in-app (CPU) training job.

## 6. Limitations

* **CPU latency:** SAM encoding takes ~1.5 s for the first click on an image, and detection takes 0.15–0.4 s. A GPU
  (`DEVICE=cuda:0`) makes both near-instant. The embedding could also be precomputed in the background for the next
  image.
* **Single-user, single-process** design: SQLite, no authentication, and a global model lock. It is fine for a lab or
  a student team, but would need Postgres, auth and a job queue for multi-user use.
* **In-app training is CPU-bound:** a run takes roughly 15–45 min on a laptop CPU. It runs in the background
  (one job per project, not persisted across restarts); a GPU (`DEVICE=cuda:0`) makes it minutes.
* **Zero-shot quality depends on the domain:** text prompts help immediately for everyday concepts (people, helmets,
  animals) but little for specialised ones (tumours, signatures) until the user labels a few images (§5.6).
* **Effort evidence:** the simulation depends on assumed time constants, and the measured study has a single
  annotator (the author) and 40 images per session. It should be repeated with several independent annotators and
  randomised image order.
* **Automation bias and UI safeguards:** the study showed that objects the model misses are easily overlooked
  (§5.3c), and that pressing *Done* with un-accepted suggestions saved an empty image. *Done* now warns when
  suggestions are still pending (and offers to accept them) and when an image would be saved without annotations.
  Still open: highlighting image regions with low model confidence and a final "check for missed objects" step.
* Boxes and polygons only: no keypoints, masks as RLE, video or 3D. No import of existing annotations yet.
* The in-depth evaluation (including the user study) uses the African Wildlife domain; generalisation is measured with
  model metrics on five domains (§5.6), not with a user study on each. The construction-safety model
  (§5.5) is evaluated with model metrics and a simulation only. It was trained on a CPU at 512 px, which limits
  small, distant workers.
* **Licensing:** Ultralytics YOLO is AGPL-3.0, so the whole project is AGPL-3.0. Closed-source use would need an
  Ultralytics enterprise licence or a differently licensed detector.

## 7. References

**Models**
* Jocher, G., & Qiu, J. (2024). *Ultralytics YOLO11* (v11). https://github.com/ultralytics/ultralytics – AGPL-3.0.
* Wang, A., Liu, L., Chen, H., Lin, Z., Han, J., & Ding, G. (2025). *YOLOE: Real-Time Seeing Anything.*
  arXiv:2503.07465 (YOLOE-26 weights via Ultralytics, AGPL-3.0).
* Vasu, P. K. A., Pouransari, H., Faghri, F., Vemulapalli, R., & Tuzel, O. (2024). *MobileCLIP: Fast Image-Text Models
  through Multi-Modal Reinforced Training.* CVPR 2024 (text encoder of YOLOE).
* Zhang, C., Han, D., Qiao, Y., Kim, J. U., Bae, S.-H., Lee, S., & Hong, C. S. (2023). *Faster Segment Anything:
  Towards Lightweight SAM for Mobile Applications* (MobileSAM). arXiv:2306.14289. https://github.com/ChaoningZhang/MobileSAM
* Kirillov, A., Mintun, E., Ravi, N., et al. (2023). *Segment Anything.* ICCV 2023. arXiv:2304.02643.

**Datasets**
* Ultralytics. *African Wildlife Dataset.* https://docs.ultralytics.com/datasets/detect/african-wildlife/ – AGPL-3.0.
* Ultralytics. *Construction-PPE Dataset.* https://docs.ultralytics.com/datasets/detect/construction-ppe/ – AGPL-3.0.
* Ultralytics. *Medical Pills*, *Signature* and *Brain Tumor* datasets. https://docs.ultralytics.com/datasets/detect/ – AGPL-3.0
  (generalisation experiment, §5.6).
* Kerem Berke. *hard-hat-detection* (Hugging Face dataset, derived from Roboflow Universe). https://huggingface.co/datasets/keremberke/hard-hat-detection – licence see dataset page.
* Lin, T.-Y., Maire, M., Belongie, S., et al. (2014). *Microsoft COCO: Common Objects in Context.* ECCV 2014
  (pretraining data of YOLO11).

**Annotation-cost literature**
* Papadopoulos, D. P., Uijlings, J. R. R., Keller, F., & Ferrari, V. (2017). *Extreme clicking for efficient object
  annotation.* ICCV 2017.
* Papadopoulos, D. P., Uijlings, J. R. R., Keller, F., & Ferrari, V. (2016). *We don't need no bounding-boxes:
  Training object class detectors using only human verification.* CVPR 2016.
* Su, H., Deng, J., & Fei-Fei, L. (2012). *Crowdsourcing annotations for visual object detection.* AAAI Workshops.

**Libraries**
* FastAPI (Ramírez), Uvicorn, Pydantic, SQLite, Pillow, OpenCV (Bradski 2000), NumPy (Harris et al. 2020), PyTorch
  (Paszke et al. 2019), pycocotools (COCO API), pandas, SciPy (Virtanen et al. 2020), Matplotlib (Hunter 2007).

No existing annotation tool (CVAT, Label Studio, LabelImg, …) was forked or wrapped. The editor, backend and
exporters are original code.
