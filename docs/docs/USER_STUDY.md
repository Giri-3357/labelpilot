# Measuring real effort (manual vs AI-assisted)

The simulation in `eval/simulate_effort.py` gives an estimate. The report should also contain
**measured** times from people using the app. The app records them automatically.

## Protocol (about 30–40 minutes per person)

1. `python scripts/seed_demo_project.py --images data/datasets/african-wildlife/images/test --n 40 --name "Study P1"`
   creates a project with 40 test images spread across the 4 classes.
2. Warm-up: annotate 3 images in each mode (discard them, or use a separate project) so the person knows the shortcuts.
3. Images 1–20: toolbar set to **Manual**. Draw every animal with `B` (box) and pick the class.
4. Images 21–40: set to **AI-assisted** with `wildlife_yolo11s.pt`. Accept, correct and complete the suggestions.
   *(For a second participant, swap the halves so that image difficulty and learning effects even out.)*
5. Press **Done & next** (or `Enter`) after each image. This stores the time, actions and object count.
6. Quality check: export both halves as COCO, then compare them with the ground-truth labels of the dataset
   if you want to show that assisted labels are at least as accurate.

## Analysis

```bash
python eval/analyze_sessions.py --db data/labelpilot.db --out eval/results
# or from the CSV downloaded on the project page
python eval/analyze_sessions.py --csv sessions_project3.csv
```

This prints seconds and actions per object for each mode, the time saved, and a one-sided Mann-Whitney U test.
It also writes `eval/results/sessions_boxplot.png`. Put the table and the plot in report section 5.2.
