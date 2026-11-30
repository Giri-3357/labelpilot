# Annotated datasets (submission item 4)

All exports were made with LabelPilot's **Export ZIP → COCO JSON** and contain `images/` + `annotations/instances.json`.

| File | Domain | Labels | Images | Objects | Notes |
|---|---|---|---|---|---|
| `Wildlife_study_3_coco.zip` | animals | buffalo, elephant, rhino, zebra | 40 | 62 | user study (report §5.3b/c); verified against the official ground truth: 56/56 objects correct |
| `Pharmacy_pills_coco.zip` | products / medical | pill | 5 | 83 | five-domain session, round 2 (report §5.3d) |
| `Documents_coco.zip` | documents | signature | 6 | 6 | five-domain session, round 2 |
| `Brain_MRI_coco.zip` | medical images | tumor | 6 | 6 | five-domain session, round 2 |
| `Wildlife_coco.zip` | animals | buffalo, elephant, rhino, zebra | 8 | 11 | five-domain session, round 2 |
| `Construction_safety_coco.zip` | real-world scenes | person, helmet, no_helmet, vest, no_vest | 6 | 36 | five-domain session, round 2 |

Images come from the held-out (validation / test) splits of the Ultralytics African Wildlife, Medical Pills,
Signature, Brain Tumor and Construction-PPE datasets (AGPL-3.0). Labelling logs: `eval/results/user_study/`. Image and object counts are taken from the labelling logs (sessions marked done).
