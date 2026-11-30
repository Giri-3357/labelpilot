Results of `eval/finetune_new_domains_colab.ipynb` (Google Colab, Tesla T4, Ultralytics 8.4.220, YOLO11s, 640 px,
batch 16, patience 30). Test split = the official val split of each dataset (same images as the generalisation
experiment in `../generalization/`); 15 % of the training images (seed 0) were held out for model selection.
Weights: `weights/pills_yolo11s.pt`, `weights/signature_yolo11s.pt`, `weights/tumor_yolo11s.pt`.
