# Object Detection on BDD100K

This repository contains an implementation of object detection on the [BDD100K dataset](https://bdd-data.berkeley.edu/).  
It includes data analysis, model training, evaluation, and a dashboard for visualization.

---

## Roadmap

- [x] Download Dataset  
- [x] Start Analysis  
- [x] Select Model Based on Analysis  
- [x] Implement Training Loop (using pretrained weights if available)  
- [x] Evaluate Model  
- [x] Report Model Performance  

---

## Getting Started

### Prerequisites
- [Git LFS](https://git-lfs.com/) must be installed.

### Setup

Clone the repository:
```bash
git clone https://github.com/imraunav/object_detection_bdd100k.git
cd object_detection_bdd100k
```

Create and activate conda environment
```bash
conda create -n bdd python=3.10 -y
conda activate bdd
```

Install the required libraries
```bash
pip install -r requirements.txt
```
---
## Training
The training script is located at `models/rtdetr/train.py`

Run training
```bash
accelerate launch -m models.rtdetr.train \
    --model_name_or_path "PekingU/rtdetr_v2_r18vd" \
    --dataset_root </path/to/assignment_bdd_data/> \
    --output_dir "rt_detr_v2_r18_ckpt" \
    --num_train_epochs 10 \
    --image_square_size 640 \
    --per_device_train_batch_size 8 \
    --gradient_accumulation_steps 2 \
    --per_device_eval_batch_size 8 \
    --checkpointing_steps epoch \
    --learning_rate 5e-5 \
    --lr_scheduler_type "cosine" \
    --num_warmup_steps 1000 \
    --ignore_mismatched_sizes \
    --cache_dir tmp \
    --seed 1235 \
    --with_tracking
```
## Inference & Evaluation
### Run Inference

Generate predictions on the validation set and save results as JSON:
```bash
accelerate launch -m models.rtdetr.infer \
    --model_name_or_path rt_detr_ckpt/rtdetr_v2_r18vd \
    --dataset_root </path/to/assignment_bdd_data/> \
    --image_square_size 640 \
    --output_dir infer_jsons/
```

## Evaluate Predictions

Evaluate and compute metrics:
```bash
python -m models.rtdetr.eval_json \
    --preds_json_path infer_jsons/predictions.json \
    --target_json_path infer_jsons/targets.json
```
---
## Dashboard
### Build Docker Image
```bash
docker build -t dashboard_env .
```

### Run dashboard
```bash
docker run -p 8501:8501 -v ./:/app -v </path/to/assignment_data_bdd/>:/data dashboard_env
```
---
## Reports

- [Data analysis](reports/data_analysis.md)
- [Model selection](reports/model_selection.md)
- [Model performance](reports/model_evaluation.md)

---
> [!CAUTION]
> **Disclaimer**
> - This project is provided *as is* without any warranties or gurantees.
> - Box coordinates were previously rescaled with the original `(h, w)` after `post_process_object_detection()`, while the model and processed targets are normalized to the *padded square* canvas. This squashed all y-coordinates by `720/1280 = 0.5625` and made predictions inconsistent with the ground-truth JSON. This is fixed (boxes are now rescaled with `(max(h, w), max(h, w))`, see `utils.detection.padded_square_size`); metrics/dashboard artifacts produced before the fix (notably `map_small/medium/large`) should be regenerated.
