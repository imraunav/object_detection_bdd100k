# Model Selection (BDD100K)

### 1. Objective
The goal of this analysis is to evaluate potential object detection models for the BDD100K dataset.  
Considering dataset challenges such as **small object sizes**, **long-tailed class distribution**, **occlusions**, and **domain diversity** (weather, time of day, scene type).

---

### 2. Candidate Models
We evaluated the following models:

| Model | Type | Pretrained | Notes |
|-------|------|------------|-------|
| Faster R-CNN | Two-stage | COCO | Strong small-object detection, slower inference |
| YOLOv8 | Single-stage, anchor-free | COCO | Fast inference, may struggle with crowded scenes and tail classes |
| DETR | Transformer-based | COCO | Handles occlusions well, needs large batches and longer training |

---

### 3. Comparison Criteria
Models are compared based on:

- **Accuracy**: Mean Average Precision (mAP) across classes  
- **Small object performance**: AP on objects < 32x32 px  
- **Occlusion handling**: Robustness to partially visible objects  
- **Tail-class performance**: Detection accuracy for rare classes  
- **Speed**: FPS and inference latency  
- **Training requirements**: Memory, batch size, convergence speed  

---

### 4. Observations

#### 4.1 Accuracy & Class Performance
- Two-stage models (Faster R-CNN, Mask R-CNN) perform better on **small and tail-class objects**.  
- Transformer-based models (DETR) handle occlusion well but **require longer training** and large batches.  
- Single-stage models (YOLOv8) achieve **fast inference** but underperform on rare classes and crowded scenes.  

#### 4.2 Small Object Detection
- Faster R-CNN with FPN or Swin backbone detects small objects better than YOLO.  
- DETR improves with **multi-scale training** and **augmentation**.

#### 4.3 Occlusion & Crowded Scenes
- DETR handle overlapping objects better.  
- YOLOv8 may produce duplicate detections due to NMS limitations in crowded scenes.  

#### 4.4 Domain Adaptability
- All models pretrained on COCO perform poorly on rare weather/time/scene conditions without fine-tuning.  
- Models with strong feature extractors (Swin Transformer) generalize slightly better.

#### 4.5 Training & Inference Trade-offs

| Model | Training Complexity | Inference Speed | Notes |
|-------|------------------|----------------|-------|
| Faster R-CNN | Medium | Medium (~10 FPS) | Good baseline |
| YOLOv8 | Low | High (~50+ FPS) | Real-time applications |
| DETR | High | Low (~5 FPS) | Requires large batch, slow convergence |

---

### 5. Performance metrics

- [Yolov8n](https://github.com/WangYangfan/yolov8) trained on BDD100k for 10 epochs with 32 batch size is reported to achieve `mAP@50=0.201` and `mAP@[0.5:0.95] = 0.0992` on the validation set. 
- [BDD100K Model Zoo](https://github.com/SysCV/bdd100k-models/tree/main/det) reveals that the best performance on validation set has been achieved by *ConvNext-S backbone* in a *Cascade R-CNN*.

- [RT-DETR](https://arxiv.org/pdf/2304.08069) a recent varient of **DETR** shows to have beat Yolov8 for both detection performance and latency. Thus this is a strong contender as well.

### 6. Recommendations

1. **Primary choice**: **Faster R-CNN with FPN or Swin backbone**  
   - Handles small objects, occlusion, and tail classes well.  
   - Can be fine-tuned for rare weather/time conditions.  

2. **Secondary choice**: **DETR**  
   - Ideal for research on occlusion-heavy scenarios.  
   - Requires longer training and more GPU resources.  

3. **If speed is critical**: **YOLOv8 or CenterNet**  
   - Suitable for real-time detection of common classes.  
   - May underperform on small or rare objects without augmentations.  


### 6. Conclusion
The **model choice depends on the trade-off between accuracy and speed**:  

- **Research / challenging detection tasks**: Faster R-CNN / Cascade R-CNN with ConvNext backbone. 
- **Real-time deployment**: YOLOv8  
- **Occlusion-heavy scenarios**: Transformer-based models like DETR can complement two-stage detectors  

### 7. Choice
For this activity I choose to train and evaluate an RT-DETR, specifically [RT-DETRv2](https://arxiv.org/pdf/2407.17140). Though this is an odd choise, this is more out of curiosity since no reporting of the performance of RT-DETR on BDD100K has been reported to the best of my knowledge as of writing this.