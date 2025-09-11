# Object Detection on BDD100K. 
Under construction

Road Map
+ [x] Download Dataset 
+ [x] Start analysis
+ [x] Select model based on analysis
+ [x] Write training loop, (get pretrained weights if found)
+ [x] Evaluate
+ [ ] Report model performance

---
## Model selection

- Detection on [Yolov8n](https://github.com/WangYangfan/yolov8) for 10 epochs with 32 batch size is reported to achieve `mAP@50=0.201` and `mAP@[0.5:0.95] = 0.0992` on the validation set. 
- 


---
> [!CAUTION]
> **Disclaimer**
> - This project is provided *as is* without any warranties or gurantees.
> - Also there is a bug in computing the metrics table using `TorchMetrics`. 
> The Ground Truth Validation json loading gives incorrect result. Saving the targets from the dataloader during inference call seems to be a workaround for now. 
> Will debug later.
> The y-coorinates are scaled for some reason by `0.55` after the `image_processor.post_process_detection()`. Is handled by `pipelines.sample` for the dashboard. Rest of the calculations work without problems since they are computed at the same scale space (both the target coordignates and the prediction coordinates go through the same pipeline). 