# Model evaluation

The `RT-DETRv2 with ResNet18` for this project was trained on 2 Nvidia L4 GPUs for 1 day on a total batchsize of 32 for 10 epochs. We used pretrained weights on COCO for initialisation. The performance on the validation set is as follows:

| -              | Metrics |
|----------------|---------|
| mAP@[0.5:0.95] | 0.209   |
| mAP@0.5        | 0.382   |
| mAP@0.75       | 0.195   |

The numbers are not the best. But lets look at the rest of the model.

---
![AP per class](assets/ap_per_class.png)

This AP per class reveals the same long tailed behavious as could be seen in the [object class distribution](data_analysis.md).

---
![AP per scale](assets/ap_per_scale.png)

AP for each class size shows that model performs well on large and medium sized objects but struggles with small objects.

---
- IoU: 0.5 ![PR@0.5](assets/pr_50.png)

The Precison-Recall curve at shows that the model has very bad recall across significant number of classes. This means the model has very poor object recognition capability.

- IoU: 0.95 ![PR@0.95](assets/pr_95.png)

Making the decisions stricter shows the same result. 

Inference: The model is very underconfident.Confidence scores are either low for object recognised or poorly localised.

---

- Yellow bbox: Predicted
- Green bbox: Ground truth
- Red bbox: False positive
- White bbox: False negetive

![Night](assets/night.png)

This sample case shows that the model detects a single object correctly during the night.

![Rainy](assets/rainy.png)

The model struggles with occluded objects in a fairly clear scene.

![Missed](assets/missed.png)
![Missed_pred](assets/missed_pred.png)

The person in the front is missed by the model and the small false possitives on left are predicted as traffic signs.

![Crowed scene](assets/fp_crowd.png)

In a crowded scene, the model gives a log of predictions but the labels are incorrect causing a lot of false positives. 

## Conclusion

<!-- The model is underperforming, particularly on small, occluded, and rare-class objects. While it handles medium and large objects moderately well, its overall object recognition and confidence are weak, especially in challenging or crowded scenarios. -->

The RT-DETRv2 model with ResNet18 was trained for 10 epochs on COCO-pretrained weights. On the validation set, it got mAP@[0.5:0.95] of 0.209, doing okay on medium and large objects but badly on small ones. Class-wise performance shows it struggles with rare classes. Precision-recall curves show low recall and low confidence, meaning it often misses objects or predicts wrong. In sample images, it can detect single objects at night, but misses occluded objects in normal scenes and makes lots of false positives in crowded scenes. Overall, the model is underperforming and not very reliable for hard cases.

---
## Suggested improvements

- Scaling the model size may help. Using ResNet34/50 or pretrained DINO as backbone may help.
- Identifying optimimal parameters for the model by observing the loss landscape behavious. This should tell us how well the model optimizes. 
- DETRs are notorious for slow convergence. Training longer may help as well.
- For long tailed classes, **stratified sampling** on the batch can be done, ensuring all classes present in single batch. 
- Curriculam learning can also help given the variety of samples in the set.