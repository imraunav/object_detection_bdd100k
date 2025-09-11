# Data analysis (BDD100K)

The training data contains 
- Image sample: 69,863
- Total objects: 1,286,871
- Occluded objects: 608,729
- Truncated objects: 89,188

And the validation data contains
- Image sample: 10,000
- Total objects: 185,526
- Occluded objects: 87,658
- Truncated objects: 12,679

Looking at these numbers, it reveals about 50% of the objects are occluded. This will make the task for the detector very difficult. Truncated objects are not as significant though.

---

The class wise object occurance reveals a long tailed distribution
![Class dist](assets/class_dist.png)

> So training the detector to detect objects at the tail end will be hard (like bike, rider, motor, train). 
> Car is the dominant class.

---

The object per image distribution shows each image is moderately dense in object annotation
![Object presence](assets/object_per_imag_dist.png)

---

Look at the object size, it reveals that the objects annotated are mostly small in size. 
![BBox size](assets/bbox_size_dist.png)

This will challenge detectors that struggle with small objects.
But this could also indicate bad annotations which would be difficult to remove.

A quick visual inspection reveals these are quite rare and can be modeled as minor noise in the input signal during training. Training on a large enough batch should reduce the weights from such outlier.
One such bad annotation can be observed here. (Notice the false class annotation on the road.)
![Bad annote](assets/bad_anote.png)

--- 

Positioning of the objects show a nice gaussian like spread, meaning most objects are in the center of the image and spread is mostly horizontally. Given most objects are supposed to be on road, this holds true.
![Positions](assets/position_dist.png)

---

Given that BDD100K annotations also present us with image and class attributed, we use those to understand the domain of the input signals.
We see that `Weather`, `Time of day` and `Scene` again reveals a long tailed distribution. 

![Weather](assets/weather_dist.png)
![Time of day](assets/time_dist.png)
![Scene](assets/scene_dist.png)

This means, our model should have a tough time on rare domains like `dawn/dusk`, `foggy`, `gas station`, `tunnel`, etc. We shall see.

--- 

Also a crowded scene looks like this with more than 80 objects in the scene

![Crowd](assets/crowded.png)