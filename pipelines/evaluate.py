from typing import Mapping

import torch
from accelerate import Accelerator
from torch.utils.data import DataLoader
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from tqdm.auto import tqdm
from transformers import AutoImageProcessor

from utils.common import nested_to_cpu
from utils.detection import convert_bbox_yolo_to_pascal, padded_square_size


def evaluation_loop(
    model: torch.nn.Module,
    image_processor: AutoImageProcessor,
    accelerator: Accelerator,
    dataloader: DataLoader,
    id2label: Mapping[int, str],
) -> dict:
    """
    Run evaluation on an object detection model using a dataloader and return
    mAP/mAR metrics.

    This function performs inference over the given dataloader, post-processes
    predictions into Pascal VOC (xyxy) format, converts ground truth boxes
    into the same format, and computes standard object detection metrics
    (mean average precision and mean average recall) using
    `torchmetrics.detection.MeanAveragePrecision`.

    Args:
        model (torch.nn.Module):
            The object detection model to evaluate.
        image_processor (AutoImageProcessor):
            Processor used to post-process model outputs and convert bounding
            boxes into the required format.
        accelerator (Accelerator):
            Hugging Face Accelerate utility for distributed evaluation.
        dataloader (DataLoader):
            Dataloader providing batches of images and ground truth labels.
        id2label (Mapping[int, str]):
            Mapping from class indices to human-readable class names.

    Returns:
        dict:
            Dictionary of evaluation metrics including:

            - `"map"`: Mean Average Precision across IoU thresholds.
            - `"map_50"`: mAP at IoU=0.5.
            - `"map_75"`: mAP at IoU=0.75.
            - `"mar_100"`: Mean Average Recall with 100 detections.
            - `"map_<class_name>"`: Per-class mAP.
            - `"mar_100_<class_name>"`: Per-class mAR.

            All values are rounded to 4 decimal places.
    """
    model.eval()
    metric = MeanAveragePrecision(box_format="xyxy", class_metrics=True)

    for step, batch in enumerate(
        tqdm(dataloader, disable=not accelerator.is_local_main_process, ncols=50)
    ):
        with torch.no_grad():
            outputs = model(**batch)

        # For metric computation we need to collect ground truth and predicted boxes in the same format

        # 1. Collect predicted boxes, classes, scores
        # image_processor convert boxes from YOLO format to Pascal VOC format
        # ([x_min, y_min, x_max, y_max] in absolute coordinates)
        # Boxes are normalized w.r.t. the padded square, so rescale with (L, L)
        image_size = padded_square_size(
            torch.stack([example["orig_size"] for example in batch["labels"]], dim=0)
        )

        predictions = image_processor.post_process_object_detection(  # type: ignore
            outputs, threshold=0.0, target_sizes=image_size
        )
        # predictions = nested_to_cpu(predictions)

        # 2. Collect ground truth boxes in the same format for metric computation
        # Do the same, convert YOLO boxes to Pascal VOC format
        target = []
        for label in batch["labels"]:
            # label = nested_to_cpu(label)
            boxes = convert_bbox_yolo_to_pascal(
                label["boxes"], padded_square_size(label["orig_size"])
            )  # type: ignore
            labels = label["class_labels"]  # type: ignore
            target.append({"boxes": boxes, "labels": labels})

        metric.update(predictions, target)  # type: ignore

    metrics = metric.compute()

    # Replace list of per class metrics with separate metric for each class
    classes = metrics.pop("classes")
    map_per_class = metrics.pop("map_per_class")
    mar_100_per_class = metrics.pop("mar_100_per_class")
    for class_id, class_map, class_mar in zip(
        classes, map_per_class, mar_100_per_class
    ):
        class_name = id2label[class_id.item()]
        metrics[f"map_{class_name}"] = class_map
        metrics[f"mar_100_{class_name}"] = class_mar

    # Convert metrics to float
    metrics = {k: round(v.item(), 4) for k, v in metrics.items()}

    return metrics
