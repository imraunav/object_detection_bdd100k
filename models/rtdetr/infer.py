"""
Inferencing from RT-DETRv2 for object detection

Author:
    Raunav
Date:
    07-Sept-2025
"""

import json
import logging
import os
from argparse import ArgumentParser
from functools import partial

import albumentations as A
import datasets
import torch
import transformers
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import gather_object
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoConfig, AutoImageProcessor, AutoModelForObjectDetection

from dataset.bdd100k import BDD100KDatasetConfig, bdd100k_dataset, bdd100k_idmaps
from dataset.utils import augment_and_transform_batch, collate_fn
from utils.common import nested_to_cpu, tensor_to_serializable
from utils.detection import convert_bbox_yolo_to_pascal
from torchmetrics.detection.mean_ap import MeanAveragePrecision


logging.basicConfig(level=logging.INFO)
logger = get_logger(__name__)


def parse_args():
    parser = ArgumentParser(description="Finetune RT-DETR for object detection task")
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        help="Path to a pretrained model or model identifier from huggingface.co/models.",
        default="PekingU/rtdetr_v2_r18vd",
    )
    parser.add_argument(
        "--dataset_root",
        type=str,
        help="Root dir of BDD100K dataset",
        required=True,
    )
    parser.add_argument(
        "--image_square_size",
        type=int,
        default=720,
        help="Image longest size will be resized to this value, then image will be padded to square.",
    )
    parser.add_argument(
        "--use_fast",
        type=bool,
        default=True,
        help="Use a fast torchvision-base image processor if it is supported for a given model.",
    )
    parser.add_argument(
        "--per_device_eval_batch_size",
        type=int,
        default=8,
        help="Batch size (per device) for the evaluation dataloader.",
    )
    parser.add_argument(
        "--dataloader_num_workers",
        type=int,
        default=4,
        help="Number of workers to use for the dataloaders.",
    )
    parser.add_argument(
        "--output_dir", type=str, required=True, help="Where to store the output json."
    )
    args = parser.parse_args()
    if args.output_dir is not None:
        os.makedirs(args.output_dir, exist_ok=True)

    return args


def main():
    args = parse_args()

    # Initialize the accelerator. We will let the accelerator handle device placement for us in this example.
    # If we're using tracking, we also need to initialize it here and it will by default pick up all supported trackers
    # in the environment
    accelerator_log_kwargs = {}

    accelerator = Accelerator(
        gradient_accumulation_steps=0,
        **accelerator_log_kwargs,
    )

    logger.info(accelerator.state, main_process_only=True)
    if accelerator.is_local_main_process:
        datasets.utils.logging.set_verbosity_warning()
        transformers.utils.logging.set_verbosity_warning()
    else:
        datasets.utils.logging.set_verbosity_error()
        transformers.utils.logging.set_verbosity_error()

    # ------------------------------------------------------------------------------------------------
    # Load pretrained config, model and image processor
    # ------------------------------------------------------------------------------------------------
    id2label, label2id = bdd100k_idmaps()

    common_pretrained_args = {}
    config = AutoConfig.from_pretrained(
        args.model_name_or_path,
        label2id=label2id,
        id2label=id2label,
        **common_pretrained_args,
    )
    model = AutoModelForObjectDetection.from_pretrained(
        args.model_name_or_path,
        config=config,
        ignore_mismatched_sizes=False,
        **common_pretrained_args,
    )
    image_processor = AutoImageProcessor.from_pretrained(
        args.model_name_or_path,
        do_resize=True,
        size={
            "max_height": args.image_square_size,
            "max_width": args.image_square_size,
        },
        do_pad=True,
        pad_size={"height": args.image_square_size, "width": args.image_square_size},
        use_fast=args.use_fast,
        **common_pretrained_args,
    )

    # ------------------------------------------------------------------------------------------------
    # Define image augmentations and dataset transforms (inference requires no augmentation)
    # ------------------------------------------------------------------------------------------------
    max_size = args.image_square_size
    inference_transform = A.Compose(
        [A.NoOp()],
        bbox_params=A.BboxParams(format="coco", label_fields=["category"], clip=True),
    )

    inference_transform_batch = partial(
        augment_and_transform_batch,
        transform=inference_transform,
        image_processor=image_processor,
    )

    inference_dataset, manager = bdd100k_dataset(
        BDD100KDatasetConfig(args.dataset_root, "val"), return_manager=True
    )
    with accelerator.main_process_first():
        inference_dataset = inference_dataset.with_transform(inference_transform_batch)  # type: ignore

    dataloader_common_args = {
        "num_workers": args.dataloader_num_workers,
        "collate_fn": collate_fn,
    }

    inference_dataloader = DataLoader(
        inference_dataset,  # type: ignore
        shuffle=False,
        batch_size=args.per_device_eval_batch_size,
        **dataloader_common_args,
    )

    # ------------------------------------------------------------------------------------------------
    # Prepare everything with the accelerator
    # ------------------------------------------------------------------------------------------------
    model, inference_dataloader = accelerator.prepare(model, inference_dataloader)

    # ---------------––––––––––-----------------------------------––––––––––--------------------------
    # Evaluate
    # ---------------––––––––––-----------------------------------––––––––––--------------------------
    logger.info("   ***** Running inference *****")
    model.eval()

    all_predictions = []
    all_targets = []
    for batch in tqdm(
        inference_dataloader,
        disable=not accelerator.is_local_main_process,
        dynamic_ncols=True,
    ):
        with torch.no_grad():
            outputs = model(**batch)

        image_size = torch.stack(
            [example["orig_size"] for example in batch["labels"]], dim=0
        )
        predictions = image_processor.post_process_object_detection(  # type: ignore
            outputs, threshold=0.0, target_sizes=image_size
        )

        # Attach image_id from labels to predictions
        target = []
        for label in batch["labels"]:
            # label = nested_to_cpu(label)
            boxes = convert_bbox_yolo_to_pascal(label["boxes"], label["orig_size"])  # type: ignore
            labels = label["class_labels"]  # type: ignore
            name = manager.get_name(label["image_id"].item())
            target.append({"boxes": boxes, "labels": labels, "name": name})

        for pred, label in zip(predictions, batch["labels"]):
            pred["name"] = manager.get_name(label["image_id"].item())  # type: ignore

        all_predictions.extend(predictions)  # type: ignore
        all_targets.extend(target)

    # After loop finishes
    # debug, see on a smaller set
    metric.update(all_predictions[:2], all_targets[:2])
    metrics = metric.compute()
    all_predictions = nested_to_cpu(all_predictions)
    all_targets = nested_to_cpu(all_targets)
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
    accelerator.print(metrics)

    # After loop finishes
    logger.info("Gathering object to main process")
    all_predictions = gather_object(all_predictions)
    all_targets = gather_object(all_targets)

    if accelerator.is_main_process:
        logger.info("Converting to serializable object")
        all_predictions = tensor_to_serializable(all_predictions)
        all_targets = tensor_to_serializable(all_targets)
        output_file = os.path.join(args.output_dir, "predictions.json")
        with open(output_file, "w") as f:
            json.dump(all_predictions, f, indent=4, ensure_ascii=False)
        output_file = os.path.join(args.output_dir, "targets.json")
        with open(output_file, "w") as f:
            json.dump(all_targets, f, indent=4, ensure_ascii=False)
        logger.info(f"Saved predictions to {output_file}")

    accelerator.wait_for_everyone()
    accelerator.end_training()


if __name__ == "__main__":
    main()
