import json
from argparse import ArgumentParser
from pprint import pprint

import matplotlib.pyplot as plt
import numpy as np
import torch
from torchmetrics.detection import MeanAveragePrecision
from tqdm import tqdm

from dataset.bdd100k import bdd100k_idmaps


def load_json_to_torch(path, device="cpu"):
    with open(path, "r") as f:
        objects = json.load(f)

    assert isinstance(objects, list)

    for obj in tqdm(objects):
        assert isinstance(obj, dict)
        for key, value in obj.items():
            if isinstance(value, list):
                value = torch.tensor(value, device=device)
                obj[key] = value
    return objects


def match_preds_targets_idx(preds, targets):
    """Sanitize mismatched index"""
    preds_dict = {p["name"]: p for p in preds}
    targets_dict = {t["name"]: t for t in targets}
    names = set(preds_dict.keys())  # & set(targets_dict.keys())
    preds = [preds_dict[name] for name in names]
    targets = [targets_dict[name] for name in names]
    return preds, targets


def plot_pr_curves(
    results, class_names=None, iou_threshold=0.5, max_dets=100, area_idx=0
):
    """
    Plot per-class precision-recall curves from torchmetrics MeanAveragePrecision results.

    Args:
        results (dict): Output of metric.compute() with extended_summary=True.
        class_names (list[str], optional): Names of classes. If None, indices are used.
        iou_threshold (float): Which IoU threshold to use (default 0.5).
        max_dets (int): Max detections to use (default 100).
        area_idx (int): Area index (0=all, 1=small, 2=medium, 3=large).
    """
    precision = results["precision"]  # (T, R, K, A, M)
    recall = results["recall"]  # (T, K, A, M)

    # IoU thresholds available
    iou_thresholds = torch.linspace(0.5, 0.95, precision.shape[0])
    # Recall thresholds (same across all)
    recall_thresholds = torch.linspace(0, 1, precision.shape[1])

    # find IoU index closest to requested threshold
    t_idx = (torch.abs(iou_thresholds - iou_threshold)).argmin().item()

    num_classes = precision.shape[2]
    if class_names is None:
        class_names = [f"Class {i}" for i in range(num_classes)]

    # index of max_dets
    max_dets_values = (
        [1, 10, 100] if precision.shape[-1] == 3 else list(range(precision.shape[-1]))
    )
    if max_dets not in max_dets_values:
        raise ValueError(f"max_dets must be one of {max_dets_values}")
    m_idx = max_dets_values.index(max_dets)

    plt.figure(figsize=(12, 8))

    for k in range(num_classes):
        prec_curve = precision[t_idx, :, k, area_idx, m_idx].cpu().numpy()
        rec_curve = recall_thresholds.cpu().numpy()

        plt.plot(rec_curve, prec_curve, label=class_names[k])

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"PR Curves (IoU={iou_threshold}, maxDets={max_dets})")
    plt.legend()
    plt.grid(True)
    plt.savefig(f"PR_curve_{iou_threshold}_{max_dets}_{area_idx}.png")
    plt.close()


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("--preds_json_path", type=str, help="Path to prediction.json")
    parser.add_argument("--target_json_path", type=str, help="Path to targets.json")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device for metric computation (default: cuda if available, else cpu)",
    )
    args = parser.parse_args()
    return args


def main():
    args = parse_args()
    preds = load_json_to_torch(
        args.preds_json_path,
        device=args.device,
    )
    targets = load_json_to_torch(
        args.target_json_path,
        device=args.device,
    )
    # simple index sanitization
    preds, targets = match_preds_targets_idx(preds, targets)
    id2label, label2id = bdd100k_idmaps()

    metric = MeanAveragePrecision(
        box_format="xyxy", class_metrics=True, extended_summary=True
    )
    metric.update(preds, targets)
    metrics = metric.compute()

    plot_pr_curves(
        metrics,
        class_names=[id2label[i] for i in id2label.keys()],
        iou_threshold=0.5,
        max_dets=100,
    )

    plot_pr_curves(
        metrics,
        class_names=[id2label[i] for i in id2label.keys()],
        iou_threshold=0.75,
        max_dets=100,
    )
    plot_pr_curves(
        metrics,
        class_names=[id2label[i] for i in id2label.keys()],
        iou_threshold=0.9,
        max_dets=100,
    )

    classes = metrics.pop("classes")
    map_per_class = metrics.pop("map_per_class")
    mar_100_per_class = metrics.pop("mar_100_per_class")
    print_metrics = {
        "map": metrics["map"],
        "map_50": metrics["map_50"],
        "map_75": metrics["map_75"],
        "map_small": metrics["map_small"],
        "map_medium": metrics["map_medium"],
        "map_large": metrics["map_large"],
    }
    for class_id, class_map, class_mar in zip(
        classes, map_per_class, mar_100_per_class
    ):
        class_name = id2label[class_id.item()]
        print_metrics[f"map_{class_name}"] = class_map
        print_metrics[f"mar_100_{class_name}"] = class_mar

    ious = metrics.pop("ious")
    precision = metrics.pop("precision")
    recall = metrics.pop("recall")
    scores = metrics.pop("scores")

    np.save("dashboard/backend/precision.npy", precision.cpu().numpy())
    np.save("dashboard/backend/recall.npy", recall.cpu().numpy())
    np.save("dashboard/backend/scores.npy", scores.cpu().numpy())

    # Convert metrics to float
    print_metrics = {k: round(v.item(), 4) for k, v in print_metrics.items()}
    pprint(print_metrics)
    with open("dashboard/backend/final_val_metrics.json", "w") as f:
        json.dump(print_metrics, f)


if __name__ == "__main__":
    main()
