import torch
from transformers.image_transforms import (
    center_to_corners_format,
    corners_to_center_format,
)


# Copied from
# github.com/huggingface/transformers/blob/main/examples/pytorch/object-detection/run_object_detection.format_image_annotations_as_coco
def format_image_annotations_as_coco(
    image_id: str, categories: list[int], areas: list[float], bboxes: list[tuple[float]]
) -> dict:
    """Format one set of image annotations to the COCO format

    Args:
        image_id (str): image id. e.g. "0001"
        categories (list[int]): list of categories/class labels corresponding to provided bounding boxes
        areas (list[float]): list of corresponding areas to provided bounding boxes
        bboxes (list[tuple[float]]): list of bounding boxes provided in COCO format
            ([x_min, y_min, width, height] in absolute coordinates)

    Returns:
        dict: {
            "image_id": image id,
            "annotations": list of formatted annotations
        }
    """
    annotations = []
    for category, area, bbox in zip(categories, areas, bboxes):
        formatted_annotation = {
            "image_id": image_id,
            "category_id": category,
            "iscrowd": 0,
            "area": area,
            "bbox": list(bbox),
        }
        annotations.append(formatted_annotation)

    return {
        "image_id": image_id,
        "annotations": annotations,
    }


def padded_square_size(orig_size: torch.Tensor) -> torch.Tensor:
    """Return the (L, L) size of the padded square canvas in original pixels.

    The image processor resizes the longest side to `image_square_size` and pads
    bottom/right to a square, so model outputs and processed GT boxes are
    normalized w.r.t. that padded square, not the original (h, w). Rescaling with
    (L, L), L = max(h, w), maps them back to original image pixels.

    Args:
        orig_size (torch.Tensor): (h, w) or a batch of shape (B, 2).

    Returns:
        torch.Tensor: same shape as `orig_size`, with both entries set to max(h, w).
    """
    longest = orig_size.max(dim=-1, keepdim=True).values
    return longest.expand_as(orig_size).clone()


# Copied from examples/pytorch/object-detection/run_object_detection.convert_bbox_yolo_to_pascal
def convert_bbox_yolo_to_pascal(
    boxes: torch.Tensor, image_size: tuple[int, int]
) -> torch.Tensor:
    """
    Convert bounding boxes from YOLO format (x_center, y_center, width, height) in range [0, 1]
    to Pascal VOC format (x_min, y_min, x_max, y_max) in absolute coordinates.

    Args:
        boxes (torch.Tensor): Bounding boxes in YOLO format (x_center, y_center, width, height)
        image_size (tuple[int, int]): Image size in format (height, width)

    Returns:
        torch.Tensor: Bounding boxes in Pascal VOC format (x_min, y_min, x_max, y_max)
    """
    device = boxes.device
    # convert center to corners format
    boxes = center_to_corners_format(boxes)  # type: ignore

    # convert to absolute coordinates
    height, width = image_size
    boxes = boxes * torch.Tensor([[width, height, width, height]]).to(device)

    return boxes


# def convert_bbox_coco_to_pascal(
#     boxes: torch.Tensor, image_size: tuple[int, int]
# ) -> torch.Tensor:
#     """
#     Convert bounding boxes from YOLO format (x_center, y_center, width, height) in range [0, 1]
#     to Pascal VOC format (x_min, y_min, x_max, y_max) in absolute coordinates.

#     Args:
#         boxes (torch.Tensor): Bounding boxes in YOLO format (x_center, y_center, width, height)
#         image_size (tuple[int, int]): Image size in format (height, width)

#     Returns:
#         torch.Tensor: Bounding boxes in Pascal VOC format (x_min, y_min, x_max, y_max)
#     """
#     device = boxes.device

#     print(boxes.shape)
#     boxes[:, 2:] += boxes[:, :2]
#     # convert to absolute coordinates
#     # height, width = image_size
#     # boxes = boxes * torch.Tensor([[width, height, width, height]]).to(device)

#     return boxes


def convert_bbox_pascal_to_yolo(
    boxes: torch.Tensor, image_size: tuple[int, int]
) -> torch.Tensor:
    """
    Convert bounding boxes from Pascal VOC format (x_min, y_min, x_max, y_max) in absolute coordinates
    to YOLO format (x_center, y_center, width, height) in range [0, 1].

    Args:
        boxes (torch.Tensor): Bounding boxes in Pascal VOC format (x_min, y_min, x_max, y_max)
        image_size (tuple[int, int]): Image size in format (height, width)

    Returns:
        torch.Tensor: Bounding boxes in YOLO format (x_center, y_center, width, height)
    """
    # convert to normalised coordinates
    device = boxes.device
    height, width = image_size
    boxes = boxes / torch.Tensor([[width, height, width, height]]).to(device)

    # convert corner to center format
    boxes = corners_to_center_format(boxes)  # type: ignore

    return boxes
