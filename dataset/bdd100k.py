import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Union, Tuple

import albumentations as A
import cv2
import datasets
from torch.utils.data import Dataset

from utils.box import Box


def bdd100k_idmaps() -> tuple[dict, dict]:
    id2label = {
        0: "car",
        1: "traffic sign",
        2: "traffic light",
        3: "person",
        4: "truck",
        5: "bus",
        6: "bike",
        7: "rider",
        8: "motor",
        9: "train",
    }
    label2id = {v: k for k, v in id2label.items()}
    return id2label, label2id


class BDD100KJsonManager:
    """Helper class for loading and interacting with BDD100K detection labels.

    This class provides a convenient wrapper around the BDD100K detection
    dataset label JSON files. It supports retrieving metadata, attributes,
    labels, and converting bounding box annotations into `Box` objects.

    Attributes:
        label_json (Path): Path to the BDD100K label JSON file.
        data (List[Dict[str, Any]]): Parsed JSON content containing image-level
            annotations (list of dicts).
    """

    def __init__(self, label_json: Union[str, Path]) -> None:
        if not isinstance(label_json, Path):
            label_json = Path(label_json)
        self.label_json = label_json

        with open(self.label_json, "r") as f:
            self.data = json.load(f)

        assert isinstance(self.data, List)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return self.data[index]

    def get_name(self, index: int) -> str:
        return self.data[index]["name"]

    def get_attributes(self, index: int) -> Dict[str, str]:
        return self.data[index].get("attributes", {})

    def get_labels(self, index: int) -> List[Dict[str, Any]]:
        return self.data[index].get("labels", [])

    def get_boxes(self, index: int) -> List[Box]:
        """Convert object annotations into `Box` objects.

        Args:
            index (int): Dataset index.

        Returns:
            List[Box]: List of bounding box objects with category and coordinates.

        Notes:
            - Only labels containing a `"box2d"` field are converted.
            - Coordinates are extracted as (x1, y1, x2, y2).
        """
        boxes = []
        for obj in self.get_labels(index):
            if "box2d" not in obj:
                continue
            d = dict(
                category=obj["category"],
                x1=obj["box2d"]["x1"],
                x2=obj["box2d"]["x2"],
                y1=obj["box2d"]["y1"],
                y2=obj["box2d"]["y2"],
            )
            if "attributes" in obj:
                d["occluded"] = obj["attributes"]["occluded"]
                d["truncated"] = obj["attributes"]["truncated"]
            boxes.append(Box(**d))
        return boxes


@dataclass
class BDD100KDatasetConfig:
    root: str
    split: Literal["train", "test", "val"]

    @property
    def json_path(self):
        return os.path.join(
            self.root,
            f"bdd100k_labels_release/bdd100k/labels/bdd100k_labels_images_{self.split}.json",
        )

    @property
    def image_path(self):
        return os.path.join(
            self.root,
            f"bdd100k_images_100k/bdd100k/images/100k/{self.split}",
        )


class BDD100KDataset(Dataset):
    """Torch dataset subclass for BDD100K"""
    def __init__(
        self,
        config: BDD100KDatasetConfig,
        transforms: Callable[..., Any],
    ) -> None:
        self.config = config
        self.transforms = transforms

        self.manager = BDD100KJsonManager(config.json_path)

        self.id2label, self.label2id = bdd100k_idmaps()

    def _get_image(self, index: int):
        name = self.manager.get_name(index)
        fullpath = os.path.join(self.config.image_path, name)
        img = cv2.imread(fullpath, cv2.IMREAD_COLOR_RGB)  # keep this consistent
        return img

    def __len__(self):
        return len(self.manager)

    def __getitem__(self, index: int):
        id = str(index)
        img = self._get_image(index)
        boxes = self.manager.get_boxes(index)

        # format the boxes to coco
        bbox = [box.to_coco() for box in boxes]
        categories = [self.label2id[box.category] for box in boxes]
        areas = [box.area for box in boxes]

        data = {
            "image_id": id,
            "image": img,
            "objects": {
                "categories": categories,
                "bbox": bbox,
                "area": areas,
            },
        }

        return data


# def bdd100k_dataset(config: BDD100KDatasetConfig):
#     config = config

#     manager = BDD100KJsonManager(config.json_path)
#     id2label, label2id = bdd100k_idmaps()

#     image_paths = []
#     image_ids = []
#     bboxes = []
#     categories = []
#     areas = []

#     for idx in range(len(manager)):
#         name = manager.get_name(idx)
#         fullpath = os.path.join(config.image_path, name)
#         boxes = manager.get_boxes(idx)

#         image_paths.append(fullpath)
#         image_ids.append(str(idx))
#         bboxes.append([box.to_coco() for box in boxes])
#         categories.append([label2id[box.category] for box in boxes])
#         areas.append([box.area for box in boxes])

#     features = datasets.Features(
#         {
#             "image_id": datasets.Value("string"),
#             "image": datasets.Image(),  # Will load as PIL.Image or np.ndarray
#             "objects": {
#                 "categories": datasets.Sequence(datasets.Value("int64")),
#                 "bbox": datasets.Sequence(
#                     datasets.Sequence(datasets.Value("float32"), length=4)
#                 ),
#                 "area": datasets.Sequence(datasets.Value("float32")),
#             },
#         }
#     )
#     ds = datasets.Dataset.from_dict(
#         {
#             "image_id": image_ids,
#             "image": image_paths,
#             "objects": {
#                 "categories": categories,
#                 "bbox": bboxes,
#                 "area": areas,
#             },
#         },
#         features=features,
#     )

#     return ds


def bdd100k_dataset(
        config: BDD100KDatasetConfig, 
        return_manager: bool = False,
    ) -> Union[datasets.Dataset, Tuple[datasets.Dataset, BDD100KJsonManager]]:
    """
    Build a Hugging Face `datasets.Dataset` for the BDD100K object detection dataset.

    This function parses the BDD100K JSON annotations using `BDD100KJsonManager`,
    converts bounding boxes to COCO format (`[x_min, y_min, width, height]`), 
    and creates a Hugging Face dataset with features for images, categories, 
    bounding boxes, and areas.

    Args:
        config (BDD100KDatasetConfig): 
            Configuration object containing paths to the image directory and 
            annotation JSON file.
        return_manager (bool, optional): 
            If `True`, also returns the `BDD100KJsonManager` instance used 
            to load annotations. Defaults to `False`.

    Returns:
        Union[datasets.Dataset, Tuple[datasets.Dataset, BDD100KJsonManager]]:
            - If `return_manager=False`: a `datasets.Dataset` object where each record has:
                - `"image_id"` (int): Unique identifier for the image.
                - `"image"` (datasets.Image): Path to the image file.
                - `"objects"` (dict):
                    - `"category"` (List[int]): List of category IDs for objects.
                    - `"bbox"` (List[List[float]]): Bounding boxes in COCO format.
                    - `"area"` (List[float]): Area of each bounding box.
            
            - If `return_manager=True`: a tuple `(dataset, manager)` where
              `manager` is the `BDD100KJsonManager` used for reading annotations.

    Example:
        >>> config = BDD100KDatasetConfig(
        ...     image_path="path/to/images",
        ...     json_path="path/to/labels.json"
        ... )
        >>> dataset = bdd100k_dataset(config)
        >>> dataset[0]["image_id"]
        0
        >>> dataset[0]["objects"]["bbox"][0]
        [120.5, 200.1, 50.2, 80.7]
    """
    manager = BDD100KJsonManager(config.json_path)
    id2label, label2id = bdd100k_idmaps()

    records = []
    for idx in range(len(manager)):
        name = manager.get_name(idx)
        fullpath = os.path.join(config.image_path, name)
        boxes = manager.get_boxes(idx)

        records.append(
            {
                "image_id": idx,
                "image": fullpath,
                "objects": {
                    "category": [label2id[box.category] for box in boxes],
                    "bbox": [box.to_coco() for box in boxes],
                    "area": [box.area for box in boxes],
                },
            }
        )

    features = datasets.Features(
        {
            "image_id": datasets.Value("int64"),
            "image": datasets.Image(),
            "objects": {
                "category": datasets.Sequence(datasets.Value("int64")),
                "bbox": datasets.Sequence(
                    datasets.Sequence(datasets.Value("float32"), length=4)
                ),
                "area": datasets.Sequence(datasets.Value("float32")),
            },
        }
    )

    ds = datasets.Dataset.from_list(records, features=features)
    if return_manager:
        return ds, manager
    return ds
