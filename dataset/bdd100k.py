import json
from pathlib import Path
from typing import Any, Dict, List, Union

from utils.box import Box


class BDD100KDetection:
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
                occluded=obj["attributes"]["occluded"],
                truncated=obj["attributes"]["truncated"],
            )
            boxes.append(Box(**d))
        return boxes
