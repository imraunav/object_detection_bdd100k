"""
Bounding box utilities for visualization and manipulation.

Defines a `Box` dataclass that represents object detection bounding boxes
and provides methods for drawing them on images with OpenCV.

Example:
    >>> box = Box("car", 50, 50, 200, 150)
    >>> img = np.zeros((300, 300, 3), dtype=np.uint8)
    >>> box.draw(img)               # draw with label
    >>> img = box.draw_transparent(img, alpha=0.5)  # draw semi-transparent box
"""

import hashlib
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
from numpy._typing import NDArray


def class_to_color(category: str) -> Tuple[int, int, int]:
    """Use hash -> RGB

    Useful for unique colors per class label
    """
    h = int(hashlib.sha1(category.encode("utf-8")).hexdigest(), 16)
    return (h % 256, (h >> 8) % 256, (h >> 16) % 256)


@dataclass
class Box:
    """Representation of a bounding box for object detection.

    Attributes:
        category (str): The object category/class name.
        x1 (float): min (minimum x) coordinate of the box.
        y1 (float): Top (minimum y) coordinate of the box.
        x2 (float): Right (maximum x) coordinate of the box.
        y2 (float): Bottom (maximum y) coordinate of the box.
    """

    category: str
    x1: float
    y1: float
    x2: float
    y2: float
    occluded: Optional[bool] = None
    truncated: Optional[bool] = None

    @property
    def top_min(self) -> Tuple[int, int]:
        return (int(self.x1), int(self.y1))

    @property
    def bottom_right(self) -> Tuple[int, int]:
        return (int(self.x2), int(self.y2))

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def centre(self) -> Tuple[float, float]:
        x_centre = self.x1 * 0.5 + self.x2 * 0.5
        y_centre = self.y1 * 0.5 + self.y2 * 0.5
        return (x_centre, y_centre)

    def draw(self, img: NDArray) -> None:
        """Draw the bounding box with label text on an image.

        Args:
            img (NDArray): The input image (OpenCV format, BGR).

        Returns:
            None. The input image is modified in place.
        """
        x1, y1, x2, y2 = map(int, [self.x1, self.y1, self.x2, self.y2])

        # Draw rectangle
        color = class_to_color(self.category)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

        # Put label with background
        label = self.category
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(img, (x1, y1 - th - 4), (x1 + tw, y1), color, -1)  # filled
        cv2.putText(
            img,
            label,
            (x1, y1 - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

    def to_coco(self) -> Tuple[float, float, float, float]:
        """
        Return the bbox as COCO format (x_min, y_min, width, height) in absolute coordinates

        Returns:
            tuple: Bounding boxes in COCO format (x_min, y_min, width, height)
        """
        w, h = self.width, self.height
        return (self.x1, self.y1, w, h)

    def to_pascal(self) -> Tuple[float, float, float, float]:
        """
        Return the bbox as absolute Pascal VOC format (x_min, y_min, x_max, y_max) in absolute coordinates

        Returns:
            tuple: Bounding boxes in Pascal VOC format (x_min, y_min, x_max, y_max)
        """
        return (self.x1, self.y1, self.x2, self.y2)


def draw_transparent_box(img: NDArray, box: Box, color=(0, 255, 0), alpha=0.3):
    """Draw transparent box instead of just bounding box"""
    overlay = img.copy()
    x1, y1, x2, y2 = map(int, [box.x1, box.y1, box.x2, box.y2])
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)  # filled box
    return cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)
