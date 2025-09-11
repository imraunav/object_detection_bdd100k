import json
import pandas as pd


def load_bdd100k_annotations(json_path):
    with open(json_path, "r") as f:
        data = json.load(f)

    categories = {c["id"]: c["name"] for c in data["categories"]}
    image_attrs = {img["id"]: img["attributes"] for img in data["images"]}

    anns = []
    for ann in data["annotations"]:
        img_id = ann["image_id"]
        attrs = image_attrs.get(img_id, {})

        anns.append(
            {
                "image_id": img_id,
                "category_id": ann["category_id"],
                "category": categories[ann["category_id"]],
                "bbox": ann["bbox"],  # [x,y,w,h]
                # image-level attributes
                "scene": attrs.get("scene", "unknown"),
                "weather": attrs.get("weather", "unknown"),
                "timeofday": attrs.get("timeofday", "unknown"),
                # object-level attributes
                "occluded": ann.get("occluded", False),
                "truncated": ann.get("truncated", False),
            }
        )
    return pd.DataFrame(anns)
