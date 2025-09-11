import json
from typing import List, Dict, Any
from argparse import ArgumentParser
import numpy as np


def sample_bdd100k(json_path: str) -> List[Dict[str, Any]]:
    """
    Sample one image for each of the specified categories from the BDD100K
    validation labels JSON. The returned samples retain their original JSON structure.

    Args:
        json_path (str): Path to the BDD100K validation labels JSON file.

    Returns:
        List[Dict[str, Any]]: List of sampled JSON entries, one for each category.
    """
    with open(json_path, "r") as f:
        data = json.load(f)

    # Define categories to check
    categories = {
        "crowded": lambda x: len(x.get("labels", [])) > 60,
        "snowy": lambda x: x.get("attributes", {}).get("weather") == "snowy",
        "overcast": lambda x: x.get("attributes", {}).get("weather") == "overcast",
        "partly_cloudy": lambda x: x.get("attributes", {}).get("weather")
        == "partly cloudy",
        "foggy": lambda x: x.get("attributes", {}).get("weather") == "foggy",
        "clear": lambda x: x.get("attributes", {}).get("weather") == "clear",
        "rainy": lambda x: x.get("attributes", {}).get("weather") == "rainy",
        "undefined_weather": lambda x: x.get("attributes", {}).get("weather")
        == "undefined",
        "night": lambda x: x.get("attributes", {}).get("timeofday") == "night",
        "daytime": lambda x: x.get("attributes", {}).get("timeofday") == "daytime",
        "dawn_dusk": lambda x: x.get("attributes", {}).get("timeofday") == "dawn/dusk",
        "undefined_time": lambda x: x.get("attributes", {}).get("timeofday")
        == "undefined",
        "city": lambda x: x.get("attributes", {}).get("scene") == "city street",
        "highway": lambda x: x.get("attributes", {}).get("scene") == "highway",
        "residential": lambda x: x.get("attributes", {}).get("scene") == "residential",
        "parking_lot": lambda x: x.get("attributes", {}).get("scene") == "parking lot",
        "undefined_scene": lambda x: x.get("attributes", {}).get("scene")
        == "undefined",
        "tunnel": lambda x: x.get("attributes", {}).get("scene") == "tunnel",
        "gas_station": lambda x: x.get("attributes", {}).get("scene") == "gas stations",
    }

    samples = {}
    for entry in data:
        for cat, cond in categories.items():
            if cat not in samples and cond(entry):
                samples[cat] = entry
        if len(samples) == len(categories):
            break

    # data = list(samples.values())
    # ensure no repeated dict
    data = {}
    for cat, inst in samples.items():
        if inst["name"] not in data:
            data[inst["name"]] = inst
    data = list(data.values())
    return data


def get_args():
    parser = ArgumentParser()
    parser.add_argument(
        "--json_true", type=str, help="Path to the BDD json for sampling"
    )
    parser.add_argument(
        "--json_detection",
        type=str,
        help="Path to the predictions produced by the model",
    )
    parser.add_argument("--output_name", type=str, help="Output file name")
    return parser.parse_args()


def correct_yscale(boxes, scale_factor=1280.0 / 720.0):
    """Scale to correct the small bug in detection pipeline"""
    boxes_np = np.array(boxes)
    boxes_np[:, 1] *= scale_factor
    boxes_np[:, 3] *= scale_factor
    return boxes_np.tolist()


def find_preds(json_detection, samples):
    # all the filenames
    names = set([s["name"] for s in samples])

    # find the predictions for the names
    with open(json_detection, "r") as f:
        preds = json.load(f)

    pred_samples = []
    for pred in preds:
        if pred["name"] in names:
            pred["boxes"] = correct_yscale(pred["boxes"])
            pred_samples.append(pred)
            names.discard(pred["name"])
        if len(names) == 0:
            break
    assert len(names) == 0, "missing preds in json"
    return pred_samples


def main():
    args = get_args()
    samples = sample_bdd100k(args.json_true)
    pred_samples = find_preds(args.json_detection, samples)

    # write these in a json for dashboard
    with open(args.output_name, "w") as f:
        json.dump(samples, f, indent=2, ensure_ascii=False)

    with open(args.output_name.replace(".json", "_pred.json"), "w") as f:
        json.dump(pred_samples, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
