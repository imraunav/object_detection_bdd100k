import json
import os
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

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

# Paths
SAMPLES_JSON_PATH = "dashboard/backend/samples.json"
VAL_IMAGES_DIR = "/data/bdd100k_images_100k/bdd100k/images/100k/val/"
PRED_JSON_PATH = "dashboard/backend/samples_pred.json"


# --- Load samples ---
@st.cache_data
def load_samples(json_path):
    with open(json_path, "r") as f:
        data = json.load(f)
    image_names = [img["name"] for img in data]
    annotations = {img["name"]: img.get("labels", []) for img in data}
    return image_names, annotations, data


# --- Load predictions ---
@st.cache_data
def load_predictions(json_path):
    with open(json_path, "r") as f:
        data = json.load(f)
    preds = {item["name"]: item for item in data}
    return preds


# --- Draw ground truth boxes ---
def draw_gt_boxes(img, labels):
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 15)
    except:
        font = ImageFont.load_default()

    for label in labels:
        box = label.get("box2d", None)
        if not box:
            continue
        category = label.get("category", "unknown")
        x1, y1, x2, y2 = box["x1"], box["y1"], box["x2"], box["y2"]
        draw.rectangle([x1, y1, x2, y2], outline="green", width=2)

        bbox = draw.textbbox((x1, y1), category, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
        draw.rectangle([x1, y1 - text_height, x1 + text_width, y1], fill="green")
        draw.text((x1, y1 - text_height), category, fill="white", font=font)
    return img


# --- Draw predicted boxes ---
def draw_pred_boxes(img, pred_entry, score_thresh=0.0):
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 15)
    except:
        font = ImageFont.load_default()

    for i, box in enumerate(pred_entry.get("boxes", [])):
        score = pred_entry.get("scores", [])[i] if "scores" in pred_entry else None
        if score is not None and score < score_thresh:
            break

        x1, y1, x2, y2 = box
        draw.rectangle([x1, y1, x2, y2], outline="orange", width=2)

        label = pred_entry.get("labels", [])[i] if "labels" in pred_entry else None
        text = f"{label}" if label else ""
        if score is not None:
            text += f" score:{score:.2f}"
        if text:
            bbox = draw.textbbox((x1, y1), text, font=font)
            text_width = bbox[2] - bbox[0]
            text_height = bbox[3] - bbox[1]
            draw.rectangle([x1, y1 - text_height, x1 + text_width, y1], fill="orange")
            draw.text((x1, y1 - text_height), text, fill="white", font=font)
    return img


# --- IoU computation ---
def compute_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interW = max(0, xB - xA)
    interH = max(0, yB - yA)
    interArea = interW * interH

    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    unionArea = boxAArea + boxBArea - interArea
    return interArea / unionArea if unionArea > 0 else 0.0


# --- Match predictions with GT ---
def match_predictions(gt_boxes, pred_boxes, iou_thresh=0.5):
    matched_gt = set()
    matched_pred = set()

    for pi, pbox in enumerate(pred_boxes):
        for gi, gbox in enumerate(gt_boxes):
            if gi in matched_gt:
                continue
            iou = compute_iou([gbox["x1"], gbox["y1"], gbox["x2"], gbox["y2"]], pbox)
            if iou >= iou_thresh:
                matched_gt.add(gi)
                matched_pred.add(pi)
                break

    unmatched_gt = [gt_boxes[i] for i in range(len(gt_boxes)) if i not in matched_gt]
    unmatched_pred = [
        pred_boxes[i] for i in range(len(pred_boxes)) if i not in matched_pred
    ]
    return unmatched_gt, unmatched_pred


# --- Draw FP and FN ---
def draw_fp_boxes(img, boxes):
    draw = ImageDraw.Draw(img)
    for x1, y1, x2, y2 in boxes:
        draw.rectangle([x1, y1, x2, y2], outline="red", width=2)
    return img


def draw_fn_boxes(img, boxes):
    draw = ImageDraw.Draw(img)
    for box in boxes:
        x1, y1, x2, y2 = box["x1"], box["y1"], box["x2"], box["y2"]
        draw.rectangle([x1, y1, x2, y2], outline="white", width=2)
    return img


# --- Main render function ---
def render():
    st.subheader("Model Visualization")
    st.write("Visualizing images from `samples.json`")

    # --- Sidebar controls ---
    st.sidebar.markdown("### Visualization Controls")
    show_gt = st.sidebar.checkbox("Show Ground Truth", value=True)
    show_pred = st.sidebar.checkbox("Show Predictions", value=True)
    pred_score_thresh = st.sidebar.slider(
        "Prediction Score Threshold", 0.0, 1.0, 0.03, 0.01
    )
    show_fp = st.sidebar.checkbox("Show False Positives", value=False)
    show_fn = st.sidebar.checkbox("Show False Negatives", value=False)
    iou_thresh = st.sidebar.slider("IoU Threshold for FP/FN", 0.0, 1.0, 0.5, 0.05)

    st.markdown(
        "**Legend:**  \n"
        "- Green: Ground Truth  \n"
        "- Orange: Predictions  \n"
        "- Red: False Positives  \n"
        "- White: False Negatives"
    )

    # --- Load data ---
    image_names, annotations, samples_data = load_samples(SAMPLES_JSON_PATH)
    preds = load_predictions(PRED_JSON_PATH)
    for name, pred in preds.items():
        pred["labels"] = [id2label[label] for label in pred["labels"]]

    # --- Image selector ---
    img_id = st.selectbox("Choose Image ID", image_names)

    # --- Show image attributes ---
    img_entry = next(item for item in samples_data if item["name"] == img_id)
    attrs = img_entry.get("attributes", {})
    weather = attrs.get("weather", "unknown")
    timeofday = attrs.get("timeofday", "unknown")
    scene = attrs.get("scene", "unknown")
    st.markdown(
        f"**Image:** {img_id}  \n"
        f"**Weather:** {weather}  \n"
        f"**Time of Day:** {timeofday}  \n"
        f"**Scene:** {scene}"
    )

    # --- Load image ---
    img_path = os.path.join(VAL_IMAGES_DIR, img_id)  # type: ignore
    if os.path.exists(img_path):
        img = Image.open(img_path)

        # Draw GT
        if show_gt and img_id in annotations:
            img = draw_gt_boxes(img, annotations[img_id])

        # Draw predictions
        if show_pred and img_id in preds:
            img = draw_pred_boxes(img, preds[img_id], score_thresh=pred_score_thresh)

        # Draw FP/FN using IoU threshold
        if (show_fp or show_fn) and img_id in preds and img_id in annotations:
            # Only keep labels with box2d
            gt_boxes = [
                {
                    "x1": l["box2d"]["x1"],
                    "y1": l["box2d"]["y1"],
                    "x2": l["box2d"]["x2"],
                    "y2": l["box2d"]["y2"],
                }
                for l in annotations[img_id]
                if "box2d" in l and l["box2d"] is not None
            ]

            pred_boxes = []
            for i, box in enumerate(preds[img_id].get("boxes", [])):
                score = preds[img_id].get("scores", [])[i]
                if score < pred_score_thresh:
                    break
                pred_boxes.append(box)

            unmatched_gt, unmatched_pred = match_predictions(
                gt_boxes, pred_boxes, iou_thresh=iou_thresh
            )

            if show_fn:
                img = draw_fn_boxes(img, unmatched_gt)
            if show_fp:
                img = draw_fp_boxes(img, unmatched_pred)

        st.image(img, caption=f"Visualization for {img_id}", use_container_width=True)
    else:
        st.warning(f"Image file not found: {img_path}")
