import json

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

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


@st.cache_data
def load_metric_json():
    with open("dashboard/backend/final_val_metrics.json", "r") as f:
        metrics = json.load(f)
    return metrics


def model_metrics():
    st.subheader("Model Performance on validation set")
    metrics = load_metric_json()

    # --- Overall Metrics ---
    st.markdown("### Overall Metrics")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("mAP@[0.5:0.95]", f"{metrics['map']:.3f}")
    col2.metric("mAP@0.5", f"{metrics['map_50']:.3f}")
    col3.metric("mAP@0.75", f"{metrics['map_75']:.3f}")

    # Compute overall AR@100 as mean of per-class AR@100
    ar100_values = [v for k, v in metrics.items() if k.startswith("mar_100_")]
    overall_ar100 = np.mean(ar100_values) if ar100_values else 0.0
    col4.metric("AR@100", f"{overall_ar100:.3f}")

    # --- Per-class AP ---
    class_names = [id2label[i] for i in range(len(id2label))]

    ap_data = []
    for cname in class_names:
        key = f"map_{cname}"
        if key in metrics:
            ap_data.append({"Class": cname, "AP": metrics[key]})

    ap_df = pd.DataFrame(ap_data)

    st.markdown("### Per-class Average Precision")
    chart = (
        alt.Chart(ap_df)
        .mark_bar()
        .encode(
            x=alt.X("AP:Q", title="Average Precision"),
            y=alt.Y("Class:N", sort="-x"),
            tooltip=["Class", "AP"],
        )
    )
    st.altair_chart(chart, use_container_width=True)

    # --- AP per Scale ---
    st.markdown("### AP by Object Scale")
    scale_df = pd.DataFrame(
        {
            "Scale": ["Small", "Medium", "Large"],
            "AP": [metrics["map_small"], metrics["map_medium"], metrics["map_large"]],
        }
    )
    chart_scale = (
        alt.Chart(scale_df)
        .mark_bar(color="teal")
        .encode(
            x=alt.X("AP:Q", title="AP"),
            y=alt.Y("Scale:N", sort="-x"),
            tooltip=["Scale", "AP"],
        )
    )
    st.altair_chart(chart_scale, use_container_width=True)

    # --- Per-class AR with configurable max_det ---
    prefix = "mar_100_"
    ar_items = {
        k.replace(prefix, ""): v for k, v in metrics.items() if k.startswith(prefix)
    }
    ar_df = pd.DataFrame(list(ar_items.items()), columns=["Class", "AR@100"])

    st.markdown("### Per-class Average Recall (AR@100)")
    chart_ar = (
        alt.Chart(ar_df)
        .mark_bar(color="orange")
        .encode(
            x=alt.X("AR@100:Q", title="Average Recall"),
            y=alt.Y("Class:N", sort="-x"),
            tooltip=["Class", "AR@100"],
        )
    )
    st.altair_chart(chart_ar, use_container_width=True)


def precision_recall_curves():
    precision = np.load("dashboard/backend/precision.npy").astype(
        np.float32
    )  # (T, R, K, A, M)
    T, R, K, A, M = precision.shape

    iou_thresholds = np.linspace(0.5, 0.95, T)
    iou_idx = st.sidebar.slider("Select IoU for Precision-Recall curve", 0, T - 1, 0)
    iou_value = iou_thresholds[iou_idx]
    st.sidebar.markdown(f"**Selected IoU:** {iou_value:.2f}")

    recall_grid = np.linspace(0, 1, R)

    class_names = [id2label[id] for id in range(K)]

    data = []
    for k, cname in enumerate(class_names):
        prec = precision[iou_idx, :, k, 0, 0]  # (R,)
        mask = prec > -1
        rec_vals = recall_grid[mask]
        prec_vals = prec[mask]

        for p, r in zip(prec_vals, rec_vals):
            data.append({"recall": r, "precision": p, "Class": cname})

    df = pd.DataFrame(data)

    mean_curve = (
        df.groupby("recall")["precision"]
        .mean()
        .reset_index()
        .assign(Class="Average (dashed)")
    )
    df_all = pd.concat([df, mean_curve], ignore_index=True)

    st.markdown(f"### Precision-Recall Curves (IoU={iou_value:.2f})")
    chart = (
        alt.Chart(df_all)
        .mark_line()
        .encode(
            x=alt.X("recall:Q", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("precision:Q", scale=alt.Scale(domain=[0, 1])),
            color="Class:N",
            strokeDash=alt.condition(
                alt.datum.Class == "Average (dashed)",
                alt.value([5, 5]),
                alt.value([1, 0]),
            ),
            tooltip=["Class", "recall", "precision"],
        )
    )
    st.altair_chart(chart, use_container_width=True)


def f1_confidence_curve():
    precision = np.load("dashboard/backend/precision.npy").astype(
        np.float32
    )  # (T, R, K, A, M)
    scores = np.load("dashboard/backend/scores.npy").astype(
        np.float32
    )  # (T, R, K, A, M)

    T, R, K, A, M = precision.shape
    iou_thresholds = np.linspace(0.5, 0.95, T)
    iou_idx = st.sidebar.slider("Select IoU for F1", 0, T - 1, 0)
    iou_value = iou_thresholds[iou_idx]

    class_names = [id2label[id] for id in range(K)]

    data = []
    for k, cname in enumerate(class_names):
        prec = precision[iou_idx, :, k, 0, 0]  # (R,)
        conf = scores[iou_idx, :, k, 0, 0]  # (R,)

        mask = prec > -1
        prec_vals = prec[mask]
        conf_vals = conf[mask]

        # approximate recall from index
        recall_grid = np.linspace(0, 1, R)[mask]
        f1_vals = 2 * (prec_vals * recall_grid) / (prec_vals + recall_grid + 1e-9)

        for f1, c in zip(f1_vals, conf_vals):
            data.append({"confidence": c, "F1": f1, "Class": cname})

    df = pd.DataFrame(data)
    mean_curve = (
        df.groupby("confidence")["F1"]
        .mean()
        .reset_index()
        .assign(Class="Average (dashed)")
    )
    df_all = pd.concat([df, mean_curve], ignore_index=True)

    st.markdown(f"### F1 vs Confidence (IoU={iou_value:.2f})")
    chart = (
        alt.Chart(df_all)
        .mark_line()
        .encode(
            x=alt.X("confidence:Q", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("F1:Q", scale=alt.Scale(domain=[0, 1])),
            color="Class:N",
            strokeDash=alt.condition(
                alt.datum.Class == "Average (dashed)",
                alt.value([5, 5]),
                alt.value([1, 0]),
            ),
            tooltip=["Class", "confidence", "F1"],
        )
    )
    st.altair_chart(chart, use_container_width=True)


def render():
    model_metrics()
    precision_recall_curves()
    f1_confidence_curve()
