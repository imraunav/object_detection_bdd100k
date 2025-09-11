import json

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st


def load_bdd100k_annotations(json_path):
    with open(json_path, "r") as f:
        data = json.load(f)

    anns = []
    for img in data:
        img_id = img["name"]
        img_attrs = img.get("attributes", {})

        for label in img.get("labels", []):
            box = label.get("box2d", None)
            if not box:
                continue

            anns.append(
                {
                    "image_id": img_id,
                    "category": label["category"],
                    "bbox": (
                        box["x1"],
                        box["y1"],
                        box["x2"] - box["x1"],
                        box["y2"] - box["y1"],
                    ),
                    "scene": img_attrs.get("scene", "unknown"),
                    "weather": img_attrs.get("weather", "unknown"),
                    "timeofday": img_attrs.get("timeofday", "unknown"),
                    "occluded": label.get("attributes", {}).get("occluded", False),
                    "truncated": label.get("attributes", {}).get("truncated", False),
                }
            )

    return pd.DataFrame(anns)


def class_counts(df: pd.DataFrame):
    """Get class counts with caching."""
    if df.empty or "category" not in df.columns:
        return pd.DataFrame(columns=["class", "count"])

    counts = df["category"].value_counts().reset_index()
    counts.columns = ["class", "count"]
    return counts


def compute_bbox_features(df: pd.DataFrame):
    df = df.copy()
    df["width"] = df["bbox"].apply(lambda b: b[2])
    df["height"] = df["bbox"].apply(lambda b: b[3])
    df["area"] = df["width"] * df["height"]
    df["x_center"] = df["bbox"].apply(lambda b: b[0] + b[2] / 2)
    df["y_center"] = df["bbox"].apply(lambda b: b[1] + b[3] / 2)
    return df


@st.cache_data
def cached_bbox_features(df):
    return compute_bbox_features(df)


def make_histogram(df, feature, plot_mode, bins=30):
    """Efficient histogram by binning in Pandas before sending to Altair."""

    # Guard: if feature missing, return empty chart
    if df.empty or feature not in df.columns:
        return (
            alt.Chart(pd.DataFrame({feature: [], "count": []}))
            .mark_bar()
            .encode(
                x=alt.X(feature, type="quantitative"),
                y=alt.Y("count", type="quantitative"),
            )
        )

    # Group by bins and count
    if plot_mode == "Per class":
        grouped = (
            df.groupby(["category", pd.cut(df[feature], bins=bins)], observed=False)
            .size()
            .reset_index(name="count")
        )
        grouped[feature] = grouped[feature].apply(lambda x: x.mid)
        chart = (
            alt.Chart(grouped)
            .mark_bar()
            .encode(
                x=alt.X(feature, bin=alt.Bin(maxbins=bins), title=feature),
                y="count",
                color="category",
            )
        )
    else:  # All classes together
        grouped = (
            df.groupby(pd.cut(df[feature], bins=bins), observed=False)
            .size()
            .reset_index(name="count")
        )
        grouped[feature] = grouped[feature].apply(lambda x: x.mid)
        chart = (
            alt.Chart(grouped)
            .mark_bar()
            .encode(
                x=alt.X(feature, bin=alt.Bin(maxbins=bins), title=feature),
                y="count",
            )
        )

    return chart


# def show_bbox_distributions(df):
# plot_mode = st.sidebar.radio(
# "BBox Plot Mode", ["Per class", "All classes together"]
# )
# features = ["width", "height", "area", "x_center", "y_center"]
# charts = [make_histogram(df, f, plot_mode) for f in features]
# Show in vertical stack (later can convert to grid)
# final_chart = alt.vconcat(*charts).resolve_scale(y="independent")
# st.altair_chart(final_chart, width='stretch')


def show_bbox_distributions(df):
    """Show bounding box distributions in a grid layout with efficient histograms."""

    if df.empty:
        st.warning("No data available for bounding box distributions.")
        return

    # Ensure bbox features exist
    required_cols = {"width", "height", "area", "x_center", "y_center"}
    if not required_cols.issubset(df.columns):
        df = compute_bbox_features(df)

    # plot_mode = st.sidebar.radio(
    #     "BBox Plot Mode", ["Per class", "All classes together"]
    # )
    plot_mode = "Per class"
    features = ["width", "height", "area", "x_center", "y_center"]

    charts = [make_histogram(df, f, plot_mode) for f in features]

    # Arrange in 3 rows, 2 columns
    rows = [charts[:2], charts[2:3], charts[3:]]
    for row in rows:
        cols = st.columns(2)
        for chart, col in zip(row, cols):
            if len(row) == 1:
                st.altair_chart(chart, use_container_width=True)
            else:
                with col:
                    st.altair_chart(chart, use_container_width=True)


def show_data_summary(df: pd.DataFrame):
    st.subheader("Dataset Summary")

    # --- Occlusion / Truncation / Total ---
    total_objects = len(df)
    num_occluded = (df["occluded"] == 1).sum() if "occluded" in df.columns else 0
    num_truncated = (df["truncated"] == 1).sum() if "truncated" in df.columns else 0

    st.markdown(
        f"""
        - **Total objects:** {total_objects:,}  
        - **Occluded objects:** {num_occluded:,}  
        - **Truncated objects:** {num_truncated:,}  
        """
    )

    # --- Objects per image distribution ---
    st.subheader("Distribution of number of objects per image")
    if "image_id" in df.columns:
        obj_per_image = df.groupby("image_id").size().reset_index(name="count")

        chart = (
            alt.Chart(obj_per_image)
            .mark_bar()
            .encode(
                x=alt.X("count:Q", bin=True, title="Number of objects per image"),
                y=alt.Y("count()", title="Number of images"),
            )
        )

        st.altair_chart(chart, use_container_width=True)  # type: ignore
    else:
        st.warning("No `image_id` column found for computing per-image distribution.")


@st.cache_data
def load_datasets(train_path, val_path):
    train_df = load_bdd100k_annotations(train_path)
    val_df = load_bdd100k_annotations(val_path)
    return train_df, val_df


def render(train_path, val_path):
    theme = st.get_option("theme.base")
    text_color = "white" if theme == "dark" else "black"

    train_df, val_df = load_datasets(train_path, val_path)

    # Sidebar filters (only show when tab1 is active)
    dataset_choice = st.sidebar.selectbox("Choose dataset", ["Train", "Validation"])
    df = train_df if dataset_choice == "Train" else val_df

    scene_filter = st.sidebar.multiselect(
        "Scene", df["scene"].unique(), default=df["scene"].unique()
    )
    weather_filter = st.sidebar.multiselect(
        "Weather", df["weather"].unique(), default=df["weather"].unique()
    )
    time_filter = st.sidebar.multiselect(
        "Time of Day", df["timeofday"].unique(), default=df["timeofday"].unique()
    )
    occluded_filter = st.sidebar.selectbox("Occluded", ["All", "True", "False"])
    truncated_filter = st.sidebar.selectbox("Truncated", ["All", "True", "False"])

    # Apply filters
    filtered_df = df[df["scene"].isin(scene_filter)]
    filtered_df = filtered_df[filtered_df["weather"].isin(weather_filter)]
    filtered_df = filtered_df[filtered_df["timeofday"].isin(time_filter)]
    if occluded_filter != "All":
        filtered_df = filtered_df[
            filtered_df["occluded"] == (occluded_filter == "True")
        ]
    if truncated_filter != "All":
        filtered_df = filtered_df[
            filtered_df["truncated"] == (truncated_filter == "True")
        ]

    # Analytics
    show_data_summary(df)
    class_counts_df = class_counts(filtered_df)

    # STEP 1: compute bbox stats here
    filtered_df = cached_bbox_features(df)

    st.subheader(f"Class Distribution in {dataset_choice} Set")

    # Bar chart with counts as labels
    chart = (
        alt.Chart(class_counts_df)
        .mark_bar()
        .encode(
            x=alt.X("class:N", sort="-y", axis=alt.Axis(title="Class")),
            y=alt.Y("count:Q", axis=alt.Axis(title="Count")),
            tooltip=["class", "count"],
        )
    )

    text = (
        alt.Chart(class_counts_df)
        .mark_text(fontSize=12, dy=-5)
        .encode(
            x=alt.X("class:N", sort="-y"),
            y="count:Q",
            text="count:Q",
            color=alt.value(text_color),
        )
    )

    st.altair_chart(chart + text, use_container_width=True)  # type: ignore

    # --- Scene Distribution ---
    st.subheader("Scene Distribution")
    scene_counts = filtered_df["scene"].value_counts().reset_index()
    scene_counts.columns = ["scene", "count"]

    scene_chart = (
        alt.Chart(scene_counts)
        .mark_bar()
        .encode(
            x=alt.X("scene:N", sort="-y", title="Scene"),
            y=alt.Y("count:Q", title="Count"),
            tooltip=["scene", "count"],
        )
    )
    scene_text = (
        alt.Chart(scene_counts)
        .mark_text(fontSize=12, dy=-5)
        .encode(
            x=alt.X("scene:N", sort="-y"),
            y="count:Q",
            text="count:Q",
            color=alt.value(text_color),
        )
    )
    st.altair_chart(scene_chart + scene_text, use_container_width=True)

    # --- Weather Distribution ---
    st.subheader("Weather Distribution")
    weather_counts = filtered_df["weather"].value_counts().reset_index()
    weather_counts.columns = ["weather", "count"]

    weather_chart = (
        alt.Chart(weather_counts)
        .mark_bar()
        .encode(
            x=alt.X("weather:N", sort="-y", title="Weather"),
            y=alt.Y("count:Q", title="Count"),
            tooltip=["weather", "count"],
        )
    )
    weather_text = (
        alt.Chart(weather_counts)
        .mark_text(fontSize=12, dy=-5)
        .encode(
            x=alt.X("weather:N", sort="-y"),
            y="count:Q",
            text="count:Q",
            color=alt.value(text_color),
        )
    )
    st.altair_chart(weather_chart + weather_text, use_container_width=True)

    # --- Time of Day Distribution ---
    st.subheader("Time of Day Distribution")
    time_counts = filtered_df["timeofday"].value_counts().reset_index()
    time_counts.columns = ["timeofday", "count"]

    time_chart = (
        alt.Chart(time_counts)
        .mark_bar()
        .encode(
            x=alt.X("timeofday:N", sort="-y", title="Time of Day"),
            y=alt.Y("count:Q", title="Count"),
            tooltip=["timeofday", "count"],
        )
    )
    time_text = (
        alt.Chart(time_counts)
        .mark_text(fontSize=12, dy=-5)
        .encode(
            x=alt.X("timeofday:N", sort="-y"),
            y="count:Q",
            text="count:Q",
            color=alt.value(text_color),
        )
    )
    st.altair_chart(time_chart + time_text, use_container_width=True)

    # STEP 2: show bbox distributions after bar chart
    st.subheader("Bounding Box Distributions")
    show_bbox_distributions(filtered_df)
