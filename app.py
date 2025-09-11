import streamlit as st

from dashboard.frontend import ui_data, ui_perf, ui_vis

# --- Dataset selection ---
train_path = (
    "/data/bdd100k_labels_release/bdd100k/labels/bdd100k_labels_images_train.json"
)
val_path = "/data/bdd100k_labels_release/bdd100k/labels/bdd100k_labels_images_val.json"

st.set_page_config(layout="wide")
st.sidebar.title("BDD100K Dashboard")

# Tabs
# tab1, tab2 = st.tabs(["Data Analysis", "Model Performance"])
page = st.sidebar.radio(
    "Choose a section:", ["Data Analysis", "Model Performance", "Visualization"]
)

if page == "Data Analysis":
    ui_data.render(train_path, val_path)

elif page == "Model Performance":
    ui_perf.render()

elif page == "Visualization":
    ui_vis.render()
