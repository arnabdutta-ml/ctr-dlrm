"""Streamlit page: Model metrics, training curves, and comparison."""

import json
import os

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


st.header("📈 Model Metrics & Comparison")

RESULTS_DIR = "results/"
HISTORY_PATH = "checkpoints/history.json"


@st.cache_data
def load_comparison():
    path = os.path.join(RESULTS_DIR, "comparison.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


@st.cache_data
def load_training_history():
    if os.path.exists(HISTORY_PATH):
        with open(HISTORY_PATH) as f:
            return json.load(f)
    return None


# --- Model Comparison Table ---
st.subheader("Model Comparison")

comparison = load_comparison()
if comparison and "table" in comparison:
    table = comparison["table"]
    st.table(table)
else:
    st.info(
        "No comparison results found. Run `python scripts/evaluate.py` "
        "after training all models."
    )
    # Show demo table
    st.markdown("**Expected results (approximate):**")
    demo_data = {
        "Model": ["Logistic Regression", "XGBoost", "DLRM"],
        "AUC-ROC": [0.780, 0.795, 0.805],
        "Log Loss": [0.470, 0.458, 0.445],
        "Accuracy": [0.769, 0.778, 0.785],
    }
    st.table(demo_data)

# --- ROC Curve Overlay ---
st.subheader("ROC Curve Comparison")
roc_path = os.path.join(RESULTS_DIR, "roc_comparison.png")
if os.path.exists(roc_path):
    st.image(roc_path)
else:
    st.info("ROC comparison plot not found. Run evaluation first.")

# --- AUC Bar Chart ---
st.subheader("AUC-ROC Comparison")
auc_path = os.path.join(RESULTS_DIR, "auc_comparison.png")
if os.path.exists(auc_path):
    st.image(auc_path)
else:
    if comparison and "model_results" in comparison:
        names = list(comparison["model_results"].keys())
        aucs = [comparison["model_results"][n]["auc_roc"] for n in names]
        fig = px.bar(x=names, y=aucs, title="AUC-ROC by Model",
                     labels={"x": "Model", "y": "AUC-ROC"})
        st.plotly_chart(fig, use_container_width=True)

# --- Training History ---
st.subheader("DLRM Training Curves")

history = load_training_history()
if history:
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train"]["loss"] for h in history]
    val_loss = [h["val"]["loss"] for h in history if h.get("val")]
    train_auc = [h["train"]["auc_roc"] for h in history]
    val_auc = [h["val"]["auc_roc"] for h in history if h.get("val")]

    col1, col2 = st.columns(2)

    with col1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=epochs, y=train_loss, name="Train Loss"))
        if val_loss:
            fig.add_trace(go.Scatter(x=epochs, y=val_loss, name="Val Loss"))
        fig.update_layout(title="Loss over Epochs", xaxis_title="Epoch",
                          yaxis_title="Loss")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=epochs, y=train_auc, name="Train AUC"))
        if val_auc:
            fig.add_trace(go.Scatter(x=epochs, y=val_auc, name="Val AUC"))
        fig.update_layout(title="AUC-ROC over Epochs", xaxis_title="Epoch",
                          yaxis_title="AUC-ROC")
        st.plotly_chart(fig, use_container_width=True)
else:
    st.info("No training history found. Train DLRM first.")

# --- Confusion Matrix with Threshold Slider ---
st.subheader("Confusion Matrix (Interactive Threshold)")
st.info(
    "Confusion matrix visualization will be available after running evaluation. "
    "Adjust the threshold slider to see how precision/recall trade off."
)
threshold = st.slider("Decision Threshold", 0.0, 1.0, 0.5, 0.05)
st.caption(
    f"At threshold {threshold:.2f}: predictions >= {threshold:.2f} are classified as 'Click'"
)

# --- Individual Model Plots ---
st.subheader("Individual Model Results")
for model_name in ["logistic_regression", "xgboost", "dlrm"]:
    metrics_path = os.path.join(RESULTS_DIR, f"{model_name}_metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            metrics = json.load(f)
        with st.expander(f"{model_name.replace('_', ' ').title()} Details"):
            col1, col2, col3 = st.columns(3)
            col1.metric("AUC-ROC", f"{metrics['auc_roc']:.4f}")
            col2.metric("Log Loss", f"{metrics['log_loss']:.4f}")
            col3.metric("Accuracy", f"{metrics['accuracy']:.4f}")

            # Show plots if available
            for plot_type in ["roc", "pr", "calibration", "pred_dist"]:
                plot_path = os.path.join(RESULTS_DIR, f"{model_name}_{plot_type}.png")
                if os.path.exists(plot_path):
                    st.image(plot_path)
