"""Streamlit page: Exploratory Data Analysis."""

import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


st.header("📊 Data Explorer")

SAMPLE_PATH = "data/sample/train_sample.csv"


@st.cache_data
def load_sample_data():
    if not os.path.exists(SAMPLE_PATH):
        return None
    return pd.read_csv(SAMPLE_PATH)


df = load_sample_data()

if df is None:
    st.warning(f"Sample data not found at `{SAMPLE_PATH}`. Run `python scripts/generate_sample.py` first.")
    st.stop()

dense_cols = [f"I{i}" for i in range(1, 14)]
sparse_cols = [f"C{i}" for i in range(1, 27)]

# --- Dataset Statistics ---
st.subheader("Dataset Statistics")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Rows", f"{len(df):,}")
col2.metric("Features", f"{len(df.columns) - 1}")
col3.metric("Positive Rate", f"{df['label'].mean():.1%}")
col4.metric("Missing Values", f"{df[dense_cols].isna().sum().sum():,}")

# --- Class Distribution ---
st.subheader("Class Distribution")
class_counts = df["label"].value_counts().reset_index()
class_counts.columns = ["label", "count"]
class_counts["label"] = class_counts["label"].map({0: "No Click", 1: "Click"})
fig = px.bar(class_counts, x="label", y="count", color="label",
             title="Click vs No Click Distribution")
st.plotly_chart(fig, use_container_width=True)

# --- Dense Feature Distributions ---
st.subheader("Dense Feature Distributions (I1–I13)")
selected_dense = st.multiselect(
    "Select features to plot", dense_cols, default=dense_cols[:4]
)
if selected_dense:
    for feat in selected_dense:
        fig = px.histogram(
            df, x=feat, nbins=50, title=f"Distribution of {feat}",
            marginal="box", color_discrete_sequence=["#4C72B0"]
        )
        st.plotly_chart(fig, use_container_width=True)

# --- Missing Values ---
st.subheader("Missing Value Rates (Dense Features)")
missing_rates = df[dense_cols].isna().mean().reset_index()
missing_rates.columns = ["feature", "missing_rate"]
fig = px.bar(missing_rates, x="feature", y="missing_rate",
             title="Missing Value Rate per Dense Feature",
             color_discrete_sequence=["#C44E52"])
fig.update_yaxes(tickformat=".0%")
st.plotly_chart(fig, use_container_width=True)

# --- Sparse Feature Cardinality ---
st.subheader("Sparse Feature Cardinality (C1–C26)")
cardinalities = []
for col in sparse_cols:
    nunique = df[col].nunique()
    cardinalities.append({"feature": col, "cardinality": nunique})
card_df = pd.DataFrame(cardinalities)
fig = px.bar(card_df, x="feature", y="cardinality",
             title="Unique Values per Sparse Feature",
             color_discrete_sequence=["#55A868"])
st.plotly_chart(fig, use_container_width=True)

# --- Correlation Heatmap ---
st.subheader("Correlation Heatmap (Dense Features)")
corr = df[dense_cols].corr()
fig = px.imshow(
    corr, text_auto=".2f", aspect="auto",
    title="Dense Feature Correlations",
    color_continuous_scale="RdBu_r",
    zmin=-1, zmax=1,
)
st.plotly_chart(fig, use_container_width=True)

# --- Sample Data Viewer ---
st.subheader("Sample Data")
n_rows = st.slider("Rows to display", 10, 100, 20)
st.dataframe(df.head(n_rows), use_container_width=True)
