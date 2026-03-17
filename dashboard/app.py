"""Main Streamlit dashboard for CTR prediction project."""

import streamlit as st

st.set_page_config(
    page_title="CTR Prediction Dashboard",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🎯 Ad Click-Through Rate Prediction")
st.markdown(
    """
    Predicting ad clicks using Meta's **Deep Learning Recommendation Model (DLRM)**
    architecture, trained on the Criteo Display Advertising dataset.

    ### Navigation

    Use the sidebar to navigate between pages:

    - **Data Explorer** — Dataset statistics, feature distributions, and correlations
    - **Model Metrics** — Training curves, model comparison, and confusion matrices
    - **Live Predictions** — Interactive prediction demo via the FastAPI backend

    ---

    ### Architecture Overview

    ```
    Dense Features (13)  ──→  Bottom MLP  ──→  Dense Embedding
                                                      │
                                                      ▼
    Sparse Features (26) ──→  Embedding Tables ──→  Dot Interaction  ──→  Top MLP  ──→  P(click)
    ```

    DLRM computes **pairwise dot-product interactions** between all feature
    embeddings (1 dense + 26 sparse = 27 vectors → 378 interaction terms),
    capturing second-order feature relationships that linear models miss.
    """
)
