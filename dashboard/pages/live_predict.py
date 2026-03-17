"""Streamlit page: Live predictions via the FastAPI backend."""

import random

import numpy as np
import requests
import streamlit as st


st.header("🔮 Live Predictions")

API_URL = st.sidebar.text_input("API URL", value="http://localhost:8000")

# --- Example Presets ---
st.subheader("Quick Examples")
col1, col2, col3 = st.columns(3)

HIGH_CTR_DENSE = [5.0, 110.0, 3.0, 16.0, 5200.0, 220.0, 18.0, 52.0, 300.0, 2.0, 1.0, 8.0, 15.0]
HIGH_CTR_SPARSE = ["68fd1e64", "80e26c9b", "fb936136", "7b4723c4", "25c83c98",
                    "7e0ccccf", "de7995b8", "1f89b562", "a73ee510", "a8cd5504",
                    "b2cb9c98", "37c9c164", "2824a5f6", "1adce6ef", "8ba8b39a",
                    "891b62e7", "e5ba7672", "f54016b9", "21ddcdc9", "b1252a9d",
                    "07b5194c", "3a171ecb", "c5c50484", "e8b83407", "9727dd16",
                    "07c540c4"]
LOW_CTR_DENSE = [0.0, 1.0, 0.0, 0.0, 50.0, 1.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0]
LOW_CTR_SPARSE = ["05db9164"] * 26

if col1.button("🔥 High CTR Example"):
    st.session_state["dense_input"] = HIGH_CTR_DENSE
    st.session_state["sparse_input"] = HIGH_CTR_SPARSE
if col2.button("❄️ Low CTR Example"):
    st.session_state["dense_input"] = LOW_CTR_DENSE
    st.session_state["sparse_input"] = LOW_CTR_SPARSE
if col3.button("🎲 Random Sample"):
    rng = np.random.RandomState()
    st.session_state["dense_input"] = rng.exponential(100, size=13).tolist()
    st.session_state["sparse_input"] = [
        f"{random.randint(0, 0xFFFFFFFF):08x}" for _ in range(26)
    ]

# --- Input Form ---
st.subheader("Input Features")

with st.form("predict_form"):
    st.markdown("**Dense Features (I1–I13)**")
    dense_cols = st.columns(4)
    dense_values = []
    defaults = st.session_state.get("dense_input", [0.0] * 13)
    for i in range(13):
        col = dense_cols[i % 4]
        val = col.number_input(
            f"I{i+1}", value=float(defaults[i]), format="%.2f", key=f"dense_{i}"
        )
        dense_values.append(val)

    st.markdown("**Sparse Features (C1–C26)**")
    sparse_cols_ui = st.columns(4)
    sparse_values = []
    sparse_defaults = st.session_state.get("sparse_input", ["00000000"] * 26)
    for i in range(26):
        col = sparse_cols_ui[i % 4]
        val = col.text_input(
            f"C{i+1}", value=sparse_defaults[i], key=f"sparse_{i}"
        )
        sparse_values.append(val)

    submitted = st.form_submit_button("Predict", type="primary")

# --- Prediction Result ---
if submitted:
    payload = {
        "dense_features": dense_values,
        "sparse_features": sparse_values,
    }
    try:
        resp = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
        if resp.status_code == 200:
            data = resp.json()
            prob = data["click_probability"]

            st.subheader("Prediction Result")
            col1, col2, col3 = st.columns(3)
            col1.metric("Click Probability", f"{prob:.4f}")
            col2.metric("Model Version", data["model_version"])
            col3.metric("Latency", f"{data['latency_ms']:.2f} ms")

            # Gauge-like progress bar
            st.progress(prob, text=f"P(click) = {prob:.1%}")

            if prob > 0.5:
                st.success("This ad is likely to be clicked!")
            else:
                st.info("This ad is unlikely to be clicked.")
        else:
            st.error(f"API error ({resp.status_code}): {resp.text}")
    except requests.ConnectionError:
        st.error(
            f"Could not connect to API at {API_URL}. "
            "Start the server with: `python scripts/serve.py --mock`"
        )
    except Exception as e:
        st.error(f"Error: {e}")

# --- Batch Upload ---
st.subheader("Batch Predictions")
st.markdown("Upload a CSV with columns: `I1..I13, C1..C26`")
uploaded = st.file_uploader("Choose CSV", type="csv")
if uploaded:
    import pandas as pd

    batch_df = pd.read_csv(uploaded)
    dense_cols_list = [f"I{i}" for i in range(1, 14)]
    sparse_cols_list = [f"C{i}" for i in range(1, 27)]

    missing_cols = [c for c in dense_cols_list + sparse_cols_list if c not in batch_df.columns]
    if missing_cols:
        st.error(f"Missing columns: {missing_cols}")
    else:
        ads = []
        for _, row in batch_df.iterrows():
            ads.append({
                "dense_features": [float(row[c]) for c in dense_cols_list],
                "sparse_features": [str(row[c]) for c in sparse_cols_list],
            })

        try:
            resp = requests.post(
                f"{API_URL}/predict/batch",
                json={"ads": ads},
                timeout=30,
            )
            if resp.status_code == 200:
                preds = resp.json()["predictions"]
                batch_df["click_probability"] = [p["click_probability"] for p in preds]
                st.dataframe(batch_df[["click_probability"] + dense_cols_list[:3]], use_container_width=True)

                csv = batch_df.to_csv(index=False)
                st.download_button("Download Results", csv, "predictions.csv", "text/csv")
            else:
                st.error(f"API error: {resp.text}")
        except requests.ConnectionError:
            st.error(f"Could not connect to API at {API_URL}.")
