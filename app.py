"""
Streamlit app for the credit card fraud detection model.

Run: streamlit run app.py
Needs fraud_model.joblib (created by train.py) in the same folder.
Optional: creditcard.csv in the same folder enables the "load example" buttons.
"""
import os

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = "fraud_model.joblib"
DATA_PATH = "creditcard.csv"
FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

st.set_page_config(page_title="Fraud Detection", page_icon="💳", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_examples():
    if not os.path.exists(DATA_PATH):
        return None
    return pd.read_csv(DATA_PATH)


# ---------------------------------------------------------------
# Setup
# ---------------------------------------------------------------
st.title("💳 Credit Card Fraud Detection")
st.caption(
    "Random Forest trained on the ULB Kaggle dataset "
    "(284,807 transactions, 0.17% fraud). Features V1-V28 are anonymized PCA components."
)

if not os.path.exists(MODEL_PATH):
    st.error(f"`{MODEL_PATH}` not found. Run `python train.py` first.")
    st.stop()

model = load_model()

threshold = st.sidebar.slider(
    "Fraud threshold",
    min_value=0.05,
    max_value=0.95,
    value=0.50,
    step=0.05,
    help="A transaction is flagged as fraud if its fraud probability is at or above this value. "
    "Lower = catch more fraud but more false alarms. Higher = fewer false alarms but more missed fraud.",
)
st.sidebar.markdown(
    "**Precision vs recall**\n\n"
    "- Lower threshold: higher recall, lower precision\n"
    "- Higher threshold: higher precision, lower recall"
)

tab_single, tab_batch = st.tabs(["Single transaction", "Upload CSV"])

# ---------------------------------------------------------------
# Tab 1: single transaction
# ---------------------------------------------------------------
with tab_single:
    examples = load_examples()

    def load_example(label):
        row = examples[examples["Class"] == label].sample(1).iloc[0]
        for f in FEATURES:
            st.session_state[f] = float(row[f])

    def reset_values():
        for f in FEATURES:
            st.session_state[f] = 0.0

    for f in FEATURES:
        st.session_state.setdefault(f, 0.0)

    if examples is not None:
        c1, c2, c3 = st.columns(3)
        c1.button("Load random legitimate example", on_click=load_example, args=(0,))
        c2.button("Load random fraud example", on_click=load_example, args=(1,))
        c3.button("Reset", on_click=reset_values)
    else:
        st.info(
            "Put `creditcard.csv` in this folder to enable example buttons. "
            "You can still enter values manually."
        )

    col_a, col_b = st.columns(2)
    col_a.number_input("Time (seconds since first transaction)", key="Time", format="%.2f")
    col_b.number_input("Amount", key="Amount", format="%.2f", min_value=0.0)

    with st.expander("Anonymized features V1 to V28"):
        cols = st.columns(4)
        for i in range(1, 29):
            cols[(i - 1) % 4].number_input(f"V{i}", key=f"V{i}", format="%.4f")

    if st.button("Predict", type="primary"):
        row = pd.DataFrame([{f: st.session_state[f] for f in FEATURES}])
        prob = float(model.predict_proba(row)[0, 1])

        st.metric("Fraud probability", f"{prob:.1%}")
        st.progress(min(max(prob, 0.0), 1.0))
        if prob >= threshold:
            st.error("🚨 Flagged as FRAUD")
        else:
            st.success("✅ Looks legitimate")

# ---------------------------------------------------------------
# Tab 2: batch scoring
# ---------------------------------------------------------------
with tab_batch:
    st.write(
        "Upload a CSV with columns `Time`, `V1`..`V28`, `Amount` "
        "(an optional `Class` column is ignored)."
    )
    uploaded = st.file_uploader("CSV file", type="csv")

    if uploaded is not None:
        data = pd.read_csv(uploaded)
        missing = [f for f in FEATURES if f not in data.columns]

        if missing:
            st.error(f"Missing columns: {', '.join(missing)}")
        else:
            probs = model.predict_proba(data[FEATURES])[:, 1]
            result = data.copy()
            result["fraud_probability"] = probs
            result["flagged_fraud"] = (probs >= threshold).astype(int)

            m1, m2 = st.columns(2)
            m1.metric("Transactions scored", f"{len(result):,}")
            m2.metric("Flagged as fraud", f"{int(result['flagged_fraud'].sum()):,}")

            st.dataframe(
                result.sort_values("fraud_probability", ascending=False).head(200),
                use_container_width=True,
            )
            st.download_button(
                "Download results as CSV",
                result.to_csv(index=False).encode("utf-8"),
                file_name="fraud_predictions.csv",
                mime="text/csv",
            )