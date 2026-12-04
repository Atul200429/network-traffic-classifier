import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ART = "artifacts"

st.set_page_config(page_title="Network Traffic Classifier", page_icon="🛡️", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(f"{ART}/best_model.joblib")


@st.cache_data
def load_meta():
    with open(f"{ART}/model_meta.json") as f:
        return json.load(f)


@st.cache_data
def load_sample():
    return pd.read_csv(f"{ART}/sample_traffic.csv")


model = load_model()
meta = load_meta()
sample = load_sample()
features = meta["features"]
stats = meta["feature_stats"]


def predict(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    X = df[features].astype("float64")

    classes = list(model.classes_)
    suspicious_index = classes.index(1)

    proba = model.predict_proba(X)[:, suspicious_index]

    out = df.copy()
    out["Suspicious_probability"] = proba.round(4)
    out["Prediction"] = np.where(
        proba >= threshold,
        "SUSPICIOUS",
        "NORMAL"
    )

    return out


# ---------------- Header ----------------
st.title("🛡️ Network Traffic Analysis & Classification System")
st.caption(
    "Classifies network flows as NORMAL or SUSPICIOUS using a machine-learning model "
    "trained on CIC-IDS2017. Academic prototype, not a production IDS."
)

with st.sidebar:
    st.header("Settings")
    st.write(f"**Active model:** {meta['best_model']}")
    threshold = st.slider(
        "Suspicious threshold", 0.05, 0.95, 0.50, 0.05,
        help="Lower value = catches more attacks (higher recall) but more false alarms.",
    )
    st.markdown("---")
    st.write("**Features used:**", len(features))
    with st.expander("Show feature list"):
        for f in features:
            st.write("•", f)

tab1, tab2, tab3 = st.tabs(["🔍 Classify traffic", "📊 Model performance", "ℹ️ About"])

# ---------------- Tab 1: Classify ----------------
with tab1:
    mode = st.radio("Input method", ["Upload CSV", "Manual entry"], horizontal=True)

    if mode == "Upload CSV":
        st.write("Upload a CSV of network flows (CIC-IDS2017 column names). "
                 "Don't have one? Download the sample below and upload it back.")
        st.download_button(
            "⬇️ Download sample_traffic.csv",
            data=sample.to_csv(index=False),
            file_name="sample_traffic.csv",
            mime="text/csv",
        )
        up = st.file_uploader("Upload CSV", type=["csv"])
        if up is not None:
            try:
                df = pd.read_csv(up, encoding="latin-1", low_memory=False)
                df.columns = df.columns.str.strip()
                missing = [c for c in features if c not in df.columns]
                if missing:
                    st.error(f"Missing required columns: {missing}")
                else:
                    if len(df) > 200_000:
                        st.warning("File is large; using the first 200,000 rows.")
                        df = df.head(200_000)
                    df[features] = df[features].replace([np.inf, -np.inf], np.nan)
                    before = len(df)
                    df = df.dropna(subset=features).reset_index(drop=True)
                    if before != len(df):
                        st.info(f"Removed {before - len(df)} rows with missing/infinite values.")

                    res = predict(df, threshold)
                    n_susp = int((res["Prediction"] == "SUSPICIOUS").sum())
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Total flows", f"{len(res):,}")
                    c2.metric("Suspicious", f"{n_susp:,}")
                    c3.metric("Suspicious %", f"{100 * n_susp / max(len(res), 1):.1f}%")

                    st.subheader("Results")
                    show_only = st.checkbox("Show only SUSPICIOUS rows")
                    view = res[res["Prediction"] == "SUSPICIOUS"] if show_only else res
                    first = ["Prediction", "Suspicious_probability"]
                    st.dataframe(view[first + [c for c in view.columns if c not in first]].head(1000))

                    if "Attack_Type" in res.columns:
                        st.subheader("Predictions vs actual attack type (if provided in file)")
                        st.dataframe(pd.crosstab(res["Attack_Type"], res["Prediction"]))

                    st.download_button(
                        "⬇️ Download results CSV",
                        data=res.to_csv(index=False),
                        file_name="classification_results.csv",
                        mime="text/csv",
                    )
            except Exception as e:
                st.error(f"Could not process file: {e}")

    else:
        st.write("Enter feature values for one flow, or load a real example.")

        def load_example(kind):
            if kind == "NORMAL":
                sub = sample[sample["Attack_Type"] == "BENIGN"]
            else:
                sub = sample[sample["Attack_Type"] != "BENIGN"]
            row = sub.sample(1).iloc[0]
            for f in features:
                st.session_state[f"f_{f}"] = float(row[f])

        for f in features:
            if f"f_{f}" not in st.session_state:
                st.session_state[f"f_{f}"] = float(stats[f]["median"])

        b1, b2, _ = st.columns([1, 1, 3])
        b1.button("Load a NORMAL example", on_click=load_example, args=("NORMAL",))
        b2.button("Load a SUSPICIOUS example", on_click=load_example, args=("SUSPICIOUS",))

        cols = st.columns(4)
        for i, f in enumerate(features):
            cols[i % 4].number_input(f, key=f"f_{f}", format="%.4f")

        if st.button("Classify this flow", type="primary"):
            row = pd.DataFrame([{f: st.session_state[f"f_{f}"] for f in features}])
            res = predict(row, threshold)
            label = res.loc[0, "Prediction"]
            p = float(res.loc[0, "Suspicious_probability"])
            if label == "SUSPICIOUS":
                st.error(f"⚠️ SUSPICIOUS (probability {p:.1%})")
            else:
                st.success(f"✅ NORMAL (suspicious probability {p:.1%})")
            st.caption(
                "A SUSPICIOUS prediction means the pattern resembles attack traffic seen in "
                "training data. It is not proof of a real security incident."
            )

# ---------------- Tab 2: Performance ----------------
with tab2:
    st.subheader("Model comparison (positive class = SUSPICIOUS)")
    comp = pd.read_csv(f"{ART}/model_comparison.csv")
    st.dataframe(comp)
    st.bar_chart(comp.set_index("Model")[["Precision", "Recall", "F1"]])

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Confusion matrices")
        st.image(f"{ART}/confusion_matrices.png")
    with c2:
        st.subheader("Top feature importances")
        st.image(f"{ART}/feature_importance.png")

    st.subheader(f"Detection rate per attack type ({meta['best_model']})")
    pa = pd.read_csv(f"{ART}/per_attack_detection.csv")
    st.dataframe(pa)
    st.caption("Attack types with very few test samples (e.g. Infiltration, SQL Injection) "
               "have unreliable detection rates.")

# ---------------- Tab 3: About ----------------
with tab3:
    st.markdown(
        """
**Project:** Network Traffic Analysis and Classification System for Detecting Suspicious Network Activity
**Institution:** COER University, Roorkee (B.Tech CSE)
**Dataset:** CIC-IDS2017 (MachineLearningCSV flows). BENIGN → NORMAL, all attacks → SUSPICIOUS.
**Models compared:** Logistic Regression, Decision Tree, Random Forest, SVM.
**Pipeline:** cleaning → feature selection (correlation + RF importance) → train/test split → training → evaluation.

**Limitations**
- Trained on a laboratory dataset; results on other networks may differ.
- Unknown (zero-day) attacks may not be detected.
- Flow-level features only; no packet-payload inspection.
- Not a replacement for a production IDS/IPS.
        """
    )
