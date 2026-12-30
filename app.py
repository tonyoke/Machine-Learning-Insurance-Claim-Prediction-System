from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st

BASE_DIR = Path(__file__).parent
MODEL_CANDIDATES = (
    BASE_DIR / "models" / "model.pkl",
    BASE_DIR / "insurance_claim.pkl",
)
MODEL_PATH = next(
    (path for path in MODEL_CANDIDATES if path.exists()),
    BASE_DIR / "models" / "model.pkl",
)
EXPECTED_FEATURES = ["Age", "Injury", "Claim_Amount"]
EXPECTED_CLASSES = ["No", "Yes"]

st.set_page_config(
    page_title="Logistic Claim Classifier",
    page_icon="📊",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading model artifact...")
def load_model(path: Path):
    if not path.exists():
        raise FileNotFoundError(
            "Model artifact not found. Ensure 'models/model.pkl' or "
            "'insurance_claim.pkl' is committed to the repository."
        )
    model = joblib.load(path)
    if not hasattr(model, "predict"):
        raise TypeError("Loaded artifact does not implement a .predict() method.")
    return model


def get_features(model) -> list[str]:
    if hasattr(model, "feature_names_in_"):
        return [str(f) for f in model.feature_names_in_]
    return EXPECTED_FEATURES


def get_classes(model) -> list[str]:
    if hasattr(model, "classes_"):
        return [str(c) for c in model.classes_]
    return EXPECTED_CLASSES


def prepare_batch_df(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    missing = [col for col in features if col not in df.columns]
    if missing:
        raise ValueError(f"Uploaded CSV is missing required columns: {missing}")
    X = df[features].apply(pd.to_numeric, errors="coerce")
    if X.isna().any().any():
        raise ValueError(
            "Batch input contains non-numeric or missing values in required feature columns."
        )
    return X


st.title("Logistic Claim Classifier")
st.caption("Production inference UI for a scikit-learn LogisticRegression model")

try:
    model = load_model(MODEL_PATH)
except Exception as exc:
    st.error(f"Failed to load model: {exc}")
    st.stop()

features = get_features(model)
classes = get_classes(model)
trained_version = getattr(model, "_sklearn_version", "unknown")

if trained_version != "unknown" and sklearn.__version__ != trained_version:
    st.warning(
        f"Runtime scikit-learn ({sklearn.__version__}) differs from model "
        f"training version ({trained_version}). Verify predictions before production use."
    )

with st.sidebar:
    st.header("Model Metadata")
    st.write(f"**Estimator:** `{type(model).__name__}`")
    st.write(f"**Features:** `{', '.join(features)}`")
    st.write(f"**Classes:** `{', '.join(classes)}`")
    st.write(f"**Saved sklearn version:** `{trained_version}`")
    st.write(f"**Runtime sklearn version:** `{sklearn.__version__}`")

tab_single, tab_batch, tab_inspect = st.tabs(
    ["Single Prediction", "Batch CSV Scoring", "Model Inspector"]
)

with tab_single:
    st.subheader("Single Record Inference")
    col1, col2, col3 = st.columns(3)
    with col1:
        age = st.number_input("Age", min_value=0.0, value=35.0, step=1.0)
    with col2:
        injury = st.number_input(
            "Injury (numeric encoding)", min_value=0.0, value=1.0, step=1.0
        )
    with col3:
        claim_amount = st.number_input(
            "Claim_Amount", min_value=0.0, value=2500.0, step=100.0
        )

    if st.button("Predict", type="primary"):
        row_map = {
            "Age": age,
            "Injury": injury,
            "Claim_Amount": claim_amount,
        }
        ordered_row = [[row_map.get(col, 0.0) for col in features]]
        input_df = pd.DataFrame(ordered_row, columns=features)
        pred_label = model.predict(input_df)[0]
        st.metric(label="Predicted Class", value=str(pred_label))

        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(input_df)[0]
            prob_df = pd.DataFrame({"class": classes, "probability": probs})
            st.dataframe(prob_df, use_container_width=True, hide_index=True)

with tab_batch:
    st.subheader("Batch Scoring via CSV")
    st.write(f"Required columns: `{', '.join(features)}`")
    uploaded = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded is not None:
        try:
            raw_df = pd.read_csv(uploaded)
            X_batch = prepare_batch_df(raw_df, features)
            preds = model.predict(X_batch)

            result_df = raw_df.copy()
            result_df["predicted_class"] = preds

            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(X_batch)
                for idx, cls_name in enumerate(classes):
                    result_df[f"prob_{cls_name}"] = probs[:, idx]

            st.dataframe(result_df, use_container_width=True)
            st.download_button(
                label="Download Predictions CSV",
                data=result_df.to_csv(index=False).encode("utf-8"),
                file_name="predictions.csv",
                mime="text/csv",
            )
        except Exception as exc:
            st.error(f"Batch scoring failed: {exc}")

with tab_inspect:
    st.subheader("Learned Parameters")
    if hasattr(model, "intercept_"):
        st.write(f"**Intercept:** `{np.asarray(model.intercept_).ravel()}`")
    if hasattr(model, "coef_"):
        coef_arr = np.asarray(model.coef_)
        if coef_arr.ndim == 1:
            coef_df = pd.DataFrame({"feature": features, "coefficient": coef_arr})
        else:
            coef_df = pd.DataFrame(
                coef_arr.T, index=features, columns=classes[: coef_arr.shape[0]]
            )
            coef_df.index.name = "feature"
            coef_df = coef_df.reset_index()
        st.dataframe(coef_df, use_container_width=True, hide_index=True)