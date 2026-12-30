from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st

BASE_DIR = Path(__file__).parent
MODEL_PATH = next(
    (
        path
        for path in (
            BASE_DIR / "models" / "model.pkl",
            BASE_DIR / "insurance_claim.pkl",
        )
        if path.exists()
    ),
    BASE_DIR / "models" / "model.pkl",
)
PROFILE_PATH = BASE_DIR / "assets" / "okezie-profile.jpg"
EXPECTED_FEATURES = ["Age", "Injury", "Claim_Amount"]
EXPECTED_CLASSES = ["No", "Yes"]

st.set_page_config(
    page_title="Okezie | Claims Intelligence",
    page_icon="◆",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading the risk model...")
def load_model(path: Path):
    if not path.exists():
        raise FileNotFoundError(
            "Model artifact not found. Ensure models/model.pkl is committed "
            "to the repository."
        )
    model = joblib.load(path)
    if not hasattr(model, "predict"):
        raise TypeError("The loaded artifact does not implement predict().")
    return model


def get_features(model) -> list[str]:
    if hasattr(model, "feature_names_in_"):
        return [str(feature) for feature in model.feature_names_in_]
    return EXPECTED_FEATURES


def get_classes(model) -> list[str]:
    if hasattr(model, "classes_"):
        return [str(label) for label in model.classes_]
    return EXPECTED_CLASSES


def prepare_batch_df(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    missing = [column for column in features if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    prepared = df[features].apply(pd.to_numeric, errors="coerce")
    if prepared.isna().any().any():
        raise ValueError(
            "The batch contains missing or non-numeric values in required columns."
        )
    return prepared


st.markdown(
    """
    <style>
    :root {
        --navy: #07182f;
        --blue: #1d4ed8;
        --cyan: #38bdf8;
        --ink: #0f172a;
        --muted: #64748b;
        --surface: rgba(255, 255, 255, 0.94);
    }
    .stApp {
        background:
            radial-gradient(circle at 92% 4%, rgba(56,189,248,.14), transparent 22rem),
            linear-gradient(145deg, #eef4fb 0%, #f8fafc 48%, #edf3f9 100%);
        color: var(--ink);
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #07182f 0%, #0b2341 100%);
        border-right: 1px solid rgba(255,255,255,.08);
    }
    [data-testid="stSidebar"] * { color: #e8eef7 !important; }
    [data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.12); }
    [data-testid="stSidebar"] [data-testid="stImage"] img {
        width: 112px !important;
        height: 112px !important;
        border-radius: 999px;
        object-position: center 22%;
        object-fit: cover;
        border: 4px solid rgba(255,255,255,.16);
        box-shadow: 0 16px 35px rgba(0,0,0,.28);
        margin: 8px auto 4px auto;
    }
    .main .block-container {
        max-width: 1180px;
        padding-top: 2.2rem;
        padding-bottom: 3rem;
    }
    .hero {
        position: relative;
        overflow: hidden;
        background: linear-gradient(118deg, #091d38 0%, #102e55 58%, #15558a 100%);
        border-radius: 22px;
        padding: 28px 32px;
        color: white;
        box-shadow: 0 18px 45px rgba(15, 40, 78, .16);
        margin-bottom: 20px;
    }
    .hero::after {
        content: "";
        position: absolute;
        width: 280px;
        height: 280px;
        right: -70px;
        top: -150px;
        border: 1px solid rgba(255,255,255,.14);
        border-radius: 50%;
        box-shadow: 0 0 0 38px rgba(255,255,255,.025), 0 0 0 76px rgba(255,255,255,.018);
    }
    .eyebrow {
        color: #93c5fd;
        font-size: 12px;
        font-weight: 800;
        letter-spacing: .16em;
        text-transform: uppercase;
    }
    .hero h1 {
        margin: 7px 0 8px;
        font-size: 34px;
        line-height: 1.12;
        letter-spacing: -.035em;
    }
    .hero p {
        color: #cfdbeb;
        max-width: 680px;
        margin: 0;
        font-size: 15px;
    }
    .status-chip {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        border: 1px solid rgba(255,255,255,.13);
        background: rgba(255,255,255,.08);
        border-radius: 999px;
        padding: 7px 11px;
        margin-top: 18px;
        font-size: 12px;
        color: #dbeafe;
    }
    .status-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #34d399;
        box-shadow: 0 0 12px #34d399;
    }
    .panel {
        background: var(--surface);
        border: 1px solid #dde6f1;
        border-radius: 16px;
        padding: 20px;
        box-shadow: 0 8px 28px rgba(51,65,85,.055);
    }
    .panel-title {
        font-size: 17px;
        font-weight: 760;
        color: #15233a;
        margin-bottom: 4px;
    }
    .panel-caption {
        color: var(--muted);
        font-size: 13px;
        margin-bottom: 15px;
    }
    [data-testid="stMetric"] {
        background: white;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 15px;
        box-shadow: 0 7px 22px rgba(51,65,85,.045);
    }
    [data-testid="stMetricLabel"] { color: #64748b; }
    [data-testid="stMetricValue"] { color: #0f2748; }
    div.stButton > button {
        border-radius: 10px;
        min-height: 46px;
        border: 1px solid #dbe4ef;
        font-weight: 750;
    }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #1d4ed8, #2563eb);
        border: none;
        box-shadow: 0 9px 20px rgba(37,99,235,.18);
    }
    [data-testid="stTabs"] [role="tablist"] {
        border-bottom: 1px solid #dde6f1;
        gap: 18px;
    }
    [data-testid="stTabs"] [role="tab"] {
        padding: 10px 2px 13px;
        font-weight: 700;
    }
    [data-testid="stTabs"] [aria-selected="true"] { color: #1d4ed8; }
    [data-testid="stFileUploader"] {
        background: white;
        border: 1px dashed #b8c7db;
        border-radius: 14px;
        padding: 10px;
    }
    .result-card {
        border: 1px solid #dfe7f1;
        border-radius: 16px;
        background: white;
        padding: 22px;
    }
    .result-label {
        color: #64748b;
        font-size: 12px;
        text-transform: uppercase;
        letter-spacing: .12em;
        font-weight: 800;
    }
    .result-value {
        font-size: 28px;
        font-weight: 820;
        margin: 5px 0 10px;
        color: #0f2748;
    }
    .low { color: #059669; }
    .high { color: #dc2626; }
    .neutral { color: #d97706; }
    .disclaimer {
        color: #94a3b8;
        font-size: 11px;
        margin-top: 18px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    if PROFILE_PATH.exists():
        st.image(str(PROFILE_PATH), width=112)
    st.markdown(
        "<h3 style='text-align:center;margin:8px 0 0;'>Okezie</h3>"
        "<p style='text-align:center;color:#9fb2cc;font-size:13px;margin:2px 0 18px;'>"
        "Claims Intelligence</p>",
        unsafe_allow_html=True,
    )
    st.divider()
    st.caption("MODEL STATUS")
    st.markdown(
        "<span style='color:#34d399;font-weight:700;'>●  Operational</span>",
        unsafe_allow_html=True,
    )
    st.caption("RISK ENGINE")
    st.markdown("**Logistic Regression**")

try:
    model = load_model(MODEL_PATH)
except Exception as exc:
    st.error(f"Unable to initialize the model: {exc}")
    st.stop()

features = get_features(model)
classes = get_classes(model)
trained_version = getattr(model, "_sklearn_version", "unknown")

st.markdown(
    """
    <section class="hero">
        <div class="eyebrow">Insurance Decision Intelligence</div>
        <h1>Claims Risk Assessment</h1>
        <p>Evaluate claim eligibility with transparent model outputs and
        probability-based decision support.</p>
        <div class="status-chip"><span class="status-dot"></span>
        Live model · Analysis-ready
        </div>
    </section>
    """,
    unsafe_allow_html=True,
)

single_tab, batch_tab, model_tab = st.tabs(
    ["Risk Assessment", "Batch Analysis", "Model Details"]
)

with single_tab:
    left, right = st.columns([1.55, 0.85], gap="large")

    with left:
        st.markdown(
            '<div class="panel"><div class="panel-title">Applicant information</div>'
            '<div class="panel-caption">Enter claim details for a single assessment.</div>',
            unsafe_allow_html=True,
        )
        claimant = st.text_input("Claimant or reference", placeholder="e.g. CLM-2026-001")
        c1, c2 = st.columns(2)
        with c1:
            age = st.number_input(
                "Age",
                min_value=0.0,
                max_value=120.0,
                value=35.0,
                step=1.0,
            )
        with c2:
            injury_option = st.selectbox(
                "Injury classification",
                options=[
                    ("No recorded injury", 0.0),
                    ("Minor injury", 1.0),
                    ("Moderate injury", 2.0),
                    ("Severe injury", 3.0),
                ],
                format_func=lambda item: item[0],
            )
            injury = injury_option[1]

        claim_amount = st.number_input(
            "Claim amount (USD)",
            min_value=0.0,
            max_value=10_000_000.0,
            value=2500.0,
            step=100.0,
        )
        st.markdown("</div>", unsafe_allow_html=True)

        predict_col, clear_col = st.columns([2, 1])
        with predict_col:
            predict_clicked = st.button(
                "Run risk assessment",
                type="primary",
                use_container_width=True,
            )
        with clear_col:
            clear_clicked = st.button(
                "Reset",
                use_container_width=True,
            )
        if clear_clicked:
            st.rerun()

    with right:
        st.markdown(
            '<div class="panel"><div class="panel-title">Decision output</div>'
            '<div class="panel-caption">Automated model assessment</div>',
            unsafe_allow_html=True,
        )

        if predict_clicked:
            row_map = {
                "Age": age,
                "Injury": injury,
                "Claim_Amount": claim_amount,
            }
            input_df = pd.DataFrame(
                [[row_map.get(feature, 0.0) for feature in features]],
                columns=features,
            )
            prediction = model.predict(input_df)[0]

            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(input_df)[0]
                class_probs = dict(zip(classes, probabilities))
            else:
                class_probs = {str(prediction): 1.0}

            yes_label = next(
                (label for label in classes if str(label).lower() in ("yes", "1", "true")),
                classes[-1] if classes else str(prediction),
            )
            probability = float(class_probs.get(yes_label, 0.0))
            result_text = str(prediction)
            if probability >= 0.70:
                result_class = "high"
                risk_text = "High claim likelihood"
            elif probability >= 0.40:
                result_class = "neutral"
                risk_text = "Moderate claim likelihood"
            else:
                result_class = "low"
                risk_text = "Low claim likelihood"

            st.markdown(
                f'<div class="result-card">'
                f'<div class="result-label">Predicted outcome</div>'
                f'<div class="result-value {result_class}">{risk_text}</div>'
                f'<strong>Claim class:</strong> {result_text}<br>'
                f'<strong>Claim confidence:</strong> {probability:.1%}'
                f'</div>',
                unsafe_allow_html=True,
            )
            st.progress(
                min(max(probability, 0.0), 1.0),
                text=f"Claim likelihood: {probability:.1%}",
            )

            if claimant:
                st.caption(f"Reference: {claimant}")
        else:
            st.markdown(
                '<div class="result-card"><div class="result-label">'
                "Status</div><div class=\"result-value neutral\">Awaiting assessment</div>"
                "Submit applicant details to generate an output.</div>",
                unsafe_allow_html=True,
            )

        st.markdown("</div>", unsafe_allow_html=True)

with batch_tab:
    st.markdown(
        '<div class="panel"><div class="panel-title">Batch claim analysis</div>'
        f'<div class="panel-caption">Upload a CSV containing: '
        f'<code>{", ".join(features)}</code></div>',
        unsafe_allow_html=True,
    )
    uploaded = st.file_uploader(
        "Upload claim data",
        type=["csv"],
        help="The file must include all model feature columns.",
    )
    if uploaded is not None:
        try:
            raw_df = pd.read_csv(uploaded)
            prepared = prepare_batch_df(raw_df, features)
            predictions = model.predict(prepared)
            results = raw_df.copy()
            results["predicted_class"] = predictions

            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(prepared)
                for index, label in enumerate(classes):
                    results[f"probability_{label}"] = probabilities[:, index]

            m1, m2, m3 = st.columns(3)
            m1.metric("Records analyzed", f"{len(results):,}")
            yes_count = int(sum(str(value).lower() in ("yes", "1", "true") for value in predictions))
            m2.metric("Positive outcomes", f"{yes_count:,}")
            m3.metric("Share positive", f"{yes_count / len(results):.1%}" if len(results) else "0.0%")
            st.dataframe(results, use_container_width=True, hide_index=True)
            st.download_button(
                "Download assessment report",
                data=results.to_csv(index=False).encode("utf-8"),
                file_name="claims_risk_assessment.csv",
                mime="text/csv",
                use_container_width=True,
            )
        except Exception as exc:
            st.error(str(exc))
    st.markdown("</div>", unsafe_allow_html=True)

with model_tab:
    m1, m2, m3 = st.columns(3)
    m1.metric("Algorithm", type(model).__name__)
    m2.metric("Input features", len(features))
    m3.metric("Runtime", f"scikit-learn {sklearn.__version__}")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            '<div class="panel"><div class="panel-title">Feature specification</div>',
            unsafe_allow_html=True,
        )
        st.dataframe(
            pd.DataFrame({"Feature": features, "Type": ["Numeric"] * len(features)}),
            use_container_width=True,
            hide_index=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with c2:
        st.markdown(
            '<div class="panel"><div class="panel-title">Output classes</div>',
            unsafe_allow_html=True,
        )
        st.dataframe(
            pd.DataFrame({"Class": classes}),
            use_container_width=True,
            hide_index=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    if hasattr(model, "coef_"):
        st.markdown(
            '<div class="panel"><div class="panel-title">Learned coefficients</div>'
            '<div class="panel-caption">Relative model parameters used for scoring.</div>',
            unsafe_allow_html=True,
        )
        coef = np.asarray(model.coef_)
        if coef.ndim == 1:
            coef_df = pd.DataFrame({"feature": features, "coefficient": coef})
        else:
            coef_df = pd.DataFrame(coef.T, index=features)
            coef_df.columns = classes[: coef.shape[0]]
            coef_df = coef_df.reset_index().rename(columns={"index": "feature"})
        st.dataframe(coef_df, use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)

st.markdown(
    '<p class="disclaimer">Decision-support tool only. Final claim decisions '
    "remain subject to policy, regulatory, and professional review.</p>",
    unsafe_allow_html=True,
)
