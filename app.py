"""Smart Drug Risk Agent

# 1. Project Overview
An intelligent AI system that takes Drug A and Drug B, predicts interaction risk,
explains the decision, forecasts future dangerous cases, and triggers real SMTP
alerts when danger is predicted and future risk is increasing.
"""

from __future__ import annotations

import base64
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

from utils.alerts import send_email_alert
from utils.data_loader import dataset_description, load_datasets
from utils.explainability import compute_shap_importance, shap_plot
from utils.forecasting import forecast_plot
from utils.pipeline import infer_pair, load_or_train_pipeline
from utils.preprocessing import clean_ddi_data
from utils.scoring import compute_scores


load_dotenv()


BACKGROUND_IMAGE_CANDIDATES = [
    Path(__file__).resolve().parent
    / "Pin by Ashwin Raj on Set Wallpapers _ Science drawing, Science poster, Chemistry posters.jpg",
    Path(__file__).resolve().parent.parent
    / "Pin by Ashwin Raj on Set Wallpapers _ Science drawing, Science poster, Chemistry posters.jpg",
]
BACKGROUND_IMAGE_PATH = next((path for path in BACKGROUND_IMAGE_CANDIDATES if path.exists()), None)
BACKGROUND_IMAGE_CSS = (
    f'url("data:image/jpeg;base64,{base64.b64encode(BACKGROUND_IMAGE_PATH.read_bytes()).decode("utf-8")}")'
    if BACKGROUND_IMAGE_PATH
    else """
        radial-gradient(circle at top left, rgba(34, 211, 238, 0.14), transparent 32rem),
        radial-gradient(circle at top right, rgba(168, 85, 247, 0.12), transparent 34rem),
        linear-gradient(135deg, #030712 0%, #07111f 52%, #090b16 100%)
    """
)


st.set_page_config(page_title="Smart Drug Risk Agent", page_icon="💊", layout="wide")

st.markdown(
    """
    <style>
    :root {
        --bg: #050816;
        --panel: rgba(255, 255, 255, 0.05);
        --line: rgba(120, 220, 255, 0.18);
        --cyan: #22d3ee;
        --purple: #a855f7;
        --green: #34d399;
        --yellow: #facc15;
        --red: #fb7185;
        --text: #e5edf7;
        --muted: #9aa8bd;
    }

    .stApp {
        background-image: __BACKGROUND_IMAGE_CSS__;
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
        background-repeat: no-repeat;
        color: var(--text);
    }

    .stApp::before {
        content: "";
        position: fixed;
        inset: 0;
        z-index: 0;
        pointer-events: none;
        background: rgba(0, 0, 0, 0.6);
    }

    .stApp > * {
        position: relative;
        z-index: 1;
    }

    [data-testid="stAppViewContainer"],
    [data-testid="stHeader"],
    [data-testid="stToolbar"] {
        background: transparent;
    }

    .block-container {
        padding-top: 2.1rem;
        padding-bottom: 3rem;
        max-width: 1380px;
    }

    section[data-testid="stSidebar"] {
        background:
            linear-gradient(180deg, rgba(10, 16, 32, 0.84), rgba(3, 7, 18, 0.88)),
            radial-gradient(circle at top, rgba(34, 211, 238, 0.16), transparent 22rem);
        border-right: 1px solid rgba(34, 211, 238, 0.16);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        height: 100vh;
        overflow-y: auto;
    }

    section[data-testid="stSidebar"] > div {
        height: 100vh;
        overflow-y: auto;
    }

    section[data-testid="stSidebar"] .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3 {
        letter-spacing: 0;
    }

    h1 {
        font-size: 2.45rem !important;
        font-weight: 850 !important;
        color: #f8fbff;
    }

    h2, h3 {
        color: #f4f7fb;
    }

    .hero {
        position: relative;
        overflow: hidden;
        padding: 1.55rem 1.6rem;
        margin-bottom: 1.25rem;
        border: 1px solid rgba(34, 211, 238, 0.18);
        border-radius: 18px;
        background:
            linear-gradient(135deg, rgba(15, 23, 42, 0.62), rgba(8, 13, 28, 0.54)),
            linear-gradient(90deg, rgba(34, 211, 238, 0.10), rgba(168, 85, 247, 0.10));
        box-shadow: 0 22px 70px rgba(0, 0, 0, 0.36), inset 0 1px 0 rgba(255, 255, 255, 0.04);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
    }

    .hero-kicker {
        color: var(--cyan);
        font-size: 0.78rem;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 0.45rem;
    }

    .hero-title {
        font-size: clamp(2rem, 4vw, 3.45rem);
        line-height: 1.02;
        font-weight: 900;
        color: #ffffff;
        margin-bottom: 0.75rem;
    }

    .hero-copy {
        max-width: 880px;
        color: #b9c5d8;
        font-size: 1.02rem;
        line-height: 1.65;
    }

    .section-card {
        position: relative;
        padding: 1.15rem 1.2rem 1.25rem;
        margin: 0.95rem 0 1.15rem;
        border-radius: 16px;
        border: 1px solid var(--line);
        background: linear-gradient(180deg, var(--panel), rgba(8, 13, 28, 0.34));
        box-shadow: 0 18px 54px rgba(0, 0, 0, 0.30), 0 0 22px rgba(34, 211, 238, 0.05);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        transition: transform 180ms ease, border-color 180ms ease, box-shadow 180ms ease;
    }

    .section-card:hover {
        transform: translateY(-1px);
        border-color: rgba(34, 211, 238, 0.34);
        box-shadow: 0 20px 60px rgba(0, 0, 0, 0.34), 0 0 26px rgba(168, 85, 247, 0.08);
    }

    .section-title {
        display: flex;
        align-items: center;
        gap: 0.6rem;
        margin: 1.1rem 0 0.8rem;
        color: #f8fbff;
        font-size: 1.32rem;
        font-weight: 850;
    }

    .section-card .section-title {
        margin-top: 0;
    }

    .section-subtitle {
        margin-top: -0.35rem;
        margin-bottom: 1rem;
        color: var(--muted);
        font-size: 0.94rem;
    }

    .summary-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.85rem;
    }

    .mini-card, .status-box, .overview-item {
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 14px;
        padding: 0.95rem 1rem;
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
    }

    .mini-label {
        color: var(--muted);
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 0.35rem;
    }

    .mini-value {
        color: #ffffff;
        font-size: 1.1rem;
        font-weight: 800;
        overflow-wrap: anywhere;
    }

    .risk-chip {
        display: inline-flex;
        align-items: center;
        border-radius: 999px;
        padding: 0.34rem 0.72rem;
        font-weight: 850;
        font-size: 0.86rem;
        border: 1px solid currentColor;
        margin-top: 0.55rem;
    }

    .stProgress {
        margin-top: 0.85rem;
    }

    .safe { color: var(--green); background: rgba(52, 211, 153, 0.10); }
    .risky { color: var(--yellow); background: rgba(250, 204, 21, 0.11); }
    .danger { color: var(--red); background: rgba(251, 113, 133, 0.12); }

    .status-box.success {
        border-color: rgba(52, 211, 153, 0.42);
        background: linear-gradient(135deg, rgba(52, 211, 153, 0.16), rgba(15, 23, 42, 0.66));
        color: #d1fae5;
    }

    .status-box.warning {
        border-color: rgba(250, 204, 21, 0.46);
        background: linear-gradient(135deg, rgba(250, 204, 21, 0.15), rgba(15, 23, 42, 0.66));
        color: #fef3c7;
    }

    .status-box.danger-box {
        border-color: rgba(251, 113, 133, 0.48);
        background: linear-gradient(135deg, rgba(251, 113, 133, 0.16), rgba(15, 23, 42, 0.66));
        color: #ffe4e6;
    }

    .status-title {
        font-weight: 850;
        margin-bottom: 0.35rem;
    }

    .muted {
        color: var(--muted);
    }

    div[data-testid="stMetric"] {
        border: 1px solid rgba(34, 211, 238, 0.17);
        border-radius: 16px;
        padding: 1rem 1.05rem;
        background: linear-gradient(180deg, rgba(255, 255, 255, 0.07), rgba(10, 15, 31, 0.48));
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.04), 0 14px 36px rgba(0, 0, 0, 0.24);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
    }

    div[data-testid="stMetric"] label {
        color: var(--muted) !important;
    }

    div[data-testid="stMetricValue"] {
        color: #ffffff;
        font-weight: 850;
    }

    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, var(--green), var(--cyan), var(--purple));
    }

    .stButton > button {
        border: 0;
        border-radius: 12px;
        padding: 0.78rem 1rem;
        font-weight: 850;
        color: #03111c;
        background: linear-gradient(135deg, var(--cyan), #7dd3fc 48%, var(--purple));
        box-shadow: 0 12px 34px rgba(34, 211, 238, 0.22);
        transition: transform 160ms ease, box-shadow 160ms ease, filter 160ms ease;
    }

    .stButton > button:hover {
        transform: translateY(-1px);
        filter: brightness(1.08);
        box-shadow: 0 16px 40px rgba(168, 85, 247, 0.26);
    }

    div[data-testid="stDataFrame"] {
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 14px;
        overflow: hidden;
        box-shadow: 0 12px 30px rgba(0, 0, 0, 0.22);
    }

    div[data-testid="stExpander"] {
        border: 1px solid rgba(34, 211, 238, 0.16);
        border-radius: 14px;
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
    }

    .sidebar-brand {
        padding: 0.9rem 0 1rem;
    }

    .sidebar-title {
        font-size: 1.35rem;
        font-weight: 900;
        color: #ffffff;
    }

    .sidebar-caption {
        color: var(--muted);
        line-height: 1.55;
        margin-top: 0.35rem;
    }

    @media (max-width: 760px) {
        .summary-grid {
            grid-template-columns: 1fr;
        }

        .hero {
            padding: 1.2rem;
        }
    }
    </style>
    """.replace("__BACKGROUND_IMAGE_CSS__", BACKGROUND_IMAGE_CSS),
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading saved AI pipeline, or training once if no saved model exists...")
def get_artifacts():
    return load_or_train_pipeline()


@st.cache_data(show_spinner=False)
def get_drug_options() -> list[str]:
    ddi, _ = load_datasets()
    ddi = clean_ddi_data(ddi)
    return sorted(set(ddi["Drug 1"]).union(set(ddi["Drug 2"])))


def risk_class(label: str) -> str:
    if label == "Low Risk":
        return "safe"
    if label == "Medium Risk":
        return "risky"
    return "danger"


def should_send_alert(risk_label: str) -> bool:
    return risk_label != "Low Risk"


def recommended_action(risk_label: str, forecast_increasing: bool) -> str:
    if risk_label in {"High Risk", "Dangerous"}:
        return "Immediate action: avoid this drug pair, escalate to the clinical reviewer, and use a safer alternative."
    if forecast_increasing:
        return "Action required: review this drug pair before approval because forecasted dangerous cases are increasing."
    return "Action required: monitor closely and require clinical confirmation before use."


def build_alert_explanation(shap_importance: pd.DataFrame, forecast_increasing: bool) -> str:
    top_features = shap_importance.head(3)
    feature_lines = [
        f"- {row['feature']}: SHAP impact {row['abs_importance']:.4f}"
        for _, row in top_features.iterrows()
    ]
    forecast_line = (
        "- Forecast trend: increasing future dangerous cases."
        if forecast_increasing
        else "- Forecast trend: not increasing."
    )
    return "\n".join(["Key model drivers:", *feature_lines, forecast_line])


def summary_card(label: str, value: str) -> str:
    return f"""
    <div class="mini-card">
        <div class="mini-label">{label}</div>
        <div class="mini-value">{value}</div>
    </div>
    """


def render_html(markup: str) -> None:
    st.html(markup)


def status_box(title: str, message: str, tone: str) -> None:
    render_html(
        f"""
        <div class="status-box {tone}">
            <div class="status-title">{title}</div>
            <div>{message}</div>
        </div>
        """
    )


def polish_plotly(fig, height: int = 360):
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(5,8,22,0.35)",
        font=dict(color="#dbeafe", family="Inter, Segoe UI, sans-serif"),
        hoverlabel=dict(bgcolor="#0f172a", bordercolor="#22d3ee", font_size=13),
        margin=dict(l=24, r=24, t=28, b=24),
        legend=dict(bgcolor="rgba(0,0,0,0)", borderwidth=0),
    )
    fig.update_xaxes(gridcolor="rgba(148,163,184,0.12)", zerolinecolor="rgba(148,163,184,0.18)")
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.12)", zerolinecolor="rgba(148,163,184,0.18)")
    return fig


def score_tone(total_score: float) -> str:
    if total_score < 35:
        return "safe"
    if total_score < 70:
        return "risky"
    return "danger"


def choose_dashboard() -> str:
    if "dashboard" not in st.session_state:
        st.session_state.dashboard = None

    if st.session_state.dashboard:
        return st.session_state.dashboard

    st.markdown(
        """
        <div class="hero">
            <div class="hero-kicker">Smart Drug Risk Agent</div>
            <div class="hero-title">Choose Dashboard</div>
            <div class="hero-copy">Select the workspace you want to open.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    col1, col2 = st.columns(2)
    with col1:
        if st.button("User Dashboard", type="primary", use_container_width=True):
            st.session_state.dashboard = "user"
            st.rerun()
    with col2:
        if st.button("Dr Dashboard", use_container_width=True):
            st.session_state.dashboard = "doctor"
            st.rerun()
    st.stop()


def render_doctor_dashboard() -> None:
    st.markdown(
        """
        <div class="hero">
            <div class="hero-kicker">Doctor Dashboard</div>
            <div class="hero-title">Add Drug Interaction</div>
            <div class="hero-copy">Add a new drug-drug interaction description to the dataset.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.form("add_interaction_form", clear_on_submit=True):
        drug_1 = st.text_input("Drug 1")
        drug_2 = st.text_input("Drug 2")
        description = st.text_area("Interaction Description", height=140)
        submitted = st.form_submit_button("Add Interaction", type="primary", use_container_width=True)

    if submitted:
        drug_1 = drug_1.strip()
        drug_2 = drug_2.strip()
        description = description.strip()
        if not drug_1 or not drug_2 or not description:
            st.error("Please fill Drug 1, Drug 2, and Interaction Description.")
            return

        ddi_path = Path(__file__).resolve().parent / "data" / "drug_drug_interactions.csv"
        new_row = pd.DataFrame(
            [{"Drug 1": drug_1, "Drug 2": drug_2, "Interaction Description": description}]
        )
        new_row.to_csv(ddi_path, mode="a", header=False, index=False)
        get_drug_options.clear()
        st.success("Interaction added successfully.")


dashboard = choose_dashboard()

if dashboard == "doctor":
    render_doctor_dashboard()
    st.stop()


all_drugs = get_drug_options()

with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-title">💊 Smart Drug Risk Agent</div>
            <div class="sidebar-caption">AI-powered DDI risk prediction, SHAP explanations, SARIMA forecasting, and real alerts.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    drug_a = st.selectbox("Drug A", all_drugs, index=0)
    drug_b = st.selectbox("Drug B", all_drugs, index=min(1, len(all_drugs) - 1))
    with st.expander("Use custom drug names", expanded=False):
        custom_a = st.text_input("Custom Drug A", "")
        custom_b = st.text_input("Custom Drug B", "")
    run = st.button("Analyze Risk", type="primary", use_container_width=True)

    st.divider()
    with st.expander("Dataset Description", expanded=False):
        st.write(dataset_description())

drug_a = custom_a.strip() or drug_a
drug_b = custom_b.strip() or drug_b

st.markdown(
    """
    <div class="hero">
        <div class="hero-kicker">Clinical AI Decision Intelligence</div>
        <div class="hero-title">Smart Drug Risk Agent</div>
        <div class="hero-copy">
            A premium dashboard for drug-pair risk classification, model explainability, forecasting,
            scoring, alerting, and adaptive behavior monitoring.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if run:
    artifacts = get_artifacts()
    row, row_scaled, prediction = infer_pair(artifacts, drug_a, drug_b)
    shap_importance = compute_shap_importance(
        artifacts.classifier.model,
        artifacts.scaled_features,
        row_scaled,
        artifacts.feature_columns,
    )
    scores = compute_scores(
        prediction["confidence"],
        shap_importance,
        artifacts.forecast_increasing,
        prediction["label"],
    )

    action = recommended_action(prediction["label"], artifacts.forecast_increasing)
    alert_result = {"status": "not_triggered", "message": "No alert needed for Low Risk predictions."}
    alert_explanation = build_alert_explanation(shap_importance, artifacts.forecast_increasing)
    if should_send_alert(prediction["label"]):
        alert_result = send_email_alert(
            drug_a=drug_a,
            drug_b=drug_b,
            risk_level=prediction["label"],
            confidence=prediction["confidence"],
            total_score=scores["total_score"],
            explanation=alert_explanation,
            action=action,
        )

    label_css = risk_class(prediction["label"])
    total_score = scores["total_score"]
    total_score_css = score_tone(total_score)

    render_html('<div class="section-title">🔍 Input Summary</div>')
    render_html(
        f"""
        <div class="section-card">
            <div class="summary-grid">
                {summary_card("Drug A", drug_a)}
                {summary_card("Drug B", drug_b)}
            </div>
        </div>
        """
    )

    render_html('<div class="section-title">⚠️ Risk Classification</div>')
    m1, m2, m3 = st.columns(3)
    with m1:
        st.metric("Risk Level", prediction["label"])
        render_html(f"<span class='risk-chip {label_css}'>{prediction['label']}</span>")
    with m2:
        st.metric("Confidence", f"{prediction['confidence']:.2%}")
        st.progress(float(prediction["confidence"]))
    with m3:
        st.metric("Total Score", f"{total_score:.2f}/100")
        st.progress(min(max(float(total_score) / 100, 0), 1))
        render_html(f"<span class='risk-chip {total_score_css}'>Score Band</span>")

    render_html('<div class="section-title">Risk Probabilities</div>')
    prob_df = pd.DataFrame({"Risk": list(prediction["probabilities"].keys()), "Probability": list(prediction["probabilities"].values())})
    prob_fig = px.bar(
        prob_df,
        x="Risk",
        y="Probability",
        color="Risk",
        color_discrete_map={"Low Risk": "#34d399", "Medium Risk": "#facc15", "High Risk": "#fb7185"},
    )
    prob_fig.update_traces(marker_line_width=0, opacity=0.92, hovertemplate="%{x}<br>Probability: %{y:.2%}<extra></extra>")
    polish_plotly(prob_fig, height=330)
    st.plotly_chart(prob_fig, use_container_width=True)

    left, right = st.columns(2)
    with left:
        render_html('<div class="section-title">📊 SHAP Explanation</div>')
        shap_fig = polish_plotly(shap_plot(shap_importance), height=390)
        st.plotly_chart(shap_fig, use_container_width=True)
        with st.expander("What this means", expanded=False):
            st.write("SHAP shows which features pushed the model decision most strongly for this drug pair.")
    with right:
        render_html('<div class="section-title">📈 Forecast Analysis</div>')
        forecast_fig = polish_plotly(forecast_plot(artifacts.risk_series, artifacts.forecast), height=390)
        forecast_fig.update_traces(line=dict(width=3), mode="lines+markers", hovertemplate="%{x|%b %d, %Y}<br>Risk count: %{y:.3f}<extra></extra>")
        st.plotly_chart(forecast_fig, use_container_width=True)
        with st.expander("Forecast signal", expanded=False):
            trend = "increasing" if artifacts.forecast_increasing else "not increasing"
            st.write(f"SARIMA forecasts dangerous risk counts over time. Current forecast trend is {trend}.")

    render_html('<div class="section-title">🧮 Scoring System</div>')
    st.progress(min(max(float(total_score) / 100, 0), 1))
    st.dataframe(
        pd.DataFrame([scores]).T.rename(columns={0: "Value"}).style.format("{:.4f}"),
        use_container_width=True,
    )

    render_html('<div class="section-title">🚨 Alert Status</div>')
    render_html(f"<div class='section-subtitle'>{action}</div>")
    if alert_result["status"] == "sent":
        status_box("Alert sent", alert_result["message"], "danger-box")
        st.success(alert_result["message"])
    elif alert_result["status"] == "failed":
        status_box("Alert failed", alert_result["message"], "danger-box")
        st.error(alert_result["message"])
    elif alert_result["status"] == "not_configured":
        status_box("Alert not configured", alert_result["message"], "warning")
        st.warning(alert_result["message"])
    else:
        status_box("No alert required", alert_result["message"], "success")
        st.info(alert_result["message"])

    render_html('<div class="section-title">🔁 Adaptive Behavior</div>')
    with st.expander("Dynamic reclustering status", expanded=True):
        st.write(artifacts.clustering_metadata["message"])
        st.write(artifacts.clustering_metadata["dynamic_reclustering"])
        st.write(
            f"Forecast error = {artifacts.forecast_error:.3f}; threshold = {artifacts.clustering_metadata['forecast_error_threshold']:.3f}."
        )

else:
    status_box("Ready for analysis", "Choose two drugs in the sidebar and click Analyze Risk.", "warning")
    render_html('<div class="section-title">Sectioned System Overview</div>')
    render_html(
        """
        <div class="section-card">
            <div class="summary-grid">
                <div class="overview-item"><b>📊 Dataset</b><br><span class="muted">DDI pairs provide interaction evidence; drug classification data provides clinical context.</span></div>
                <div class="overview-item"><b>🧹 Preprocessing</b><br><span class="muted">Missing values, categorical encoding, cleaning, and StandardScaler are applied.</span></div>
                <div class="overview-item"><b>🧬 Feature Engineering</b><br><span class="muted">Numeric features include interaction frequency, co-occurrence, and similarity score.</span></div>
                <div class="overview-item"><b>🔁 Clustering</b><br><span class="muted">DBSCAN + FCM generate pseudo-labels where direct labels are unavailable.</span></div>
                <div class="overview-item"><b>⚠️ Classification</b><br><span class="muted">SVM with RBF kernel is optimized using GridSearchCV and cross-validation.</span></div>
                <div class="overview-item"><b>📈 Forecasting</b><br><span class="muted">SARIMA forecasts dangerous risk counts and supports dynamic reclustering.</span></div>
                <div class="overview-item"><b>🧮 Scoring</b><br><span class="muted">Score = Confidence x Feature Importance; Total Score = SVM + SHAP + Forecast.</span></div>
                <div class="overview-item"><b>🚨 Alerts</b><br><span class="muted">SMTP email alerts are sent for dangerous predictions with increasing forecast.</span></div>
            </div>
        </div>
        """
    )
