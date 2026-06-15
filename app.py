"""
CI/CD Failure Prediction Platform — Enterprise Dashboard
Single-page Streamlit UI. Analysis via src.pipeline (backend frozen).
"""

import os
import re
import subprocess
import sys
from datetime import datetime
from typing import Dict, List, Tuple

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

from src.feature_extractor import FEATURE_NAMES
from src.llm_engine import get_fix_suggestions
from src.pipeline import (
    DEFAULT_HISTORY_PATH,
    MODEL_PATH,
    append_history,
    get_failed_feature_names,
    run_analysis,
)
from src.predictor import reload_model
from src.risk_scorer import should_block_deployment
from src.training_logs import CANONICAL_LOGS

load_dotenv()

st.set_page_config(
    page_title="CI/CD Failure Prediction Platform",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

_BASE = os.path.dirname(os.path.abspath(__file__))
HISTORY_PATH = DEFAULT_HISTORY_PATH
TRAIN_SCRIPT = os.path.join(_BASE, "scripts", "train_model.py")

C_BG = "#0b0f14"
C_SURFACE = "#141a22"
C_SURFACE_ALT = "#1a2332"
C_BORDER = "#2a3441"
C_TEXT = "#e8eef4"
C_MUTED = "#8b9cb3"
C_ACCENT = "#4c8bf5"
C_PASS = "#3ecf8e"
C_FAIL = "#e5534b"
C_WARN = "#d4a24c"

PLOT_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Segoe UI, system-ui, sans-serif", color=C_TEXT, size=12),
    colorway=[C_ACCENT, C_PASS, C_WARN, C_FAIL, "#9b8cff", "#5bc0de"],
)

SAMPLE_LOGS = {
    "Healthy": CANONICAL_LOGS["PASS"],
    "Dependency": CANONICAL_LOGS["DEPENDENCY_FAILURE"],
    "Build": CANONICAL_LOGS["BUILD_FAILURE"],
    "Test": CANONICAL_LOGS["TEST_FAILURE"],
    "Timeout": CANONICAL_LOGS["TIMEOUT_FAILURE"],
    "Config": CANONICAL_LOGS["CONFIGURATION_FAILURE"],
}

if "log_input" not in st.session_state:
    st.session_state.log_input = ""
if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None
if "analysis_data" not in st.session_state:
    st.session_state.analysis_data = None
if "llm_report" not in st.session_state:
    st.session_state.llm_report = None


def inject_styles():
    st.markdown(
        f"""
        <style>
        .stApp {{ background-color: {C_BG}; }}
        [data-testid="stSidebar"] {{
            background-color: {C_SURFACE};
            border-right: 1px solid {C_BORDER};
        }}
        [data-testid="stSidebar"] .block-container {{ padding-top: 1rem; }}
        .main .block-container {{
            padding-top: 1.25rem;
            padding-bottom: 2rem;
            max-width: 1200px;
        }}
        .section-label {{
            font-size: 0.68rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.12em;
            color: {C_MUTED};
            margin: 2.25rem 0 0.85rem 0;
            padding-bottom: 0.45rem;
            border-bottom: 1px solid {C_BORDER};
        }}
        .exec-header {{
            background: linear-gradient(135deg, {C_SURFACE} 0%, {C_SURFACE_ALT} 100%);
            border: 1px solid {C_BORDER};
            border-radius: 10px;
            padding: 1.5rem 1.75rem;
            margin-bottom: 0.25rem;
        }}
        .exec-title {{
            font-size: 1.5rem;
            font-weight: 700;
            color: {C_TEXT};
            margin: 0 0 0.3rem 0;
            letter-spacing: -0.02em;
        }}
        .exec-subtitle {{
            font-size: 0.9rem;
            color: {C_MUTED};
            margin: 0 0 1rem 0;
        }}
        .status-row {{ display: flex; flex-wrap: wrap; gap: 1.25rem; }}
        .status-pill {{
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            font-size: 0.72rem;
            color: {C_MUTED};
            text-transform: uppercase;
            letter-spacing: 0.06em;
        }}
        .status-dot {{ width: 7px; height: 7px; border-radius: 50%; }}
        .pred-card {{
            background: {C_SURFACE};
            border: 1px solid {C_BORDER};
            border-radius: 10px;
            padding: 1.35rem 1.5rem 1.1rem 1.5rem;
            margin-bottom: 0.5rem;
        }}
        .pred-card-top {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.75rem 1.25rem;
            margin-bottom: 1rem;
            padding-bottom: 1rem;
            border-bottom: 1px solid {C_BORDER};
        }}
        .pred-badge {{
            font-size: 0.7rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            padding: 0.35rem 0.65rem;
            border-radius: 4px;
        }}
        .pred-stat {{
            font-size: 0.72rem;
            color: {C_MUTED};
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }}
        .pred-stat strong {{
            display: block;
            font-size: 1.05rem;
            color: {C_TEXT};
            font-weight: 600;
            text-transform: none;
            letter-spacing: 0;
            margin-top: 0.15rem;
        }}
        .summary-box {{
            background: {C_SURFACE_ALT};
            border: 1px solid {C_BORDER};
            border-radius: 8px;
            padding: 1rem 1.15rem;
            color: {C_TEXT};
            line-height: 1.55;
            font-size: 0.88rem;
            margin: 0.75rem 0 1rem 0;
        }}
        .analysis-panel {{
            background: {C_SURFACE};
            border: 1px solid {C_BORDER};
            border-radius: 10px;
            padding: 1.25rem 1.35rem;
        }}
        .panel-title {{
            font-size: 0.78rem;
            font-weight: 600;
            color: {C_TEXT};
            margin: 0 0 0.65rem 0;
            text-transform: uppercase;
            letter-spacing: 0.06em;
        }}
        .panel-list {{
            margin: 0;
            padding-left: 1.15rem;
            color: {C_MUTED};
            font-size: 0.86rem;
            line-height: 1.5;
        }}
        .deploy-line {{
            font-size: 0.86rem;
            color: {C_TEXT};
            margin-top: 0.85rem;
            padding-top: 0.85rem;
            border-top: 1px solid {C_BORDER};
        }}
        div[data-testid="stMetric"] {{
            background: {C_SURFACE};
            border: 1px solid {C_BORDER};
            border-radius: 8px;
            padding: 0.65rem 0.85rem;
        }}
        div[data-testid="stMetric"] label {{ color: {C_MUTED} !important; font-size: 0.7rem !important; }}
        div[data-testid="stMetric"] [data-testid="stMetricValue"] {{
            color: {C_TEXT} !important;
            font-size: 1.25rem !important;
        }}
        .rem-subtitle {{
            color: {C_MUTED};
            font-size: 0.88rem;
            margin: -0.35rem 0 1.1rem 0;
            line-height: 1.5;
        }}
        .rem-summary-grid {{
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 0.75rem;
            margin-bottom: 1.1rem;
        }}
        @media (max-width: 900px) {{
            .rem-summary-grid {{ grid-template-columns: 1fr; }}
        }}
        .rem-summary-item {{
            background: {C_SURFACE};
            border: 1px solid {C_BORDER};
            border-radius: 8px;
            padding: 0.85rem 1rem;
        }}
        .rem-summary-label {{
            font-size: 0.68rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: {C_MUTED};
            margin-bottom: 0.35rem;
        }}
        .rem-summary-value {{
            font-size: 0.95rem;
            font-weight: 600;
            color: {C_TEXT};
        }}
        .rem-priority-high {{ color: {C_FAIL}; }}
        .rem-priority-critical {{ color: {C_FAIL}; }}
        .rem-priority-medium {{ color: {C_WARN}; }}
        .rem-priority-low {{ color: {C_PASS}; }}
        .rem-practices-panel {{
            background: {C_SURFACE};
            border: 1px solid {C_BORDER};
            border-radius: 10px;
            padding: 1.1rem 1.2rem;
            height: 100%;
        }}
        .rem-practice-item {{
            font-size: 0.84rem;
            color: {C_MUTED};
            margin: 0 0 0.55rem 0;
            padding-left: 1.1rem;
            position: relative;
            line-height: 1.45;
        }}
        .rem-practice-item::before {{
            content: "";
            position: absolute;
            left: 0;
            top: 0.45rem;
            width: 5px;
            height: 5px;
            border-radius: 1px;
            background: {C_PASS};
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def section(title: str):
    st.markdown(f'<p class="section-label">{title}</p>', unsafe_allow_html=True)


def status_dot(ok: bool) -> str:
    color = C_PASS if ok else C_FAIL
    return f'<span class="status-dot" style="background:{color};"></span>'


def load_history() -> pd.DataFrame:
    if not os.path.exists(HISTORY_PATH):
        return pd.DataFrame()
    try:
        df = pd.read_csv(HISTORY_PATH)
        if df.empty:
            return df
        if "prediction" not in df.columns and "label" in df.columns:
            df["prediction"] = df["label"].replace({"FAIL": "FAILURE", "PASS": "PASS"})
        if "prediction" in df.columns:
            df = df[df["prediction"].notna() & (df["prediction"].astype(str).str.strip() != "")]
        return df
    except Exception:
        return pd.DataFrame()


def history_kpis(df: pd.DataFrame) -> dict:
    if df.empty or "prediction" not in df.columns:
        return {"total": 0, "success_rate": 0.0, "failure_rate": 0.0, "avg_risk": 0.0}
    total = len(df)
    pass_count = (df["prediction"] == "PASS").sum()
    success = (pass_count / total * 100) if total else 0.0
    avg_risk = float(df["risk_score"].mean()) if "risk_score" in df.columns else 0.0
    return {
        "total": total,
        "success_rate": success,
        "failure_rate": 100.0 - success,
        "avg_risk": avg_risk,
    }


def make_gauge(value: float, title: str, bar_color: str = C_ACCENT) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=min(100, max(0, value)),
            number=dict(suffix="%", font=dict(size=26, color=C_TEXT)),
            title=dict(text=title, font=dict(size=12, color=C_MUTED)),
            gauge=dict(
                axis=dict(range=[0, 100], tickcolor=C_MUTED),
                bar=dict(color=bar_color, thickness=0.72),
                bgcolor="#1c2430",
                borderwidth=0,
                steps=[
                    dict(range=[0, 40], color="rgba(62, 207, 142, 0.12)"),
                    dict(range=[40, 70], color="rgba(212, 162, 76, 0.12)"),
                    dict(range=[70, 100], color="rgba(229, 83, 75, 0.12)"),
                ],
            ),
        )
    )
    fig.update_layout(
        height=185,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=PLOT_LAYOUT["font"],
        margin=dict(l=16, r=16, t=52, b=8),
    )
    return fig


def apply_plot_style(fig, height=260, title=None):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=PLOT_LAYOUT["font"],
        title=dict(text=title, font=dict(size=13, color=C_MUTED)) if title else None,
        margin=dict(l=40, r=16, t=44 if title else 24, b=32),
    )
    fig.update_layout(
        xaxis=dict(gridcolor="#252f3d", linecolor=C_BORDER, zeroline=False),
        yaxis=dict(gridcolor="#252f3d", linecolor=C_BORDER, zeroline=False),
    )
    return fig


def executive_summary_text(prediction: str, confidence: float, severity: dict, risk: dict, blocked: bool) -> str:
    pred_label = prediction.replace("_", " ")
    sev = severity.get("severity_level", "unknown").title()
    risk_label = risk.get("label", "Unknown")
    deploy = "Deployment is blocked pending resolution." if blocked else "Deployment may proceed with standard controls."
    if prediction == "PASS":
        return (
            f"Pipeline classified as PASS at {confidence:.1f}% confidence. "
            f"Severity {sev}; risk {risk_label}. No remediation required."
        )
    return (
        f"Pipeline classified as {pred_label} at {confidence:.1f}% confidence. "
        f"Severity {sev} ({severity.get('severity_score', 0)}/100); "
        f"risk {risk_label} ({risk.get('risk_score', 0)}/100). {deploy}"
    )


def render_executive_header(model_ok: bool, groq_ok: bool):
    st.markdown(
        f"""
        <div class="exec-header">
            <div class="exec-title">CI/CD Failure Prediction Platform</div>
            <div class="exec-subtitle">AI-Powered CI/CD Failure Prediction and Automated Remediation</div>
            <div class="status-row">
                <span class="status-pill">{status_dot(True)} System Online</span>
                <span class="status-pill">{status_dot(model_ok)} Model {"Ready" if model_ok else "Missing"}</span>
                <span class="status-pill">{status_dot(model_ok)} Engine Active</span>
                <span class="status-pill">{status_dot(groq_ok)} LLM {"Connected" if groq_ok else "Offline"}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_prediction_summary_card(
    prediction: str,
    confidence: float,
    severity: dict,
    risk: dict,
    should_block: bool,
    block_reason: str,
    class_probabilities: dict,
):
    is_pass = prediction == "PASS"
    badge_bg = "rgba(62,207,142,0.15)" if is_pass else "rgba(229,83,75,0.15)"
    badge_fg = C_PASS if is_pass else C_FAIL
    badge_text = "PASS" if is_pass else "FAILURE"
    failure_type = "—" if is_pass else prediction.replace("_", " ")

    st.markdown(
        f"""
        <div class="pred-card">
            <div class="pred-card-top">
                <span class="pred-badge" style="background:{badge_bg};color:{badge_fg};">{badge_text}</span>
                <span class="pred-stat">Failure type<strong>{failure_type}</strong></span>
                <span class="pred-stat">Confidence<strong>{confidence:.1f}%</strong></span>
                <span class="pred-stat">Severity<strong>{severity["severity_level"].title()} ({severity["severity_score"]}/100)</strong></span>
                <span class="pred-stat">Risk<strong>{risk.get("label", "—")} ({risk["risk_score"]}/100)</strong></span>
            </div>
            <div class="summary-box">{executive_summary_text(prediction, confidence, severity, risk, should_block)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    g1, g2 = st.columns(2)
    with g1:
        st.plotly_chart(
            make_gauge(confidence, "Confidence", C_PASS if is_pass else C_ACCENT),
            width="stretch",
        )
    with g2:
        risk_val = float(risk["risk_score"])
        risk_color = C_FAIL if risk_val >= 65 else (C_WARN if risk_val >= 35 else C_PASS)
        st.plotly_chart(make_gauge(risk_val, "Deployment Risk", risk_color), width="stretch")

    if class_probabilities:
        probs_df = pd.DataFrame(
            [
                {"Class": k.replace("_", " "), "Probability": v}
                for k, v in sorted(class_probabilities.items(), key=lambda x: -x[1])
            ]
        )
        fig = px.bar(
            probs_df,
            y="Class",
            x="Probability",
            orientation="h",
            color_discrete_sequence=[C_ACCENT],
        )
        st.plotly_chart(
            apply_plot_style(fig, height=220, title="Class probability distribution"),
            width="stretch",
        )


def _list_html(items: list, ordered: bool = False) -> str:
    tag = "ol" if ordered else "ul"
    body = "".join(f"<li>{item}</li>" for item in items)
    return f'<{tag} class="panel-list">{body}</{tag}>'


# ── AI Remediation presentation (UI only) ─────────────────────────────────────

_ISSUE_DEFAULTS: Dict[str, Tuple[str, str, str]] = {
    "DEPENDENCY_FAILURE": ("Dependency Failure", "Package Manager / Runtime", "High"),
    "BUILD_FAILURE": ("Build Failure", "Compiler / Build System", "Critical"),
    "TEST_FAILURE": ("Test Failure", "Test Suite / Application Logic", "High"),
    "TIMEOUT_FAILURE": ("Timeout Failure", "Pipeline / Infrastructure", "Medium"),
    "CONFIGURATION_FAILURE": ("Configuration Failure", "Environment / Secrets", "High"),
}

_BEST_PRACTICES: Dict[str, List[str]] = {
    "DEPENDENCY_FAILURE": [
        "Pin dependency versions in requirements or lock files",
        "Use virtual environments aligned with CI images",
        "Maintain consistent package versions across stages",
        "Regularly audit and update dependencies",
        "Monitor install logs for resolution conflicts",
    ],
    "BUILD_FAILURE": [
        "Reproduce builds locally before pushing",
        "Pin compiler and base image versions",
        "Keep build scripts and manifests in source control",
        "Run incremental builds in CI for faster feedback",
        "Monitor build duration and resource limits",
    ],
    "TEST_FAILURE": [
        "Run failing tests locally with the same environment",
        "Isolate flaky tests with retries and reporting",
        "Maintain stable test data and fixtures",
        "Gate merges on required test suites",
        "Review recent commits affecting failing modules",
    ],
    "TIMEOUT_FAILURE": [
        "Profile slow pipeline stages for bottlenecks",
        "Set realistic timeout thresholds per job",
        "Parallelize independent jobs where possible",
        "Scale agents or runners when sustained pressure appears",
        "Monitor queue times and external service latency",
    ],
    "CONFIGURATION_FAILURE": [
        "Validate environment variables in staging first",
        "Store secrets in a managed vault or CI secret store",
        "Use configuration templates per environment",
        "Document required keys in runbooks",
        "Monitor deploy steps for missing credentials",
    ],
}

_GENERIC_PRACTICES: List[str] = [
    "Pin dependency and tool versions",
    "Use isolated environments per pipeline stage",
    "Maintain consistent configuration across environments",
    "Review CI logs after every failed run",
    "Monitor pipeline health trends proactively",
]


def _severity_to_priority(severity_level: str) -> str:
    mapping = {
        "critical": "Critical",
        "high": "High",
        "medium": "Medium",
        "low": "Low",
    }
    return mapping.get((severity_level or "").lower(), "Medium")


def _priority_css_class(priority: str) -> str:
    p = priority.lower()
    if p in ("critical", "high"):
        return "rem-priority-high" if p == "high" else "rem-priority-critical"
    if p == "medium":
        return "rem-priority-medium"
    return "rem-priority-low"


def _split_action_details(line: str) -> Tuple[str, str]:
    line = re.sub(r"^\d+[\.\):\-]\s*", "", line.strip())
    line = re.sub(r"^step\s+\d+[:\.\)]\s*", "", line, flags=re.I).strip()
    if not line:
        return "Action required", "Refer to pipeline logs for context."

    if ":" in line and line.index(":") < 80:
        action, details = line.split(":", 1)
        return action.strip(), details.strip()

    if " - " in line:
        action, details = line.split(" - ", 1)
        return action.strip(), details.strip()

    parts = re.split(r"(?<=[.!?])\s+", line, maxsplit=1)
    if len(parts) == 2 and len(parts[0]) < 120:
        return parts[0].strip(), parts[1].strip()

    if len(line) <= 100:
        return line, "Apply this step in your CI environment and re-run the pipeline."

    return line[:97] + "...", line


def parse_remediation_steps(raw: str) -> List[Dict[str, str]]:
    """Parse LLM plain-text output into step / action / details rows."""
    if not raw or not raw.strip():
        return []

    text = raw.strip()
    text = re.sub(r"\*\*", "", text)

    if text.startswith("⚠") or "GROQ_API_KEY" in text:
        return [{"step": 1, "action": "Configuration required", "details": text}]

    chunks = re.split(r"\n(?=\s*\d+[\.\)]\s)", text)
    if len(chunks) <= 1:
        chunks = re.split(r"\n(?=\s*[-•]\s)", text)
    if len(chunks) <= 1:
        chunks = [ln.strip() for ln in text.split("\n") if ln.strip()]

    steps: List[Dict[str, str]] = []
    for chunk in chunks:
        chunk = chunk.strip()
        if not chunk:
            continue
        action, details = _split_action_details(chunk)
        steps.append({"step": len(steps) + 1, "action": action, "details": details})

    if not steps:
        steps.append({"step": 1, "action": "Review recommendations", "details": text})

    return steps[:8]


def build_remediation_summary(
    prediction: str,
    severity: dict,
    analysis: dict,
) -> Dict[str, str]:
    category, component, default_priority = _ISSUE_DEFAULTS.get(
        prediction,
        (prediction.replace("_", " "), "CI/CD Pipeline", "Medium"),
    )
    rc = analysis.get("root_cause") or {}
    components = rc.get("affected_components") or []
    if components and components[0] != "N/A":
        component = components[0]

    priority = _severity_to_priority(severity.get("severity_level", ""))
    if severity.get("severity_level") == "critical":
        priority = "Critical"
    elif default_priority == "Critical":
        priority = default_priority

    return {
        "issue_category": category,
        "affected_component": component,
        "priority": priority,
    }


def render_ai_remediation_section(
    prediction: str,
    analysis: dict,
    severity: dict,
    llm_raw: str,
):
    section("AI Remediation")
    st.markdown(
        '<p class="rem-subtitle">AI-generated remediation recommendations based on '
        "detected pipeline failures.</p>",
        unsafe_allow_html=True,
    )

    summary = build_remediation_summary(prediction, severity, analysis)
    pclass = _priority_css_class(summary["priority"])
    st.markdown(
        f"""
        <div class="rem-summary-grid">
            <div class="rem-summary-item">
                <div class="rem-summary-label">Issue category</div>
                <div class="rem-summary-value">{summary["issue_category"]}</div>
            </div>
            <div class="rem-summary-item">
                <div class="rem-summary-label">Affected component</div>
                <div class="rem-summary-value">{summary["affected_component"]}</div>
            </div>
            <div class="rem-summary-item">
                <div class="rem-summary-label">Recommended priority</div>
                <div class="rem-summary-value {pclass}">{summary["priority"]}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    steps = parse_remediation_steps(llm_raw)
    practices = _BEST_PRACTICES.get(prediction, _GENERIC_PRACTICES)
    practices_html = "".join(
        f'<p class="rem-practice-item">{item}</p>' for item in practices
    )

    table_col, side_col = st.columns([2.4, 1])
    with table_col:
        st.markdown('<p class="panel-title" style="margin-top:0;">Remediation steps</p>', unsafe_allow_html=True)
        if steps:
            table_df = pd.DataFrame(
                [
                    {
                        "Step": f"Step {s['step']}",
                        "Action": s["action"],
                        "Details": s["details"],
                    }
                    for s in steps
                ]
            )
            st.dataframe(
                table_df,
                width="stretch",
                hide_index=True,
                column_config={
                    "Step": st.column_config.TextColumn("Step", width="small"),
                    "Action": st.column_config.TextColumn("Action", width="medium"),
                    "Details": st.column_config.TextColumn("Details", width="large"),
                },
            )
        else:
            st.info("No remediation steps available.")

    with side_col:
        st.markdown(
            f'<div class="rem-practices-panel">'
            f'<p class="panel-title" style="margin-top:0;">Best practices</p>'
            f"{practices_html}</div>",
            unsafe_allow_html=True,
        )

    with st.expander("Full AI response (raw)", expanded=False):
        st.text(llm_raw)


# ── Sidebar (samples + status) ────────────────────────────────────────────────
inject_styles()

model_exists = os.path.exists(MODEL_PATH)
groq_enabled = bool(os.environ.get("GROQ_API_KEY"))
with st.sidebar:
    st.markdown("##### Controls")
    st.caption("Load a sample log or clear the workspace.")
    for label, log_text in SAMPLE_LOGS.items():
        if st.button(label, key=f"sb_{label}", width="stretch"):
            st.session_state.log_input = log_text
            st.session_state.prediction_result = None
            st.session_state.analysis_data = None
            st.session_state.llm_report = None
            st.rerun()
    if st.button("Clear", width="stretch"):
        st.session_state.log_input = ""
        st.session_state.prediction_result = None
        st.session_state.analysis_data = None
        st.session_state.llm_report = None
        st.rerun()
    st.divider()
    st.caption("System")
    st.markdown(
        f"Model: **{'Ready' if model_exists else 'Missing'}**  \n"
        f"LLM: **{'Online' if groq_enabled else 'Offline'}**  \n"
        f"Features: **{len(FEATURE_NAMES)}**"
    )

# ── Main layout ─────────────────────────────────────────────────────────────
render_executive_header(model_exists, groq_enabled)

section("KPI Overview")
history_df = load_history()
hk = history_kpis(history_df)
k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Predictions", hk["total"])
k2.metric("Success Rate", f"{hk['success_rate']:.1f}%")
k3.metric("Failure Rate", f"{hk['failure_rate']:.1f}%")
k4.metric("Average Risk", f"{hk['avg_risk']:.0f}" if hk["total"] else "—")

section("Log Input")
log_col, upload_col = st.columns([2.5, 1])
with log_col:
    log_input = st.text_area(
        "CI/CD log",
        value=st.session_state.log_input,
        height=200,
        placeholder="Paste build output, test results, deployment logs…",
        label_visibility="collapsed",
    )
    st.session_state.log_input = log_input
with upload_col:
    st.caption(f"{len(log_input):,} characters")
    uploaded = st.file_uploader("Upload file", type=["log", "txt"], label_visibility="visible")
    if uploaded is not None and st.button("Load file", width="stretch"):
        st.session_state.log_input = uploaded.read().decode("utf-8", errors="ignore")
        st.session_state.prediction_result = None
        st.session_state.analysis_data = None
        st.session_state.llm_report = None
        st.rerun()

analyze_clicked = st.button("Analyze Pipeline", type="primary")

if analyze_clicked:
    if not st.session_state.log_input.strip():
        st.error("Provide a CI/CD log before analyzing.")
    else:
        with st.spinner("Running prediction pipeline…"):
            pipeline_out = run_analysis(st.session_state.log_input)
            if not pipeline_out.get("valid", False):
                st.error(pipeline_out.get("error", "Validation failed"))
            elif pipeline_out.get("error") and pipeline_out.get("prediction", {}).get("prediction") == "ERROR":
                st.error(pipeline_out.get("error", "Prediction failed"))
            else:
                st.session_state.prediction_result = pipeline_out["prediction"]
                st.session_state.analysis_data = pipeline_out["analysis"]
                st.session_state.llm_report = None
                append_history(pipeline_out["prediction"], pipeline_out["analysis"], HISTORY_PATH)
                st.rerun()

has_result = (
    st.session_state.prediction_result is not None
    and st.session_state.analysis_data is not None
)

if has_result:
    result = st.session_state.prediction_result
    analysis = st.session_state.analysis_data
    prediction = result.get("prediction", "ERROR")
    confidence = float(result.get("confidence", 0))
    severity = analysis["severity"]
    risk = analysis["risk"]
    should_block, block_reason = should_block_deployment(risk["risk_score"], prediction)
    is_pass = prediction == "PASS"
    rc = analysis.get("root_cause") or {}

    section("Prediction Summary")
    render_prediction_summary_card(
        prediction,
        confidence,
        severity,
        risk,
        should_block,
        block_reason,
        result.get("class_probabilities") or {},
    )

    section("Root Cause & Risk")
    rc_col, risk_col = st.columns(2)

    with rc_col:
        st.markdown('<div class="analysis-panel">', unsafe_allow_html=True)
        st.markdown('<p class="panel-title">Root cause</p>', unsafe_allow_html=True)
        if rc.get("root_causes"):
            st.markdown(
                _list_html(rc["root_causes"]) + '<p class="panel-title" style="margin-top:1rem;">Affected components</p>'
                + _list_html(rc.get("affected_components", []))
                + '<p class="panel-title" style="margin-top:1rem;">Recommended actions</p>'
                + _list_html(rc.get("recommended_actions", []), ordered=True),
                unsafe_allow_html=True,
            )
        if analysis.get("critical_factors"):
            st.markdown(
                '<p class="panel-title" style="margin-top:1rem;">Critical factors</p>'
                + _list_html(analysis["critical_factors"]),
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

    with risk_col:
        st.markdown('<div class="analysis-panel">', unsafe_allow_html=True)
        st.markdown('<p class="panel-title">Severity & deployment risk</p>', unsafe_allow_html=True)
        st.markdown(
            f'<p style="color:{C_MUTED};font-size:0.86rem;margin:0 0 0.5rem 0;">'
            f'{severity.get("description", "")}</p>',
            unsafe_allow_html=True,
        )
        if severity.get("factors"):
            st.markdown(_list_html(severity["factors"][:6]), unsafe_allow_html=True)
        st.markdown(
            f'<p class="panel-title" style="margin-top:1rem;">Mitigation</p>',
            unsafe_allow_html=True,
        )
        strategies = risk.get("mitigation_strategies", [])[:6]
        if strategies:
            st.markdown(_list_html(strategies), unsafe_allow_html=True)
        deploy_status = "Blocked" if should_block else "Approved"
        st.markdown(
            f'<p class="deploy-line"><strong>Deployment:</strong> {deploy_status} — '
            f"{block_reason or 'Within policy thresholds.'}</p>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<p style="color:{C_MUTED};font-size:0.82rem;margin:0.5rem 0 0 0;">'
            f'{risk.get("description", "")}</p>',
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    section("Explainability")
    if analysis.get("shap"):
        shap = analysis["shap"]
        top_features = shap.get("top_features", [])[:10]
        if top_features:
            feat_df = pd.DataFrame(
                [{"Feature": n.replace("_", " "), "Importance": v} for n, v in top_features]
            )
            fig_feat = px.bar(
                feat_df,
                x="Importance",
                y="Feature",
                orientation="h",
                color_discrete_sequence=[C_ACCENT],
            )
            st.plotly_chart(
                apply_plot_style(fig_feat, height=300, title="Top contributing features (SHAP)"),
                width="stretch",
            )
        insights = shap.get("key_insights", [])
        if insights:
            st.markdown(
                '<div class="analysis-panel" style="margin-top:0.75rem;">'
                '<p class="panel-title">Key insights</p>'
                + _list_html(insights)
                + "</div>",
                unsafe_allow_html=True,
            )
    else:
        st.info("Explainability data unavailable for this analysis.")

    if not is_pass:
        if st.session_state.llm_report is None:
            with st.spinner("Generating remediation report…"):
                try:
                    feat_dict = dict(zip(FEATURE_NAMES, analysis["features"]))
                    st.session_state.llm_report = get_fix_suggestions(
                        get_failed_feature_names(feat_dict),
                        st.session_state.log_input,
                        prediction,
                    )
                except Exception as exc:
                    st.session_state.llm_report = f"Remediation unavailable: {exc}"
        render_ai_remediation_section(
            prediction,
            analysis,
            severity,
            st.session_state.llm_report or "",
        )

    with st.expander("Technical details — extracted features", expanded=False):
        st.dataframe(
            pd.DataFrame({"Feature": FEATURE_NAMES, "Value": analysis["features"]}),
            width="stretch",
            hide_index=True,
        )

elif not analyze_clicked:
    st.markdown(
        f'<p style="color:{C_MUTED};font-size:0.88rem;margin:1rem 0 0.5rem 0;">'
        f'Paste or upload a log, then run <strong style="color:{C_TEXT};">Analyze Pipeline</strong>.'
        "</p>",
        unsafe_allow_html=True,
    )

section("Historical Analytics")
history_df = load_history()
if history_df.empty:
    st.caption("No prediction history yet. Analyses are recorded after each run.")
else:
    df = history_df.copy()
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        df = df.sort_values("timestamp")

    chart_row1, chart_row2 = st.columns(2)

    with chart_row1:
        if "timestamp" in df.columns and "prediction" in df.columns:
            df["is_pass"] = (df["prediction"] == "PASS").astype(int)
            df["rolling_pass"] = df["is_pass"].rolling(3, min_periods=1).mean() * 100
            fig_trend = px.line(
                df,
                x="timestamp",
                y="rolling_pass",
                markers=True,
                color_discrete_sequence=[C_ACCENT],
            )
            fig_trend.update_layout(yaxis_title="Pass rate (%)", xaxis_title="")
            st.plotly_chart(
                apply_plot_style(fig_trend, height=280, title="Prediction trend"),
                width="stretch",
            )

    with chart_row2:
        failure_counts = df[df["prediction"] != "PASS"]["prediction"].value_counts()
        if len(failure_counts) > 0:
            fig_fail = px.bar(
                x=failure_counts.index.str.replace("_", " "),
                y=failure_counts.values,
                labels={"x": "", "y": "Count"},
                color_discrete_sequence=[C_FAIL],
            )
            st.plotly_chart(
                apply_plot_style(fig_fail, height=280, title="Failure distribution"),
                width="stretch",
            )
        else:
            st.caption("No failure records in history.")

    chart_row3, chart_row4 = st.columns(2)

    with chart_row3:
        if "severity" in df.columns:
            sev_counts = df["severity"].fillna("unknown").value_counts()
            fig_sev = px.bar(
                x=sev_counts.index.str.title(),
                y=sev_counts.values,
                color_discrete_sequence=[C_WARN],
            )
            st.plotly_chart(
                apply_plot_style(fig_sev, height=260, title="Severity distribution"),
                width="stretch",
            )

    with chart_row4:
        if "risk_score" in df.columns:
            fig_risk = px.histogram(
                df,
                x="risk_score",
                nbins=min(16, max(5, len(df) // 2)),
                color_discrete_sequence=[C_ACCENT],
            )
            fig_risk.update_layout(xaxis_title="Risk score", yaxis_title="Count")
            st.plotly_chart(
                apply_plot_style(fig_risk, height=260, title="Risk distribution"),
                width="stretch",
            )

    st.caption("Recent runs")
    show_cols = [c for c in ["timestamp", "prediction", "confidence", "severity", "risk_score"] if c in df.columns]
    st.dataframe(df[show_cols].tail(12), width="stretch", hide_index=True)

    dl_col, _ = st.columns([1, 3])
    with dl_col:
        st.download_button(
            "Export CSV",
            df.to_csv(index=False).encode("utf-8"),
            file_name=f"prediction_history_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv",
            width="stretch",
        )

    with st.expander("Model maintenance"):
        st.caption("Retrain via scripts/train_model.py (log-derived dataset).")
        if st.button("Retrain model"):
            with st.spinner("Training…"):
                proc = subprocess.run(
                    [sys.executable, TRAIN_SCRIPT],
                    cwd=_BASE,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if proc.returncode != 0:
                    st.error(proc.stderr or proc.stdout or "Training failed")
                else:
                    reload_model()
                    st.success("Model retrained.")
                    if proc.stdout:
                        st.code(proc.stdout[-1200:])

st.markdown(
    f'<p style="text-align:center;color:{C_MUTED};font-size:0.72rem;margin-top:2rem;">'
    "CI/CD Failure Prediction Platform · 2026"
    "</p>",
    unsafe_allow_html=True,
)
