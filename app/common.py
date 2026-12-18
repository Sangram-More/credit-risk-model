"""Small helpers shared by the app pages: data loading, page layout and styling."""

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

# Hosts like Streamlit Community Cloud install requirements but not this package itself
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from credit_risk.config import CONFIG, path  # noqa: E402

BLUE, ORANGE, GREY, RED, GREEN, AMBER = (
    "#2563eb", "#f97316", "#94a3b8", "#dc2626", "#16a34a", "#d97706",
)  # fmt: skip
INK, MUTED = "#0f172a", "#64748b"

# Grade A (safest) to G (riskiest), green to red
GRADE_COLORS = dict(
    zip(
        CONFIG["grades"]["labels"],
        ["#15803d", "#22c55e", "#84cc16", "#eab308", "#f59e0b", "#ea580c", "#dc2626"],
        strict=True,
    )
)

# Plain-English names for the model's input columns
FEATURE_LABELS = {
    "loan_amnt": "Loan amount", "annual_inc": "Annual income", "dti": "Debt-to-income",
    "fico": "FICO score", "credit_history_years": "Credit history (years)",
    "revol_bal": "Credit card balance", "revol_util": "Credit utilization",
    "acc_open_past_24mths": "Accounts opened, last 24 months",
    "inq_last_6mths": "Credit inquiries, last 6 months",
    "delinq_2yrs": "Late payments, last 2 years",
    "home_ownership": "Home ownership", "purpose": "Loan purpose",
    "loan_to_income": "Loan-to-income", "revol_bal_to_income": "Card balance-to-income",
    "emp_length_years": "Years employed", "open_acc": "Open accounts",
    "pub_rec": "Public records", "pub_rec_bankruptcies": "Bankruptcies",
    "total_acc": "Total accounts", "mort_acc": "Mortgage accounts",
    "bc_util": "Bankcard utilization", "mo_sin_old_rev_tl_op": "Months since oldest card",
    "mths_since_recent_inq": "Months since last inquiry", "avg_cur_bal": "Average balance",
    "percent_bc_gt_75": "% cards over 75% used",
}  # fmt: skip

PAGES = [
    ("streamlit_app.py", "Score an applicant", ":material/person_search:"),
    ("pages/2_Portfolio.py", "Portfolio", ":material/donut_large:"),
    ("pages/3_Model_comparison.py", "Model comparison", ":material/compare_arrows:"),
    ("pages/4_Monitoring.py", "Monitoring", ":material/monitor_heart:"),
    ("pages/5_Production_simulation.py", "Production simulation", ":material/play_circle:"),
]

# One Plotly look for every chart
pio.templates["credit"] = go.layout.Template(
    layout={
        "font": {"family": "Inter, Segoe UI, sans-serif", "color": INK, "size": 13},
        "title": {"font": {"size": 15, "color": INK}, "x": 0, "xanchor": "left"},
        "colorway": [BLUE, ORANGE, GREEN, RED, GREY],
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "margin": {"l": 10, "r": 10, "t": 20, "b": 10},
        "xaxis": {"gridcolor": "#e9eef5", "zeroline": False, "linecolor": "#cbd5e1"},
        "yaxis": {"gridcolor": "#e9eef5", "zeroline": False, "linecolor": "#cbd5e1"},
        "legend": {"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0, "xanchor": "left"},
        "hoverlabel": {"bgcolor": "white", "font": {"color": INK}},
    }
)
pio.templates.default = "plotly_white+credit"

CSS = """
<style>
/* Page width and spacing */
.block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1300px;}
[data-testid="stAppDeployButton"] {display: none;}

/* Hero header */
.hero {
  background: linear-gradient(120deg, #0f1b33 0%, #1e3a8a 60%, #2563eb 100%);
  color: #fff; border-radius: 16px; padding: 1.6rem 2rem; margin-bottom: 1.4rem;
  box-shadow: 0 10px 30px -12px rgba(30, 58, 138, .45);
}
.hero .eyebrow {
  text-transform: uppercase; letter-spacing: .12em; font-size: .72rem;
  opacity: .75; font-weight: 600;
}
.hero h1 {color: #fff; font-size: 1.9rem; font-weight: 700; margin: .25rem 0 .35rem; padding: 0;}
.hero p {margin: 0; opacity: .85; font-size: .98rem; max-width: 60rem;}

/* Metric cards */
[data-testid="stMetric"] {
  background: #fff; border: 1px solid #e2e8f0; border-radius: 12px;
  padding: .9rem 1.1rem; box-shadow: 0 1px 2px rgba(15, 23, 42, .04);
}
[data-testid="stMetricLabel"] p {
  color: #64748b; font-size: .78rem; font-weight: 600;
  text-transform: uppercase; letter-spacing: .04em;
}
[data-testid="stMetricLabel"] p {white-space: normal; word-break: normal; overflow-wrap: normal;}

/* Production simulation: tiles wrap into as many equal columns as fit */
.st-key-sim-tiles {
  display: grid !important; gap: .75rem; align-items: stretch !important;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
}
.st-key-sim-tiles > div {width: auto !important; min-width: 0; height: auto !important;
  align-self: stretch !important;}
.st-key-sim-tiles [data-testid="stMetric"] {height: 100%; box-sizing: border-box;}
.st-key-sim-buttons {flex-wrap: wrap;}
[data-testid="stMetricValue"] {font-weight: 700; color: #0f172a;}
[data-testid="stMetricValue"] > div {overflow: visible; text-overflow: clip;}

/* Bordered containers become white cards */
[class*="st-key-card-"] {
  background: #fff; box-shadow: 0 1px 3px rgba(15, 23, 42, .05);
}
[class*="st-key-card-"] [data-testid="stMetric"] {background: #f8fafc;}
.section-label {
  font-size: .75rem; font-weight: 700; color: #2563eb; text-transform: uppercase;
  letter-spacing: .08em; margin: .2rem 0 .1rem;
}
.card-title {font-size: 1.05rem; font-weight: 700; color: #0f172a; margin-bottom: .2rem;}
.card-sub {font-size: .85rem; color: #64748b; margin-bottom: .6rem;}

/* Decision and grade badges */
.decision {
  display: flex; align-items: center; justify-content: space-between; gap: 1rem;
  border-radius: 12px; padding: 1rem 1.2rem; margin-bottom: .8rem;
}
.decision.approve {background: #ecfdf3; border: 1px solid #a7f3c4;}
.decision.decline {background: #fef2f2; border: 1px solid #fecaca;}
.decision .label {font-size: .75rem; font-weight: 700; letter-spacing: .08em;
  text-transform: uppercase; color: #64748b;}
.decision .value {font-size: 1.6rem; font-weight: 800;}
.decision.approve .value {color: #15803d;}
.decision.decline .value {color: #b91c1c;}
.grade-badge {
  width: 3.2rem; height: 3.2rem; border-radius: 12px; color: #fff; font-weight: 800;
  font-size: 1.6rem; display: flex; align-items: center; justify-content: center;
}

/* Reason chips */
.reason {
  display: flex; align-items: center; gap: .6rem; background: #fff7ed;
  border: 1px solid #fed7aa; border-radius: 10px; padding: .55rem .8rem;
  margin-bottom: .45rem; font-size: .9rem; color: #7c2d12;
}
.reason .rank {
  background: #f97316; color: #fff; border-radius: 50%; min-width: 1.4rem; height: 1.4rem;
  display: flex; align-items: center; justify-content: center; font-size: .75rem;
  font-weight: 700;
}

.req {color: #dc2626; font-weight: 700;}
[data-testid="InputInstructions"] {display: none;}

/* Placeholder before the first score */
.placeholder {text-align: center; padding: 3.5rem 1.5rem;}
.placeholder .icon {font-size: 2.6rem; margin-bottom: .6rem;}

/* Production simulation */
.sim-date .label {font-size: .72rem; font-weight: 700; letter-spacing: .1em;
  text-transform: uppercase; color: #64748b;}
.sim-date .value {font-size: 2rem; font-weight: 800; color: #0f172a; line-height: 1.2;}
.sim-date .sub {font-size: .82rem; color: #64748b;}
.health {display: flex; align-items: center; gap: .7rem; border-radius: 12px;
  padding: .8rem 1.1rem; margin: .2rem 0 1rem; font-size: .92rem; flex-wrap: wrap;}
.health .dot {width: .75rem; height: .75rem; border-radius: 50%; flex: none;}
.health.green {background: #ecfdf3; border: 1px solid #a7f3c4; color: #14532d;}
.health.green .dot {background: #16a34a; box-shadow: 0 0 0 4px #bbf7d0;}
.health.amber {background: #fffbeb; border: 1px solid #fde68a; color: #78350f;}
.health.amber .dot {background: #d97706; box-shadow: 0 0 0 4px #fde68a;}
.health.red {background: #fef2f2; border: 1px solid #fecaca; color: #7f1d1d;}
.health.red .dot {background: #dc2626; box-shadow: 0 0 0 4px #fecaca;}
/* The line behind the icons is a background, so the scroll box cannot clip it */
.timeline {max-height: 460px; overflow-y: auto; padding-top: .3rem;
  background: linear-gradient(#e2e8f0, #e2e8f0) no-repeat 1.0rem 0 / 2px 100%;}
.event {display: flex; gap: .7rem; margin: 0 0 .9rem; align-items: flex-start;}
.event code {font-size: .8rem;}
.event .icon {background: #fff; border: 1px solid #e2e8f0; border-radius: 50%;
  min-width: 2.1rem; height: 2.1rem; display: flex; align-items: center;
  justify-content: center; font-size: 1rem;}
.event .when {font-size: .72rem; font-weight: 700; color: #64748b; text-transform: uppercase;
  letter-spacing: .06em;}
.event .what {font-weight: 700; color: #0f172a; font-size: .95rem;}
.event .detail {font-size: .85rem; color: #475569;}
.event.alert .what {color: #b91c1c;}
.event.approved .what {color: #15803d;}

/* Comparison table */
table.compare {width: 100%; border-collapse: collapse; font-size: .92rem;}
table.compare th {
  text-align: right; color: #64748b; font-size: .75rem; text-transform: uppercase;
  letter-spacing: .06em; padding: .5rem .9rem; border-bottom: 2px solid #e2e8f0;
}
table.compare th:first-child, table.compare td:first-child {text-align: left;}
table.compare td {
  text-align: right; padding: .55rem .9rem; border-bottom: 1px solid #f1f5f9;
  font-variant-numeric: tabular-nums;
}
table.compare td.best {color: #15803d; font-weight: 700;}

/* Sidebar */
[data-testid="stSidebar"] .brand {font-size: 1.15rem; font-weight: 800; color: #fff;}
[data-testid="stSidebar"] .brand-sub {font-size: .8rem; color: #94a3b8; margin-bottom: 1rem;}
[data-testid="stSidebar"] .side-note {font-size: .78rem; color: #94a3b8; line-height: 1.45;}
</style>
"""


def setup_page(title, subtitle, eyebrow="Credit risk model"):
    """Page config, shared styling, sidebar navigation and the page header."""
    st.set_page_config(
        page_title=f"{title} · Credit risk",
        page_icon=":material/account_balance:",
        layout="wide",
        initial_sidebar_state="auto",
    )
    st.markdown(CSS, unsafe_allow_html=True)
    sidebar()
    st.markdown(
        f'<div class="hero"><div class="eyebrow">{eyebrow}</div>'
        f"<h1>{title}</h1><p>{subtitle}</p></div>",
        unsafe_allow_html=True,
    )


def sidebar():
    with st.sidebar:
        st.markdown(
            '<div class="brand">Credit Risk Lab</div>'
            '<div class="brand-sub">Probability-of-default model · LendingClub</div>',
            unsafe_allow_html=True,
        )
        for page, label, icon in PAGES:
            try:
                st.page_link(page, label=label, icon=icon)
            except Exception:  # pages unknown, e.g. when a page runs on its own in tests
                pass
        st.divider()
        st.markdown(
            '<div class="side-note">LightGBM champion with monotone constraints, Platt '
            "calibration and SHAP reason codes. Tested on 2015 loans the model never saw."
            "</div>",
            unsafe_allow_html=True,
        )


def card_header(title, subtitle=None):
    html = f'<div class="card-title">{title}</div>'
    if subtitle:
        html += f'<div class="card-sub">{subtitle}</div>'
    st.markdown(html, unsafe_allow_html=True)


def section_label(text):
    st.markdown(f'<div class="section-label">{text}</div>', unsafe_allow_html=True)


@st.cache_data
def load_sample():
    """30,000 random loans from 2015, already scored by report.py."""
    return pd.read_parquet(path("models") / "app_data.parquet")


@st.cache_data
def load_metrics():
    return json.loads((path("models") / "metrics.json").read_text())


def load_reports():
    """Not cached, so a new monitoring report shows up right away."""
    return [json.loads(f.read_text()) for f in sorted(path("reports").glob("*.json"))]


def stop_if_not_trained():
    if not (path("models") / "app_data.parquet").exists():
        st.error("No trained model yet. Run `python -m credit_risk.pipeline` first.")
        st.stop()
