"""Page 4: drift over time, read from monitoring/reports/."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from common import BLUE, FEATURE_LABELS, GREY, RED, card_header, load_reports, setup_page

from credit_risk.config import CONFIG

setup_page(
    "Monitoring",
    "Monthly drift checks on the score and every input, plus performance on early defaults "
    "once their labels arrive.",
)
reports = load_reports()
if not reports:
    st.info("No reports yet. Run `python -m credit_risk.monitor --months 1`.")
    st.stop()

cfg = CONFIG["monitoring"]
months = [r["month"] for r in reports]
features = sorted(reports[-1]["feature_psi"])


def drift_chart(values):
    fig = go.Figure()
    fig.add_hrect(y0=cfg["psi_watch"], y1=cfg["psi_action"], fillcolor="#fef3c7",
                  opacity=0.6, line_width=0, layer="below")  # fmt: skip
    fig.add_scatter(
        x=months, y=values, mode="lines+markers", line={"color": BLUE, "width": 2.5},
        name="PSI",
        marker={"color": [RED if v > cfg["psi_action"] else BLUE for v in values], "size": 8},
    )  # fmt: skip
    fig.add_hline(cfg["psi_watch"], line_dash="dot", line_color=GREY, annotation_text="watch")
    fig.add_hline(cfg["psi_action"], line_dash="dash", line_color=RED, annotation_text="action")
    fig.update_layout(yaxis_title="PSI", height=340, showlegend=False)
    fig.update_xaxes(tickformat="%b %Y")
    return fig


latest = reports[-1]
breach_months = sum(bool(r["breaches"]) for r in reports)
boxes = st.columns(4)
boxes[0].metric("Latest month", latest["month"])
boxes[1].metric("Score PSI", f"{latest['score_psi']:.3f}")
boxes[2].metric("Status", latest["score_status"].capitalize())
boxes[3].metric("Months with a breach", f"{breach_months} of {len(reports)}")

with st.container(border=True, key="card-1"):
    card_header(
        "Score drift",
        f"PSI of the predicted PD against the training reference. Watch above "
        f"{cfg['psi_watch']}, act above {cfg['psi_action']}.",
    )
    fig = drift_chart([r["score_psi"] for r in reports])
    st.plotly_chart(fig, width="stretch", theme=None)

with st.container(border=True, key="card-2"):
    worst_feature = max(features, key=lambda f: max(r["feature_psi"][f] for r in reports))
    card_header("Feature drift", "Starts on the feature that drifted most.")
    feature = st.selectbox(
        "Feature", features, features.index(worst_feature),
        format_func=lambda f: f"{FEATURE_LABELS.get(f, f)}  ·  {f}",
    )  # fmt: skip
    fig = drift_chart([r["feature_psi"][feature] for r in reports])
    st.plotly_chart(fig, width="stretch", theme=None)

with st.container(border=True, key="card-3"):
    card_header(
        "Performance on early defaults",
        f"Labels arrive {cfg['label_lag_months']} months after the loans are issued.",
    )
    fig = go.Figure()
    fig.add_scatter(
        x=[r["performance"]["cohort_month"] for r in reports],
        y=[r["performance"]["early_ks"] for r in reports],
        mode="lines+markers", line={"color": BLUE, "width": 2.5}, name="KS",
    )  # fmt: skip
    limit = latest["performance"]["reference_early_ks"] - cfg["ks_drop"]
    fig.add_hline(limit, line_dash="dash", line_color=RED, annotation_text="action")
    fig.update_layout(xaxis_title="month the loans were issued", yaxis_title="KS", height=340)
    fig.update_xaxes(tickformat="%b %Y")
    st.plotly_chart(fig, width="stretch", theme=None)

with st.container(border=True, key="card-4"):
    card_header("Breaches")
    rows = [{"month": r["month"], "breach": b} for r in reports for b in r["breaches"]]
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    else:
        st.success("No breaches so far.")
