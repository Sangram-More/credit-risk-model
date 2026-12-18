"""Page 3: scorecard vs. LightGBM."""

import plotly.graph_objects as go
import streamlit as st
from common import (
    BLUE,
    GREY,
    ORANGE,
    card_header,
    load_metrics,
    load_sample,
    setup_page,
    stop_if_not_trained,
)
from sklearn.metrics import roc_curve

from credit_risk.evaluate import calibration_table

setup_page(
    "Scorecard vs. LightGBM",
    "A transparent WoE scorecard against the gradient-boosted champion, both tested on 2015 "
    "loans that neither model saw during training.",
)
stop_if_not_trained()
sample = load_sample()
results = load_metrics()["results"]
MODELS = {"lightgbm": ("LightGBM", BLUE), "scorecard": ("Scorecard", ORANGE)}

lgb, card = results["lightgbm"]["oot"], results["scorecard"]["oot"]
boxes = st.columns(4)
for box, (key, label, better_low) in zip(
    boxes,
    [("auc", "AUC", False), ("gini", "Gini", False), ("ks", "KS", False),
     ("brier", "Brier score", True)],
    strict=True,
):  # fmt: skip
    delta = lgb[key] - card[key]
    box.metric(
        f"{label} · LightGBM", f"{lgb[key]:.3f}", f"{delta:+.3f} vs scorecard",
        delta_color="inverse" if better_low else "normal",
    )  # fmt: skip

with st.container(border=True, key="card-1"):
    card_header("All 2015 loans", "Out-of-time test set, never used for training or tuning.")
    # (key, label, format, which is better: "high", "low" or None)
    ROWS = [
        ("auc", "AUC", "{:.4f}", "high"), ("gini", "Gini", "{:.4f}", "high"),
        ("ks", "KS", "{:.4f}", "high"), ("brier", "Brier score", "{:.4f}", "low"),
        ("mean_pd", "Mean predicted PD", "{:.1%}", None),
        ("default_rate", "Observed default rate", "{:.1%}", None),
    ]  # fmt: skip
    html = '<table class="compare"><tr><th>Metric</th><th>Scorecard</th><th>LightGBM</th></tr>'
    for key, label, fmt, better in ROWS:
        a, b = card[key], lgb[key]
        best = {"high": max(a, b), "low": min(a, b)}.get(better)
        cells = "".join(
            f'<td class="{"best" if v == best else ""}">{fmt.format(v)}</td>' for v in (a, b)
        )
        html += f"<tr><td>{label}</td>{cells}</tr>"
    st.markdown(html + "</table>", unsafe_allow_html=True)

roc, calibration = go.Figure(), go.Figure()
for name, (label, color) in MODELS.items():
    x, y, _ = roc_curve(sample["target"], sample[f"pd_{name}"])
    roc.add_scatter(x=x, y=y, name=label, line={"color": color, "width": 2.5})
    t = calibration_table(sample["target"], sample[f"pd_{name}"])
    calibration.add_scatter(
        x=t["predicted"], y=t["observed"], name=label, mode="lines+markers",
        line={"color": color, "width": 2.5},
    )  # fmt: skip
roc.add_scatter(x=[0, 1], y=[0, 1], name="Random", line={"color": GREY, "dash": "dash"})
calibration.add_scatter(
    x=[0, 0.4], y=[0, 0.4], name="Perfect", line={"color": GREY, "dash": "dash"}
)
roc.update_layout(xaxis_title="good loans flagged", yaxis_title="defaults caught", height=380)
calibration.update_layout(
    xaxis_title="predicted PD", yaxis_title="observed default rate", height=380
)
calibration.update_xaxes(tickformat=".0%")
calibration.update_yaxes(tickformat=".0%")

left, right = st.columns(2)
with left, st.container(border=True, key="card-2"):
    card_header("ROC curve", "Higher and further left is better.")
    st.plotly_chart(roc, width="stretch", theme=None)
with right, st.container(border=True, key="card-3"):
    card_header("Calibration", "Closer to the dashed line means the PDs can be trusted as-is.")
    st.plotly_chart(calibration, width="stretch", theme=None)
st.caption("Charts use a 30,000-loan sample; the table and cards use every 2015 loan.")

gain = lgb["auc"] - card["auc"]
with st.container(border=True, key="card-4"):
    card_header("What the extra complexity buys you")
    st.write(
        f"LightGBM adds **{gain:.3f} AUC**. Its monotonic constraints and SHAP reason codes keep "
        "it explainable, but the scorecard is still simpler to audit: every applicant's score is "
        "a sum of fixed points. Where each decision must be checked by hand, the scorecard is a "
        "reasonable choice; otherwise the better ranking is worth having."
    )
