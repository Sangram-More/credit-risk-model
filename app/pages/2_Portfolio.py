"""Page 2: grades, and the trade-off between approvals and losses."""

import plotly.express as px
import streamlit as st
from common import (
    BLUE,
    GRADE_COLORS,
    GREY,
    card_header,
    load_metrics,
    load_sample,
    setup_page,
    stop_if_not_trained,
)

from credit_risk.calibrate import approval_curve, expected_loss

setup_page(
    "Portfolio view",
    "How the model's grades behave on real 2015 loans, and what each approval policy would "
    "cost in expected losses.",
)
stop_if_not_trained()
sample = load_sample()
lgd = load_metrics()["lgd"]

by_grade = sample.groupby("grade").agg(
    loans=("pd", "size"), predicted=("pd", "mean"), actual=("target", "mean")
)
grade_colors = [GRADE_COLORS[g] for g in by_grade.index]

top = st.columns(4)
top[0].metric("Loans in sample", f"{len(sample):,}")
top[1].metric("Observed default rate", f"{sample['target'].mean():.1%}")
top[2].metric("Mean predicted PD", f"{sample['pd'].mean():.1%}")
top[3].metric("Loss given default", f"{lgd:.0%}")

left, right = st.columns(2)
with left, st.container(border=True, key="card-1"):
    card_header("Loans per grade", "Grade A is the safest, G the riskiest.")
    fig = px.bar(by_grade.reset_index(), x="grade", y="loans", color="grade",
                 color_discrete_sequence=grade_colors)  # fmt: skip
    fig.update_layout(showlegend=False, height=320, xaxis_title=None, yaxis_title="loans")
    st.plotly_chart(fig, width="stretch", theme=None)
with right, st.container(border=True, key="card-2"):
    card_header("Default rate by grade", "Bars: what happened. Dots: what the model predicted.")
    fig = px.bar(by_grade.reset_index(), x="grade", y="actual", color="grade",
                 color_discrete_sequence=grade_colors)  # fmt: skip
    fig.add_scatter(x=by_grade.index, y=by_grade["predicted"], mode="markers", name="predicted",
                    marker={"color": "#0f172a", "size": 10, "symbol": "diamond"})  # fmt: skip
    fig.update_layout(showlegend=False, height=320, xaxis_title=None)
    fig.update_yaxes(tickformat=".0%", title="default rate")
    st.plotly_chart(fig, width="stretch", theme=None)

with st.container(border=True, key="card-3"):
    card_header(
        "Choose an approval rate",
        "Approve the safest applicants first and see what the portfolio would look like.",
    )
    rate = st.slider("Approve the safest … % of applicants", 5, 100, 70, 5) / 100
    approved = sample.nsmallest(int(len(sample) * rate), "pd")
    loss = expected_loss(approved["pd"], lgd, approved["loan_amnt"]).sum()

    boxes = st.columns(4)
    boxes[0].metric("PD cutoff", f"{approved['pd'].max():.1%}")
    boxes[1].metric("Expected loss", f"${loss / 1e6:,.1f}M")
    boxes[2].metric("Loss per $ lent", f"{loss / approved['loan_amnt'].sum():.1%}")
    boxes[3].metric("Actual default rate", f"{approved['target'].mean():.1%}")

    fig = px.area(
        approval_curve(sample, lgd), x="approval_rate", y="expected_loss",
        color_discrete_sequence=[BLUE],
    )  # fmt: skip
    fig.add_vline(x=rate, line_dash="dot", line_color=GREY, annotation_text=f"{rate:.0%}")
    fig.update_xaxes(tickformat=".0%", title="approval rate")
    fig.update_yaxes(title="expected loss ($)")
    fig.update_layout(height=340)
    st.plotly_chart(fig, width="stretch", theme=None)
    st.caption(f"Expected loss = PD × LGD ({lgd:.0%}, estimated from past defaults) × loan amount.")

with st.expander("Grade table"):
    table = by_grade.rename(
        columns={"loans": "Loans", "predicted": "Predicted default rate",
                 "actual": "Observed default rate"}
    ).rename_axis("Grade")  # fmt: skip
    st.dataframe(
        table.style.format(
            {"Loans": "{:,}", "Predicted default rate": "{:.1%}", "Observed default rate": "{:.1%}"}
        ),
        width="content",
    )
