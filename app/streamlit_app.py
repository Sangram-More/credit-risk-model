"""Page 1: score one applicant. Run with: streamlit run app/streamlit_app.py"""

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from common import (
    AMBER,
    FEATURE_LABELS,
    GRADE_COLORS,
    GREEN,
    RED,
    card_header,
    load_sample,
    section_label,
    setup_page,
    stop_if_not_trained,
)

from credit_risk.config import CONFIG
from credit_risk.features import CATEGORIES, FEATURES
from credit_risk.scoring import load_champion, score_applicant

setup_page(
    "Score an applicant",
    "Enter an application to get its probability of default, risk grade, expected loss and "
    "the reasons behind the decision.",
)
stop_if_not_trained()
sample = load_sample()

# The form starts from a real (2015) applicant. Fields not shown keep that loan's values.
with st.sidebar:
    st.divider()
    row_number = st.number_input(
        "Start from sample loan #", 0, len(sample) - 1, 0,
        help="Pre-fills the form with a real 2015 applicant. Fields not shown keep its values.",
    )  # fmt: skip
row = sample.iloc[int(row_number)][FEATURES].to_dict()

# (label, min, max, step, format); grouped the way an underwriter reads an application
SECTIONS = {
    "Loan": {
        "loan_amnt": ("Loan amount ($)", 500, 40_000, 500, "%.0f"),
    },
    "Income & debt": {
        "annual_inc": ("Annual income ($)", 1_000, 10_000_000, 1_000, "%.0f"),
        "dti": ("Debt-to-income (%)", 0, 100, 0.5, "%.1f"),
        "revol_bal": ("Credit card balance ($)", 0, 3_000_000, 500, "%.0f"),
        "revol_util": ("Credit utilization (%)", 0, 150, 1, "%.1f"),
    },
    "Credit history": {
        "fico": ("FICO score", 300, 850, 5, "%.0f"),
        "credit_history_years": ("Credit history (years)", 0, 100, 1, "%.1f"),
        "acc_open_past_24mths": ("Accounts opened, last 24 months", 0, 70, 1, "%.0f"),
        "inq_last_6mths": ("Credit inquiries, last 6 months", 0, 40, 1, "%.0f"),
        "delinq_2yrs": ("Late payments, last 2 years", 0, 60, 1, "%.0f"),
    },
}
REQUIRED = {"loan_amnt", "annual_inc"}  # the model can handle any other field left empty
CATEGORY_LABELS = {"home_ownership": "Home ownership", "purpose": "Loan purpose"}
LABELS = {f: spec[0] for fields in SECTIONS.values() for f, spec in fields.items()}
LABELS = FEATURE_LABELS | LABELS  # form labels (with units) win in the SHAP chart


def number_field(column, feature, label, low, high, step, fmt):
    # The box is pre-filled through session state with value=None, so the user can also clear
    # it (a box created with a number as its value snaps back to that number when emptied).
    # A missing value shows as an empty box and stays missing.
    # Every argument is a float, so the step must be one too; the default (0.01) would make
    # the +/- buttons change nothing visible in a whole-number field.
    key = f"{feature}-{row_number}"
    if key not in st.session_state:
        start = None if np.isnan(row[feature]) else float(np.clip(row[feature], low, high))
        st.session_state[key] = start
    if feature in REQUIRED:
        label += " :red[*]"
    value = column.number_input(
        label, float(low), float(high), None, float(step), format=fmt, key=key
    )
    row[feature] = np.nan if value is None else value


def category_field(column, feature):
    options = CATEGORIES[feature]
    row[feature] = column.selectbox(
        CATEGORY_LABELS[feature], options, options.index(row[feature]),
        format_func=lambda o: o.replace("_", " ").capitalize(), key=f"{feature}-{row_number}",
    )  # fmt: skip


form_col, result_col = st.columns([11, 9], gap="large")

with form_col, st.container(border=True, key="card-1"):
    card_header(
        "Application",
        'Change any field and press Score. Fields marked <span class="req">*</span> are '
        "required; any other field can be left empty.",
    )
    with st.form("applicant", border=False, enter_to_submit=False):
        # Two fields per row, each row its own columns so the boxes line up even when a
        # long label wraps; three per row left too little room for the numbers.
        for section in SECTIONS:
            section_label(section)
            fields = list(SECTIONS[section])
            if section == "Loan":
                fields += ["purpose", "home_ownership"]
            for start in range(0, len(fields), 2):
                for column, feature in zip(
                    st.columns(2, vertical_alignment="bottom"),
                    fields[start : start + 2],
                    strict=False,
                ):
                    if feature in CATEGORIES:
                        category_field(column, feature)
                    else:
                        number_field(column, feature, *SECTIONS[section][feature])
        submitted = st.form_submit_button("Score applicant", type="primary", width="stretch")

# Results appear only once the form is submitted, and disappear again when another sample
# loan is picked, so what is shown always matches the fields as they were scored.
if submitted:
    st.session_state["scored_loan"] = row_number
if st.session_state.get("scored_loan") != row_number:
    with result_col, st.container(border=True, key="card-2"):
        st.markdown(
            '<div class="placeholder"><div class="icon">📋</div>'
            '<div class="card-title">No score yet</div>'
            '<div class="card-sub">Review the application, then press <b>Score applicant</b> '
            "to see the decision, grade, expected loss and the reasons behind it.</div></div>",
            unsafe_allow_html=True,
        )
    st.stop()

if np.isnan(row["loan_amnt"]) or np.isnan(row["annual_inc"]):
    with result_col:
        st.warning("Loan amount and annual income are required.")
    st.stop()

result = score_applicant(row)
cutoff = float(load_champion().cutoff)


def pd_gauge(value):
    top = max(0.5, value * 1.2)
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value * 100,
            number={"suffix": "%", "valueformat": ".1f", "font": {"size": 38}},
            gauge={
                "axis": {"range": [0, top * 100], "ticksuffix": "%", "tickwidth": 1},
                "bar": {"color": "#0f172a", "thickness": 0.28},
                "bgcolor": "white",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, cutoff * 100], "color": "#bbf7d0"},
                    {"range": [cutoff * 100, min(top, cutoff * 2) * 100], "color": "#fde68a"},
                    {"range": [min(top, cutoff * 2) * 100, top * 100], "color": "#fecaca"},
                ],
                "threshold": {
                    "line": {"color": RED, "width": 3},
                    "thickness": 0.85,
                    "value": cutoff * 100,
                },
            },
            title={"text": "Probability of default", "font": {"size": 13, "color": "#64748b"}},
        )
    )
    fig.update_layout(height=230, margin={"l": 40, "r": 40, "t": 40, "b": 10})
    return fig


with result_col, st.container(border=True, key="card-2"):
    approved = result["decision"] == "Approve"
    st.markdown(
        f'<div class="decision {"approve" if approved else "decline"}">'
        f'<div><div class="label">Decision</div>'
        f'<div class="value">{"✓ Approve" if approved else "✕ Decline"}</div></div>'
        f'<div style="text-align:center"><div class="label">Grade</div>'
        f'<div class="grade-badge" style="background:{GRADE_COLORS[result["grade"]]}">'
        f"{result['grade']}</div></div></div>",
        unsafe_allow_html=True,
    )
    st.plotly_chart(
        pd_gauge(result["pd"]), width="stretch", theme=None, config={"displayModeBar": False}
    )
    rate = CONFIG["approval_rate"]
    st.caption(f"Red line: approval cutoff at {cutoff:.1%} PD (safest {rate:.0%} of applicants).")
    m1, m2 = st.columns(2)
    m1.metric("Score (points)", result["points"])
    m2.metric("Expected loss", f"${result['expected_loss']:,.0f}")

    st.markdown("&nbsp;", unsafe_allow_html=True)
    card_header(
        "What raised the risk",
        "Only the factors that counted against the applicant."
        if approved
        else "The main reasons for the decline.",
    )
    chips = "".join(
        f'<div class="reason"><span class="rank">{i}</span>{code["reason"]}</div>'
        for i, code in enumerate(result["reasons"], 1)
    )
    st.markdown(chips or "Nothing raised the risk.", unsafe_allow_html=True)


def waterfall(explanation, top=10):
    """SHAP contributions as a horizontal waterfall, largest first."""
    values = np.asarray(explanation.values, dtype=float)
    order = np.argsort(-np.abs(values))
    shown, rest = order[:top], order[top:]

    def describe(i):
        value = explanation.data[i]
        if isinstance(value, str):
            value = value.replace("_", " ")
        elif value is None or (isinstance(value, float) and np.isnan(value)):
            value = "missing"
        else:
            value = f"{float(value):,.2f}".rstrip("0").rstrip(".")
        return f"{LABELS.get(FEATURES[i], FEATURES[i])} = {value}"

    labels = [describe(i) for i in shown[::-1]]
    deltas = list(values[shown[::-1]])
    if len(rest):
        labels.insert(0, f"{len(rest)} other features")
        deltas.insert(0, float(values[rest].sum()))
    base = float(np.ravel(explanation.base_values)[0])

    fig = go.Figure(
        go.Waterfall(
            orientation="h",
            base=base,
            measure=["relative"] * len(deltas),
            y=labels,
            x=deltas,
            text=[f"{d:+.2f}" for d in deltas],
            textposition="outside",
            increasing={"marker": {"color": RED}},
            decreasing={"marker": {"color": GREEN}},
            connector={"line": {"color": "#cbd5e1", "width": 1}},
            hovertemplate="<b>%{y}</b><br>%{customdata}<extra></extra>",
            customdata=[
                f"{'raises' if d > 0 else 'lowers'} the log-odds of default by {abs(d):.2f}"
                for d in deltas
            ],
        )
    )
    final = base + sum(deltas)
    # Room on both sides so the value labels never run into the axis text
    path = base + np.concatenate([[0], np.cumsum(deltas)])
    pad = (path.max() - path.min()) * 0.15
    fig.update_xaxes(range=[path.min() - pad, path.max() + pad])
    fig.add_vline(base, line_dash="dot", line_color="#94a3b8", annotation_text="average applicant",
                  annotation_position="bottom")  # fmt: skip
    fig.add_vline(final, line_dash="dash", line_color=AMBER, line_width=2,
                  annotation_text=f"this applicant ({final:.2f})",
                  annotation_position="top", annotation_font_color=AMBER)  # fmt: skip
    fig.update_layout(
        height=40 * len(labels) + 130,
        showlegend=False,
        xaxis_title="log-odds of default (red raises the risk, green lowers it)",
        margin={"l": 10, "r": 40, "t": 40, "b": 10},
    )
    return fig


with st.container(border=True, key="card-3"):
    card_header(
        "How the model got there",
        "Each bar is one feature's contribution (SHAP value) for this applicant, starting from "
        "the average applicant (dotted line). Units are raw log-odds, before calibration.",
    )
    st.plotly_chart(
        waterfall(result["explanation"]),
        width="stretch",
        theme=None,
        config={"displayModeBar": False},
    )
