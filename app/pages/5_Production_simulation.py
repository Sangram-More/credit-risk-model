"""Page 5: replay the model's life in production, one month at a time.

Reads what the monitoring replay already wrote (monitoring/reports, monitoring/retrain) and
shows only what would have been known at the simulated date. Nothing here changes a file:
approving a challenger is recorded for the demo only.
"""

import json
import re
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from common import (
    AMBER,
    BLUE,
    FEATURE_LABELS,
    GREEN,
    GREY,
    RED,
    card_header,
    load_reports,
    setup_page,
)

from credit_risk.config import CONFIG, ROOT, path
from credit_risk.features import CATEGORIES

setup_page(
    "Production simulation",
    "Step through 2016–2018 as if the model were live. Each month brings new applications, "
    "drift checks, late-arriving default labels, alerts, and a human decision on retraining.",
    eyebrow="Model in production",
)
reports = load_reports()
if not reports:
    st.info("No reports yet. Run `python -m credit_risk.monitor --months 36`.")
    st.stop()

cfg = CONFIG["monitoring"]
months = [r["month"] for r in reports]
by_month = {r["month"]: r for r in reports}
LAG = cfg["label_lag_months"]


NO_TOOLBAR = {"displayModeBar": False}
METRIC_NAMES = {"auc": "AUC", "ks": "KS", "brier": "Brier score"}


def readable(text):
    """Swap raw column names in alert text for plain names."""
    for raw in sorted(FEATURE_LABELS, key=len, reverse=True):
        text = text.replace(f"PSI of {raw} ", f"PSI of {FEATURE_LABELS[raw].lower()} ")
    return text


def label(month):
    return pd.Period(month, "M").strftime("%b %Y")


# ---------- Retrain notes written by `python -m credit_risk.retrain --month` ----------
@st.cache_data
def load_retrain_notes():
    notes = {}
    for file in sorted((ROOT / "monitoring" / "retrain").glob("20*.md")):
        text = file.read_text(encoding="utf-8")
        rows = {}
        for line in text.splitlines():
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) == 3 and cells[0] not in ("Metric", "---"):
                try:
                    rows[cells[0]] = (float(cells[1]), float(cells[2]))
                except ValueError:
                    pass
        windows = dict(re.findall(r"- (train|calib|holdout): (.+)", text))
        notes[file.stem] = {
            "skipped": "Skipped" in text,
            "reason": text.split("Skipped:", 1)[1].strip() if "Skipped" in text else "",
            "metrics": rows,
            "windows": windows,
            "wins": "Challenger wins: yes" in text,
        }
    return notes


notes = load_retrain_notes()

# ---------- Time control ----------
if "sim_month" not in st.session_state:
    st.session_state["sim_month"] = months[0]
    st.session_state["playing"] = False
    st.session_state["decisions"] = {}


def step(n):
    i = months.index(st.session_state["sim_month"])
    st.session_state["sim_month"] = months[int(np.clip(i + n, 0, len(months) - 1))]


def jump(month):
    st.session_state["sim_month"] = month
    st.session_state["playing"] = False


def toggle_play():
    if st.session_state["sim_month"] == months[-1]:
        st.session_state["sim_month"] = months[0]
    st.session_state["playing"] = not st.session_state["playing"]


# Autoplay: the previous run asked for one more month. The month must change here, before
# the slider that owns it is drawn.
if st.session_state.pop("advance", False) and st.session_state["playing"]:
    step(1)
    if st.session_state["sim_month"] == months[-1]:
        st.session_state["playing"] = False


with st.container(border=True, key="card-1"):
    now = st.session_state["sim_month"]
    i = months.index(now)
    left, right = st.columns([2, 3], vertical_alignment="center")
    with left:
        st.markdown(
            f'<div class="sim-date"><div class="label">Simulated date</div>'
            f'<div class="value">{label(now)}</div>'
            f'<div class="sub">Month {i + 1} of {len(months)} in production · champion trained on '
            f"loans up to {label(by_month[now]['model_train_end'])}</div></div>",
            unsafe_allow_html=True,
        )
    with right:
        # Buttons keep their natural width and wrap to a second line on narrow screens
        with st.container(horizontal=True, gap="small", key="sim-buttons"):
            st.button("⏮", on_click=jump, args=(months[0],), disabled=i == 0,
                      help=f"Back to {label(months[0])}")  # fmt: skip
            st.button("◀ Back", on_click=step, args=(-1,), disabled=i == 0)
            st.button("Next ▶", on_click=step, args=(1,), disabled=i == len(months) - 1,
                      type="primary")  # fmt: skip
            st.button("⏸ Pause" if st.session_state["playing"] else "▶ Play",
                      on_click=toggle_play)  # fmt: skip
        st.select_slider(
            "Jump to month", options=months, key="sim_month", format_func=label,
            label_visibility="collapsed",
        )  # fmt: skip

now = st.session_state["sim_month"]
i = months.index(now)
seen = reports[: i + 1]  # only what has happened by the simulated date
report = by_month[now]

# ---------- Health banner and tiles ----------
watch_features = [f for f, v in report["feature_psi"].items() if v > cfg["psi_watch"]]
if report["breaches"]:
    status, css, detail = "Action needed", "red", readable("; ".join(report["breaches"]))
elif report["score_status"] != "stable" or watch_features:
    status, css = "Watch", "amber"
    names = ", ".join(FEATURE_LABELS.get(f, f) for f in watch_features[:3])
    detail = (
        f"Some inputs are drifting ({names}). No threshold crossed yet."
        if names
        else ("The score distribution is drifting. No threshold crossed yet.")
    )
else:
    status, css, detail = "Stable", "green", "Score and inputs look like the training data."
st.markdown(
    f'<div class="health {css}"><span class="dot"></span><b>Model health: {status}</b>'
    f"<span>{detail}</span></div>",
    unsafe_allow_html=True,
)

reviews = [m for m in notes if m <= now]
last_review = reviews[-1] if reviews else None
# Alerts before the latest retraining review count as handled; any from its month on are open.
since = [r for r in seen if r["breaches"] and (last_review is None or r["month"] >= last_review)]
prev = seen[-2] if len(seen) > 1 else None
# A grid (see .st-key-sim-tiles in common.py): 5 tiles in a row when there is room,
# fewer per row on laptops with the sidebar open, one per row on phones.
tiles = st.container(key="sim-tiles")
tiles.metric(
    "Applications", f"{report['loans']:,}",
    f"{report['loans'] - prev['loans']:+,}" if prev else None,
    delta_color="off", chart_data=[r["loans"] for r in seen], chart_type="area",
)  # fmt: skip
tiles.metric(
    "Mean PD", f"{report['mean_pd']:.1%}",
    f"{(report['mean_pd'] - prev['mean_pd']) * 100:+.1f} pts" if prev else None,
    delta_color="inverse", chart_data=[r["mean_pd"] for r in seen], chart_type="area",
)  # fmt: skip
tiles.metric(
    "Score PSI", f"{report['score_psi']:.3f}", report["score_status"].capitalize(),
    delta_color={"stable": "green", "watch": "orange", "action": "red"}[report["score_status"]],
    delta_arrow="off", chart_data=[r["score_psi"] for r in seen], chart_type="area",
)  # fmt: skip
tiles.metric(
    "Open alerts",
    len(since),
    help="Months with a threshold breach since the last retraining review.",
)
tiles.metric(
    "Early-default KS", f"{report['performance']['early_ks']:.3f}",
    label(report["performance"]["cohort_month"]), delta_color="off", delta_arrow="off",
    help=f"Ranking power on loans issued {LAG} months ago, whose early-default labels have "
    "just arrived.", chart_data=[r["performance"]["early_ks"] for r in seen], chart_type="line",
)  # fmt: skip

# ---------- Charts that grow month by month ----------
x_range = [pd.Period(months[0], "M").start_time - pd.Timedelta(days=20),
           pd.Period(months[-1], "M").start_time + pd.Timedelta(days=20)]  # fmt: skip


def grow_chart(height=300):
    fig = go.Figure()
    fig.update_layout(height=height, showlegend=False)
    fig.update_xaxes(range=x_range, tickformat="%b %Y")
    fig.add_vline(pd.Period(now, "M").start_time, line_color="#0f172a", line_width=1,
                  line_dash="dot")  # fmt: skip
    return fig


left, right = st.columns(2)
with left, st.container(border=True, key="card-2"):
    card_header("Score drift so far", "PSI of this month's scores against the training data.")
    fig = grow_chart()
    fig.add_hrect(y0=cfg["psi_watch"], y1=cfg["psi_action"], fillcolor="#fef3c7", opacity=0.6,
                  line_width=0, layer="below")  # fmt: skip
    values = [r["score_psi"] for r in seen]
    fig.add_scatter(
        x=[r["month"] for r in seen], y=values, mode="lines+markers",
        line={"color": BLUE, "width": 2.5},
        marker={"size": 7, "color": [RED if v > cfg["psi_action"] else BLUE for v in values]},
        hovertemplate="%{x|%b %Y}: PSI %{y:.3f}<extra></extra>",
    )  # fmt: skip
    fig.add_hline(cfg["psi_action"], line_dash="dash", line_color=RED, annotation_text="action")
    fig.update_yaxes(range=[0, max(0.3, max(values) * 1.15)], title="PSI")
    st.plotly_chart(fig, width="stretch", theme=None, config=NO_TOOLBAR)

with right, st.container(border=True, key="card-3"):
    card_header(
        "Performance, as labels arrive",
        f"Default labels arrive {LAG} months late, so the newest months cannot be judged yet "
        "(grey area).",
    )
    fig = grow_chart()
    cohorts = [r["performance"]["cohort_month"] for r in seen]
    fig.add_vrect(x0=pd.Period(cohorts[-1], "M").start_time, x1=pd.Period(now, "M").start_time,
                  fillcolor="#e2e8f0", opacity=0.6, line_width=0, layer="below",
                  annotation_text="labels not in yet", annotation_position="top left")  # fmt: skip
    limit = report["performance"]["reference_early_ks"] - cfg["ks_drop"]
    ks = [r["performance"]["early_ks"] for r in seen]
    fig.add_scatter(
        x=cohorts, y=ks, mode="lines+markers", line={"color": BLUE, "width": 2.5},
        marker={"size": 7, "color": [RED if v < limit else BLUE for v in ks]},
        hovertemplate="loans from %{x|%b %Y}: KS %{y:.3f}<extra></extra>",
    )  # fmt: skip
    fig.add_hline(limit, line_dash="dash", line_color=RED, annotation_text="action")
    first_cohort = (pd.Period(months[0], "M") - LAG).start_time - pd.Timedelta(days=20)
    fig.update_xaxes(range=[first_cohort, x_range[1]])
    fig.update_yaxes(title="KS")
    st.plotly_chart(fig, width="stretch", theme=None, config=NO_TOOLBAR)


# ---------- Why did it drift? ----------
@st.cache_data
def reference():
    return json.loads((path("models") / "reference.json").read_text())


def drift_word(value):
    if value > cfg["psi_action"]:
        return "above the action line"
    return "in the watch zone" if value > cfg["psi_watch"] else "stable"


def bin_labels(edges):
    def fmt(v):
        return f"{v:,.0f}" if abs(v) >= 100 else f"{v:,.2f}".rstrip("0").rstrip(".")

    inner = [f"{fmt(a)}–{fmt(b)}" for a, b in zip(edges[:-1], edges[1:], strict=True)]
    return [f"< {fmt(edges[0])}", *inner, f"≥ {fmt(edges[-1])}", "missing"]


with st.container(border=True, key="card-4"):
    psi_now = report["feature_psi"]
    order = sorted(psi_now, key=psi_now.get, reverse=True)
    card_header(
        f"Why is it drifting? · {label(now)}",
        "Left: every input's PSI this month. Right: the selected input's distribution now "
        "compared with the training data. Bars that changed most drive the PSI.",
    )
    left, right = st.columns([2, 3], gap="large")
    with left:
        top = order[:10][::-1]
        fig = go.Figure(go.Bar(
            x=[psi_now[f] for f in top], y=[FEATURE_LABELS.get(f, f) for f in top],
            orientation="h",
            marker_color=[RED if psi_now[f] > cfg["psi_action"] else
                          AMBER if psi_now[f] > cfg["psi_watch"] else GREEN for f in top],
            hovertemplate="%{y}: PSI %{x:.3f}<extra></extra>",
        ))  # fmt: skip
        fig.add_vline(cfg["psi_watch"], line_dash="dot", line_color=GREY)
        fig.add_vline(cfg["psi_action"], line_dash="dash", line_color=RED)
        fig.update_layout(height=360, xaxis_title="PSI (top 10 inputs)")
        st.plotly_chart(fig, width="stretch", theme=None, config=NO_TOOLBAR)
    with right:
        # The label holds no monthly number: a keyed dropdown keeps its first labels.
        feature = st.selectbox(
            "Input", order, format_func=lambda f: FEATURE_LABELS.get(f, f), key="drift-feature",
        )  # fmt: skip
        ref = reference()["features"][feature]
        if "feature_shares" not in report:
            st.info("This month's report has no input distributions. "
                    "Rerun monitoring with `python -m credit_risk.pipeline`.")  # fmt: skip
        else:
            current = np.asarray(report["feature_shares"][feature])
            if feature in CATEGORIES:
                bins = [c.replace("_", " ").capitalize() for c in CATEGORIES[feature]]
            else:
                bins = bin_labels(ref["edges"])
            expected = np.asarray(ref["shares"])
            keep = (expected > 0.001) | (current > 0.001)  # hide empty bins, e.g. "missing"
            fig = go.Figure()
            fig.add_bar(x=np.array(bins)[keep], y=expected[keep], name="training data",
                        marker_color="#cbd5e1")  # fmt: skip
            fig.add_bar(x=np.array(bins)[keep], y=current[keep], name=label(now),
                        marker_color=BLUE)  # fmt: skip
            fig.update_layout(height=320, barmode="group", bargap=0.25, legend_title_text="")
            fig.update_xaxes(tickangle=-35, tickfont={"size": 11})
            fig.update_yaxes(tickformat=".0%", title="share of applicants")
            st.plotly_chart(fig, width="stretch", theme=None, config=NO_TOOLBAR)
            change = (current - expected)[keep]
            biggest = int(np.argmax(np.abs(change)))
            st.caption(
                f"PSI {psi_now[feature]:.3f} ({drift_word(psi_now[feature])}). "
                f"Biggest move: **{np.array(bins)[keep][biggest]}** went from "
                f"{expected[keep][biggest]:.1%} to {current[keep][biggest]:.1%} of applicants."
            )


# ---------- Event timeline ----------
def events_until(month):
    items = [(months[0], "live", "Model went live",
              f"LightGBM champion trained on loans up to {label(reports[0]['model_train_end'])}. "
              "Monthly drift checks start.")]  # fmt: skip
    for r in reports:
        if r["month"] > month:
            break
        if r["breaches"]:
            items.append((r["month"], "alert", "Drift alert raised",
                          readable("; ".join(r["breaches"]))))  # fmt: skip
        note = notes.get(r["month"])
        if note and note["skipped"]:
            items.append((r["month"], "skip", "Retraining skipped", note["reason"]))
        elif note:
            m = note["metrics"]
            auc = m.get("auc", (np.nan, np.nan))
            outcome = "beats" if note["wins"] else "does not beat"
            items.append((r["month"], "retrain", "Challenger trained",
                          f"Challenger {outcome} the champion: AUC {auc[0]:.4f} → {auc[1]:.4f}. "
                          + ("Waiting for human approval." if note["wins"] else "")))  # fmt: skip
        decision = st.session_state["decisions"].get(r["month"])
        if decision:
            items.append((decision["at"], decision["kind"], decision["title"], decision["text"]))
    # Newest first; within a month, later events (e.g. a decision after an alert) go on top
    order = sorted(enumerate(items), key=lambda pair: (pair[1][0], pair[0]), reverse=True)
    return [item for _, item in order]


def with_code(text):
    """Markdown `code` to HTML, since the event log is raw HTML."""
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", text)


ICONS = {"live": "🚀", "alert": "🚨", "skip": "⏭️", "retrain": "🧪", "approved": "✅",
         "rejected": "✋"}  # fmt: skip

left, right = st.columns([3, 2], gap="large")
with left, st.container(border=True, key="card-5"):
    events = events_until(now)
    card_header("Event log", f"{len(events)} events up to {label(now)}, newest first.")
    html = "".join(
        f'<div class="event {kind}"><div class="icon">{ICONS[kind]}</div><div>'
        f'<div class="when">{label(when)}</div><div class="what">{title}</div>'
        f'<div class="detail">{with_code(text)}</div></div></div>'
        for when, kind, title, text in events
    )
    st.markdown(f'<div class="timeline">{html}</div>', unsafe_allow_html=True)

with right, st.container(border=True, key="card-6"):
    card_header("Challenger review", "A human signs off before a new model goes live.")
    pending = [m for m in notes if m <= now and notes[m]["wins"]]
    if not pending:
        st.markdown(
            '<div class="card-sub">No challenger to review yet. A drift alert leads to '
            "retraining on loans that have fully matured; if the new model clearly beats the "
            "champion it appears here.</div>",
            unsafe_allow_html=True,
        )
    else:
        month = pending[-1]
        note = notes[month]
        rows = "".join(
            f"<tr><td>{METRIC_NAMES[name]}</td><td>{a:.4f}</td>"
            f'<td class="{"best" if (b < a if name == "brier" else b > a) else ""}">{b:.4f}</td>'
            "</tr>"
            for name, (a, b) in note["metrics"].items()
            if name in METRIC_NAMES
        )
        st.markdown(
            f'<div class="card-sub">Trained in {label(month)} on loans issued '
            f"{note['windows'].get('train', '?')}; compared on "
            f"{note['windows'].get('holdout', '?')} loans neither model trained on.</div>"
            f'<table class="compare"><tr><th>Metric</th><th>Champion</th><th>Challenger</th></tr>'
            f"{rows}</table>",
            unsafe_allow_html=True,
        )
        gain = CONFIG["retrain"]["min_auc_gain"]
        st.caption(f"Win rule: AUC at least +{gain} and Brier no worse. Result: "
                   f"{'passed' if note['wins'] else 'failed'}.")  # fmt: skip
        decision = st.session_state["decisions"].get(month)
        if decision:
            if decision["kind"] == "approved":
                st.success(decision["text"])
            else:
                st.warning(decision["text"])
            if st.button("Undo decision", width="stretch"):
                del st.session_state["decisions"][month]
                st.rerun()
        else:
            a, b = st.columns(2)
            if a.button("✅ Approve", type="primary", width="stretch"):
                st.session_state["decisions"][month] = {
                    "at": now, "kind": "approved", "title": "Challenger approved",
                    "text": f"Approved in {label(now)}. In production this promotes the "
                    "challenger (`retrain --promote`) and resets the drift reference. "
                    "Demo only: no model file was changed.",
                }  # fmt: skip
                st.rerun()
            if b.button("✋ Reject", width="stretch"):
                st.session_state["decisions"][month] = {
                    "at": now, "kind": "rejected", "title": "Challenger rejected",
                    "text": f"Rejected in {label(now)}. The current champion stays live and "
                    "monitoring continues.",
                }  # fmt: skip
                st.rerun()

st.caption(
    "Replayed from the saved monitoring reports, which were produced with the original "
    "champion. Retraining notes come from `python -m credit_risk.retrain --month`."
)

# ---------- Autoplay ----------
if st.session_state["playing"]:
    time.sleep(1.2)
    st.session_state["advance"] = True
    st.rerun()
