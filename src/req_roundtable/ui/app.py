"""Run with req-roundtable ui from the project checkout."""

from collections import Counter
from html import escape
from pathlib import Path
from zipfile import BadZipFile

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from req_roundtable.analysis import load_benchmark_bundle
from req_roundtable.dimensions import SHORT_DIM
from req_roundtable.reporting import issue_kpi
from req_roundtable.ui import data

NAVY, TEAL, BLUE, AMBER, CORAL = "#102941", "#04765f", "#305e95", "#d99a30", "#d46452"
COLORS = dict(zip(data.DECISIONS, [TEAL, AMBER, CORAL], strict=True))
STYLE = """
<style>
.block-container {padding-top:3.8rem; padding-bottom:2.4rem}
.rr {background:#102941;color:white;border-radius:12px;padding:22px 26px;
 font:15px/1.45 "Segoe UI",sans-serif;font-variant-numeric:tabular-nums}
.rr small {display:block;font:600 12px/1.5 Consolas,monospace;letter-spacing:.07em;
 text-transform:uppercase;color:#b9d0e0}
.rr .rr-name {font:normal clamp(28px,3vw,42px)/1.18 Georgia,serif;margin:6px 0;overflow-wrap:anywhere}
.rr .rr-meta {color:#8ee8cd;font:14px/1.6 Consolas,monospace;overflow-wrap:anywhere}
.rr-grid {display:grid;grid-template-columns:1fr 1.45fr 1.25fr 1.25fr;gap:16px;
 border-top:1px solid #385068;padding-top:15px;margin-top:16px}
.rr-grid b {display:block;font-size:clamp(19px,1.6vw,26px);line-height:1.6}
.rr-grid span {font-size:13px;color:#c2d5e3}
.rr-gt {display:flex;align-items:center;flex-wrap:wrap;gap:6px 24px;
 margin-top:14px;border-top:1px solid #385068;padding-top:12px;color:#8ee8cd}
.rr-gt b {color:white}
[data-baseweb="tab-list"] {gap:1.3rem;overflow-x:auto}
[data-baseweb="tab"][aria-selected="true"] {color:#04765f}
[data-baseweb="tab-highlight"] {background-color:#04765f}
@media(max-width:1050px){.rr-grid{grid-template-columns:1fr 1fr}.rr{padding:18px}}
</style>
"""


def sidebar() -> data.Review | None:
    st.subheader("Requirements roundtable")
    mode = st.radio("Workspace", ["Saved Showcase Explorer", "Offline Replay / Mock Runner"])
    st.divider()
    if mode == "Saved Showcase Explorer":
        snapshots = data.discover_showcases()
        name = st.selectbox("Saved review", [*snapshots, "Custom path"])
        if name in snapshots:
            return data.load_review(snapshots[name])
        path = st.text_input(
            "Snapshot, workbook or run directory", placeholder="Path to .json or .xlsx"
        )
        if path.strip():
            return data.load_review(Path(path.strip()).expanduser())
        return None

    docs = data.discover_documents()
    if not docs:
        st.warning("Launch from the repository containing data/requirements and data/replay_cache.")
        return None
    doc = st.selectbox(
        "Document", [d + ".csv" if d == "demo_mini" else d for d in docs]
    ).removesuffix(".csv")
    choices = ["mock_demo"] if doc == "demo_mini" else data.TREATMENTS
    treatment = st.selectbox("Treatment", choices)
    rater = ""
    if treatment == "single_llm":
        rater = st.selectbox("Single rater", data.available_raters(doc))
    discussion = treatment in ("full_method_mock_rt", "mock_demo")
    rounds = st.slider("Maximum discussion rounds", 1, 5, 3, disabled=not discussion)
    if not discussion:
        st.caption("This baseline uses only archived round 0 scores.")
    elif treatment == "mock_demo":
        st.caption("Five deterministic mock reviewers score and discuss the requirements.")
    else:
        st.caption("Archived round 0 scores with simulated revisions. No API calls.")
    selection = (doc, treatment, rounds, rater)
    if st.button("Run", type="primary", use_container_width=True):
        with st.spinner("Reviewing requirements offline…"):
            st.session_state.review = data.run_offline(*selection)
            st.session_state.selection = selection
    if st.session_state.get("selection") == selection:
        return st.session_state.review
    return None


def header(review: data.Review):
    run, gt = review.run, review.gt
    issue_label, initial, issue_detail = issue_kpi(run, data.BENCHMARKS)
    final = len(run["final_problems"])
    last = run["round_history"][-1]
    status = "Converged" if last["issue_converged"] or last["score_converged"] else "Not converged"
    if not last["round"]:
        status = "Round 0 only"
    j = last["issue_jaccard"]
    counts = Counter(e["decision"] for e in run["outlier_decisions"])
    outliers = " / ".join(str(counts[k]) for k in data.DECISIONS)
    scores = ""
    if gt:
        scores = f"""<div class="rr-gt"><small>Ground truth · micro</small>
        <span>Precision <b>{gt["micro_precision"]:.2%}</b></span>
        <span>Recall <b>{gt["micro_recall"]:.2%}</b></span>
        <span>F1 <b>{gt["micro_f1"]:.2%}</b></span></div>"""
    st.markdown(
        f"""<div class="rr"><small>Requirements roundtable</small>
<div class="rr-name">{escape(run["doc_name"])}</div>
<div class="rr-meta">{escape(run["treatment"])} &nbsp; {escape(run.get("mode") or "")}</div>
<div class="rr-grid">
<div><small>Requirements</small><b>{len(run["requirements"]):,}</b><span>U · A · C · V</span></div>
<div><small>{issue_label}</small><b>{initial} → {final}</b><span>{issue_detail}</span></div>
<div><small>Consensus · R{last["round"]}</small><b>{status}</b>
<span>Final Jaccard &nbsp; {"—" if j is None else f"{j:.4f}"}</span></div>
<div><small>Outliers</small><b>{outliers}</b><span>Good / Uncertain / Bad</span></div>
</div>{scores}</div>""",
        unsafe_allow_html=True,
    )


def issues(review: data.Review):
    dim, search = st.columns([1, 2])
    kind = dim.selectbox(
        "Dimension",
        ["ALL", *SHORT_DIM],
        help=" / ".join(f"{d} = {label}" for d, label in SHORT_DIM.items()),
    )
    keyword = search.text_input(
        "Search issues", placeholder="Requirement, model, evidence or rewrite"
    )
    rows = data.issue_rows(review.run, kind, keyword)
    st.caption(f"{len(rows)} of {len(review.run['final_problems'])} team-level problems")
    if rows:
        frame = pd.DataFrame(rows)
        st.dataframe(
            frame,
            hide_index=True,
            use_container_width=True,
            column_config={
                "Support": st.column_config.ProgressColumn(
                    "Weighted support", format="%.3f", min_value=0, max_value=1
                ),
                "Requirement": st.column_config.TextColumn(width="large"),
                "Suggested rewrite": st.column_config.TextColumn(width="large"),
            },
        )
        labels = [f"{r['Item']} · {SHORT_DIM.get(r['Dim'], r['Dim'])}" for r in rows]
        selected = labels.index(st.selectbox("Read full issue", labels))
        row = rows[selected]
        st.write(row["Requirement"])
        left, right = st.columns([2, 3])
        left.markdown("**Evidence**")
        left.write(row["Evidence"] or "—")
        right.markdown("**Suggested rewrite**")
        right.success(row["Suggested rewrite"] or "—")
        st.caption(
            f"Supporting models · {row['Models']}   |   Weighted support · {row['Support']:.3f}"
        )
    else:
        st.info("No matching issues. Clear the search or choose ALL to see every issue.")
    buttons = st.columns(3 if review.workbook else 2)
    if rows:
        buttons[0].download_button(
            "Filtered CSV",
            frame.to_csv(index=False).encode("utf-8-sig"),
            "issues.csv",
            "text/csv",
            use_container_width=True,
        )
    buttons[1].download_button(
        "Standalone HTML report", review.html, "report.html", "text/html", use_container_width=True
    )
    if review.workbook:
        buttons[2].download_button(
            "Excel workbook",
            review.workbook,
            f"{review.run['doc_name']}_roundtable_report.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )


def plot(fig: go.Figure, height: int = 278):
    fig.update_layout(
        template="plotly_white",
        height=height,
        font=dict(family="Segoe UI, sans-serif", color=NAVY),
        margin=dict(l=8, r=22, t=12, b=10),
        legend=dict(orientation="h", y=-0.2),
        bargap=0.38,
        hovermode="closest",
        separators=".,",
    )
    fig.update_xaxes(automargin=True, gridcolor="#e5eef3")
    fig.update_yaxes(automargin=True, gridcolor="#e5eef3")
    st.plotly_chart(
        fig, use_container_width=True, theme=None, config={"displaylogo": False, "responsive": True}
    )


def microscope(run: dict):
    if not run["outlier_events"]:
        st.info("No outlier events were recorded for this run.")
        return
    decision = st.radio("Decision", ["ALL", *data.DECISIONS], horizontal=True)
    events = data.outlier_rows(run, decision)
    if not events:
        st.info("No events with this decision. Choose ALL to inspect other events.")
        return
    labels = [f"{e['item']} · {e['dim']} · {e['rater']} · {e['decision']}" for e in events]
    event = events[labels.index(st.selectbox("Outlier event", labels))]
    metrics = st.columns(4)
    for col, (label, value) in zip(
        metrics,
        [
            ("Quality · Q", f"{event['Q']:.3f}"),
            ("Hard fail", "Yes" if event["hard_fail"] else "No"),
            ("Rater score", event["score"]),
            ("Group median", event["baseline_median"]),
        ],
        strict=True,
    ):
        col.metric(label, value)
    left, right = st.columns([1, 1.2])
    with left:
        st.markdown("**Quality dimensions**")
        scores = data.quality_scores(event)
        fig = go.Figure(
            go.Bar(
                x=list(scores.values()),
                y=[k.replace("_", " ").capitalize() for k in scores],
                orientation="h",
                marker_color=COLORS[event["decision"]],
                texttemplate="%{x}/2",
                textposition="outside",
                cliponaxis=False,
            )
        )
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(range=[0, 2.4], dtick=1)
        plot(fig)
    with right:
        st.markdown("**Rationale**")
        st.write(event.get("rationale") or "—")
        st.markdown("**Suggested rewrite**")
        st.success(event.get("suggestion") or "—")
    with st.expander("Original requirement"):
        st.write(next((r["text"] for r in run["requirements"] if r["item"] == event["item"]), "—"))


def convergence(run: dict):
    history = run["round_history"]
    x = [f"Round {r['round']}" for r in history]
    a, b = st.columns(2)
    with a:
        st.markdown("**Issues by round**")
        fig = go.Figure()
        for name, field, color in [
            ("Candidates", "n_issue_candidates", BLUE),
            ("Meeting threshold", "n_team_issues_ge_theta", TEAL),
        ]:
            fig.add_bar(name=name, x=x, y=[r[field] for r in history], marker_color=color)
        plot(fig)
    with b:
        st.markdown("**Jaccard with previous round**")
        if len(history) > 1:
            fig = go.Figure(
                go.Scatter(
                    x=x,
                    y=[r["issue_jaccard"] for r in history],
                    mode="lines+markers",
                    line=dict(color=TEAL, width=3),
                    marker_size=10,
                )
            )
            fig.update_yaxes(range=[0, 1.06], tickformat=".0%")
            plot(fig)
        else:
            st.info("Jaccard becomes available after the first discussion round.")
    profiles = data.model_rows(run)
    if not profiles:
        return
    names = [p["rater"] for p in profiles]
    c, d = st.columns(2)
    with c:
        st.markdown("**Model profile · outlier decisions**")
        if run["outlier_decisions"]:
            fig = go.Figure()
            for key, color in COLORS.items():
                fig.add_bar(name=key, x=names, y=[r[key] for r in profiles], marker_color=color)
            fig.update_layout(barmode="stack")
            plot(fig)
        else:
            st.caption("No decisions to compare.")
    with d:
        st.markdown("**Fixed global weight**")
        fig = go.Figure(
            go.Bar(
                x=names,
                y=[p["weight"] for p in profiles],
                marker_color=BLUE,
                texttemplate="%{y:.2%}",
                textposition="auto",
            )
        )
        fig.update_yaxes(tickformat=".0%")
        plot(fig)


def bars(rows, label, field, colors, fmt=".2%", height=220):
    fig = go.Figure(
        go.Bar(
            x=[r[field] for r in rows],
            y=[r[label] for r in rows],
            marker_color=colors,
            orientation="h",
            texttemplate="%{x:" + fmt + "}",
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(range=[0, max(r[field] for r in rows) * 1.35], visible=False)
    plot(fig, height)


def benchmarks():
    if not (data.BENCHMARKS / "common10_v2").is_dir():
        st.info("Open the workbench from the project checkout to view published benchmarks.")
        return
    bundle = load_benchmark_bundle(data.BENCHMARKS)
    scope, pool = bundle["scope"], bundle["candidates"]
    st.subheader("common10_v2 · published results")
    st.caption(
        f"{scope['documents']} documents · {scope['requirements']:,} requirements · {scope['units']:,} annotated cells. "
        f"Full method reduced {pool['initial']} candidates to {pool['final']} problems ({pool['reduction']:.2%})."
    )
    rows = data.treatment_rows(bundle)
    for col, field, fmt in zip(
        st.columns(2), ["Micro-precision", "Problems/doc"], [".2%", ".1f"], strict=True
    ):
        with col:
            st.markdown(f"**{field} · document mean**")
            bars(rows, "Treatment", field, [TEAL, BLUE, AMBER, CORAL], fmt)
    st.divider()
    outliers = bundle["outliers"]
    st.markdown(f"**Ground-truth hit rate · {outliers['total']} outlier events**")
    rows = []
    for key, label in [
        ("good", "Good"),
        ("uncertain", "Uncertain"),
        ("bad", "Bad"),
        ("non_good", "Non-good"),
        ("bad_hard_fail", "Hard-fail"),
    ]:
        stats = outliers[key]
        rows.append(
            {
                "Decision": label,
                "GT hits": f"{stats['gt_hits']}/{stats['count']}",
                "Hit rate": stats["gt_hit_rate"],
                "Median Q": f"{stats['median_Q']:.2f}",
            }
        )
    left, right = st.columns(2)
    with left:
        bars(rows, "Decision", "Hit rate", [TEAL, AMBER, CORAL, BLUE, CORAL])
    with right:
        st.dataframe(
            [{**r, "Hit rate": f"{r['Hit rate']:.2%}"} for r in rows],
            hide_index=True,
            use_container_width=True,
        )
    st.caption("Non-good combines uncertain and bad. Hard-fail is a subset of bad.")
    st.divider()
    st.markdown("**Engineering reliability · all historical runs**")
    rows = data.reliability_rows(bundle)
    left, right = st.columns(2)
    with left:
        bars(rows, "Metric", "Rate", TEAL, height=255)
    with right:
        st.dataframe(
            [{**r, "Rate": f"{r['Rate']:.2%}"} for r in rows],
            hide_index=True,
            use_container_width=True,
        )


def main():
    st.set_page_config(page_title="Requirements roundtable", layout="wide")
    st.markdown(STYLE, unsafe_allow_html=True)
    with st.sidebar:
        try:
            review = sidebar()
        except (
            OSError,
            ValueError,
            RuntimeError,
            KeyError,
            BadZipFile,
            TypeError,
            AttributeError,
        ) as exc:
            st.error(f"Could not load the review. {exc}")
            return
    if review is None:
        st.subheader("Review requirements offline")
        st.info("Choose a saved review or configure a run in the sidebar and select Run.")
        benchmarks()
        return
    header(review)
    team, quality, rounds, scorecard = st.tabs(
        [
            "Team issues",
            "Outlier microscope",
            "Convergence & weights",
            "Benchmarks & reliability",
        ]
    )
    with team:
        issues(review)
    with quality:
        microscope(review.run)
    with rounds:
        convergence(review.run)
    with scorecard:
        benchmarks()


if __name__ == "__main__":
    main()
