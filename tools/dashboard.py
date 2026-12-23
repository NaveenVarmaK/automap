"""
tools/dashboard.py
==================
Interactive Streamlit dashboard for comparing evaluation metrics
across pipeline runs.

Usage:
    # Compare last 3 runs
    python -m tools.dashboard --runs 3

    # Compare last 10 runs
    python -m tools.dashboard --runs 10

    # Compare all available runs
    python -m tools.dashboard --runs 0

    # Custom output directory
    python -m tools.dashboard --runs 5 --output-dir data/output
"""

from __future__ import annotations
import sys
import argparse
import json
import os
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# --------------------------------------------------------------
# Data loading helpers
# --------------------------------------------------------------

def discover_runs(output_dir: str | Path, n_latest: int = 0) -> list[dict]:
    """Discover run folders and load their eval_metrics.json.

    Parameters
    ----------
    output_dir : path to the output directory containing run_* folders.
    n_latest   : number of latest runs to load.  0 = all.

    Returns
    -------
    List of dicts, each with keys: run_id, run_dir, timestamp, metrics.
    Sorted newest-first.
    """
    output_dir = Path(output_dir)
    run_dirs = sorted(
        [d for d in output_dir.iterdir()
         if d.is_dir() and d.name.startswith("run_")],
        key=lambda d: d.name,
        reverse=True,  # newest first
    )

    if n_latest > 0:
        run_dirs = run_dirs[:n_latest]

    runs = []
    for rd in run_dirs:
        metrics_file = rd / "eval_metrics.json"
        if not metrics_file.exists():
            continue
        with open(metrics_file) as f:
            metrics = json.load(f)

        # Parse timestamp from folder name  run_YYYYMMDD_HHMMSS
        m = re.match(r"run_(\d{8})_(\d{6})", rd.name)
        if m:
            ts = f"{m.group(1)[:4]}-{m.group(1)[4:6]}-{m.group(1)[6:8]} " \
                 f"{m.group(2)[:2]}:{m.group(2)[2:4]}:{m.group(2)[4:6]}"
        else:
            ts = rd.name

        runs.append({
            "run_id": rd.name,
            "run_dir": str(rd),
            "timestamp": ts,
            "metrics": metrics,
        })

    return runs


def _safe(metrics: dict, key: str, default=0):
    """Safely get a metric value, returning default if missing/None."""
    v = metrics.get(key, default)
    return default if v is None else v


# --------------------------------------------------------------
# Streamlit dashboard
# --------------------------------------------------------------

def launch_dashboard(runs: list[dict]):
    """Build and serve the Streamlit dashboard."""
    import streamlit as st
    import pandas as pd
    import plotly.graph_objects as go
    import plotly.express as px

    st.set_page_config(
        page_title="Agentic RML Pipeline -- Metrics Dashboard",
        layout="wide",
    )

    st.title("Agentic RML Pipeline -- Metrics Dashboard")
    st.caption(f"Comparing **{len(runs)}** run(s)  -  newest first")

    if not runs:
        st.error("No runs with eval_metrics.json found in the output directory.")
        return

    # -- Build master DataFrame --
    rows = []
    for r in runs:
        m = r["metrics"]
        row = {"Run": r["run_id"], "Timestamp": r["timestamp"]}
        row.update(m)
        rows.append(row)

    df = pd.DataFrame(rows)

    # -- Sidebar: run selector --
    st.sidebar.header("Run Selector")
    selected_runs = st.sidebar.multiselect(
        "Select runs to display",
        options=df["Run"].tolist(),
        default=df["Run"].tolist(),
    )
    df_sel = df[df["Run"].isin(selected_runs)].copy()

    if df_sel.empty:
        st.warning("No runs selected. Use the sidebar to pick runs.")
        return

    # Short label for charts
    df_sel["Label"] = df_sel["Timestamp"].apply(lambda t: t[5:])  # strip year

    # --------------------------------------------------------------
    # TAB LAYOUT
    # --------------------------------------------------------------
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "L1 -- Pipeline Success",
        "L2 -- Gold Standard",
        "L3 -- Column Coverage",
        "Config & Model",
        "Raw Data",
    ])

    # ============================================================
    # TAB 1 -- Level 1: Pipeline Success
    # ============================================================
    with tab1:
        st.subheader("Level 1 -- Pipeline Success Metrics")

        # Status overview table
        l1_cols = [
            "Run", "Timestamp",
            "L1_yarrrml_produced", "L1_yarrrml_syntactic_valid",
            "L1_yarrrml_translatable", "L1_rml_materializable",
            "L1_pipeline_success", "L1_retry_count",
            "L1_total_triples", "L1_total_latency_sec",
        ]
        available_l1 = [c for c in l1_cols if c in df_sel.columns]
        df_l1 = df_sel[available_l1].copy()

        # Boolean columns -> display text
        bool_cols = [c for c in available_l1 if df_l1[c].dtype == bool or
                     set(df_l1[c].dropna().unique()).issubset({True, False})]
        for bc in bool_cols:
            df_l1[bc] = df_l1[bc].map({True: "Yes", False: "No"})

        st.dataframe(df_l1.set_index("Run"), use_container_width=True)

        # Charts row
        col1, col2 = st.columns(2)

        with col1:
            fig_retries = px.bar(
                df_sel, x="Label", y="L1_retry_count",
                title="Retry Count per Run",
                color="L1_retry_count",
                color_continuous_scale="Reds",
                labels={"L1_retry_count": "Retries", "Label": "Run"},
            )
            fig_retries.update_layout(showlegend=False, height=350)
            st.plotly_chart(fig_retries, use_container_width=True)

        with col2:
            fig_latency = px.bar(
                df_sel, x="Label", y="L1_total_latency_sec",
                title="Total Latency (seconds)",
                color="L1_total_latency_sec",
                color_continuous_scale="Blues",
                labels={"L1_total_latency_sec": "Seconds", "Label": "Run"},
            )
            fig_latency.update_layout(showlegend=False, height=350)
            st.plotly_chart(fig_latency, use_container_width=True)

        # Triple count
        if "L1_total_triples" in df_sel.columns:
            fig_triples = px.bar(
                df_sel, x="Label", y="L1_total_triples",
                title="Total Triples Generated",
                color="L1_total_triples",
                color_continuous_scale="Greens",
                labels={"L1_total_triples": "Triples", "Label": "Run"},
            )
            fig_triples.update_layout(showlegend=False, height=350)
            st.plotly_chart(fig_triples, use_container_width=True)

        # Pipeline success rate (pie)
        n_success = int(df_sel.get("L1_pipeline_success", pd.Series()).sum())
        n_fail = len(df_sel) - n_success
        fig_pie = go.Figure(go.Pie(
            labels=["Success", "Failure"],
            values=[n_success, n_fail],
            marker_colors=["#2ecc71", "#e74c3c"],
            hole=0.4,
        ))
        fig_pie.update_layout(title="Pipeline Success Rate", height=320)
        st.plotly_chart(fig_pie, use_container_width=True)

    # ============================================================
    # TAB 2 -- Level 2: Gold-Standard KG Comparison
    # ============================================================
    with tab2:
        st.subheader("Level 2 -- Gold-Standard Knowledge Graph Comparison")

        # Check if L2 was skipped for all runs
        l2_available = df_sel[df_sel.get("L2_skipped", True) == False]  # noqa: E712
        if l2_available.empty:
            st.info("Level 2 evaluation was skipped for all selected runs "
                    "(no gold KG comparison available).")
        else:
            # -- F1 Scores comparison --
            st.markdown("### F1 Scores Overview")
            f1_metrics = ["L2_norm_triple_f1",
                          "L2_predicate_f1", "L2_class_f1"]
            f1_labels = ["Normalised Triple F1",
                         "Predicate F1", "Class F1"]

            fig_f1 = go.Figure()
            for i, (mk, lb) in enumerate(zip(f1_metrics, f1_labels)):
                if mk in l2_available.columns:
                    fig_f1.add_trace(go.Bar(
                        name=lb,
                        x=l2_available["Label"],
                        y=l2_available[mk],
                    ))
            fig_f1.update_layout(
                barmode="group", yaxis_range=[0, 1.05],
                title="F1 Scores Across Runs",
                yaxis_title="F1", height=420,
            )
            st.plotly_chart(fig_f1, use_container_width=True)

            # -- Precision / Recall grouped --
            col1, col2 = st.columns(2)

            with col1:
                st.markdown("#### Triple-Level (Normalised)")
                prec_rec = ["L2_norm_triple_precision", "L2_norm_triple_recall"]
                prec_rec_avail = [c for c in prec_rec if c in l2_available.columns]
                if prec_rec_avail:
                    fig_pr = go.Figure()
                    for mk in prec_rec_avail:
                        fig_pr.add_trace(go.Bar(
                            name=mk.split("_")[-1].title(),
                            x=l2_available["Label"],
                            y=l2_available[mk],
                        ))
                    fig_pr.update_layout(
                        barmode="group", yaxis_range=[0, 1.05], height=340,
                    )
                    st.plotly_chart(fig_pr, use_container_width=True)

            with col2:
                st.markdown("#### Predicate-Level")
                pred_metrics = ["L2_predicate_precision", "L2_predicate_recall"]
                pred_avail = [c for c in pred_metrics if c in l2_available.columns]
                if pred_avail:
                    fig_pred = go.Figure()
                    for mk in pred_avail:
                        fig_pred.add_trace(go.Bar(
                            name=mk.split("_")[-1].title(),
                            x=l2_available["Label"],
                            y=l2_available[mk],
                        ))
                    fig_pred.update_layout(
                        barmode="group", yaxis_range=[0, 1.05], height=340,
                    )
                    st.plotly_chart(fig_pred, use_container_width=True)

            # -- True/False positive counts --
            st.markdown("### Triple Counts (Normalised)")
            count_metrics = ["L2_norm_true_positives", "L2_norm_false_positives",
                             "L2_norm_false_negatives"]
            count_avail = [c for c in count_metrics if c in l2_available.columns]
            if count_avail:
                fig_counts = go.Figure()
                colors = {"L2_norm_true_positives": "#2ecc71",
                          "L2_norm_false_positives": "#e74c3c",
                          "L2_norm_false_negatives": "#f39c12"}
                names = {"L2_norm_true_positives": "True Positives",
                         "L2_norm_false_positives": "False Positives",
                         "L2_norm_false_negatives": "False Negatives"}
                for mk in count_avail:
                    fig_counts.add_trace(go.Bar(
                        name=names.get(mk, mk),
                        x=l2_available["Label"],
                        y=l2_available[mk],
                        marker_color=colors.get(mk),
                    ))
                fig_counts.update_layout(barmode="group", height=380)
                st.plotly_chart(fig_counts, use_container_width=True)

            # -- Missing / Extra predicates --
            st.markdown("### Missing & Extra Predicates")
            for _, row in l2_available.iterrows():
                with st.expander(f"{row['Run']}"):
                    c1, c2 = st.columns(2)
                    missing = row.get("L2_predicates_missing", [])
                    extra = row.get("L2_predicates_extra", [])
                    with c1:
                        st.markdown("**Missing predicates**")
                        if missing and isinstance(missing, list) and len(missing):
                            for p in missing:
                                st.markdown(f"- `{p}`")
                        else:
                            st.success("None -- all predicates covered!")
                    with c2:
                        st.markdown("**Extra predicates (not in gold)**")
                        if extra and isinstance(extra, list) and len(extra):
                            for p in extra:
                                st.markdown(f"- `{p}`")
                        else:
                            st.success("None -- no extra predicates.")

            # -- Object-type mismatches (IRI vs Literal) --
            st.markdown("### Object-Type Mismatches (IRI vs Literal)")
            st.caption(
                "Predicates where the generated KG uses a different object type "
                "(IRI reference vs literal value) compared to the gold standard."
            )
            has_type_mm = any(
                _safe(row, "L2_object_type_mismatches", 0) > 0
                for _, row in l2_available.iterrows()
            )
            if not has_type_mm:
                st.success("No object-type mismatches detected in any run.")
            else:
                for _, row in l2_available.iterrows():
                    n_mm = _safe(row, "L2_object_type_mismatches", 0)
                    details = row.get("L2_object_type_mismatch_details", [])
                    if n_mm > 0:
                        with st.expander(f"[WARN] {row['Run']} -- {n_mm} mismatch(es)"):
                            if isinstance(details, list):
                                for d in details:
                                    st.markdown(f"- `{d}`")
                            else:
                                st.write(details)
                    else:
                        st.markdown(f"[PASS] {row['Run']} -- no mismatches")

    # ============================================================
    # TAB 3 -- Level 3: Column Coverage
    # ============================================================
    with tab3:
        st.subheader("Level 3 -- Column Coverage & Structural Completeness")

        l3_skipped = df_sel.get("L3_skipped", pd.Series(dtype=bool))
        l3_available = df_sel[l3_skipped == False] if not l3_skipped.empty else df_sel  # noqa

        if l3_available.empty:
            st.info("Level 3 evaluation was skipped for all selected runs.")
        else:
            # Coverage bars
            coverage_cols = [
                ("L3_column_coverage_by_yarrrml", "YARRRML Coverage"),
                ("L3_column_coverage_by_value", "Value Coverage"),
            ]
            fig_cov = go.Figure()
            for mk, lb in coverage_cols:
                if mk in l3_available.columns:
                    fig_cov.add_trace(go.Bar(
                        name=lb,
                        x=l3_available["Label"],
                        y=l3_available[mk],
                    ))
            fig_cov.update_layout(
                barmode="group", yaxis_range=[0, 1.05],
                title="Column Coverage Rates",
                yaxis_title="Coverage", height=420,
            )
            st.plotly_chart(fig_cov, use_container_width=True)

            # Columns total vs mapped
            st.markdown("### Column Mapping Breakdown")
            col1, col2 = st.columns(2)
            for _, row in l3_available.iterrows():
                total = _safe(row, "L3_columns_total", 0)
                with col1:
                    st.metric(
                        f"{row['Run'][-6:]} -- YARRRML",
                        f"{_safe(row, 'L3_columns_mapped_yarrrml', 0)}/{total}",
                    )
                with col2:
                    st.metric(
                        f"{row['Run'][-6:]} -- Value",
                        f"{_safe(row, 'L3_columns_mapped_value', 0)}/{total}",
                    )

            # Missing columns detail
            st.markdown("### Missing Columns Detail")
            for _, row in l3_available.iterrows():
                with st.expander(f"{row['Run']}"):
                    c1, c2 = st.columns(2)
                    with c1:
                        st.markdown("**Missing in YARRRML**")
                        missing_y = row.get("L3_columns_missing_yarrrml", [])
                        if missing_y and isinstance(missing_y, list) and len(missing_y):
                            for c in missing_y:
                                st.markdown(f"- `{c}`")
                        else:
                            st.success("All columns mapped!")
                    with c2:
                        st.markdown("**Missing Values**")
                        missing_v = row.get("L3_columns_missing_value", [])
                        if missing_v and isinstance(missing_v, list) and len(missing_v):
                            for c in missing_v:
                                st.markdown(f"- `{c}`")
                        else:
                            st.success("All values found!")

    # ============================================================
    # TAB 4 -- Model & Config Comparison
    # ============================================================
    with tab4:
        st.subheader("Model & Configuration Comparison")

        config_cols = [
            "Run", "Timestamp",
            "llm_provider", "llm_default_model",
            "schema_agent_model", "schema_agent_temperature",
            "mapper_agent_model", "mapper_agent_temperature",
            "yarrrml_architect_model", "yarrrml_architect_temperature",
            "refiner_model", "refiner_temperature",
        ]
        available_cfg = [c for c in config_cols if c in df_sel.columns]
        if available_cfg:
            st.dataframe(
                df_sel[available_cfg].set_index("Run"),
                use_container_width=True,
            )

        # Temperature comparison radar
        temp_cols = [
            ("schema_agent_temperature", "Schema"),
            ("mapper_agent_temperature", "Mapper"),
            ("yarrrml_architect_temperature", "Architect"),
            ("refiner_temperature", "Refiner"),
        ]
        temp_avail = [(k, lb) for k, lb in temp_cols if k in df_sel.columns]
        if temp_avail:
            st.markdown("### Temperature Settings (Radar)")
            fig_radar = go.Figure()
            for _, row in df_sel.iterrows():
                vals = [_safe(row, k, 0) for k, _ in temp_avail]
                labels = [lb for _, lb in temp_avail]
                # Close the polygon
                vals.append(vals[0])
                labels.append(labels[0])
                fig_radar.add_trace(go.Scatterpolar(
                    r=vals, theta=labels,
                    fill="toself", name=row["Run"][-6:],
                ))
            fig_radar.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                height=420,
            )
            st.plotly_chart(fig_radar, use_container_width=True)

        # Performance vs retries scatter
        st.markdown("### Performance vs Retries")
        if "L2_norm_triple_f1" in df_sel.columns and "L1_retry_count" in df_sel.columns:
            fig_scatter = px.scatter(
                df_sel, x="L1_retry_count", y="L2_norm_triple_f1",
                size="L1_total_latency_sec",
                color="llm_default_model" if "llm_default_model" in df_sel.columns else None,
                hover_data=["Run", "Timestamp"],
                title="Norm Triple F1 vs Retry Count (bubble = latency)",
                labels={
                    "L1_retry_count": "Retries",
                    "L2_norm_triple_f1": "Norm Triple F1",
                },
            )
            fig_scatter.update_layout(height=420)
            st.plotly_chart(fig_scatter, use_container_width=True)

    # ============================================================
    # TAB 5 -- Raw Data
    # ============================================================
    with tab5:
        st.subheader("Raw Metrics (all fields)")
        st.dataframe(df_sel.set_index("Run"), use_container_width=True)

        # Download button
        csv_bytes = df_sel.to_csv(index=False).encode()
        st.download_button(
            "Download as CSV",
            data=csv_bytes,
            file_name="pipeline_metrics_comparison.csv",
            mime="text/csv",
        )

        # Per-run JSON expanders
        st.markdown("### Per-Run JSON")
        for r in runs:
            if r["run_id"] in selected_runs:
                with st.expander(f"{r['run_id']}"):
                    st.json(r["metrics"])


# --------------------------------------------------------------
# CLI entry-point
# --------------------------------------------------------------

def _parse_args():
    parser = argparse.ArgumentParser(
        description="Launch the Agentic RML Pipeline metrics dashboard.",
    )
    parser.add_argument(
        "--runs", "-n", type=int, default=5,
        help="Number of latest runs to compare (0 = all). Default: 5.",
    )
    parser.add_argument(
        "--output-dir", "-o", type=str,
        default=str(PROJECT_ROOT / "data" / "output"),
        help="Path to the output directory containing run_* folders.",
    )
    parser.add_argument(
        "--port", "-p", type=int, default=8501,
        help="Port for the Streamlit server. Default: 8501.",
    )
    return parser.parse_args()


def main():
    """CLI entry-point: discover runs, then launch Streamlit."""
    import subprocess

    args = _parse_args()

    output_dir = Path(args.output_dir)
    if not output_dir.exists():
        print(f"[ERROR] Output directory not found: {output_dir}")
        sys.exit(1)

    runs = discover_runs(output_dir, args.runs)
    if not runs:
        print("[ERROR] No run folders with eval_metrics.json found.")
        sys.exit(1)

    print(f"Found {len(runs)} run(s) with metrics.")
    print(f"   Launching dashboard on http://localhost:{args.port} ...")

    # Launch streamlit as a subprocess so it works both standalone
    # and when invoked from main.py --dashboard
    cmd = [
        sys.executable, "-m", "streamlit", "run",
        str(Path(__file__).resolve()),
        "--server.port", str(args.port),
        "--server.headless", "true",
        "--browser.gatherUsageStats", "false",
        "--",
        "--runs", str(args.runs),
        "--output-dir", str(output_dir),
    ]
    try:
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        print("\nDashboard stopped.")


# --------------------------------------------------------------
# Streamlit entry-point (when streamlit runs this file directly)
# --------------------------------------------------------------

def _streamlit_main():
    """Called when Streamlit executes this script."""
    # Parse args passed after `--`
    import streamlit as st  # noqa: F811

    # Try to get args from sys.argv (Streamlit passes them through)
    n_latest = 5
    output_dir = str(PROJECT_ROOT / "data" / "output")

    argv = sys.argv[1:]
    i = 0
    while i < len(argv):
        if argv[i] in ("--runs", "-n") and i + 1 < len(argv):
            n_latest = int(argv[i + 1])
            i += 2
        elif argv[i] in ("--output-dir", "-o") and i + 1 < len(argv):
            output_dir = argv[i + 1]
            i += 2
        else:
            i += 1

    runs = discover_runs(output_dir, n_latest)
    launch_dashboard(runs)


if __name__ == "__main__":
    # Detect whether we're inside a Streamlit runtime
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        ctx = get_script_run_ctx()
        if ctx is not None:
            _streamlit_main()
        else:
            main()
    except (ImportError, ModuleNotFoundError):
        main()

