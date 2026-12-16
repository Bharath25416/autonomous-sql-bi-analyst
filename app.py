"""Streamlit UI for the Autonomous SQL & BI Data Analyst Team."""

from __future__ import annotations

import os
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

from agent_graph import (
    DEFAULT_CHAT_MODEL,
    DEFAULT_EMBEDDING_MODEL,
    AnalystState,
    build_analyst_graph,
)
from db_setup import get_database_url, get_schema_info, init_database

load_dotenv()

st.set_page_config(
    page_title="Autonomous SQL & BI Data Analyst Team",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

SAMPLE_QUESTIONS = [
    "Show monthly net revenue and gross profit trend across 2025 and 2026 for non-cancelled orders.",
    "Which product categories and sub-categories generate the highest profit margin?",
    "Compare revenue, order count, and average order value across customer segments and regions.",
    "Who are our top 10 customers by total revenue, and what is their loyalty tier?",
    "Analyze order return and cancellation rates by sales channel.",
]

STATUS_BADGES = {
    "completed": "✅",
    "approved": "✅",
    "retry": "🔄",
    "error": "❌",
    "warning": "⚠️",
    "max_retries_reached": "⚠️",
}


def render_trace_events(container: Any, events: list[dict[str, Any]]) -> None:
    """Render structured agent execution trace entries into a Streamlit container."""
    with container.container():
        if not events:
            st.caption("Waiting for agents to start...")
            return
        for idx, event in enumerate(events, start=1):
            badge = STATUS_BADGES.get(event.get("status", ""), "•")
            agent = event.get("agent", "Agent")
            summary = event.get("summary", "")
            duration = event.get("duration_ms")
            ts = event.get("timestamp", "")
            duration_txt = f" ({duration:.0f} ms)" if isinstance(duration, (int, float)) else ""

            with st.expander(
                f"{idx}. {badge} **{agent}** — {summary}{duration_txt}",
                expanded=(event.get("status") in {"retry", "error", "max_retries_reached"}),
            ):
                if ts:
                    st.caption(f"Timestamp (UTC): {ts}")
                details = event.get("details") or {}
                if details:
                    st.json(details)


def render_chart(
    df: pd.DataFrame,
    chart_spec: dict[str, Any],
    override_type: str | None = None,
) -> None:
    """Render an interactive Plotly chart or KPI card from ChartSpec."""
    if df.empty:
        st.info("No rows returned to visualize.")
        return

    chart_type = override_type or chart_spec.get("chart_type", "bar")
    title = chart_spec.get("title") or "Analysis Visualization"
    x_col = chart_spec.get("x_column")
    y_col = chart_spec.get("y_column")
    color_col = chart_spec.get("color_column")
    x_label = chart_spec.get("x_label") or x_col
    y_label = chart_spec.get("y_label") or y_col
    sort_order = chart_spec.get("sort_order", "none")

    plot_df = df.copy()

    # Validate columns exist in df
    if x_col not in plot_df.columns:
        x_col = None
    if y_col not in plot_df.columns:
        numeric_cols = plot_df.select_dtypes(include="number").columns.tolist()
        y_col = numeric_cols[0] if numeric_cols else None
    if color_col not in plot_df.columns or color_col in {x_col, y_col}:
        color_col = None

    if chart_type == "metric" and y_col:
        val = plot_df[y_col].iloc[0]
        formatted_val = f"{val:,.2f}" if isinstance(val, float) else f"{val}"
        st.metric(label=title, value=formatted_val)
        return

    if chart_type == "table" or not x_col or not y_col:
        st.dataframe(plot_df, use_container_width=True)
        return

    if sort_order == "ascending" and y_col in plot_df.columns:
        plot_df = plot_df.sort_values(by=y_col, ascending=True)
    elif sort_order == "descending" and y_col in plot_df.columns:
        plot_df = plot_df.sort_values(by=y_col, ascending=False)

    labels = {x_col: x_label or x_col, y_col: y_label or y_col}

    if chart_type == "bar":
        fig = px.bar(
            plot_df,
            x=x_col,
            y=y_col,
            color=color_col,
            title=title,
            labels=labels,
            barmode="group",
            template="plotly_white",
        )
    elif chart_type == "line":
        fig = px.line(
            plot_df,
            x=x_col,
            y=y_col,
            color=color_col,
            markers=True,
            title=title,
            labels=labels,
            template="plotly_white",
        )
    elif chart_type == "area":
        fig = px.area(
            plot_df,
            x=x_col,
            y=y_col,
            color=color_col,
            title=title,
            labels=labels,
            template="plotly_white",
        )
    elif chart_type == "scatter":
        fig = px.scatter(
            plot_df,
            x=x_col,
            y=y_col,
            color=color_col,
            title=title,
            labels=labels,
            template="plotly_white",
        )
    elif chart_type == "pie":
        fig = px.pie(
            plot_df,
            names=x_col,
            values=y_col,
            title=title,
            hole=0.35,
            template="plotly_white",
        )
    else:
        st.dataframe(plot_df, use_container_width=True)
        return

    fig.update_layout(height=430, margin=dict(l=20, r=20, t=50, b=20))
    st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------------------
# Initialize DB & Session State
# ---------------------------------------------------------------------------

db_url = get_database_url()
if "db_init_info" not in st.session_state:
    st.session_state["db_init_info"] = init_database(db_url)

if "analysis_result" not in st.session_state:
    st.session_state["analysis_result"] = None

if "question_input" not in st.session_state:
    st.session_state["question_input"] = SAMPLE_QUESTIONS[0]

# ---------------------------------------------------------------------------
# Sidebar: Configuration & Live Schema Explorer
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("⚙️ Team Configuration")

    env_api_key = os.getenv("GOOGLE_API_KEY", "")
    api_key_input = st.text_input(
        "Google API Key",
        value=env_api_key,
        type="password",
        help="Required for Gemini chat and embedding models.",
    )
    if api_key_input:
        os.environ["GOOGLE_API_KEY"] = api_key_input.strip()

    model_name = st.text_input("Chat Model", value=DEFAULT_CHAT_MODEL)
    embedding_model = st.text_input("Embedding Model", value=DEFAULT_EMBEDDING_MODEL)
    max_retries = st.slider(
        "Max Critic Self-Correction Retries",
        min_value=0,
        max_value=2,
        value=2,
        help="Maximum SQL rewrite loops when Critic detects an error or mismatch.",
    )

    st.divider()
    st.header("🗄️ Database Explorer")
    db_info = st.session_state["db_init_info"]
    st.caption(f"**Dialect:** `{db_info['dialect']}`")
    st.caption(f"**Source:** `{db_info['database_url']}`")

    if st.button("🔄 Reset & Re-seed Demo DB", use_container_width=True):
        st.session_state["db_init_info"] = init_database(db_url, force_reseed=True)
        st.success("Database reset and re-seeded.")
        st.rerun()

    schema_info = get_schema_info(db_url, include_samples=False)
    for tname, tmeta in schema_info["tables"].items():
        with st.expander(f"`{tname}` ({tmeta['row_count']:,} rows)", expanded=False):
            st.caption(tmeta.get("description", ""))
            col_df = pd.DataFrame(tmeta["columns"])[["name", "type", "primary_key"]]
            st.dataframe(col_df, hide_index=True, use_container_width=True)

# ---------------------------------------------------------------------------
# Main Workspace
# ---------------------------------------------------------------------------

st.title("📊 Autonomous SQL & BI Data Analyst Team")
st.markdown(
    "Multi-agent LangGraph workflow (**Planner → SQL Generator → Safe Executor → Critic Loop → BI Insights**) "
    "powered by **Gemini** and **Pydantic** structured outputs."
)

# Sample question quick-picks
st.caption("Try an example business question:")
q_cols = st.columns(len(SAMPLE_QUESTIONS))
for idx, sample_q in enumerate(SAMPLE_QUESTIONS):
    short_label = [
        "📈 Revenue & Profit Trend",
        "🏷️ Category Margins",
        "🌍 Segments & Regions",
        "🏆 Top 10 Customers",
        "↩️ Return Rates",
    ][idx]
    if q_cols[idx].button(short_label, use_container_width=True, help=sample_q):
        st.session_state["question_input"] = sample_q

with st.form("analyst_query_form", clear_on_submit=False):
    question = st.text_area(
        "Ask a business intelligence question:",
        key="question_input",
        height=85,
        placeholder="e.g., What is our quarterly revenue and profit margin by product category in 2025?",
    )
    run_clicked = st.form_submit_button("🚀 Run Analyst Team", type="primary", use_container_width=True)

if run_clicked:
    active_key = (api_key_input or os.getenv("GOOGLE_API_KEY") or "").strip()
    if not active_key:
        st.error("Please provide a valid `GOOGLE_API_KEY` in the sidebar or `.env` file before running.")
    elif not question.strip():
        st.warning("Please enter a business question.")
    else:
        st.subheader("🔍 Live Agent Execution Trace")
        trace_placeholder = st.empty()
        live_trace: list[dict[str, Any]] = []
        accumulated_state: dict[str, Any] = {
            "question": question.strip(),
            "database_url": db_url,
            "model_name": model_name.strip() or DEFAULT_CHAT_MODEL,
            "embedding_model": embedding_model.strip() or DEFAULT_EMBEDDING_MODEL,
            "max_retries": max_retries,
            "retry_count": 0,
            "trace": [],
        }

        compiled_graph = build_analyst_graph(api_key=active_key)

        try:
            with st.status("Running Autonomous SQL & BI Team...", expanded=True) as status_box:
                for update in compiled_graph.stream(accumulated_state, stream_mode="updates"):
                    for node_name, node_payload in update.items():
                        status_box.write(f"Completed stage: **{node_name}**")
                        new_events = node_payload.get("trace", [])
                        if new_events:
                            live_trace.extend(new_events)
                        for k, v in node_payload.items():
                            if k != "trace":
                                accumulated_state[k] = v
                        render_trace_events(trace_placeholder, live_trace)

                accumulated_state["trace"] = live_trace
                final_status = accumulated_state.get("final_status", "completed")
                if final_status == "failed":
                    status_box.update(label="Analysis finished with errors", state="error")
                else:
                    status_box.update(label="Analysis complete", state="complete")

            st.session_state["analysis_result"] = accumulated_state
        except Exception as exc:
            st.error(f"Workflow execution failed: {exc}")

# ---------------------------------------------------------------------------
# Display Results (persisted in session_state)
# ---------------------------------------------------------------------------

result: AnalystState | dict[str, Any] | None = st.session_state.get("analysis_result")

if result:
    if not run_clicked:
        st.subheader("🔍 Agent Execution Trace")
        render_trace_events(st.empty(), result.get("trace", []))

    insights = result.get("bi_insights") or {}
    records = result.get("query_result_records") or []
    df_result = pd.DataFrame(records)
    exec_error = result.get("execution_error")

    st.divider()
    st.subheader("📌 Executive Summary")

    kpis = insights.get("kpis") or []
    if kpis:
        kpi_cols = st.columns(len(kpis))
        for col, kpi in zip(kpi_cols, kpis):
            col.metric(
                label=kpi.get("label", "KPI"),
                value=kpi.get("value", "-"),
                delta=kpi.get("context"),
            )

    if insights.get("executive_summary"):
        st.info(insights["executive_summary"])

    left_col, right_col = st.columns(2)
    with left_col:
        st.markdown("**Key Findings**")
        for finding in insights.get("key_findings") or []:
            st.markdown(f"- {finding}")
    with right_col:
        st.markdown("**Recommendations**")
        for rec in insights.get("recommendations") or []:
            st.markdown(f"- {rec}")

    st.divider()

    viz_tab, data_tab, sql_tab = st.tabs(
        ["📊 Interactive Chart", "📋 Data Table", "🧾 Generated SQL & Plan"]
    )

    with viz_tab:
        chart_spec = insights.get("chart_spec") or {}
        if df_result.empty:
            st.warning(exec_error or "No data rows were returned for this query.")
        else:
            chart_options = ["bar", "line", "area", "scatter", "pie", "metric", "table"]
            default_type = chart_spec.get("chart_type", "bar")
            default_idx = chart_options.index(default_type) if default_type in chart_options else 0
            override_type = st.selectbox(
                "Chart Type",
                options=chart_options,
                index=default_idx,
                key="chart_type_override",
            )
            render_chart(df_result, chart_spec, override_type=override_type)

    with data_tab:
        if df_result.empty:
            st.warning(exec_error or "No rows returned.")
        else:
            meta = result.get("query_metadata") or {}
            st.caption(
                f"Rows: {meta.get('row_count', len(df_result))} | "
                f"Execution time: {meta.get('execution_time_ms', 'N/A')} ms"
                + (" (truncated to max row limit)" if meta.get("truncated") else "")
            )
            st.dataframe(df_result, use_container_width=True)
            csv_bytes = df_result.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Download CSV",
                data=csv_bytes,
                file_name="bi_analysis_results.csv",
                mime="text/csv",
            )

    with sql_tab:
        sql_spec = result.get("sql_spec") or {}
        st.markdown("**Generated Read-Only SQL**")
        st.code(result.get("sql_query", "-- No SQL generated"), language="sql")
        if sql_spec.get("explanation"):
            st.markdown(f"**Explanation:** {sql_spec['explanation']}")
        if sql_spec.get("assumptions"):
            st.markdown("**Assumptions:**")
            for assumption in sql_spec["assumptions"]:
                st.markdown(f"- {assumption}")
        if result.get("plan"):
            with st.expander("Analytical Plan (Planner Output)", expanded=False):
                st.json(result["plan"])
