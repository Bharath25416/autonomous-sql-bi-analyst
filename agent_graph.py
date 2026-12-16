"""LangGraph multi-agent workflow for Autonomous SQL & BI Data Analysis."""

from __future__ import annotations

import json
import math
import operator
import os
import time
from datetime import datetime, timezone
from typing import Annotated, Any, Literal, Optional, TypedDict

import pandas as pd
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from db_setup import (
    BUSINESS_GLOSSARY,
    UnsafeSQLError,
    execute_read_only_query,
    format_schema_prompt,
    get_database_url,
    get_schema_info,
    init_database,
)

load_dotenv()

DEFAULT_CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite")
DEFAULT_EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")


# ---------------------------------------------------------------------------
# Pydantic Structured Output Schemas
# ---------------------------------------------------------------------------


class AnalysisPlan(BaseModel):
    """Structured analytical plan produced by the Planner agent."""

    objective: str = Field(description="Clear restatement of the user's business question.")
    relevant_tables: list[str] = Field(
        description="List of database table names needed to answer the question."
    )
    metrics: list[str] = Field(
        description="Quantitative metrics or aggregations to compute (e.g., total revenue, profit margin)."
    )
    dimensions: list[str] = Field(
        description="Grouping or breakdown dimensions (e.g., month, region, category)."
    )
    filters_and_time_range: str = Field(
        description="Filters, status exclusions, or date bounds required by the question."
    )
    analysis_steps: list[str] = Field(
        description="Ordered 2-5 analytical steps to resolve the question."
    )
    suggested_chart_type: Literal["bar", "line", "area", "scatter", "pie", "metric", "table"] = Field(
        description="Most appropriate visualization type for the expected result."
    )


class SQLQuerySpec(BaseModel):
    """Structured SQL generation output produced by the SQL Generator agent."""

    sql: str = Field(
        description=(
            "A single valid, read-only SELECT or WITH SQL query matching the target database dialect. "
            "Never include DROP, DELETE, UPDATE, INSERT, ALTER, or multiple statements."
        )
    )
    explanation: str = Field(
        description="Concise plain-English explanation of the query logic, joins, and filters."
    )
    tables_used: list[str] = Field(description="Tables referenced in the SQL query.")
    assumptions: list[str] = Field(
        default_factory=list,
        description="Any analytical assumptions made (e.g., excluding Cancelled orders).",
    )


class CriticEvaluation(BaseModel):
    """Structured validation decision produced by the Critic agent."""

    approved: bool = Field(
        description="True if the query succeeded and meaningfully answers the user's question."
    )
    issue_category: Literal[
        "none",
        "syntax_error",
        "schema_mismatch",
        "empty_result",
        "logic_mismatch",
        "unsafe_sql",
    ] = Field(description="Category of problem detected, or 'none' if approved.")
    feedback: str = Field(
        description=(
            "Specific, actionable SQL correction guidance if not approved, "
            "or brief validation confirmation if approved."
        )
    )


class ChartSpec(BaseModel):
    """Interactive chart specification for Streamlit/Plotly rendering."""

    chart_type: Literal["bar", "line", "area", "scatter", "pie", "metric", "table"] = Field(
        description="Chart type best suited to the returned result shape."
    )
    title: str = Field(description="Clear executive chart title.")
    x_column: Optional[str] = Field(
        default=None,
        description="Exact column name from query results for the X-axis or category labels.",
    )
    y_column: Optional[str] = Field(
        default=None,
        description="Exact numeric column name from query results for the Y-axis or values.",
    )
    color_column: Optional[str] = Field(
        default=None,
        description="Optional exact column name for series/color grouping.",
    )
    x_label: Optional[str] = Field(default=None, description="Human-readable X-axis label.")
    y_label: Optional[str] = Field(default=None, description="Human-readable Y-axis label.")
    sort_order: Literal["none", "ascending", "descending"] = Field(
        default="none",
        description="Optional sort direction for bar/category charts.",
    )


class KPIMetric(BaseModel):
    """Single KPI callout for the executive summary."""

    label: str = Field(description="Short KPI label (e.g., 'Total Revenue').")
    value: str = Field(description="Formatted KPI value (e.g., '$1,245,300').")
    context: Optional[str] = Field(
        default=None,
        description="Brief supporting context (e.g., '+14.2% YoY' or 'Across 4 regions').",
    )


class BIInsightsOutput(BaseModel):
    """Structured BI report and visualization spec produced by the BI Insights agent."""

    executive_summary: str = Field(
        description="Concise 2-4 sentence executive summary directly answering the business question."
    )
    key_findings: list[str] = Field(
        description="3-5 bulleted data-backed findings citing exact numbers from the query result."
    )
    recommendations: list[str] = Field(
        description="2-3 concrete, actionable business recommendations grounded in the findings."
    )
    kpis: list[KPIMetric] = Field(
        default_factory=list,
        description="Up to 4 headline KPI metrics derived from the returned data.",
    )
    chart_spec: ChartSpec = Field(
        description="Visualization configuration referencing exact columns from the query output."
    )


# ---------------------------------------------------------------------------
# LangGraph State Definition
# ---------------------------------------------------------------------------


class AnalystState(TypedDict, total=False):
    """Shared state passed across the LangGraph multi-agent pipeline."""

    question: str
    database_url: str
    model_name: str
    embedding_model: str
    max_retries: int
    retry_count: int
    schema_info: dict[str, Any]
    schema_context: str
    relevant_context_notes: list[str]
    plan: dict[str, Any] | None
    sql_spec: dict[str, Any] | None
    sql_query: str
    query_result_records: list[dict[str, Any]]
    query_columns: list[str]
    query_metadata: dict[str, Any]
    execution_error: str | None
    critic_feedback: str | None
    critic_approved: bool
    bi_insights: dict[str, Any] | None
    final_status: str
    trace: Annotated[list[dict[str, Any]], operator.add]


# ---------------------------------------------------------------------------
# Embedding-Based Schema & Glossary Context Helper
# ---------------------------------------------------------------------------

_EMBEDDING_CACHE: dict[str, list[tuple[str, str, list[float]]]] = {}


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def retrieve_relevant_context(
    question: str,
    schema_info: dict[str, Any],
    embeddings_client: Any | None = None,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
) -> tuple[list[str], list[str]]:
    """Rank relevant tables and glossary items using gemini-embedding-001 when enabled.

    Falls back gracefully to returning all tables if embeddings are disabled,
    unavailable, or if no API key is set.
    """
    tables = list(schema_info.get("tables", {}).keys())
    enable_embeddings = os.getenv("ENABLE_SCHEMA_EMBEDDINGS", "true").lower() in {
        "1",
        "true",
        "yes",
    }
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()

    if not enable_embeddings or (embeddings_client is None and not api_key):
        return tables, ["Schema context loaded directly (embeddings skipped)."]

    try:
        client = embeddings_client or GoogleGenerativeAIEmbeddings(
            model=embedding_model,
            google_api_key=api_key,
        )
        cache_key = f"{embedding_model}:{','.join(sorted(tables))}"
        if cache_key not in _EMBEDDING_CACHE:
            docs: list[tuple[str, str]] = []
            for tname, tmeta in schema_info.get("tables", {}).items():
                col_names = ", ".join(c["name"] for c in tmeta.get("columns", []))
                docs.append(
                    (
                        f"table:{tname}",
                        f"Table {tname}: {tmeta.get('description', '')} Columns: {col_names}",
                    )
                )
            for term, definition in BUSINESS_GLOSSARY.items():
                docs.append((f"glossary:{term}", f"{term}: {definition}"))

            vectors = client.embed_documents([doc_text for _, doc_text in docs])
            _EMBEDDING_CACHE[cache_key] = [
                (doc_id, doc_text, vec) for (doc_id, doc_text), vec in zip(docs, vectors)
            ]

        query_vec = client.embed_query(question)
        scored: list[tuple[float, str, str]] = []
        for doc_id, doc_text, doc_vec in _EMBEDDING_CACHE[cache_key]:
            scored.append((_cosine_similarity(query_vec, doc_vec), doc_id, doc_text))
        scored.sort(key=lambda item: item[0], reverse=True)

        ranked_tables = [
            doc_id.split(":", 1)[1]
            for _, doc_id, _ in scored
            if doc_id.startswith("table:")
        ]
        top_notes = [
            f"{doc_id} (similarity {score:.2f})"
            for score, doc_id, _ in scored[:4]
        ]
        # Keep all tables available in prompt when schema is compact (<= 8 tables),
        # while ordering them by semantic relevance.
        ordered_tables = ranked_tables if len(tables) <= 8 else ranked_tables[:5]
        return ordered_tables or tables, top_notes
    except Exception as exc:
        return tables, [f"Embedding retrieval fallback to full schema ({exc})."]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%H:%M:%S")


def _make_trace_event(
    agent: str,
    status: str,
    summary: str,
    details: dict[str, Any] | None = None,
    duration_ms: float | None = None,
) -> dict[str, Any]:
    return {
        "timestamp": _utc_timestamp(),
        "agent": agent,
        "status": status,
        "summary": summary,
        "duration_ms": round(duration_ms, 1) if duration_ms is not None else None,
        "details": details or {},
    }


def _create_chat_llm(
    model_name: str = DEFAULT_CHAT_MODEL,
    api_key: str | None = None,
    temperature: float = 0.0,
) -> ChatGoogleGenerativeAI:
    resolved_key = (api_key or os.getenv("GOOGLE_API_KEY") or "").strip()
    if not resolved_key:
        raise ValueError(
            "GOOGLE_API_KEY is missing. Set it in .env or enter it in the Streamlit sidebar."
        )
    return ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=resolved_key,
        temperature=temperature,
    )


def _format_records_preview(
    records: list[dict[str, Any]],
    limit: int = 20,
) -> str:
    if not records:
        return "[] (0 rows)"
    preview = records[:limit]
    return json.dumps(preview, default=str, indent=2)


def _validate_and_fix_chart_spec(
    raw_spec: ChartSpec,
    columns: list[str],
    records: list[dict[str, Any]],
) -> ChartSpec:
    """Ensure ChartSpec column references match actual returned columns."""
    if not columns or not records:
        return ChartSpec(
            chart_type="table",
            title=raw_spec.title or "Query Results",
            x_column=None,
            y_column=None,
            color_column=None,
            x_label=raw_spec.x_label,
            y_label=raw_spec.y_label,
            sort_order="none",
        )

    col_lookup = {c.lower(): c for c in columns}

    def resolve_col(candidate: str | None) -> str | None:
        if not candidate:
            return None
        if candidate in columns:
            return candidate
        return col_lookup.get(candidate.lower())

    x_col = resolve_col(raw_spec.x_column)
    y_col = resolve_col(raw_spec.y_column)
    color_col = resolve_col(raw_spec.color_column)

    df = pd.DataFrame(records)
    numeric_cols = [c for c in columns if pd.api.types.is_numeric_dtype(df[c])]
    non_numeric_cols = [c for c in columns if c not in numeric_cols]

    if len(columns) == 1 and len(records) == 1:
        return ChartSpec(
            chart_type="metric",
            title=raw_spec.title or columns[0],
            x_column=None,
            y_column=columns[0],
            color_column=None,
            x_label=None,
            y_label=raw_spec.y_label or columns[0],
            sort_order="none",
        )

    if y_col is None and numeric_cols:
        y_col = numeric_cols[0]
    if x_col is None:
        x_col = non_numeric_cols[0] if non_numeric_cols else columns[0]

    chart_type = raw_spec.chart_type
    if chart_type in {"bar", "line", "area", "scatter", "pie"} and (x_col is None or y_col is None):
        chart_type = "table"

    if color_col in {x_col, y_col}:
        color_col = None

    return ChartSpec(
        chart_type=chart_type,
        title=raw_spec.title or "Analysis Chart",
        x_column=x_col,
        y_column=y_col,
        color_column=color_col,
        x_label=raw_spec.x_label or x_col,
        y_label=raw_spec.y_label or y_col,
        sort_order=raw_spec.sort_order,
    )


# ---------------------------------------------------------------------------
# Graph Builder
# ---------------------------------------------------------------------------


def build_analyst_graph(
    llm: Any | None = None,
    embeddings_client: Any | None = None,
    api_key: str | None = None,
):
    """Compile and return the LangGraph StateGraph for the BI Analyst Team."""

    def get_llm(state: AnalystState):
        if llm is not None:
            return llm
        return _create_chat_llm(
            model_name=state.get("model_name", DEFAULT_CHAT_MODEL),
            api_key=api_key,
            temperature=0.0,
        )

    # 1. Planner Node
    def planner_node(state: AnalystState) -> dict[str, Any]:
        t0 = time.perf_counter()
        db_url = get_database_url(state.get("database_url"))
        init_database(db_url)
        schema_info = state.get("schema_info") or get_schema_info(db_url, include_samples=True)

        ordered_tables, context_notes = retrieve_relevant_context(
            question=state["question"],
            schema_info=schema_info,
            embeddings_client=embeddings_client,
            embedding_model=state.get("embedding_model", DEFAULT_EMBEDDING_MODEL),
        )
        schema_context = format_schema_prompt(schema_info, selected_tables=ordered_tables)

        planner_llm = get_llm(state).with_structured_output(AnalysisPlan)
        system_prompt = (
            "You are the Lead Analytics Planner on an Autonomous SQL & BI Data Analyst Team. "
            "Given a user's business question and database schema, produce a precise analytical plan. "
            "Reference only real tables and columns from the schema."
        )
        user_prompt = (
            f"Business Question:\n{state['question']}\n\n"
            f"Database Schema:\n{schema_context}"
        )
        plan_obj: AnalysisPlan = planner_llm.invoke(
            [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
        )
        plan_dict = plan_obj.model_dump()
        duration_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "database_url": db_url,
            "schema_info": schema_info,
            "schema_context": schema_context,
            "relevant_context_notes": context_notes,
            "plan": plan_dict,
            "retry_count": state.get("retry_count", 0),
            "max_retries": state.get("max_retries", 2),
            "trace": [
                _make_trace_event(
                    agent="Planner",
                    status="completed",
                    summary=f"Planned analysis across {', '.join(plan_obj.relevant_tables)}",
                    details={
                        "objective": plan_obj.objective,
                        "relevant_tables": plan_obj.relevant_tables,
                        "metrics": plan_obj.metrics,
                        "dimensions": plan_obj.dimensions,
                        "suggested_chart": plan_obj.suggested_chart_type,
                        "context_retrieval": context_notes,
                    },
                    duration_ms=duration_ms,
                )
            ],
        }

    # 2. SQL Generator Node
    def sql_generator_node(state: AnalystState) -> dict[str, Any]:
        t0 = time.perf_counter()
        retry_count = state.get("retry_count", 0)
        dialect = (state.get("schema_info") or {}).get("dialect", "sqlite")

        sql_llm = get_llm(state).with_structured_output(SQLQuerySpec)

        dialect_tips = (
            "- Target dialect is SQLite: use strftime('%Y-%m', col) for monthly grouping, "
            "ROUND(expr, 2), NULLIF(x, 0), and standard ANSI JOINs. Do NOT use DATE_TRUNC or ILIKE."
            if dialect == "sqlite"
            else f"- Target dialect is {dialect}: write valid {dialect} SQL."
        )

        system_prompt = (
            "You are the Senior SQL Engineer on an Autonomous SQL & BI Data Analyst Team.\n"
            "Write a single, accurate, read-only SELECT or WITH query to answer the user's question.\n"
            "Rules:\n"
            "- STRICTLY READ-ONLY: Only SELECT or WITH CTEs. Never output DROP, DELETE, UPDATE, INSERT, ALTER, or multiple statements.\n"
            "- Use explicit table aliases and clear, snake_case column aliases (e.g., total_revenue, order_count).\n"
            "- Only reference tables and columns that exist in the schema.\n"
            "- Order results meaningfully (e.g., chronological for time series, descending metric for rankings).\n"
            "- Keep result sets concise and visualization-ready (e.g., LIMIT 100 when listing entities).\n"
            f"{dialect_tips}"
        )

        retry_block = ""
        if retry_count > 0:
            retry_block = (
                f"\n\nPREVIOUS ATTEMPT FAILED (Retry {retry_count} of {state.get('max_retries', 2)}):\n"
                f"Previous SQL:\n{state.get('sql_query', '')}\n"
                f"Execution Error: {state.get('execution_error') or 'None'}\n"
                f"Critic Feedback: {state.get('critic_feedback') or 'Fix the query.'}\n"
                "Correct all issues noted above."
            )

        user_prompt = (
            f"Business Question:\n{state['question']}\n\n"
            f"Analytical Plan:\n{json.dumps(state.get('plan') or {}, indent=2)}\n\n"
            f"Database Schema:\n{state.get('schema_context', '')}"
            f"{retry_block}"
        )

        sql_spec: SQLQuerySpec = sql_llm.invoke(
            [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
        )
        duration_ms = (time.perf_counter() - t0) * 1000.0
        attempt_num = retry_count + 1

        return {
            "sql_spec": sql_spec.model_dump(),
            "sql_query": sql_spec.sql.strip(),
            "execution_error": None,
            "trace": [
                _make_trace_event(
                    agent="SQL Generator",
                    status="completed",
                    summary=f"Generated SQL query (attempt {attempt_num})",
                    details={
                        "attempt": attempt_num,
                        "tables_used": sql_spec.tables_used,
                        "explanation": sql_spec.explanation,
                        "assumptions": sql_spec.assumptions,
                        "sql": sql_spec.sql.strip(),
                    },
                    duration_ms=duration_ms,
                )
            ],
        }

    # 3. Executor Node
    def executor_node(state: AnalystState) -> dict[str, Any]:
        t0 = time.perf_counter()
        sql_query = state.get("sql_query", "")
        db_url = state.get("database_url")

        try:
            df, metadata = execute_read_only_query(sql_query, database_url=db_url)
            records = df.to_dict(orient="records")
            columns = list(df.columns)
            duration_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "query_result_records": records,
                "query_columns": columns,
                "query_metadata": metadata,
                "execution_error": None,
                "trace": [
                    _make_trace_event(
                        agent="Executor",
                        status="completed",
                        summary=(
                            f"Executed safely in {metadata['execution_time_ms']} ms "
                            f"({metadata['row_count']} rows, {metadata['column_count']} cols)"
                        ),
                        details={
                            "row_count": metadata["row_count"],
                            "columns": columns,
                            "truncated": metadata["truncated"],
                            "execution_time_ms": metadata["execution_time_ms"],
                        },
                        duration_ms=duration_ms,
                    )
                ],
            }
        except (UnsafeSQLError, RuntimeError, Exception) as exc:
            duration_ms = (time.perf_counter() - t0) * 1000.0
            err_msg = str(exc)
            return {
                "query_result_records": [],
                "query_columns": [],
                "query_metadata": {},
                "execution_error": err_msg,
                "trace": [
                    _make_trace_event(
                        agent="Executor",
                        status="error",
                        summary=f"Execution failed: {err_msg[:120]}",
                        details={"error": err_msg, "sql": sql_query},
                        duration_ms=duration_ms,
                    )
                ],
            }

    # 4. Critic Node (Self-Correction Loop Controller)
    def critic_node(state: AnalystState) -> dict[str, Any]:
        t0 = time.perf_counter()
        retry_count = state.get("retry_count", 0)
        max_retries = state.get("max_retries", 2)
        exec_error = state.get("execution_error")
        records = state.get("query_result_records", [])
        columns = state.get("query_columns", [])

        critic_llm = get_llm(state).with_structured_output(CriticEvaluation)
        system_prompt = (
            "You are the Principal SQL Critic & QA Reviewer. "
            "Inspect the SQL query, execution outcome, and result preview against the user's question and schema. "
            "If there was a SQL syntax error, schema mismatch, unsafe query, or empty/wrong result that can be fixed, "
            "set approved=false and provide concrete, specific repair instructions. "
            "If the query ran cleanly and the returned columns and rows validly answer the question, set approved=true."
        )
        user_prompt = (
            f"Business Question:\n{state['question']}\n\n"
            f"Analytical Plan:\n{json.dumps(state.get('plan') or {}, indent=2)}\n\n"
            f"Generated SQL:\n{state.get('sql_query', '')}\n\n"
            f"Execution Error: {exec_error or 'None'}\n"
            f"Returned Columns: {columns}\n"
            f"Row Count: {len(records)}\n"
            f"Preview Rows:\n{_format_records_preview(records, limit=5)}"
        )

        try:
            review: CriticEvaluation = critic_llm.invoke(
                [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
            )
        except Exception as exc:
            # Deterministic fallback if critic structured output call fails
            if exec_error:
                review = CriticEvaluation(
                    approved=False,
                    issue_category="syntax_error",
                    feedback=f"Query failed with error: {exec_error}. Fix syntax/column references. ({exc})",
                )
            else:
                review = CriticEvaluation(
                    approved=True,
                    issue_category="none",
                    feedback="Execution succeeded with valid result rows.",
                )

        # Never approve if an actual execution error occurred
        if exec_error and review.approved:
            review = CriticEvaluation(
                approved=False,
                issue_category="unsafe_sql" if "Blocked unsafe SQL" in exec_error else "syntax_error",
                feedback=f"Execution raised an error that must be corrected: {exec_error}",
            )

        duration_ms = (time.perf_counter() - t0) * 1000.0

        if review.approved:
            return {
                "critic_approved": True,
                "critic_feedback": review.feedback,
                "final_status": "completed",
                "trace": [
                    _make_trace_event(
                        agent="Critic",
                        status="approved",
                        summary="Approved SQL and query results",
                        details={
                            "issue_category": review.issue_category,
                            "feedback": review.feedback,
                        },
                        duration_ms=duration_ms,
                    )
                ],
            }

        if retry_count < max_retries:
            next_retry = retry_count + 1
            return {
                "critic_approved": False,
                "critic_feedback": review.feedback,
                "retry_count": next_retry,
                "trace": [
                    _make_trace_event(
                        agent="Critic",
                        status="retry",
                        summary=f"Requested revision ({review.issue_category}) -> retry {next_retry}/{max_retries}",
                        details={
                            "issue_category": review.issue_category,
                            "feedback": review.feedback,
                            "next_retry": next_retry,
                        },
                        duration_ms=duration_ms,
                    )
                ],
            }

        # Max retries reached
        final_status = "failed" if exec_error else "completed_with_warnings"
        return {
            "critic_approved": False,
            "critic_feedback": review.feedback,
            "final_status": final_status,
            "trace": [
                _make_trace_event(
                    agent="Critic",
                    status="max_retries_reached",
                    summary=f"Stopped after {max_retries} retries ({review.issue_category})",
                    details={
                        "issue_category": review.issue_category,
                        "feedback": review.feedback,
                    },
                    duration_ms=duration_ms,
                )
            ],
        }

    def route_after_critic(state: AnalystState) -> Literal["sql_generator", "bi_insights"]:
        if state.get("critic_approved"):
            return "bi_insights"
        if state.get("final_status") in {"failed", "completed_with_warnings"}:
            return "bi_insights"
        return "sql_generator"

    # 5. BI Insights & Chart Spec Generator Node
    def bi_insights_node(state: AnalystState) -> dict[str, Any]:
        t0 = time.perf_counter()
        records = state.get("query_result_records", [])
        columns = state.get("query_columns", [])
        exec_error = state.get("execution_error")

        if exec_error and not records:
            duration_ms = (time.perf_counter() - t0) * 1000.0
            fallback_insights = BIInsightsOutput(
                executive_summary=(
                    f"Unable to complete the analysis because SQL execution failed after retries: {exec_error}"
                ),
                key_findings=[
                    f"Last critic assessment: {state.get('critic_feedback') or 'Query failed validation.'}"
                ],
                recommendations=[
                    "Rephrase the question with more specific table or metric names, or inspect the schema in the sidebar."
                ],
                kpis=[],
                chart_spec=ChartSpec(
                    chart_type="table",
                    title="No Data Available",
                    x_column=None,
                    y_column=None,
                    color_column=None,
                    sort_order="none",
                ),
            )
            return {
                "bi_insights": fallback_insights.model_dump(),
                "final_status": "failed",
                "trace": [
                    _make_trace_event(
                        agent="BI Insights",
                        status="warning",
                        summary="Generated failure summary (no query rows available)",
                        details={"error": exec_error},
                        duration_ms=duration_ms,
                    )
                ],
            }

        bi_llm = get_llm(state).with_structured_output(BIInsightsOutput)
        suggested_chart = (state.get("plan") or {}).get("suggested_chart_type", "bar")

        system_prompt = (
            "You are the Executive BI Analyst & Data Visualization Architect.\n"
            "Synthesize the SQL query results into a crisp executive summary, data-backed key findings, "
            "actionable recommendations, headline KPIs, and an accurate ChartSpec.\n"
            "Rules:\n"
            "- Only cite numbers that appear in the provided query results.\n"
            "- In ChartSpec, x_column, y_column, and color_column MUST match exact names in Returned Columns (or null).\n"
            "- For time-series data, prefer 'line' or 'area'; for category comparisons, 'bar'; for share of whole (<= 7 slices), 'pie'; "
            "for single scalar result, 'metric'; otherwise 'table'."
        )
        user_prompt = (
            f"Business Question:\n{state['question']}\n\n"
            f"SQL Executed:\n{state.get('sql_query', '')}\n\n"
            f"SQL Explanation:\n{(state.get('sql_spec') or {}).get('explanation', '')}\n\n"
            f"Suggested Chart Type from Planner: {suggested_chart}\n"
            f"Returned Columns: {columns}\n"
            f"Total Rows Returned: {len(records)}\n"
            f"Data Preview (up to 40 rows):\n{_format_records_preview(records, limit=40)}"
        )

        insights: BIInsightsOutput = bi_llm.invoke(
            [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
        )
        validated_chart = _validate_and_fix_chart_spec(insights.chart_spec, columns, records)
        insights.chart_spec = validated_chart

        duration_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "bi_insights": insights.model_dump(),
            "final_status": state.get("final_status") or "completed",
            "trace": [
                _make_trace_event(
                    agent="BI Insights",
                    status="completed",
                    summary=(
                        f"Generated executive brief, {len(insights.kpis)} KPIs, "
                        f"and '{validated_chart.chart_type}' chart spec"
                    ),
                    details={
                        "chart_type": validated_chart.chart_type,
                        "chart_title": validated_chart.title,
                        "x_column": validated_chart.x_column,
                        "y_column": validated_chart.y_column,
                        "findings_count": len(insights.key_findings),
                    },
                    duration_ms=duration_ms,
                )
            ],
        }

    # Assemble StateGraph
    graph = StateGraph(AnalystState)
    graph.add_node("planner", planner_node)
    graph.add_node("sql_generator", sql_generator_node)
    graph.add_node("executor", executor_node)
    graph.add_node("critic", critic_node)
    graph.add_node("bi_insights", bi_insights_node)

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "sql_generator")
    graph.add_edge("sql_generator", "executor")
    graph.add_edge("executor", "critic")
    graph.add_conditional_edges(
        "critic",
        route_after_critic,
        {
            "sql_generator": "sql_generator",
            "bi_insights": "bi_insights",
        },
    )
    graph.add_edge("bi_insights", END)

    return graph.compile()


def run_analysis(
    question: str,
    database_url: str | None = None,
    model_name: str = DEFAULT_CHAT_MODEL,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    max_retries: int = 2,
    api_key: str | None = None,
    llm: Any | None = None,
    embeddings_client: Any | None = None,
) -> AnalystState:
    """Run the full autonomous SQL & BI workflow synchronously and return final state."""
    compiled = build_analyst_graph(
        llm=llm,
        embeddings_client=embeddings_client,
        api_key=api_key,
    )
    initial_state: AnalystState = {
        "question": question,
        "database_url": get_database_url(database_url),
        "model_name": model_name,
        "embedding_model": embedding_model,
        "max_retries": max_retries,
        "retry_count": 0,
        "trace": [],
    }
    return compiled.invoke(initial_state)
