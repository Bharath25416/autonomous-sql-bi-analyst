"""Unit and integration tests for db_setup.py and agent_graph.py."""

from __future__ import annotations

import pytest

from agent_graph import (
    AnalysisPlan,
    BIInsightsOutput,
    ChartSpec,
    CriticEvaluation,
    KPIMetric,
    SQLQuerySpec,
    build_analyst_graph,
)
from db_setup import (
    UnsafeSQLError,
    execute_read_only_query,
    format_schema_prompt,
    get_schema_info,
    init_database,
    validate_read_only_sql,
)


class _FakeStructuredLLM:
    """Minimal stub supporting LangChain's .with_structured_output(Schema).invoke(...)."""

    def __init__(self, schema_cls, responder):
        self._schema_cls = schema_cls
        self._responder = responder

    def invoke(self, messages):
        return self._responder(self._schema_cls, messages)


class _FakeChatLLM:
    """Fake LLM router returning structured Pydantic outputs for each node."""

    def __init__(self, sql_responses: list[str], always_fail_critic: bool = False):
        self._sql_responses = list(sql_responses)
        self._sql_calls = 0
        self._always_fail_critic = always_fail_critic

    def with_structured_output(self, schema_cls):
        return _FakeStructuredLLM(schema_cls, self._respond)

    def _respond(self, schema_cls, messages):
        if schema_cls is AnalysisPlan:
            return AnalysisPlan(
                objective="Compute total revenue and profit by region",
                relevant_tables=["sales", "orders"],
                metrics=["SUM(revenue)", "SUM(profit)"],
                dimensions=["region"],
                filters_and_time_range="Exclude Cancelled orders",
                analysis_steps=[
                    "Join sales with orders",
                    "Filter out Cancelled orders",
                    "Aggregate revenue and profit by region",
                ],
                suggested_chart_type="bar",
            )

        if schema_cls is SQLQuerySpec:
            idx = min(self._sql_calls, len(self._sql_responses) - 1)
            sql = self._sql_responses[idx]
            self._sql_calls += 1
            return SQLQuerySpec(
                sql=sql,
                explanation="Aggregates net revenue and gross profit by region.",
                tables_used=["sales", "orders"],
                assumptions=["Excludes Cancelled orders"],
            )

        if schema_cls is CriticEvaluation:
            human_text = messages[-1].content
            has_error = "Execution Error: None" not in human_text
            if has_error or self._always_fail_critic:
                return CriticEvaluation(
                    approved=False,
                    issue_category="syntax_error",
                    feedback="Column name or SQL syntax invalid; use valid columns from sales and orders.",
                )
            return CriticEvaluation(
                approved=True,
                issue_category="none",
                feedback="Query succeeded and returned regional revenue and profit.",
            )

        if schema_cls is BIInsightsOutput:
            return BIInsightsOutput(
                executive_summary="Regional sales analysis completed successfully across all active regions.",
                key_findings=["North America and Europe lead overall revenue."],
                recommendations=["Prioritize high-margin software bundles in top regions."],
                kpis=[KPIMetric(label="Regions Analyzed", value="4", context="All active territories")],
                chart_spec=ChartSpec(
                    chart_type="bar",
                    title="Revenue by Region",
                    x_column="region",
                    y_column="total_revenue",
                    sort_order="descending",
                ),
            )

        raise ValueError(f"Unexpected schema class: {schema_cls}")


class _FakeEmbeddings:
    """Deterministic local embedding stub for testing schema context ranking."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0 if "sales" in t.lower() else 0.2, 0.5] for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.5]


@pytest.fixture()
def temp_db_url(tmp_path):
    db_path = tmp_path / "test_analyst.db"
    return f"sqlite:///{db_path.as_posix()}"


def test_init_database_and_schema_inspection(temp_db_url):
    first = init_database(temp_db_url)
    assert first["seeded_now"] is True
    assert first["row_counts"]["customers"] == 120
    assert first["row_counts"]["products"] == 32
    assert first["row_counts"]["orders"] == 780
    assert first["row_counts"]["sales"] > 780

    # Idempotent re-init does not re-seed
    second = init_database(temp_db_url)
    assert second["seeded_now"] is False
    assert second["row_counts"] == first["row_counts"]

    schema = get_schema_info(temp_db_url)
    assert set(schema["tables"].keys()) == {"customers", "products", "orders", "sales"}
    prompt = format_schema_prompt(schema)
    assert "sales" in prompt
    assert "customers" in prompt


@pytest.mark.parametrize(
    "unsafe_sql",
    [
        "DROP TABLE sales",
        "DELETE FROM orders WHERE order_id = 1",
        "UPDATE customers SET segment = 'VIP'",
        "INSERT INTO products (product_id) VALUES (999)",
        "ALTER TABLE sales ADD COLUMN notes TEXT",
        "TRUNCATE TABLE orders",
        "CREATE TABLE evil (id INT)",
        "PRAGMA writable_schema = ON",
        "SELECT * FROM sales; DROP TABLE sales",
        "/* stealth */ DELETE FROM sales",
        "SELECT * INTO new_table FROM sales",
        "",
    ],
)
def test_read_only_guardrails_block_unsafe_sql(temp_db_url, unsafe_sql):
    init_database(temp_db_url)
    with pytest.raises(UnsafeSQLError):
        validate_read_only_sql(unsafe_sql)
    with pytest.raises(UnsafeSQLError):
        execute_read_only_query(unsafe_sql, database_url=temp_db_url)


def test_read_only_allows_select_and_with_and_string_literals(temp_db_url):
    init_database(temp_db_url)
    sql = """
    WITH valid_orders AS (
        SELECT order_id, status
        FROM orders
        WHERE status != 'Cancelled' AND order_number != 'DROP-UPDATE-DELETE'
    )
    SELECT s.region, ROUND(SUM(s.revenue), 2) AS total_revenue
    FROM sales s
    JOIN valid_orders vo ON s.order_id = vo.order_id
    GROUP BY s.region
    ORDER BY total_revenue DESC;
    """
    df, meta = execute_read_only_query(sql, database_url=temp_db_url)
    assert not df.empty
    assert list(df.columns) == ["region", "total_revenue"]
    assert meta["row_count"] == 4


def test_langgraph_self_correction_loop_recovers_on_retry(temp_db_url, monkeypatch):
    monkeypatch.setenv("ENABLE_SCHEMA_EMBEDDINGS", "true")
    init_database(temp_db_url)

    bad_sql = "SELECT nonexistent_column, SUM(revenue) FROM sales GROUP BY region"
    good_sql = (
        "SELECT s.region, ROUND(SUM(s.revenue), 2) AS total_revenue, "
        "ROUND(SUM(s.profit), 2) AS total_profit "
        "FROM sales s JOIN orders o ON s.order_id = o.order_id "
        "WHERE o.status != 'Cancelled' GROUP BY s.region ORDER BY total_revenue DESC"
    )
    fake_llm = _FakeChatLLM(sql_responses=[bad_sql, good_sql])
    graph = build_analyst_graph(llm=fake_llm, embeddings_client=_FakeEmbeddings())

    result = graph.invoke(
        {
            "question": "Total revenue and profit by region?",
            "database_url": temp_db_url,
            "max_retries": 2,
            "retry_count": 0,
            "trace": [],
        }
    )

    assert result["final_status"] == "completed"
    assert result["critic_approved"] is True
    assert result["retry_count"] == 1
    assert result["execution_error"] is None
    assert len(result["query_result_records"]) == 4
    assert result["bi_insights"]["chart_spec"]["x_column"] == "region"
    assert result["bi_insights"]["chart_spec"]["y_column"] == "total_revenue"

    agents_in_trace = [event["agent"] for event in result["trace"]]
    assert agents_in_trace == [
        "Planner",
        "SQL Generator",
        "Executor",
        "Critic",
        "SQL Generator",
        "Executor",
        "Critic",
        "BI Insights",
    ]


def test_langgraph_stops_after_max_retries(temp_db_url, monkeypatch):
    monkeypatch.setenv("ENABLE_SCHEMA_EMBEDDINGS", "false")
    init_database(temp_db_url)

    always_bad_sql = "SELECT missing_col FROM sales"
    fake_llm = _FakeChatLLM(sql_responses=[always_bad_sql])
    graph = build_analyst_graph(llm=fake_llm)

    result = graph.invoke(
        {
            "question": "Broken query test",
            "database_url": temp_db_url,
            "max_retries": 2,
            "retry_count": 0,
            "trace": [],
        }
    )

    assert result["final_status"] == "failed"
    assert result["critic_approved"] is False
    assert result["retry_count"] == 2
    assert result["execution_error"] is not None
    # 1 initial + 2 retries = 3 SQL Generator calls
    sql_gen_events = [e for e in result["trace"] if e["agent"] == "SQL Generator"]
    assert len(sql_gen_events) == 3
