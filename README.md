# Autonomous SQL & BI Data Analyst Team

An end-to-end, multi-agent Business Intelligence (BI) application built with **LangGraph**, **Google Gemini** (`langchain-google-genai`), **Pydantic** structured outputs, **SQLAlchemy**, **pandas**, and **Streamlit**. Ask natural-language business questions and watch an autonomous analyst team plan the analysis, write dialect-aware SQL, execute it safely in read-only mode, self-correct errors via a Critic loop, and deliver interactive visualizations alongside an executive brief.

---

## Key Capabilities

- **4-Agent LangGraph Workflow**: Orchestrates **Planner → SQL Generator → Safe Executor & Critic (self-correction loop) → BI Insights & Chart Spec** using `langgraph.graph.StateGraph`.
- **Strict Pydantic Structured Outputs**: Every agent node communicates through typed Pydantic v2 models (`AnalysisPlan`, `SQLQuerySpec`, `CriticEvaluation`, `BIInsightsOutput`, `ChartSpec`) via `.with_structured_output(...)`.
- **Semantic Schema & Glossary Retrieval**: Uses `gemini-embedding-001` (`GoogleGenerativeAIEmbeddings`) with cosine similarity to rank relevant tables and business metric definitions (falling back cleanly to the full schema when disabled or when no API key is configured).
- **Defense-in-Depth Read-Only SQL Guardrails**: Combines static SQL AST/token validation (blocking `DROP`, `DELETE`, `UPDATE`, `INSERT`, `ALTER`, `TRUNCATE`, `CREATE`, `PRAGMA`, `INTO`, and multi-statement queries) with database-level read-only enforcement (`PRAGMA query_only = ON` on SQLite, `SET TRANSACTION READ ONLY` on PostgreSQL).
- **Auto-Seeded Retail/B2B Dataset + PostgreSQL Option**: Automatically initializes and seeds `data/analyst_demo.db` with relational `customers`, `products`, `orders`, and `sales` tables, or connects to PostgreSQL via `DATABASE_URL`.
- **Interactive Streamlit Workspace**: Streams a live **Agent Execution Trace**, displays syntax-highlighted SQL and analytical plans, renders interactive **Plotly** charts with live chart-type switching, provides CSV export, and presents executive KPIs, findings, and recommendations.

---

## Architecture & Agent Workflow

The LangGraph pipeline (`agent_graph.py`) maintains a shared `AnalystState` and executes across five graph nodes representing the four core analyst roles:

```mermaid
flowchart LR
    START([User Question]) --> Planner[1. Planner<br/>AnalysisPlan]
    Planner --> SQLGen[2. SQL Generator<br/>SQLQuerySpec]
    SQLGen --> Executor[3a. Safe Executor<br/>Read-Only SQL]
    Executor --> Critic[3b. Critic<br/>CriticEvaluation]
    Critic -->|Error or mismatch &<br/>retry_count < max_retries| SQLGen
    Critic -->|Approved or max retries reached| BI[4. BI Insights & Chart<br/>BIInsightsOutput + ChartSpec]
    BI --> END([Streamlit UI Output])
```

1. **Planner (`planner` node)**  
   Inspects the database schema (`get_schema_info`), optionally ranks tables and `BUSINESS_GLOSSARY` entries with `gemini-embedding-001` (`retrieve_relevant_context`), and uses `gemini-3.5-flash-lite` to produce an `AnalysisPlan` (objective, relevant tables, metrics, dimensions, filters, steps, and suggested chart type).
2. **SQL Generator (`sql_generator` node)**  
   Translates the analytical plan and dialect-specific guidance (`sqlite` or `postgresql`) into a single read-only `SELECT` or `WITH` query wrapped in `SQLQuerySpec` (SQL, explanation, tables used, and assumptions). On retries, it incorporates prior SQL, execution errors, and Critic feedback.
3. **Read-Only Executor & Critic Self-Correction Loop (`executor` + `critic` nodes)**  
   - **Executor** validates and runs the query through `execute_read_only_query` (`db_setup.py`), capturing row counts, column names, execution latency (`ms`), or errors.
   - **Critic** evaluates the SQL, error message (if any), returned columns, and sample rows into a `CriticEvaluation`. If an error or semantic mismatch is detected and `retry_count < max_retries` (default `2`, allowing up to 3 total attempts), it increments `retry_count` and routes back to **SQL Generator** with actionable repair instructions.
4. **BI Insights & Chart Agent (`bi_insights` node)**  
   Produces `BIInsightsOutput` containing an executive summary, data-backed key findings, actionable recommendations, up to 4 `KPIMetric` callouts, and a `ChartSpec` (`bar`, `line`, `area`, `scatter`, `pie`, `metric`, or `table`) whose column references are validated against the actual returned DataFrame columns.

---

## Models & Environment Configuration

| Component | Default Value | Env Variable | Purpose |
| :--- | :--- | :--- | :--- |
| Chat Model | `gemini-3.5-flash-lite` | `GEMINI_CHAT_MODEL` | Structured planning, SQL generation, critique, and BI synthesis |
| Embedding Model | `gemini-embedding-001` | `GEMINI_EMBEDDING_MODEL` | Cosine-similarity ranking of schema tables & business glossary |
| Schema Embeddings | `true` | `ENABLE_SCHEMA_EMBEDDINGS` | Toggle embedding-based context ranking (`true` / `false`) |
| Database URL | `sqlite:///data/analyst_demo.db` | `DATABASE_URL` | SQLite file path or PostgreSQL SQLAlchemy connection string |
| Row Safeguard | `500` | `MAX_QUERY_ROWS` | Maximum rows returned per executed query |

> **Security Note:** Never commit `.env` or API credentials. `.gitignore` excludes `.env`, `.venv/`, and local `data/*.db` files.

---

## Database Schema & Safety Guardrails

On startup (or by running `python db_setup.py`), `init_database()` automatically creates and deterministically seeds (`seed=42`) a realistic retail & B2B dataset spanning `2024-01-01` through `2026-12-15` if the target database is empty:

| Table | Seeded Rows | Key Columns |
| :--- | :---: | :--- |
| `customers` | 120 | `customer_id`, `customer_name`, `segment`, `region`, `country`, `city`, `signup_date`, `loyalty_tier` |
| `products` | 32 | `product_id`, `sku`, `product_name`, `category`, `sub_category`, `brand`, `unit_cost`, `unit_price`, `is_active` |
| `orders` | 780 | `order_id`, `order_number`, `customer_id`, `order_date`, `ship_date`, `status`, `sales_channel`, `payment_method`, `region`, `total_amount` |
| `sales` | 1,444 | `sale_id`, `order_id`, `customer_id`, `product_id`, `sale_date`, `quantity`, `unit_price`, `discount_pct`, `revenue`, `cost`, `profit`, `region`, `sales_channel` |

### Read-Only SQL Enforcement (`db_setup.py`)

`validate_read_only_sql()` and `execute_read_only_query()` enforce multiple layers of protection:
- Strips `--` and `/* ... */` comments as well as quoted string literals before keyword scanning (preventing comment-obfuscated attacks without false-blocking string filters).
- Rejects empty inputs and multiple semicolon-separated statements.
- Requires queries to begin with `SELECT` or `WITH`.
- Blocks mutating and administrative keywords (`DROP`, `DELETE`, `UPDATE`, `INSERT`, `ALTER`, `TRUNCATE`, `REPLACE`, `CREATE`, `ATTACH`, `DETACH`, `GRANT`, `REVOKE`, `MERGE`, `CALL`, `EXEC`, `EXECUTE`, `PRAGMA`, `VACUUM`, `REINDEX`, `COPY`, `LOAD`, `INTO`), raising `UnsafeSQLError`.
- Executes queries inside a read-only database session (`PRAGMA query_only = ON` for SQLite; `SET TRANSACTION READ ONLY` for PostgreSQL) followed by `rollback()`.

---

## Project Structure

```text
autonomous-sql-bi-analyst/
├── app.py                  # Streamlit UI (live trace, Plotly charts, SQL viewer, CSV export)
├── agent_graph.py          # LangGraph StateGraph, Pydantic schemas, embedding helper, and 4-agent nodes
├── db_setup.py             # SQLAlchemy schema, auto-seeding, inspection, and read-only SQL guardrails
├── requirements.txt        # Python dependencies (with optional PostgreSQL driver note)
├── .env.example            # Environment variable template
├── .gitignore              # Git exclusions (.env, .venv, data/*.db, caches)
├── data/
│   └── analyst_demo.db     # Auto-generated SQLite demo database (gitignored)
└── tests/
    ├── conftest.py         # Pytest path configuration
    └── test_analyst.py     # Unit & integration tests for DB guardrails and LangGraph retry loop
```

---

## Local Setup & Usage

### 1. Clone the Repository

```bash
git clone https://github.com/Bharath25416/autonomous-sql-bi-analyst.git
cd autonomous-sql-bi-analyst
```

### 2. Create a Virtual Environment & Install Dependencies

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Copy `.env.example` to `.env` and add your Google Gemini API key (or enter it directly in the Streamlit sidebar at runtime):

```bash
cp .env.example .env
```

Example `.env` (see `.env.example`):

```env
GOOGLE_API_KEY=your-google-api-key-here
GEMINI_CHAT_MODEL=gemini-3.5-flash-lite
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
DATABASE_URL=sqlite:///data/analyst_demo.db
ENABLE_SCHEMA_EMBEDDINGS=true
MAX_QUERY_ROWS=500
```

#### Optional: Using PostgreSQL

1. Install a PostgreSQL driver such as `psycopg2-binary` (uncomment `# psycopg2-binary>=2.9.9` in `requirements.txt` and re-run `pip install -r requirements.txt`).
2. Set `DATABASE_URL` in `.env`, for example:
   ```env
   DATABASE_URL=postgresql+psycopg2://user:password@localhost:5432/retail_bi
   ```
3. `init_database()` uses SQLAlchemy `MetaData` definitions compatible with both SQLite and PostgreSQL and will create/seed the 4 tables if they are missing or empty.

### 4. (Optional) Pre-Seed the Demo Database

`app.py` initializes the database automatically on startup, or you can seed it manually:

```bash
python db_setup.py
```

### 5. Launch the Streamlit Application

```bash
streamlit run app.py
```

### 6. Run Tests

The test suite (`tests/test_analyst.py`) verifies database seeding, schema inspection, read-only SQL guardrails, and the LangGraph Critic self-correction loop (using mocked structured LLM and embedding stubs so tests run offline without API charges):

```bash
pytest -v
```
