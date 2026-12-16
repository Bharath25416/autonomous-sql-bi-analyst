"""Database setup, auto-seeding, schema inspection, and read-only SQL execution."""

from __future__ import annotations

import os
import random
import re
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import (
    Boolean,
    Column,
    Date,
    Float,
    ForeignKey,
    Integer,
    MetaData,
    String,
    Table,
    create_engine,
    inspect,
    text,
)
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "analyst_demo.db"
DEFAULT_DATABASE_URL = f"sqlite:///{DEFAULT_DB_PATH.as_posix()}"

FORBIDDEN_SQL_KEYWORDS = frozenset(
    {
        "DROP",
        "DELETE",
        "UPDATE",
        "INSERT",
        "ALTER",
        "TRUNCATE",
        "REPLACE",
        "CREATE",
        "ATTACH",
        "DETACH",
        "GRANT",
        "REVOKE",
        "MERGE",
        "CALL",
        "EXEC",
        "EXECUTE",
        "PRAGMA",
        "VACUUM",
        "REINDEX",
        "COPY",
        "LOAD",
        "INTO",  # blocks SELECT ... INTO / INSERT INTO
    }
)

ALLOWED_START_KEYWORDS = frozenset({"SELECT", "WITH"})

TABLE_DESCRIPTIONS: dict[str, str] = {
    "customers": (
        "Customer master records including customer_id, customer_name, segment "
        "(Consumer, Corporate, Small Business, Enterprise), region, country, city, "
        "signup_date, and loyalty_tier."
    ),
    "products": (
        "Product catalog with product_id, sku, product_name, category, sub_category, "
        "brand, unit_cost, unit_price, and is_active status."
    ),
    "orders": (
        "Order header records linking customer_id, order_date, ship_date, status "
        "(Completed, Shipped, Processing, Returned, Cancelled), sales_channel, "
        "payment_method, region, and total_amount."
    ),
    "sales": (
        "Line-level sales fact table linking order_id, customer_id, and product_id "
        "with sale_date, quantity, unit_price, discount_pct, revenue, cost, profit, "
        "region, and sales_channel."
    ),
}

BUSINESS_GLOSSARY: dict[str, str] = {
    "Net Revenue": "Sum of sales.revenue (already reflects quantity * unit_price * (1 - discount_pct)).",
    "Gross Profit": "Sum of sales.profit (sales.revenue - sales.cost).",
    "Profit Margin %": "ROUND(SUM(sales.profit) * 100.0 / NULLIF(SUM(sales.revenue), 0), 2).",
    "Average Order Value (AOV)": "SUM(orders.total_amount) / COUNT(DISTINCT orders.order_id) or AVG(orders.total_amount).",
    "Valid / Recognized Sales": "Usually filter orders.status NOT IN ('Cancelled', 'Returned') unless analyzing returns or cancellations.",
    "Time Range": "Sample retail dataset spans 2024-01-01 through 2026-12-15.",
}


class UnsafeSQLError(ValueError):
    """Raised when a SQL query violates read-only safety guardrails."""


def get_database_url(database_url: str | None = None) -> str:
    """Resolve the database URL from argument, environment, or default SQLite path."""
    url = (database_url or os.getenv("DATABASE_URL") or "").strip()
    if not url:
        return DEFAULT_DATABASE_URL
    if url.startswith("sqlite:///") and not url.startswith("sqlite:///:memory:"):
        raw_path = url.removeprefix("sqlite:///")
        path_obj = Path(raw_path)
        if not path_obj.is_absolute():
            path_obj = (PROJECT_ROOT / path_obj).resolve()
        path_obj.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{path_obj.as_posix()}"
    return url


def get_engine(database_url: str | None = None) -> Engine:
    """Create a SQLAlchemy engine for SQLite or PostgreSQL."""
    resolved_url = get_database_url(database_url)
    if resolved_url.startswith("sqlite:///") and not resolved_url.startswith("sqlite:///:memory:"):
        db_file = Path(resolved_url.removeprefix("sqlite:///"))
        db_file.parent.mkdir(parents=True, exist_ok=True)
        return create_engine(resolved_url, future=True, connect_args={"check_same_thread": False})
    return create_engine(resolved_url, future=True, pool_pre_ping=True)


def build_metadata() -> MetaData:
    """Define the relational schema for customers, products, orders, and sales."""
    metadata = MetaData()

    Table(
        "customers",
        metadata,
        Column("customer_id", Integer, primary_key=True),
        Column("customer_name", String(120), nullable=False),
        Column("email", String(160), nullable=False),
        Column("segment", String(40), nullable=False),
        Column("region", String(40), nullable=False),
        Column("country", String(60), nullable=False),
        Column("city", String(80), nullable=False),
        Column("signup_date", Date, nullable=False),
        Column("loyalty_tier", String(30), nullable=False),
    )

    Table(
        "products",
        metadata,
        Column("product_id", Integer, primary_key=True),
        Column("sku", String(32), nullable=False, unique=True),
        Column("product_name", String(140), nullable=False),
        Column("category", String(60), nullable=False),
        Column("sub_category", String(60), nullable=False),
        Column("brand", String(60), nullable=False),
        Column("unit_cost", Float, nullable=False),
        Column("unit_price", Float, nullable=False),
        Column("is_active", Boolean, nullable=False),
    )

    Table(
        "orders",
        metadata,
        Column("order_id", Integer, primary_key=True),
        Column("order_number", String(32), nullable=False, unique=True),
        Column("customer_id", Integer, ForeignKey("customers.customer_id"), nullable=False),
        Column("order_date", Date, nullable=False),
        Column("ship_date", Date, nullable=False),
        Column("status", String(30), nullable=False),
        Column("sales_channel", String(40), nullable=False),
        Column("payment_method", String(40), nullable=False),
        Column("region", String(40), nullable=False),
        Column("total_amount", Float, nullable=False),
    )

    Table(
        "sales",
        metadata,
        Column("sale_id", Integer, primary_key=True),
        Column("order_id", Integer, ForeignKey("orders.order_id"), nullable=False),
        Column("customer_id", Integer, ForeignKey("customers.customer_id"), nullable=False),
        Column("product_id", Integer, ForeignKey("products.product_id"), nullable=False),
        Column("sale_date", Date, nullable=False),
        Column("quantity", Integer, nullable=False),
        Column("unit_price", Float, nullable=False),
        Column("discount_pct", Float, nullable=False),
        Column("revenue", Float, nullable=False),
        Column("cost", Float, nullable=False),
        Column("profit", Float, nullable=False),
        Column("region", String(40), nullable=False),
        Column("sales_channel", String(40), nullable=False),
    )

    return metadata


def _generate_seed_data(seed: int = 42) -> dict[str, list[dict[str, Any]]]:
    """Generate deterministic, realistic retail & B2B sales data across 2024-2026."""
    rng = random.Random(seed)

    first_names = [
        "Ava", "Liam", "Noah", "Sophia", "Mason", "Isabella", "Lucas", "Mia",
        "Ethan", "Amelia", "Oliver", "Harper", "Elijah", "Evelyn", "Mateo", "Aria",
        "Clara", "Julian", "Nora", "Leo", "Elena", "Caleb", "Hannah", "Sebastian",
    ]
    last_names = [
        "Patel", "Chen", "Rodriguez", "Kim", "Müller", "Thompson", "Garcia", "Nguyen",
        "Anderson", "Martinez", "Silva", "Kowalski", "Okafor", "Lindqvist", "Wright",
        "Tanaka", "Hernandez", "Brooks", "Bennett", "Foster", "Hayes", "Park",
    ]
    company_suffixes = ["Labs", "Retail", "Group", "Systems", "Solutions", "Ventures", "Co", "Partners"]

    geo_catalog = [
        ("North America", "United States", "New York"),
        ("North America", "United States", "Austin"),
        ("North America", "United States", "Seattle"),
        ("North America", "United States", "Chicago"),
        ("North America", "Canada", "Toronto"),
        ("Europe", "United Kingdom", "London"),
        ("Europe", "Germany", "Berlin"),
        ("Europe", "France", "Paris"),
        ("Europe", "Netherlands", "Amsterdam"),
        ("Asia Pacific", "Singapore", "Singapore"),
        ("Asia Pacific", "Japan", "Tokyo"),
        ("Asia Pacific", "Australia", "Sydney"),
        ("Latin America", "Brazil", "Sao Paulo"),
        ("Latin America", "Mexico", "Mexico City"),
    ]
    segments = ["Consumer", "Small Business", "Corporate", "Enterprise"]
    segment_weights = [0.38, 0.27, 0.22, 0.13]
    loyalty_tiers = ["Bronze", "Silver", "Gold", "Platinum"]

    customers: list[dict[str, Any]] = []
    base_signup = date(2023, 1, 10)
    for cid in range(1, 121):
        region, country, city = rng.choice(geo_catalog)
        segment = rng.choices(segments, weights=segment_weights, k=1)[0]
        fname = rng.choice(first_names)
        lname = rng.choice(last_names)
        if segment in {"Corporate", "Enterprise"}:
            name = f"{lname} {rng.choice(company_suffixes)}"
            email = f"procurement@{lname.lower()}{cid}.com"
        else:
            name = f"{fname} {lname}"
            email = f"{fname.lower()}.{lname.lower()}{cid}@example.com"
        signup_date = base_signup + timedelta(days=rng.randint(0, 950))
        tier = rng.choices(loyalty_tiers, weights=[0.40, 0.30, 0.20, 0.10], k=1)[0]
        customers.append(
            {
                "customer_id": cid,
                "customer_name": name,
                "email": email,
                "segment": segment,
                "region": region,
                "country": country,
                "city": city,
                "signup_date": signup_date,
                "loyalty_tier": tier,
            }
        )

    product_specs = [
        # (sku, name, category, sub_category, brand, cost, price, active)
        ("EL-1001", "ProBook 14 Laptop", "Electronics", "Laptops", "ApexTech", 680.0, 1149.0, True),
        ("EL-1002", "UltraBook X1 Carbon", "Electronics", "Laptops", "ApexTech", 920.0, 1599.0, True),
        ("EL-1003", "VisionView 27 4K Monitor", "Electronics", "Monitors", "Lumina", 240.0, 449.0, True),
        ("EL-1004", "VisionView 34 Curved Ultrawide", "Electronics", "Monitors", "Lumina", 410.0, 749.0, True),
        ("EL-1005", "StudioDock USB-C Hub", "Electronics", "Peripherals", "ConnectX", 55.0, 129.0, True),
        ("EL-1006", "NoiseCancel Pro Headset", "Electronics", "Audio", "Sonica", 110.0, 249.0, True),
        ("EL-1007", "SmartTab 11 Tablet", "Electronics", "Tablets", "ApexTech", 310.0, 529.0, True),
        ("EL-1008", "LaserJet Enterprise Printer", "Electronics", "Printers", "PrintCore", 290.0, 549.0, True),
        ("FN-2001", "ErgoMesh Task Chair", "Furniture", "Chairs", "SitWell", 185.0, 389.0, True),
        ("FN-2002", "Executive Leather Chair", "Furniture", "Chairs", "SitWell", 295.0, 599.0, True),
        ("FN-2003", "FlexStand Dual-Motor Desk", "Furniture", "Desks", "WorkFlow", 340.0, 699.0, True),
        ("FN-2004", "Oak Studio Conference Table", "Furniture", "Tables", "WorkFlow", 520.0, 999.0, True),
        ("FN-2005", "Acoustic Privacy Pod", "Furniture", "Partitions", "QuietSpace", 1150.0, 2199.0, True),
        ("FN-2006", "Modular Storage Cabinet", "Furniture", "Storage", "WorkFlow", 140.0, 289.0, True),
        ("FN-2007", "Monitor Riser Bamboo", "Furniture", "Accessories", "SitWell", 22.0, 59.0, False),
        ("OS-3001", "Premium Copy Paper Case (10 Reams)", "Office Supplies", "Paper", "PaperCraft", 24.0, 48.0, True),
        ("OS-3002", "Gel Ink Executive Pen Set", "Office Supplies", "Writing", "NotePro", 8.0, 24.0, True),
        ("OS-3003", "Magnetic Glass Whiteboard 48x36", "Office Supplies", "Boards", "ClearView", 78.0, 169.0, True),
        ("OS-3004", "Heavy-Duty Cross-Cut Shredder", "Office Supplies", "Equipment", "SafeGuard", 95.0, 199.0, True),
        ("OS-3005", "Ergonomic Desk Organizer Set", "Office Supplies", "Storage", "NotePro", 14.0, 36.0, True),
        ("OS-3006", "Thermal Label Printer Rolls (20pk)", "Office Supplies", "Labels", "PrintCore", 18.0, 42.0, True),
        ("SW-4001", "CloudSuite Team Annual Seat", "Software & Cloud", "Productivity", "CloudNine", 45.0, 180.0, True),
        ("SW-4002", "DataGuard Backup Enterprise", "Software & Cloud", "Security", "ShieldOps", 90.0, 320.0, True),
        ("SW-4003", "BI Analytics Studio License", "Software & Cloud", "Analytics", "InsightAI", 110.0, 450.0, True),
        ("SW-4004", "DesignFlow Pro Subscription", "Software & Cloud", "Creative", "PixelForge", 65.0, 240.0, True),
        ("SW-4005", "Endpoint Defender 10-Pack", "Software & Cloud", "Security", "ShieldOps", 120.0, 399.0, True),
        ("AC-5001", "Mechanical Tactile Keyboard", "Accessories", "Input Devices", "KeyCraft", 48.0, 119.0, True),
        ("AC-5002", "Precision Wireless Mouse", "Accessories", "Input Devices", "KeyCraft", 28.0, 79.0, True),
        ("AC-5003", "4K Webcam Pro", "Accessories", "Video", "Lumina", 52.0, 129.0, True),
        ("AC-5004", "100W GaN Fast Charger", "Accessories", "Power", "ConnectX", 22.0, 59.0, True),
        ("AC-5005", "Laptop Sleeve Ballistic Nylon", "Accessories", "Cases", "CarryAll", 15.0, 45.0, True),
        ("AC-5006", "Dual Monitor Gas-Spring Arm", "Accessories", "Mounts", "WorkFlow", 49.0, 119.0, True),
    ]

    products: list[dict[str, Any]] = []
    for pid, (sku, name, cat, sub_cat, brand, cost, price, active) in enumerate(product_specs, start=1):
        products.append(
            {
                "product_id": pid,
                "sku": sku,
                "product_name": name,
                "category": cat,
                "sub_category": sub_cat,
                "brand": brand,
                "unit_cost": cost,
                "unit_price": price,
                "is_active": active,
            }
        )

    channels = ["Online", "Direct Sales", "Partner", "Retail Store"]
    channel_weights = [0.46, 0.25, 0.16, 0.13]
    payment_methods = ["Credit Card", "Invoice", "ACH", "Digital Wallet"]
    statuses = ["Completed", "Shipped", "Processing", "Returned", "Cancelled"]
    status_weights = [0.74, 0.12, 0.05, 0.05, 0.04]
    discounts = [0.0, 0.0, 0.0, 0.05, 0.10, 0.15, 0.20]

    start_date = date(2024, 1, 1)
    end_date = date(2026, 12, 15)
    total_days = (end_date - start_date).days

    orders: list[dict[str, Any]] = []
    sales: list[dict[str, Any]] = []
    sale_id = 1

    # Generate 780 orders skewed slightly toward Q4 & 2025-2026 growth
    for oid in range(1, 781):
        customer = rng.choice(customers)
        # Mild growth bias over time + Q4 seasonal lift
        while True:
            day_offset = rng.randint(0, total_days)
            order_dt = start_date + timedelta(days=day_offset)
            year_weight = 0.72 + 0.14 * (order_dt.year - 2024)
            q4_boost = 1.35 if order_dt.month in (10, 11, 12) else 1.0
            if rng.random() < min(1.0, year_weight * q4_boost * 0.78):
                break

        if order_dt < customer["signup_date"]:
            order_dt = min(end_date, customer["signup_date"] + timedelta(days=rng.randint(1, 90)))

        status = rng.choices(statuses, weights=status_weights, k=1)[0]
        # Recent orders in Dec 2026 more likely Processing/Shipped
        if order_dt >= date(2026, 12, 5) and status == "Completed":
            status = rng.choice(["Completed", "Shipped", "Processing"])

        ship_dt = order_dt + timedelta(days=rng.randint(1, 6))
        channel = (
            rng.choices(["Direct Sales", "Partner", "Online"], weights=[0.50, 0.30, 0.20], k=1)[0]
            if customer["segment"] in {"Corporate", "Enterprise"}
            else rng.choices(channels, weights=channel_weights, k=1)[0]
        )
        pay_method = (
            rng.choice(["Invoice", "ACH", "Credit Card"])
            if customer["segment"] in {"Corporate", "Enterprise"}
            else rng.choice(["Credit Card", "Digital Wallet", "ACH"])
        )

        n_items = rng.choices([1, 2, 3, 4], weights=[0.42, 0.33, 0.17, 0.08], k=1)[0]
        chosen_products = rng.sample(products, k=n_items)

        order_total = 0.0
        for prod in chosen_products:
            if customer["segment"] in {"Corporate", "Enterprise"}:
                qty = rng.randint(1, 8)
            else:
                qty = rng.choices([1, 2, 3, 4], weights=[0.60, 0.25, 0.10, 0.05], k=1)[0]

            disc = rng.choice(discounts)
            if channel == "Direct Sales" and qty >= 4:
                disc = max(disc, 0.10)

            revenue = round(qty * prod["unit_price"] * (1.0 - disc), 2)
            cost = round(qty * prod["unit_cost"], 2)
            profit = round(revenue - cost, 2)
            order_total += revenue

            sales.append(
                {
                    "sale_id": sale_id,
                    "order_id": oid,
                    "customer_id": customer["customer_id"],
                    "product_id": prod["product_id"],
                    "sale_date": order_dt,
                    "quantity": qty,
                    "unit_price": prod["unit_price"],
                    "discount_pct": disc,
                    "revenue": revenue,
                    "cost": cost,
                    "profit": profit,
                    "region": customer["region"],
                    "sales_channel": channel,
                }
            )
            sale_id += 1

        orders.append(
            {
                "order_id": oid,
                "order_number": f"ORD-{order_dt.year}-{oid:05d}",
                "customer_id": customer["customer_id"],
                "order_date": order_dt,
                "ship_date": ship_dt,
                "status": status,
                "sales_channel": channel,
                "payment_method": pay_method,
                "region": customer["region"],
                "total_amount": round(order_total, 2),
            }
        )

    return {
        "customers": customers,
        "products": products,
        "orders": orders,
        "sales": sales,
    }


def init_database(database_url: str | None = None, force_reseed: bool = False) -> dict[str, Any]:
    """Create schema if missing and auto-seed sample retail/sales data when empty."""
    resolved_url = get_database_url(database_url)
    engine = get_engine(resolved_url)
    metadata = build_metadata()
    core_tables = ("customers", "products", "orders", "sales")

    inspector = inspect(engine)
    existing_tables = set(inspector.get_table_names())
    missing_tables = [t for t in core_tables if t not in existing_tables]

    if force_reseed:
        metadata.drop_all(engine)
        metadata.create_all(engine)
        needs_seed = True
    elif missing_tables:
        metadata.create_all(engine)
        needs_seed = True
    else:
        with engine.connect() as conn:
            counts = {
                t: conn.execute(text(f"SELECT COUNT(*) FROM {t}")).scalar_one()
                for t in core_tables
            }
        needs_seed = any(count == 0 for count in counts.values())
        if needs_seed:
            metadata.drop_all(engine)
            metadata.create_all(engine)

    seeded_now = False
    if needs_seed:
        seed_data = _generate_seed_data()
        with engine.begin() as conn:
            for table_name in core_tables:
                table_obj = metadata.tables[table_name]
                conn.execute(table_obj.insert(), seed_data[table_name])
        seeded_now = True

    with engine.connect() as conn:
        row_counts = {
            t: int(conn.execute(text(f"SELECT COUNT(*) FROM {t}")).scalar_one())
            for t in core_tables
        }

    return {
        "database_url": resolved_url,
        "dialect": engine.dialect.name,
        "seeded_now": seeded_now,
        "row_counts": row_counts,
    }


def _strip_sql_comments_and_literals(sql: str) -> str:
    """Replace SQL string literals and comments with spaces for safe keyword scanning."""
    pattern = re.compile(
        r"""
        --[^\r\n]*                  | # single-line comment
        /\*[\s\S]*?\*/              | # block comment
        '(?:''|\\'|[^'])*'          | # single-quoted string
        "(?:""|\\"|[^"])*"            # double-quoted identifier/string
        """,
        re.VERBOSE,
    )
    return pattern.sub(" ", sql)


def validate_read_only_sql(sql: str) -> str:
    """Validate that SQL is a single read-only SELECT/WITH query.

    Blocks DROP, DELETE, UPDATE, INSERT, ALTER, TRUNCATE, CREATE, PRAGMA,
    multi-statement queries, and other mutating or administrative commands.
    """
    if not sql or not sql.strip():
        raise UnsafeSQLError("SQL query cannot be empty.")

    cleaned = sql.strip()
    # Allow a single trailing semicolon, reject multiple statements.
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()
    if not cleaned:
        raise UnsafeSQLError("SQL query cannot be empty.")

    stripped_no_comments_literals = _strip_sql_comments_and_literals(cleaned)

    if ";" in stripped_no_comments_literals:
        raise UnsafeSQLError(
            "Multiple SQL statements are not allowed. Submit a single read-only SELECT query."
        )

    tokens = re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", stripped_no_comments_literals.upper())
    if not tokens:
        raise UnsafeSQLError("SQL query must start with SELECT or WITH.")

    if tokens[0] not in ALLOWED_START_KEYWORDS:
        raise UnsafeSQLError(
            f"Only read-only SELECT or WITH queries are permitted (found '{tokens[0]}')."
        )

    blocked_found = [tok for tok in tokens if tok in FORBIDDEN_SQL_KEYWORDS]
    if blocked_found:
        unique_blocked = ", ".join(dict.fromkeys(blocked_found))
        raise UnsafeSQLError(
            f"Blocked unsafe SQL operation(s): {unique_blocked}. Only read-only queries are permitted."
        )

    return cleaned


def execute_read_only_query(
    sql: str,
    database_url: str | None = None,
    max_rows: int | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Execute a validated read-only SQL query and return a DataFrame plus metadata."""
    validated_sql = validate_read_only_sql(sql)
    row_limit = max_rows or int(os.getenv("MAX_QUERY_ROWS", "500"))

    resolved_url = get_database_url(database_url)
    if resolved_url == DEFAULT_DATABASE_URL and not DEFAULT_DB_PATH.exists():
        init_database(resolved_url)

    engine = get_engine(resolved_url)
    start_time = time.perf_counter()

    try:
        with engine.connect() as conn:
            if engine.dialect.name == "sqlite":
                conn.exec_driver_sql("PRAGMA query_only = ON")
            elif engine.dialect.name.startswith("postgresql"):
                conn.exec_driver_sql("SET TRANSACTION READ ONLY")

            result = conn.execute(text(validated_sql))
            columns = list(result.keys())
            rows = result.fetchmany(row_limit + 1)
            truncated = len(rows) > row_limit
            if truncated:
                rows = rows[:row_limit]
            df = pd.DataFrame(rows, columns=columns)
            conn.rollback()
    except UnsafeSQLError:
        raise
    except SQLAlchemyError as exc:
        raise RuntimeError(f"SQL execution error: {exc}") from exc

    elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
    metadata = {
        "row_count": len(df),
        "column_count": len(df.columns),
        "columns": list(df.columns),
        "truncated": truncated,
        "max_rows": row_limit,
        "execution_time_ms": elapsed_ms,
        "executed_sql": validated_sql,
        "dialect": engine.dialect.name,
    }
    return df, metadata


def get_schema_info(
    database_url: str | None = None,
    include_samples: bool = True,
    sample_rows: int = 3,
) -> dict[str, Any]:
    """Inspect database tables, columns, foreign keys, row counts, and sample rows."""
    resolved_url = get_database_url(database_url)
    if resolved_url == DEFAULT_DATABASE_URL and not DEFAULT_DB_PATH.exists():
        init_database(resolved_url)

    engine = get_engine(resolved_url)
    inspector = inspect(engine)
    tables_info: dict[str, Any] = {}

    for table_name in inspector.get_table_names():
        columns = []
        pk_constraint = inspector.get_pk_constraint(table_name) or {}
        pk_cols = set(pk_constraint.get("constrained_columns") or [])

        for col in inspector.get_columns(table_name):
            columns.append(
                {
                    "name": col["name"],
                    "type": str(col["type"]),
                    "nullable": bool(col.get("nullable", True)),
                    "primary_key": col["name"] in pk_cols,
                }
            )

        fks = []
        for fk in inspector.get_foreign_keys(table_name):
            fks.append(
                {
                    "constrained_columns": fk.get("constrained_columns", []),
                    "referred_table": fk.get("referred_table"),
                    "referred_columns": fk.get("referred_columns", []),
                }
            )

        with engine.connect() as conn:
            row_count = int(conn.execute(text(f'SELECT COUNT(*) FROM "{table_name}"')).scalar_one())

        samples: list[dict[str, Any]] = []
        if include_samples and row_count > 0:
            df_sample, _ = execute_read_only_query(
                f'SELECT * FROM "{table_name}" LIMIT {int(sample_rows)}',
                database_url=resolved_url,
                max_rows=sample_rows,
            )
            samples = df_sample.to_dict(orient="records")

        tables_info[table_name] = {
            "description": TABLE_DESCRIPTIONS.get(table_name, ""),
            "row_count": row_count,
            "columns": columns,
            "foreign_keys": fks,
            "sample_rows": samples,
        }

    return {
        "database_url": resolved_url,
        "dialect": engine.dialect.name,
        "tables": tables_info,
        "glossary": BUSINESS_GLOSSARY,
    }


def format_schema_prompt(
    schema_info: dict[str, Any],
    selected_tables: list[str] | None = None,
) -> str:
    """Format inspected schema info into a concise prompt block for LLM agents."""
    tables = schema_info.get("tables", {})
    table_names = (
        [t for t in selected_tables if t in tables]
        if selected_tables
        else list(tables.keys())
    )
    if not table_names:
        table_names = list(tables.keys())

    lines: list[str] = [f"Database Dialect: {schema_info.get('dialect', 'sqlite')}"]
    lines.append("\nTables:")
    for tname in table_names:
        meta = tables[tname]
        lines.append(f"\n- {tname} ({meta['row_count']} rows): {meta.get('description', '')}")
        col_strs = []
        for c in meta["columns"]:
            pk_tag = " [PK]" if c["primary_key"] else ""
            col_strs.append(f"  - {c['name']} ({c['type']}{pk_tag})")
        lines.extend(col_strs)
        for fk in meta.get("foreign_keys", []):
            lines.append(
                f"  - FK: {', '.join(fk['constrained_columns'])} -> "
                f"{fk['referred_table']}({', '.join(fk['referred_columns'])})"
            )
        if meta.get("sample_rows"):
            lines.append(f"  - Sample row: {meta['sample_rows'][0]}")

    glossary = schema_info.get("glossary", {})
    if glossary:
        lines.append("\nBusiness Metrics & Conventions:")
        for term, definition in glossary.items():
            lines.append(f"- {term}: {definition}")

    return "\n".join(lines)


if __name__ == "__main__":
    summary = init_database()
    print(f"Database ready ({summary['dialect']}): {summary['database_url']}")
    print("Row counts:", summary["row_counts"])
