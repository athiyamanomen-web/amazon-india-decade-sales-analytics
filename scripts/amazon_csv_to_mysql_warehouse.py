from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import mysql.connector
from mysql.connector import Error

# =========================================================
# AMAZON CSV -> MYSQL WAREHOUSE PIPELINE
# ---------------------------------------------------------
# 1. Create database
# 2. Create staging table from combined CSV
# 3. Load CSV into staging table in chunks
# 4. Build dim_customers, dim_products, dim_date
# 5. Build fact_transactions
# 6. Create indexes for faster analysis / Power BI
# =========================================================

# -----------------------------
# CONFIG
# -----------------------------
HOST = "localhost"
USER = "root"
PASSWORD = ""  # put your MySQL password if any
DATABASE = "amazon_analytics"

CSV_PATH = Path(r"E:\Amazon_Sales_Analytics\data\processed\amazon_all_years_combined.csv")
STAGING_TABLE = "stg_amazon_combined"

READ_CHUNK_SIZE = 2000
INSERT_BATCH_SIZE = 500


# -----------------------------
# HELPERS
# -----------------------------

def get_connection(database: Optional[str] = None):
    return mysql.connector.connect(
        host=HOST,
        user=USER,
        password=PASSWORD,
        database=database,
        connection_timeout=600,
        autocommit=False,
    )



def run_queries(cursor, queries: Sequence[str]) -> None:
    for query in queries:
        cursor.execute(query)



def map_dtype_to_mysql(dtype) -> str:
    dtype_str = str(dtype)
    if "int64" in dtype_str:
        return "BIGINT"
    if "float64" in dtype_str:
        return "DOUBLE"
    if "bool" in dtype_str:
        return "BOOLEAN"
    return "TEXT"



def normalize_chunk_for_mysql(chunk: pd.DataFrame) -> List[Tuple[object, ...]]:
    chunk = chunk.replace({np.nan: None})
    chunk = chunk.replace("nan", None)
    chunk = chunk.astype(object)
    return [tuple(None if pd.isna(x) else x for x in row) for row in chunk.to_numpy()]


# -----------------------------
# DATABASE + STAGING
# -----------------------------

def create_database() -> None:
    conn = get_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(f"CREATE DATABASE IF NOT EXISTS {DATABASE}")
        conn.commit()
        print(f"Database '{DATABASE}' is ready.")
    finally:
        cursor.close()
        conn.close()



def build_staging_schema_from_csv(csv_path: Path) -> tuple[pd.DataFrame, str]:
    sample_df = pd.read_csv(csv_path, nrows=1000, low_memory=False)
    print("Sample loaded for schema creation.")

    sql_columns = []
    for col, dtype in zip(sample_df.columns, sample_df.dtypes):
        sql_type = map_dtype_to_mysql(dtype)
        sql_columns.append(f"`{col}` {sql_type}")

    create_table_query = f"""
    CREATE TABLE IF NOT EXISTS {STAGING_TABLE} (
        {', '.join(sql_columns)}
    );
    """
    return sample_df, create_table_query



def recreate_staging_table(create_table_query: str) -> None:
    conn = get_connection(DATABASE)
    cursor = conn.cursor()
    try:
        cursor.execute(f"DROP TABLE IF EXISTS {STAGING_TABLE}")
        cursor.execute(create_table_query)
        conn.commit()
        print(f"Table '{STAGING_TABLE}' created successfully.")
    finally:
        cursor.close()
        conn.close()



def load_csv_into_staging(csv_path: Path, columns: Sequence[str]) -> None:
    columns_str = ", ".join([f"`{col}`" for col in columns])
    placeholders = ", ".join(["%s"] * len(columns))
    insert_query = f"INSERT INTO {STAGING_TABLE} ({columns_str}) VALUES ({placeholders})"

    total_inserted = 0
    conn = get_connection(DATABASE)
    cursor = conn.cursor()

    try:
        for chunk_no, chunk in enumerate(
            pd.read_csv(csv_path, chunksize=READ_CHUNK_SIZE, low_memory=False),
            start=1,
        ):
            rows = normalize_chunk_for_mysql(chunk)

            for start in range(0, len(rows), INSERT_BATCH_SIZE):
                batch = rows[start:start + INSERT_BATCH_SIZE]
                try:
                    cursor.executemany(insert_query, batch)
                    conn.commit()
                    total_inserted += len(batch)
                except Error:
                    try:
                        cursor.close()
                        conn.close()
                    except Exception:
                        pass

                    conn = get_connection(DATABASE)
                    cursor = conn.cursor()
                    cursor.executemany(insert_query, batch)
                    conn.commit()
                    total_inserted += len(batch)

            print(f"Chunk {chunk_no} completed | Total inserted: {total_inserted}")

        cursor.execute(f"SELECT COUNT(*) FROM {STAGING_TABLE}")
        row_count = cursor.fetchone()[0]
        print("All data inserted successfully.")
        print(f"Row count in {STAGING_TABLE}: {row_count}")
    finally:
        cursor.close()
        conn.close()
        print("MySQL connection closed after staging load.")


# -----------------------------
# DIMENSIONS + FACT
# -----------------------------

def build_dim_customers(cursor) -> None:
    queries = [
        "DROP TABLE IF EXISTS dim_customers",
        """
        CREATE TABLE dim_customers AS
        SELECT
            customer_id,
            MAX(customer_city) AS customer_city,
            MAX(customer_state) AS customer_state,
            MAX(customer_tier) AS customer_tier,
            MAX(customer_spending_tier) AS customer_spending_tier,
            MAX(customer_age_group) AS customer_age_group,
            MAX(city_cleaned) AS city_cleaned
        FROM stg_amazon_combined
        GROUP BY customer_id
        """,
        """
        ALTER TABLE dim_customers
        MODIFY customer_id TEXT NOT NULL
        """,
    ]
    run_queries(cursor, queries)
    print("dim_customers created.")



def build_dim_products(cursor) -> None:
    queries = [
        "DROP TABLE IF EXISTS dim_products",
        """
        CREATE TABLE dim_products AS
        SELECT
            product_id,
            MAX(product_name) AS product_name,
            MAX(category) AS category,
            MAX(subcategory) AS subcategory,
            MAX(brand) AS brand,
            MAX(product_weight_kg) AS product_weight_kg,
            MAX(product_rating) AS product_rating,
            MAX(price_cleaned_final) AS price_cleaned_final,
            MAX(category_standardized) AS category_standardized
        FROM stg_amazon_combined
        GROUP BY product_id
        """,
        """
        ALTER TABLE dim_products
        MODIFY product_id TEXT NOT NULL
        """,
    ]
    run_queries(cursor, queries)
    print("dim_products created.")



def build_dim_date(cursor) -> None:
    queries = [
        "DROP TABLE IF EXISTS dim_date",
        """
        CREATE TABLE dim_date AS
        SELECT
            clean_order_date AS full_date,
            MIN(order_day) AS order_day,
            MIN(order_month) AS order_month,
            MIN(order_year) AS order_year,
            MIN(order_quarter) AS order_quarter,
            MIN(order_weekday) AS order_weekday
        FROM stg_amazon_combined
        WHERE clean_order_date IS NOT NULL
        GROUP BY clean_order_date
        """,
        """
        ALTER TABLE dim_date
        ADD COLUMN date_key INT AUTO_INCREMENT PRIMARY KEY FIRST
        """,
    ]
    run_queries(cursor, queries)
    print("dim_date created.")



def build_fact_transactions(cursor) -> None:
    queries = [
        "DROP TABLE IF EXISTS fact_transactions",
        """
        CREATE TABLE fact_transactions AS
        SELECT
            s.transaction_id,
            s.customer_id,
            s.product_id,
            d.date_key,
            s.quantity,
            s.discount_percent,
            s.discounted_price_inr,
            s.subtotal_inr,
            s.delivery_charges,
            s.final_amount_inr,
            s.delivery_days_cleaned,
            s.delivery_type,
            s.payment_method_cleaned,
            s.payment_category,
            s.is_prime_member_cleaned,
            s.is_prime_eligible_cleaned,
            s.is_festival_sale_cleaned,
            s.festival_name,
            s.rating_cleaned,
            s.return_status_cleaned,
            s.source_year
        FROM stg_amazon_combined s
        LEFT JOIN dim_date d
            ON s.clean_order_date = d.full_date
        """,
    ]
    run_queries(cursor, queries)
    print("fact_transactions created.")



def validate_core_tables(cursor) -> None:
    print("\n================ VALIDATION ================")

    cursor.execute(
        """
        SELECT COUNT(*)
        FROM (
            SELECT full_date
            FROM dim_date
            GROUP BY full_date
            HAVING COUNT(*) > 1
        ) x
        """
    )
    dup_count = cursor.fetchone()[0]
    print("Duplicate full_date rows in dim_date:", dup_count)

    for table_name in [STAGING_TABLE, "dim_customers", "dim_products", "dim_date", "fact_transactions"]:
        cursor.execute(f"SELECT COUNT(*) FROM {table_name}")
        count = cursor.fetchone()[0]
        print(f"{table_name}: {count:,} rows")


# -----------------------------
# INDEXES
# -----------------------------

def create_indexes(cursor) -> None:
    index_queries = [
        # staging
        "CREATE INDEX idx_stg_order_date ON stg_amazon_combined(clean_order_date(20))",
        "CREATE INDEX idx_stg_order_year ON stg_amazon_combined(order_year)",
        "CREATE INDEX idx_stg_order_month ON stg_amazon_combined(order_month)",
        "CREATE INDEX idx_stg_customer_id ON stg_amazon_combined(customer_id(50))",
        "CREATE INDEX idx_stg_product_id ON stg_amazon_combined(product_id(50))",
        "CREATE INDEX idx_stg_category ON stg_amazon_combined(category(100))",
        "CREATE INDEX idx_stg_subcategory ON stg_amazon_combined(subcategory(100))",
        "CREATE INDEX idx_stg_brand ON stg_amazon_combined(brand(100))",
        "CREATE INDEX idx_stg_city ON stg_amazon_combined(city_cleaned(100))",
        "CREATE INDEX idx_stg_state ON stg_amazon_combined(customer_state(100))",
        "CREATE INDEX idx_stg_age_group ON stg_amazon_combined(customer_age_group(50))",
        "CREATE INDEX idx_stg_payment_category ON stg_amazon_combined(payment_category(50))",
        "CREATE INDEX idx_stg_festival_flag ON stg_amazon_combined(is_festival_sale_cleaned)",
        "CREATE INDEX idx_stg_return_status ON stg_amazon_combined(return_status_cleaned(50))",
        # dim_customers
        "CREATE INDEX idx_dim_customers_city ON dim_customers(city_cleaned(100))",
        "CREATE INDEX idx_dim_customers_state ON dim_customers(customer_state(100))",
        "CREATE INDEX idx_dim_customers_age_group ON dim_customers(customer_age_group(50))",
        "CREATE INDEX idx_dim_customers_tier ON dim_customers(customer_tier(50))",
        # dim_products
        "CREATE INDEX idx_dim_products_category ON dim_products(category(100))",
        "CREATE INDEX idx_dim_products_subcategory ON dim_products(subcategory(100))",
        "CREATE INDEX idx_dim_products_brand ON dim_products(brand(100))",
        "CREATE INDEX idx_dim_products_category_std ON dim_products(category_standardized(100))",
        # dim_date
        "CREATE INDEX idx_dim_date_full_date ON dim_date(full_date(20))",
        "CREATE INDEX idx_dim_date_year ON dim_date(order_year)",
        "CREATE INDEX idx_dim_date_month ON dim_date(order_month)",
        "CREATE INDEX idx_dim_date_quarter ON dim_date(order_quarter)",
        # fact_transactions
        "CREATE INDEX idx_fact_customer_id ON fact_transactions(customer_id(50))",
        "CREATE INDEX idx_fact_product_id ON fact_transactions(product_id(50))",
        "CREATE INDEX idx_fact_date_key ON fact_transactions(date_key)",
        "CREATE INDEX idx_fact_payment_category ON fact_transactions(payment_category(50))",
        "CREATE INDEX idx_fact_festival_flag ON fact_transactions(is_festival_sale_cleaned)",
        "CREATE INDEX idx_fact_return_status ON fact_transactions(return_status_cleaned(50))",
    ]

    print("\n================ INDEX CREATION ================")
    for query in index_queries:
        try:
            cursor.execute(query)
            print("Created:", query)
        except Error as e:
            print("Skipped / Error:", query)
            print("Reason:", e)


# -----------------------------
# MAIN PIPELINE
# -----------------------------

def build_warehouse() -> None:
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"CSV not found: {CSV_PATH}")

    create_database()
    sample_df, create_table_query = build_staging_schema_from_csv(CSV_PATH)
    recreate_staging_table(create_table_query)
    load_csv_into_staging(CSV_PATH, list(sample_df.columns))

    conn = get_connection(DATABASE)
    cursor = conn.cursor()
    try:
        print("\nConnected to MySQL for warehouse build.")
        build_dim_customers(cursor)
        build_dim_products(cursor)
        build_dim_date(cursor)
        build_fact_transactions(cursor)
        conn.commit()

        validate_core_tables(cursor)
        create_indexes(cursor)
        conn.commit()

        print("\nWarehouse build completed successfully.")
    finally:
        cursor.close()
        conn.close()
        print("MySQL connection closed.")


if __name__ == "__main__":
    build_warehouse()
