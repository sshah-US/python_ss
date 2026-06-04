import os
import json
import numpy as np
import pandas as pd
from sqlalchemy import create_engine


# ====================================================
# EXTRACT
# ====================================================

def extract_data(file_path):

    with open(file_path, "r") as f:
        data = json.load(f)

    # Flatten metadata columns
    df = pd.json_normalize(data)

    print(f"Loaded {len(df)} records")

    return df


# ====================================================
# TRANSFORM
# ====================================================

def transform_data(df):

    print("Starting transformations...")

    # ==========================================
    # DATE CONVERSIONS
    # ==========================================

    df["order_date"] = pd.to_datetime(
        df["order_date"],
        errors="coerce"
    )

    df["ship_date"] = pd.to_datetime(
        df["ship_date"],
        format="%m/%d/%Y",
        errors="coerce"
    )

    df["last_updated"] = pd.to_datetime(
        df["last_updated"],
        errors="coerce"
    )

    # ==========================================
    # CURRENCY CONVERSIONS
    # ==========================================

    currency_cols = [
        "unit_price",
        "shipping_cost"
    ]

    for col in currency_cols:
        df[col] = (
            df[col]
            .astype(str)
            .str.replace("$", "", regex=False)
            .astype(float)
        )

    # ==========================================
    # DISCOUNT CONVERSION
    # ==========================================

    df["discount_pct"] = (
        df["discount_pct"]
        .astype(str)
        .str.replace("%", "", regex=False)
        .astype(float)
    )

    # ==========================================
    # MISSING VALUES
    # ==========================================

    median_rating = df["customer_rating"].median()

    df["customer_rating"] = (
        df["customer_rating"]
        .fillna(median_rating)
    )

    df["metadata.campaign"] = (
        df["metadata.campaign"]
        .fillna("No Campaign")
    )

    # ==========================================
    # BUSINESS METRICS
    # ==========================================

    # Delivery Days

    df["delivery_days"] = (
        df["ship_date"] - df["order_date"]
    ).dt.days

    # Revenue

    df["revenue"] = (
        df["quantity"]
        * df["unit_price"]
        * (1 - df["discount_pct"] / 100)
    )

    # Estimated Profit

    df["estimated_profit"] = (
        df["revenue"]
        - df["shipping_cost"]
        - df["metadata.tax_amount"]
    )

    # ==========================================
    # AGE GROUP
    # ==========================================

    df["age_group"] = pd.cut(
        df["customer_age"],
        bins=[0, 18, 30, 45, 60, 100],
        labels=[
            "Teen",
            "Young Adult",
            "Adult",
            "Middle Age",
            "Senior"
        ]
    )

    # ==========================================
    # HIGH VALUE ORDER FLAG
    # ==========================================

    df["high_value_order"] = np.where(
        df["revenue"] > 1000,
        "Yes",
        "No"
    )

    # ==========================================
    # DATE DIMENSIONS
    # ==========================================

    df["order_year"] = df["order_date"].dt.year

    df["order_month"] = (
        df["order_date"]
        .dt.month_name()
    )

    df["quarter"] = (
        df["order_date"]
        .dt.to_period("Q")
        .astype(str)
    )

    # ==========================================
    # RATING CATEGORY
    # ==========================================

    df["rating_category"] = pd.cut(
        df["customer_rating"],
        bins=[0, 2, 3, 4, 5],
        labels=[
            "Poor",
            "Average",
            "Good",
            "Excellent"
        ],
        include_lowest=True
    )

    print("Transformations completed")

    return df


# ====================================================
# LOAD
# ====================================================

def load_data(df):

    print("Loading data...")

    os.makedirs("output", exist_ok=True)

    # ==========================================
    # CLEANED DATASET
    # ==========================================

    df.to_csv(
        "output/sales_cleaned.csv",
        index=False
    )

    # ==========================================
    # FACT TABLE
    # ==========================================

    fact_sales = df[
        [
            "order_id",
            "customer_id",
            "product_name",
            "quantity",
            "revenue",
            "discount_pct",
            "shipping_cost",
            "metadata.tax_amount",
            "estimated_profit",
            "order_status"
        ]
    ]

    fact_sales.to_csv(
        "output/fact_sales.csv",
        index=False
    )

    # ==========================================
    # CUSTOMER DIMENSION
    # ==========================================

    dim_customer = (
        df[
            [
                "customer_id",
                "customer_name",
                "email",
                "customer_state",
                "customer_age",
                "age_group",
                "customer_rating",
                "rating_category"
            ]
        ]
        .drop_duplicates()
    )

    dim_customer.to_csv(
        "output/dim_customer.csv",
        index=False
    )

    # ==========================================
    # PRODUCT DIMENSION
    # ==========================================

    dim_product = (
        df[
            [
                "product_name",
                "product_category"
            ]
        ]
        .drop_duplicates()
    )

    dim_product.to_csv(
        "output/dim_product.csv",
        index=False
    )

    # ==========================================
    # DATE DIMENSION
    # ==========================================

    dim_date = (
        df[
            [
                "order_date",
                "order_month",
                "order_year",
                "quarter"
            ]
        ]
        .drop_duplicates()
    )

    dim_date.to_csv(
        "output/dim_date.csv",
        index=False
    )

    # ==========================================
    # POSTGRESQL LOAD
    # ==========================================

    # db credentials
    db_user = "postgres"
    db_password = "root"
    db_host = "localhost"
    db_port = "5432"
    db_name = "json_ETL"

    # Database Connection
    DATABASE_URL = (
        f"postgresql+psycopg2://{db_user}:{db_password}"
        f"@{db_host}:{db_port}/{db_name}"
    )

    engine = create_engine(DATABASE_URL)

    fact_sales.to_sql(
        "fact_sales",
        engine,
        if_exists="replace",
        index=False
    )

    dim_customer.to_sql(
        "dim_customer",
        engine,
        if_exists="replace",
        index=False
    )

    dim_product.to_sql(
        "dim_product",
        engine,
        if_exists="replace",
        index=False
    )

    dim_date.to_sql(
        "dim_date",
        engine,
        if_exists="replace",
        index=False
    )

    print("CSV files created")
    print("PostgreSQL tables loaded successfully")


# ====================================================
# MAIN
# ====================================================

def main():

    df = extract_data("sales_data.json")

    df = transform_data(df)

    load_data(df)

    print("ETL Pipeline Completed Successfully")


if __name__ == "__main__":
    main()