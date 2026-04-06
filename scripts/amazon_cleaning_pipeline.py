from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd


# =========================================================
# AMAZON INDIA DATA CLEANING PIPELINE (2015-2025)
# ---------------------------------------------------------
# This script consolidates the user's earlier Date_format.py
# and Data_Cleaning.py notebook-style logic into one reusable
# production-style pipeline.
#
# Questions covered:
# 1.  Date standardization
# 2.  Original price cleaning
# 3.  Customer rating cleaning
# 4.  City standardization
# 5.  Boolean normalization
# 6.  Category standardization
# 7.  Delivery days cleaning
# 8.  Duplicate handling
# 9.  Price outlier correction
# 10. Payment method standardization
# =========================================================

RAW_PATTERN = "amazon_india_*.csv"
IGNORE_FILENAMES = {"amazon_india_products_catalog.csv", "amazon_india_2022 (1).csv"}
YEAR_REGEX = re.compile(r"amazon_india_(\d{4})\.csv$")


# -----------------------------
# Global mappings
# -----------------------------
CATEGORY_MAP = {
    "electronics": "Electronics",
    "electronic": "Electronics",
    "electronicss": "Electronics",
    "electronics and accessories": "Electronics",
}

BOOLEAN_MAP = {
    "true": True,
    "false": False,
    "yes": True,
    "no": False,
    "y": True,
    "n": False,
    "1": True,
    "0": False,
    "t": True,
    "f": False,
}

PAYMENT_METHOD_MAP = {
    "cod": "Cash on Delivery",
    "cash on delivery": "Cash on Delivery",
    "c o d": "Cash on Delivery",
    "credit card": "Credit Card",
    "creditcard": "Credit Card",
    "cc": "Credit Card",
    "debit card": "Debit Card",
    "debitcard": "Debit Card",
    "dc": "Debit Card",
    "net banking": "Net Banking",
    "netbanking": "Net Banking",
    "upi": "UPI",
    "wallet": "Wallet",
    "bnpl": "BNPL",
    "buy now pay later": "BNPL",
}

PAYMENT_CATEGORY_MAP = {
    "Cash on Delivery": "Offline",
    "Credit Card": "Card",
    "Debit Card": "Card",
    "Net Banking": "Bank Transfer",
    "UPI": "Digital",
    "Wallet": "Digital",
    "BNPL": "Credit/Deferred",
}

CITY_CANONICAL_MAP = {
    # Delhi
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "delhi ncr": "Delhi",
    "delhi/ncr": "Delhi",
    # Mumbai
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "mumba": "Mumbai",
    # Bengaluru
    "bangalore": "Bengaluru",
    "bengaluru": "Bengaluru",
    "banglore": "Bengaluru",
    "bengalore": "Bengaluru",
    # Chennai
    "chennai": "Chennai",
    "madras": "Chennai",
    "chenai": "Chennai",
    # Kolkata
    "kolkata": "Kolkata",
    "calcutta": "Kolkata",
    # Common other cities from the dataset
    "ahmedabad": "Ahmedabad",
    "allahabad": "Allahabad",
    "bhopal": "Bhopal",
    "bhubaneswar": "Bhubaneswar",
    "chandigarh": "Chandigarh",
    "coimbatore": "Coimbatore",
    "faridabad": "Faridabad",
    "ghaziabad": "Ghaziabad",
    "gurgaon": "Gurugram",
    "gurugram": "Gurugram",
    "guwahati": "Guwahati",
    "hyderabad": "Hyderabad",
    "indore": "Indore",
    "jaipur": "Jaipur",
    "kanpur": "Kanpur",
    "kochi": "Kochi",
    "lucknow": "Lucknow",
    "ludhiana": "Ludhiana",
    "madurai": "Madurai",
    "meerut": "Meerut",
    "mangalore": "Mangaluru",
    "mangaluru": "Mangaluru",
    "mumbai suburban": "Mumbai",
    "nagpur": "Nagpur",
    "nashik": "Nashik",
    "noida": "Noida",
    "patna": "Patna",
    "pune": "Pune",
    "rajkot": "Rajkot",
    "ranchi": "Ranchi",
    "surat": "Surat",
    "thane": "Thane",
    "tiruchirappalli": "Tiruchirappalli",
    "trichy": "Tiruchirappalli",
    "trivandrum": "Thiruvananthapuram",
    "thiruvananthapuram": "Thiruvananthapuram",
    "vadodara": "Vadodara",
    "varanasi": "Varanasi",
    "vijayawada": "Vijayawada",
    "visakhapatnam": "Visakhapatnam",
}

RETURN_STATUS_MAP = {
    "delivered": "Delivered",
    "returned": "Returned",
    "cancelled": "Cancelled",
    "canceled": "Cancelled",
}


# -----------------------------
# Utilities
# -----------------------------
def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def extract_year_from_filename(path: Path) -> int:
    match = YEAR_REGEX.search(path.name)
    if not match:
        raise ValueError(f"Could not extract year from filename: {path.name}")
    return int(match.group(1))


def normalize_string_series(series: pd.Series) -> pd.Series:
    return (
        series.astype("string")
        .str.strip()
        .str.lower()
        .replace({"": pd.NA, "nan": pd.NA, "none": pd.NA, "null": pd.NA})
    )


# -----------------------------
# Step 1: Date cleaning
# -----------------------------
def _custom_reconstruct_dates(df: pd.DataFrame, year_hint: int) -> pd.Series:
    raw = df["order_date"].astype("string")
    parts = raw.str.split(r"[/-]", expand=True).reindex(columns=[0, 1, 2])

    p1 = pd.to_numeric(parts[0], errors="coerce")
    p2 = pd.to_numeric(parts[1], errors="coerce")
    p3 = pd.to_numeric(parts[2], errors="coerce")

    order_month = pd.to_numeric(df.get("order_month"), errors="coerce")
    order_year = pd.to_numeric(df.get("order_year"), errors="coerce")
    year_hint_2 = year_hint % 100

    year = pd.Series(np.nan, index=df.index, dtype="float")
    month = pd.Series(np.nan, index=df.index, dtype="float")
    day = pd.Series(np.nan, index=df.index, dtype="float")

    # 4-digit year anywhere
    for candidate in (p1, p2, p3):
        mask = candidate.between(1900, 2100, inclusive="both") & year.isna()
        year.loc[mask] = candidate.loc[mask]

    # 2-digit year when it matches order_year or filename year
    year_sources = [
        (p1, p2, p3),
        (p2, p1, p3),
        (p3, p1, p2),
    ]
    for y_part, m_part, d_part in year_sources:
        order_year_2 = order_year % 100
        mask_two_digit = (
            year.isna()
            & y_part.notna()
            & y_part.between(0, 99, inclusive="both")
            & (
                (order_year_2.notna() & (y_part == order_year_2))
                | (y_part == year_hint_2)
            )
        )
        year.loc[mask_two_digit] = np.where(
            y_part.loc[mask_two_digit] <= 30,
            2000 + y_part.loc[mask_two_digit],
            1900 + y_part.loc[mask_two_digit],
        )

    # Determine month using order_month when available
    month_candidates = [p1, p2, p3]
    for candidate in month_candidates:
        mask = month.isna() & order_month.notna() & (candidate == order_month)
        month.loc[mask] = candidate.loc[mask]

    # Fallback month from any valid 1..12 value not already used as year
    for candidate in month_candidates:
        mask = month.isna() & candidate.between(1, 12, inclusive="both")
        month.loc[mask] = candidate.loc[mask]

    # Day = leftover 1..31 value not chosen as year/month where possible
    for idx in df.index:
        values = [p1.loc[idx], p2.loc[idx], p3.loc[idx]]
        valid_vals = [v for v in values if pd.notna(v)]
        if not valid_vals:
            continue
        if pd.notna(month.loc[idx]) and pd.notna(year.loc[idx]):
            leftovers = [v for v in valid_vals if v != month.loc[idx] and v != (year.loc[idx] % 100) and v != year.loc[idx]]
        elif pd.notna(month.loc[idx]):
            leftovers = [v for v in valid_vals if v != month.loc[idx]]
        else:
            leftovers = valid_vals
        day_candidates = [v for v in leftovers if 1 <= v <= 31]
        if day_candidates:
            day.loc[idx] = day_candidates[0]

    out = pd.to_datetime(
        pd.DataFrame({
            "year": year,
            "month": month,
            "day": day,
        }),
        errors="coerce",
    )
    return out



def clean_dates(df: pd.DataFrame, year_hint: int) -> Tuple[pd.DataFrame, Dict[str, int]]:
    df = df.copy()
    raw = df["order_date"].astype("string").str.strip()

    parsed = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")

    # direct 4-format pass discovered in the raw files
    formats = ["%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%m/%d/%Y"]
    parse_counts: Dict[str, int] = {}
    for fmt in formats:
        mask = parsed.isna()
        parsed_try = pd.to_datetime(raw.where(mask), format=fmt, errors="coerce")
        parsed = parsed.fillna(parsed_try)
        parse_counts[fmt] = int(parsed_try.notna().sum())

    invalid_before_custom = int(parsed.isna().sum())
    if invalid_before_custom:
        custom_fixed = _custom_reconstruct_dates(df.loc[parsed.isna()].copy(), year_hint)
        parsed.loc[parsed.isna()] = custom_fixed

    df["clean_order_date"] = parsed.dt.strftime("%Y-%m-%d")
    dt = pd.to_datetime(df["clean_order_date"], errors="coerce")
    df["order_day"] = dt.dt.day
    df["order_weekday"] = dt.dt.day_name()

    summary = {
        "parsed_directly": int(sum(parse_counts.values())),
        "invalid_before_custom": invalid_before_custom,
        "invalid_after_custom": int(dt.isna().sum()),
    }
    summary.update({f"parsed_{fmt}": count for fmt, count in parse_counts.items()})
    return df, summary


# -----------------------------
# Step 2: Price cleaning
# -----------------------------
def clean_price_column(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    price = df["original_price_inr"].astype("string")
    price = price.replace(
        {
            "Price on Request": pd.NA,
            "price on request": pd.NA,
            "N/A": pd.NA,
            "NA": pd.NA,
            "": pd.NA,
            "nan": pd.NA,
        }
    )
    price = (
        price.str.replace("₹", "", regex=False)
        .str.replace("Rs", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    df["price_cleaned"] = pd.to_numeric(price, errors="coerce")
    return df


# -----------------------------
# Step 3: Rating cleaning
# -----------------------------
def clean_ratings(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    s = normalize_string_series(df["customer_rating"])
    rating = pd.Series(np.nan, index=df.index, dtype="float64")

    plain_mask = s.str.fullmatch(r"\d+(\.\d+)?", na=False)
    rating.loc[plain_mask] = pd.to_numeric(s[plain_mask], errors="coerce")

    star_extract = s.str.extract(r"(\d+(\.\d+)?)\s*stars?", expand=True)[0]
    star_mask = star_extract.notna()
    rating.loc[star_mask] = pd.to_numeric(star_extract[star_mask], errors="coerce")

    frac = s.str.extract(r"^\s*(\d+(\.\d+)?)\s*/\s*(\d+(\.\d+)?)\s*$", expand=True)
    num = pd.to_numeric(frac[0], errors="coerce")
    den = pd.to_numeric(frac[2], errors="coerce")
    frac_mask = num.notna() & den.notna() & (den > 0)
    rating.loc[frac_mask] = (num[frac_mask] / den[frac_mask]) * 5

    rating = rating.where(rating.isna() | ((rating >= 1.0) & (rating <= 5.0)), np.nan).round(1)
    df["rating_cleaned"] = rating
    return df


# -----------------------------
# Step 4: City cleaning
# -----------------------------
def clean_cities(df: pd.DataFrame, reference_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df = df.copy()
    city_norm = (
        df["customer_city"].astype("string")
        .str.strip()
        .str.lower()
        .str.replace(r"[^a-z\s/]", "", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .replace({"": pd.NA, "nan": pd.NA, "none": pd.NA, "null": pd.NA})
    )

    df["city_normalized"] = city_norm
    df["city_cleaned"] = city_norm.map(CITY_CANONICAL_MAP)
    df["city_cleaned"] = df["city_cleaned"].fillna(df["city_normalized"].str.title())

    current_unmapped = (
        df.loc[df["city_cleaned"].isna() & df["city_normalized"].notna(), ["city_normalized"]]
        .drop_duplicates()
        .sort_values("city_normalized")
        .reset_index(drop=True)
    )

    if not current_unmapped.empty:
        current_unmapped["final_city"] = ""
        current_unmapped["status"] = "review"
        ensure_dir(reference_dir)
        unmatched_path = reference_dir / "city_unmatched_all_years.csv"

        if unmatched_path.exists():
            old = pd.read_csv(unmatched_path)
            combined = (
                pd.concat([old, current_unmapped], ignore_index=True)
                .drop_duplicates(subset=["city_normalized"])
                .sort_values("city_normalized")
                .reset_index(drop=True)
            )
        else:
            combined = current_unmapped.copy()

        combined.to_csv(unmatched_path, index=False)

    return df, current_unmapped

# -----------------------------
# Step 5: Boolean cleaning
# -----------------------------
def clean_booleans(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ["is_prime_member", "is_prime_eligible", "is_festival_sale"]:
        normalized = normalize_string_series(df[col])
        df[f"{col}_cleaned"] = normalized.map(BOOLEAN_MAP)
    return df


# -----------------------------
# Step 6: Category cleaning
# -----------------------------
def clean_categories(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    cleaned = (
        df["category"].astype("string")
        .str.strip()
        .str.lower()
        .str.replace("&", "and", regex=False)
        .str.replace(r"\s+", " ", regex=True)
    )
    df["category_cleaned"] = cleaned
    df["category_standardized"] = cleaned.map(CATEGORY_MAP).fillna(cleaned.str.title())
    return df


# -----------------------------
# Step 7: Delivery days cleaning
# -----------------------------
def clean_delivery_days(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    col = "delivery_days"
    clean = normalize_string_series(df[col])
    clean = clean.str.replace("days", "", regex=False).str.strip()
    clean = clean.replace({"same day": "0", "express": "1-2"})

    numbers = clean.str.extract(r"(\d+)(?:\s*-\s*(\d+))?", expand=True)
    num1 = pd.to_numeric(numbers[0], errors="coerce")
    num2 = pd.to_numeric(numbers[1], errors="coerce")
    delivery_cleaned = np.where(num2.notna(), (num1 + num2) / 2, num1)

    df[f"{col}_cleaned"] = pd.to_numeric(delivery_cleaned, errors="coerce")
    df.loc[df[f"{col}_cleaned"] < 0, f"{col}_cleaned"] = np.nan
    df.loc[df[f"{col}_cleaned"] > 30, f"{col}_cleaned"] = np.nan
    return df


# -----------------------------
# Step 8: Duplicate handling
# -----------------------------
def handle_duplicates(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int], Dict[str, pd.DataFrame]]:
    df = df.copy()
    review_outputs: Dict[str, pd.DataFrame] = {}
    summary: Dict[str, int] = {}

    summary["rows_before"] = len(df)

    exact_dups = df[df.duplicated(keep=False)].copy()
    summary["exact_full_row_duplicates"] = len(exact_dups)
    if not exact_dups.empty:
        review_outputs["exact_duplicates"] = exact_dups
        df = df.drop_duplicates().copy()

    # Remove explicit synthetic duplicate marker first.
    txn_dup_mask = df["transaction_id"].astype("string").str.endswith("_DUP", na=False)
    explicit_txn_dups = df[txn_dup_mask].copy()
    summary["explicit__DUP_rows_removed"] = int(txn_dup_mask.sum())
    if not explicit_txn_dups.empty:
        review_outputs["explicit_dup_rows"] = explicit_txn_dups
        df = df.loc[~txn_dup_mask].copy()

    business_keys = ["customer_id", "product_id", "clean_order_date", "final_amount_inr"]
    business_dups = df[df.duplicated(subset=business_keys, keep=False)].copy()
    summary["business_key_duplicate_rows"] = len(business_dups)
    if not business_dups.empty:
        review_outputs["business_duplicates_review"] = business_dups
        # Keep first row within each exact business key group.
        df = df.drop_duplicates(subset=business_keys, keep="first").copy()

    summary["rows_after"] = len(df)
    summary["rows_removed_total"] = summary["rows_before"] - summary["rows_after"]
    return df, summary, review_outputs


# -----------------------------
# Step 9: Price outlier correction
# -----------------------------
def choose_corrected_price(row: pd.Series) -> Tuple[float, bool, str]:
    price = row["price_cleaned"]
    median_price = row["product_median_price"]
    discount = row["discount_percent"]
    qty = row["quantity"]
    delivery = row["delivery_charges"]
    actual_final = row["final_amount_inr"]

    if pd.isna(price):
        return price, False, "No Action"

    candidates = [price]
    if price > 0:
        candidates.extend([price / 10, price / 100])

    def score(candidate: float) -> float:
        expected_discounted = candidate * (1 - discount / 100)
        expected_subtotal = expected_discounted * qty
        expected_final = expected_subtotal + delivery
        final_diff_pct = abs(actual_final - expected_final) / abs(expected_final) * 100 if expected_final not in (0, np.nan) and pd.notna(expected_final) else np.inf
        ratio_penalty = abs(candidate / median_price - 1) if pd.notna(median_price) and median_price > 0 else 0
        return final_diff_pct + ratio_penalty

    best = min(candidates, key=score)
    corrected = not np.isclose(best, price, equal_nan=True)
    error_type = "Original Price Error" if corrected else "No Action"
    return best, corrected, error_type



def fix_price_outliers(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    numeric_cols = [
        "price_cleaned",
        "discount_percent",
        "quantity",
        "delivery_charges",
        "final_amount_inr",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["delivery_charges"] = df["delivery_charges"].fillna(0)

    product_median = df.groupby("product_id")["price_cleaned"].median()
    df["product_median_price"] = df["product_id"].map(product_median)
    df["price_ratio"] = df["price_cleaned"] / df["product_median_price"]

    df["expected_discounted_unit_price"] = df["price_cleaned"] * (1 - df["discount_percent"] / 100)
    df["expected_subtotal"] = df["expected_discounted_unit_price"] * df["quantity"]
    df["expected_final_amount"] = df["expected_subtotal"] + df["delivery_charges"]
    df["final_diff"] = df["final_amount_inr"] - df["expected_final_amount"]
    df["final_diff_pct"] = np.where(
        df["expected_final_amount"].abs() > 0,
        (df["final_diff"].abs() / df["expected_final_amount"].abs()) * 100,
        np.nan,
    )

    chosen = df.apply(choose_corrected_price, axis=1, result_type="expand")
    chosen.columns = ["price_cleaned_corrected", "price_was_corrected", "error_type"]
    df = pd.concat([df, chosen], axis=1)

    df["price_cleaned_final"] = np.where(df["price_was_corrected"], df["price_cleaned_corrected"], df["price_cleaned"])
    return df


# -----------------------------
# Step 10: Payment standardization
# -----------------------------
def clean_payment_methods(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    payment_col = "payment_method"
    normalized = (
        df[payment_col].astype("string")
        .str.strip()
        .str.lower()
        .str.replace(r"[\.\_\-\/]+", " ", regex=True)
        .str.replace(r"\s+", " ", regex=True)
    )
    df[f"{payment_col}_normalized"] = normalized
    df["payment_method_cleaned"] = normalized.map(PAYMENT_METHOD_MAP).fillna(normalized.str.title())
    df["payment_category"] = df["payment_method_cleaned"].map(PAYMENT_CATEGORY_MAP).fillna("Other")
    return df


# -----------------------------
# Final standardization helpers
# -----------------------------
def finalize_common_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "clean_order_date" in df.columns:
        df["clean_order_date"] = pd.to_datetime(df["clean_order_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    if "return_status" in df.columns:
        status_norm = normalize_string_series(df["return_status"])
        df["return_status_cleaned"] = status_norm.map(RETURN_STATUS_MAP).fillna(status_norm.str.title())
    return df


# -----------------------------
# Save helpers
# -----------------------------
def save_step(df: pd.DataFrame, output_dir: Path, year: int, step_no: int, label: str, enabled: bool) -> Optional[Path]:
    if not enabled:
        return None
    ensure_dir(output_dir)
    path = output_dir / f"amazon_{year}_step{step_no}_{label}.csv"
    df.to_csv(path, index=False)
    return path


# -----------------------------
# Per-file pipeline
# -----------------------------
def process_single_file(
    raw_file: Path,
    processed_root: Path,
    reference_dir: Path,
    save_intermediate: bool = True,
) -> Dict[str, object]:
    year = extract_year_from_filename(raw_file)
    output_dir = processed_root / str(year)
    ensure_dir(output_dir)

    df = pd.read_csv(raw_file, low_memory=False)
    summary: Dict[str, object] = {"file": raw_file.name, "year": year, "input_rows": len(df)}

    df, date_summary = clean_dates(df, year)
    summary.update(date_summary)
    save_step(df, output_dir, year, 1, "dates", save_intermediate)

    df = clean_price_column(df)
    summary["price_cleaned_nulls"] = int(df["price_cleaned"].isna().sum())
    save_step(df, output_dir, year, 2, "price", save_intermediate)

    df = clean_ratings(df)
    summary["rating_cleaned_nulls"] = int(df["rating_cleaned"].isna().sum())
    save_step(df, output_dir, year, 3, "rating", save_intermediate)

    df, unmatched_cities = clean_cities(df, reference_dir)
    summary["unmatched_city_values"] = int(len(unmatched_cities))
    save_step(df, output_dir, year, 4, "city", save_intermediate)

    df = clean_booleans(df)
    save_step(df, output_dir, year, 5, "boolean_columns", save_intermediate)

    df = clean_categories(df)
    save_step(df, output_dir, year, 6, "category_standardized", save_intermediate)

    df = clean_delivery_days(df)
    summary["delivery_days_cleaned_nulls"] = int(df["delivery_days_cleaned"].isna().sum())
    save_step(df, output_dir, year, 7, "delivery_days", save_intermediate)

    df, dup_summary, dup_reviews = handle_duplicates(df)
    summary.update({f"dup_{k}": v for k, v in dup_summary.items()})
    save_step(df, output_dir, year, 8, "duplicates_cleaned", save_intermediate)
    if save_intermediate:
        for name, review_df in dup_reviews.items():
            review_df.to_csv(output_dir / f"amazon_{year}_step8_{name}.csv", index=False)

    df = fix_price_outliers(df)
    summary["price_rows_corrected"] = int(df["price_was_corrected"].fillna(False).sum())
    save_step(df, output_dir, year, 9, "price_outliers_fixed", save_intermediate)

    df = clean_payment_methods(df)
    save_step(df, output_dir, year, 10, "payment_method_cleaned", save_intermediate)

    df = finalize_common_columns(df)
    final_path = output_dir / f"amazon_{year}_cleaned_final.csv"
    df.to_csv(final_path, index=False)
    summary["final_rows"] = len(df)
    summary["final_output_path"] = str(final_path)

    with open(output_dir / f"amazon_{year}_cleaning_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


# -----------------------------
# Batch processing
# -----------------------------
def discover_raw_files(raw_dir: Path) -> List[Path]:
    files: List[Path] = []
    for path in sorted(raw_dir.glob(RAW_PATTERN)):
        if path.name in IGNORE_FILENAMES:
            continue
        if YEAR_REGEX.search(path.name):
            files.append(path)
    return files



def process_all_years(
    raw_dir: Path,
    processed_root: Path,
    reference_dir: Path,
    save_intermediate: bool = True,
) -> pd.DataFrame:
    raw_files = discover_raw_files(raw_dir)
    if not raw_files:
        raise FileNotFoundError(f"No yearly raw files found in {raw_dir}")

    summaries: List[Dict[str, object]] = []
    for raw_file in raw_files:
        summary = process_single_file(
            raw_file=raw_file,
            processed_root=processed_root,
            reference_dir=reference_dir,
            save_intermediate=save_intermediate,
        )
        summaries.append(summary)
        print(f"Processed {raw_file.name} -> {summary['final_output_path']}")

    summary_df = pd.DataFrame(summaries).sort_values("year")
    ensure_dir(processed_root)
    summary_df.to_csv(processed_root / "all_years_cleaning_summary.csv", index=False)
    return summary_df


# -----------------------------
# CLI
# -----------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Amazon India 2015-2025 cleaning pipeline")
    parser.add_argument("--raw-dir", type=str, default="/mnt/data", help="Folder containing raw yearly CSV files")
    parser.add_argument("--processed-dir", type=str, default="/mnt/data/processed", help="Folder to save cleaned outputs")
    parser.add_argument("--reference-dir", type=str, default="/mnt/data/reference", help="Folder to save reference/review CSVs")
    parser.add_argument(
        "--no-intermediate",
        action="store_true",
        help="Skip saving step-by-step intermediate CSV files",
    )
    return parser


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()

    summary_df = process_all_years(
        raw_dir=Path(args.raw_dir),
        processed_root=Path(args.processed_dir),
        reference_dir=Path(args.reference_dir),
        save_intermediate=not args.no_intermediate,
    )
    print("\nCleaning completed for all discovered years.")
    print(summary_df[["year", "input_rows", "final_rows", "price_rows_corrected", "unmatched_city_values"]])
