from pathlib import Path
import pandas as pd


# =========================================================
# COMBINE ALL CLEANED YEARLY FILES INTO ONE MASTER DATASET
# =========================================================

PROCESSED_DIR = Path(r"E:\Amazon_Sales_Analytics\data\processed")
OUTPUT_FILE = Path(r"E:\Amazon_Sales_Analytics\data\processed\amazon_all_years_combined.csv")


def extract_year_from_filename(file_path: Path) -> int:
    """
    Extract year from filenames like:
    amazon_2015_cleaned_final.csv
    """
    name = file_path.stem  # amazon_2015_cleaned_final
    parts = name.split("_")
    for part in parts:
        if part.isdigit() and len(part) == 4:
            return int(part)
    raise ValueError(f"Could not extract year from filename: {file_path.name}")


def discover_cleaned_files(processed_dir: Path) -> list[Path]:
    """
    Find all cleaned final CSVs inside year folders.
    """
    files = sorted(processed_dir.glob(r"*\amazon_*_cleaned_final.csv"))
    if not files:
        raise FileNotFoundError(f"No cleaned final CSV files found in: {processed_dir}")
    return files


def combine_all_years(processed_dir: Path, output_file: Path) -> pd.DataFrame:
    """
    Read all yearly cleaned files, add source_year, combine them,
    and save one master CSV.
    """
    files = discover_cleaned_files(processed_dir)

    all_dfs = []
    summary_rows = []

    for file_path in files:
        year = extract_year_from_filename(file_path)
        df = pd.read_csv(file_path, low_memory=False)

        df["source_year"] = year
        all_dfs.append(df)

        summary_rows.append({
            "year": year,
            "rows": len(df),
            "columns": len(df.columns),
            "file": str(file_path)
        })

        print(f"Loaded {file_path.name} | rows = {len(df):,}")

    combined_df = pd.concat(all_dfs, ignore_index=True)

    # Optional: remove exact full-row duplicates across all years
    before = len(combined_df)
    combined_df = combined_df.drop_duplicates().reset_index(drop=True)
    after = len(combined_df)

    output_file.parent.mkdir(parents=True, exist_ok=True)
    combined_df.to_csv(output_file, index=False)

    summary_df = pd.DataFrame(summary_rows).sort_values("year")
    summary_path = output_file.parent / "amazon_all_years_combined_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    print("\n================ COMBINE SUMMARY ================")
    print(summary_df[["year", "rows", "columns"]])
    print("------------------------------------------------")
    print(f"Combined rows before dedup : {before:,}")
    print(f"Combined rows after dedup  : {after:,}")
    print(f"Final columns              : {combined_df.shape[1]}")
    print(f"Master file saved at       : {output_file}")
    print(f"Summary file saved at      : {summary_path}")

    return combined_df


if __name__ == "__main__":
    combine_all_years(PROCESSED_DIR, OUTPUT_FILE)