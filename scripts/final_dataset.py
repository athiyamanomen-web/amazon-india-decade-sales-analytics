'''
After combining all years, I reduced 63 columns to a focused analytical dataset of ~20 columns by removing intermediate and transformation-specific fields, keeping only business-relevant attributes for EDA and dashboarding.
'''


import pandas as pd
from pathlib import Path

INPUT_FILE = Path(r"E:\Amazon_Sales_Analytics\data\processed\amazon_all_years_combined.csv")
OUTPUT_FILE = Path(r"E:\Amazon_Sales_Analytics\data\processed\amazon_final_dataset.csv")

df = pd.read_csv(INPUT_FILE, low_memory=False)

columns_to_keep = [
    "clean_order_date",
    "order_day",
    "order_weekday",
    "source_year",
    "customer_id",
    "city_cleaned",
    "product_id",
    "category_standardized",
    "price_cleaned_final",
    "discount_percent",
    "quantity",
    "delivery_charges",
    "final_amount_inr",
    "rating_cleaned",
    "is_prime_member_cleaned",
    "is_festival_sale_cleaned",
    "delivery_days_cleaned",
    "payment_method_cleaned",
    "payment_category",
    "return_status_cleaned"
]

df_final = df[columns_to_keep].copy()

df_final.to_csv(OUTPUT_FILE, index=False)

print("Final dataset created!")
print(f"Rows: {len(df_final):,}")
print(f"Columns: {len(df_final.columns)}")
print(f"Saved at: {OUTPUT_FILE}")


