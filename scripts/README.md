# 🧾 Data Processing Scripts

## 📌 Overview

This folder contains Python scripts used for **data cleaning, transformation, and database preparation** in the Amazon Sales Analytics project.

---

## 🔄 Workflow

The data pipeline follows a multi-stage process:

### 1️⃣ Year-wise Data Cleaning

**amazon_cleaning_pipeline.py**

* Cleans raw data for each individual year (2015–2025)
* Handles:

  * date inconsistencies
  * missing values
  * price corrections
  * category standardization
* Outputs:

  * cleaned dataset for each year

---

### 2️⃣ Combine All Years

**combine_all_years.py**

* Merges all cleaned yearly datasets
* Produces a unified dataset covering 2015–2025

---

### 3️⃣ Final Dataset Preparation (Optional)

**final_dataset.py**

* Used for additional transformations and EDA preparation
* May include:

  * feature selection
  * derived columns
  * formatting for analysis

---

### 4️⃣ Load Data into MySQL

**amazon_csv_to_mysql_warehouse.py**

* Loads the combined dataset into MySQL
* Creates structured tables for:

  * transactions (fact table)
  * customers
  * products
  * date dimensions

---

## 🧠 Purpose

These scripts enable:

* Scalable year-wise data cleaning
* Efficient dataset consolidation
* SQL-ready data warehouse creation
* Optimized querying for dashboards

---

## ⚠️ Notes

* Data is processed **year-by-year before combining**
* Full dataset is not included due to size constraints
* File paths may need adjustment depending on environment

---
