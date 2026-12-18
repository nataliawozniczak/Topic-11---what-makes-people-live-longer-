"""
tools.py - Data loading and cleaning for the project:
"Countries - What makes people live longer?" (Topic 11)
"""

import numpy as np
import pandas as pd


def load_indicator(path, column_name, year="2022"):
    """Load one World Bank CSV file and return Country Code + selected year."""
    # World Bank CSV files have 4 header/metadata lines before the table
    df = pd.read_csv(path, skiprows=4, encoding="utf-8-sig")

    # Keep only the country code and the chosen year column
    df = df[["Country Code", year]].copy()

    # Rename the year column to a clear name (e.g., "gdp")
    df = df.rename(columns={year: column_name})

    # Make sure the values are numeric (turn bad values into NaN)
    df[column_name] = pd.to_numeric(df[column_name], errors="coerce")

    return df


def load_data(year="2022", data_folder="data"):
    """
    Load all World Bank CSV files, remove regional/income aggregates,
    merge them by Country Code, and add log10(GDP per capita).
    """
    # 1. Load country metadata to filter out non-country rows
    #    (Rows like "World", "High income", "Sub-Saharan Africa" have an empty Region)
    meta = pd.read_csv(f"{data_folder}/metadata_country.csv", encoding="utf-8-sig")
    countries = meta[meta["Region"].notna() & (meta["Region"].str.strip() != "")].copy()
    countries = countries[["Country Code", "TableName", "Region", "IncomeGroup"]]
    countries = countries.rename(columns={"TableName": "Country"})

    # 2. List of indicator files and the simple column names we want
    files = {
        "life_expectancy": "life_expectancy.csv",
        "gdp": "gdp.csv",
        "health_spending": "health_spending.csv",
        "doctors": "doctors.csv",
        "education": "education.csv",
        "urban": "urban.csv",
        "water": "water.csv",
    }

    # 3. Merge all indicators onto the list of real countries
    df = countries.copy()
    for col_name, filename in files.items():
        path = f"{data_folder}/{filename}"
        indicator_df = load_indicator(path, col_name, year=year)
        df = df.merge(indicator_df, on="Country Code", how="left")

    # 4. Drop duplicate rows just in case
    df = df.drop_duplicates(subset=["Country Code"])

    # 5. Add log10 of GDP per capita (easier to read and better for linear regression)
    #    Only compute log10 where GDP > 0
    df["log_gdp"] = np.where(df["gdp"] > 0, np.log10(df["gdp"]), np.nan)

    # 6. Drop rows that are missing the target variable (life_expectancy)
    df = df.dropna(subset=["life_expectancy"]).reset_index(drop=True)

    return df
