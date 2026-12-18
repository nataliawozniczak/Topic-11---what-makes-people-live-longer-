"""tools.py - we load our World Bank files and join them into one clean table."""
import numpy as np
import pandas as pd

# our year. 2018 has the most complete data, and it is before COVID
YEAR = "2018"

# if a country has no number for 2018, we take the closest earlier year, but not older than 2015
EARLIER_YEARS = ["2017", "2016", "2015"]

# the name of each file and the name we give its column
FILES = {
    "life_expectancy.csv": "life_expectancy",
    "gdp.csv": "gdp",
    "health_spending.csv": "health_spending",
    "doctors.csv": "doctors",
    "education.csv": "education",
    "urban.csv": "urban",
    "water.csv": "water",
}


def read_indicator(file_name, column_name):
    """Read one file and return a small table with the country code and one number per country."""
    raw = pd.read_csv("data/" + file_name, skiprows=4)    # the first 4 lines are notes, so we skip them
    raw[column_name] = raw[YEAR]                          # a new column with the 2018 numbers
    for year in EARLIER_YEARS:
        raw[column_name] = raw[column_name].fillna(raw[year])    # fill the gaps with this earlier year
    return raw[["Country Code", column_name]]


def load_data():
    """Read all the files, clean them and return one table, one row per country."""
    # 1. the list of countries with their name and region
    countries = pd.read_csv("data/metadata_country.csv")
    countries = countries[["Country Code", "TableName", "Region"]]
    countries = countries.rename(columns={"TableName": "country", "Region": "region"})

    # 2. rows like World or European Union are not countries, and they have no region, so we drop them
    countries = countries[countries["region"].notna()]

    # 3. we add the files one by one and match them by the country code
    data = countries
    for file_name, column_name in FILES.items():
        data = data.merge(read_indicator(file_name, column_name), on="Country Code", how="left")

    # 4. we keep only countries that have all the numbers, 217 countries become 157
    data = data.dropna()

    # 5. a new column with log GDP, so 1000 dollars becomes 3 and 10000 dollars becomes 4
    data["log_gdp"] = np.log10(data["gdp"])

    data = data.reset_index(drop=True)                    # numbers the rows again from 0
    return data
