# -*- coding: utf-8 -*-
"""
clean_data.py
Standalone cleaning script - mirrors Notebook 01 exactly.
Run from the project root:
    python src/clean_data.py
"""

import ast
import re
import sys
import hashlib
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT      = Path(r"C:\Users\nicho\Mega\school\NLP project1")
RAW_CSV   = ROOT / "data" / "raw"     / "Hotel_Reviews.csv"
CLEAN_CSV = ROOT / "data" / "cleaned" / "hotels_clean.csv"
CLEAN_CSV.parent.mkdir(parents=True, exist_ok=True)

assert RAW_CSV.exists(), f"Raw file not found: {RAW_CSV}"
print("Python :", sys.version.split()[0])
print("Pandas :", pd.__version__)
print("Raw CSV:", str(RAW_CSV))
print()

# 1. Load
print("Step 1: Loading raw CSV ...")
df = pd.read_csv(RAW_CSV)
print(f"  Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")

# 2. Synthetic user_id
print("Step 2: Engineering user_id ...")

def make_user_id(row):
    fp = (
        str(row["Reviewer_Nationality"]).strip().lower()
        + "||" + str(row["Negative_Review"])[:80].strip().lower()
        + "||" + str(row["Positive_Review"])[:80].strip().lower()
    )
    return hashlib.md5(fp.encode()).hexdigest()[:10]

df["user_id"] = df.apply(make_user_id, axis=1)
print(f"  Unique synthetic users: {df['user_id'].nunique():,}")

# 3. city / country
CITY_FIXES = {
    "United": "London",
    "Kingdom": "London",
}

def parse_city_country(addr):
    addr = str(addr).strip()
    # Known multi-word countries
    if addr.endswith("United Kingdom"):
        return "London", "United Kingdom"
    if addr.endswith("Netherlands"):
        return "Amsterdam", "Netherlands"
    if addr.endswith("France"):
        return "Paris", "France"
    if addr.endswith("Spain"):
        return "Barcelona", "Spain"
    if addr.endswith("Italy"):
        return "Milan", "Italy"
    if addr.endswith("Austria"):
        return "Vienna", "Austria"
    tokens = addr.split()
    country = tokens[-1] if len(tokens) >= 1 else "Unknown"
    city    = tokens[-2] if len(tokens) >= 2 else "Unknown"
    return city, country

print("Step 3: Extracting city and country ...")
df[["city", "country"]] = df["Hotel_Address"].apply(
    lambda x: pd.Series(parse_city_country(x))
)

# 4. Parse Tags
print("Step 4: Parsing Tags ...")

TRIP_TYPES = {"Leisure trip", "Business trip"}
TRAVELLER_TYPES = {
    "Solo traveler", "Couple",
    "Family with young children", "Family with older children",
    "Group", "Travelers with friends",
}
SKIP_ROOM = TRIP_TYPES | TRAVELLER_TYPES | {"Submitted from a mobile device"}

def safe_parse_tags(tag_str):
    try:
        raw = ast.literal_eval(tag_str)
        return [t.strip() for t in raw if t.strip()]
    except Exception:
        return []

def extract_trip_type(tags):
    for t in tags:
        if t in TRIP_TYPES:
            return t
    return "Unknown"

def extract_traveller_type(tags):
    for t in tags:
        if t in TRAVELLER_TYPES:
            return t
    return "Unknown"

def extract_room_type(tags):
    for t in tags:
        if t not in SKIP_ROOM and not re.match(r"^\d+\s+night", t, re.I):
            return t
    return "Unknown"

def extract_nights(tags):
    for t in tags:
        m = re.search(r"(\d+)\s+night", t, re.I)
        if m:
            return int(m.group(1))
    return np.nan

_tags = df["Tags"].apply(safe_parse_tags)
df["trip_type"]      = _tags.apply(extract_trip_type)
df["traveller_type"] = _tags.apply(extract_traveller_type)
df["room_type"]      = _tags.apply(extract_room_type)
df["nights_stayed"]  = _tags.apply(extract_nights)
print("  Tags parsed.")

# 5. Clean
print("Step 5: Cleaning ...")

n0 = len(df)
df = df.drop_duplicates()
print(f"  Dropped {n0 - len(df):,} exact duplicates")

df["Review_Date"] = pd.to_datetime(df["Review_Date"], dayfirst=True, errors="coerce")
n1 = len(df)
df = (
    df
    .sort_values("Review_Date", ascending=False)
    .drop_duplicates(subset=["user_id", "Hotel_Name"], keep="first")
)
print(f"  Dropped {n1 - len(df):,} duplicate (user, hotel) pairs")

n2 = len(df)
df = df[df["Reviewer_Score"].between(1, 10)].copy()
print(f"  Dropped {n2 - len(df):,} rows with invalid scores")

blank = df["Reviewer_Nationality"].str.strip() == ""
df.loc[blank, "Reviewer_Nationality"] = "Unknown"
df["Reviewer_Nationality"] = df["Reviewer_Nationality"].str.strip()
print(f"  Fixed {blank.sum():,} blank nationality rows")

df["Negative_Review"] = df["Negative_Review"].str.strip().replace("No Negative", "")
df["Positive_Review"] = df["Positive_Review"].str.strip().replace("No Positive", "")

hc = df.groupby("Hotel_Name")[["lat", "lng"]].transform("median")
df["lat"] = df["lat"].fillna(hc["lat"])
df["lng"] = df["lng"].fillna(hc["lng"])
print(f"  Missing lat/lng after fill: {df[['lat','lng']].isnull().sum().to_dict()}")

df["nights_stayed"] = df["nights_stayed"].clip(upper=30)
df["days_since_review"] = df["days_since_review"].str.extract(r"(\d+)").astype(float)

# 6. Activity filter
print("Step 6: Applying activity filter (users >= 2, hotels >= 5) ...")
MIN_USER  = 2
MIN_HOTEL = 5

for i in range(10):
    n_before = len(df)
    ku = df["user_id"].value_counts()
    kh = df["Hotel_Name"].value_counts()
    df = df[
        df["user_id"].isin(ku[ku >= MIN_USER].index) &
        df["Hotel_Name"].isin(kh[kh >= MIN_HOTEL].index)
    ].copy()
    if len(df) == n_before:
        print(f"  Converged at iteration {i+1}")
        break

# 7. hotel_id
hmap = {n: i for i, n in enumerate(sorted(df["Hotel_Name"].unique()))}
df["hotel_id"] = df["Hotel_Name"].map(hmap)

# 8. Date features
df["review_year"]  = df["Review_Date"].dt.year
df["review_month"] = df["Review_Date"].dt.month

# 9. Select columns and save
KEEP = [
    "user_id", "hotel_id", "Hotel_Name",
    "Reviewer_Score",
    "Average_Score", "Total_Number_of_Reviews",
    "Additional_Number_of_Scoring",
    "lat", "lng", "city", "country", "Hotel_Address",
    "Reviewer_Nationality",
    "Total_Number_of_Reviews_Reviewer_Has_Given",
    "trip_type", "traveller_type", "room_type", "nights_stayed",
    "Positive_Review", "Negative_Review",
    "Review_Total_Positive_Word_Counts",
    "Review_Total_Negative_Word_Counts",
    "Review_Date", "review_year", "review_month", "days_since_review",
]
df_clean = df[KEEP].reset_index(drop=True)
df_clean.to_csv(CLEAN_CSV, index=False)

# 10. Summary
n_i = len(df_clean)
n_u = df_clean["user_id"].nunique()
n_h = df_clean["Hotel_Name"].nunique()
sp  = 1 - n_i / (n_u * n_h)

print()
print("=" * 46)
print("  CLEANED DATASET SUMMARY")
print("=" * 46)
print(f"  Total interactions  : {n_i:>10,}")
print(f"  Unique users        : {n_u:>10,}")
print(f"  Unique hotels       : {n_h:>10,}")
print(f"  Sparsity            : {sp*100:>9.4f} %")
print(f"  Score mean          : {df_clean['Reviewer_Score'].mean():>10.3f}")
print(f"  Score std           : {df_clean['Reviewer_Score'].std():>10.3f}")
print(f"  Score min / max     :  {df_clean['Reviewer_Score'].min()} / {df_clean['Reviewer_Score'].max()}")
print(f"  Cities              : {df_clean['city'].nunique():>10,}")
print(f"  Countries           : {df_clean['country'].nunique():>10,}")
print(f"  File size           : {CLEAN_CSV.stat().st_size/1e6:>9.1f} MB")
print("=" * 46)
print(f"\nSaved: {CLEAN_CSV}")
