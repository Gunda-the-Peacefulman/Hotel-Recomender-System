"""
Hotel Recommender — Flask Web App
Run: python app/flask_app.py
Then open: http://127.0.0.1:5000
"""

from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
from pathlib import Path

app = Flask(__name__)

ROOT = Path(__file__).resolve().parent.parent

# ── Load data once at startup ─────────────────────────────────────────────────
df         = pd.read_csv(ROOT / "data" / "cleaned" / "hotels_clean.csv")
hotel_stats = pd.read_csv(ROOT / "data" / "cleaned" / "hotel_stats.csv")

# Build a rich hotel table: one row per hotel with all needed info
def build_hotel_table():
    def safe_mode(x):
        m = x.mode()
        return m.iloc[0] if len(m) else "Unknown"

    tbl = (
        df.groupby("Hotel_Name")
        .agg(
            city            = ("city",           "first"),
            country         = ("country",        "first"),
            avg_score       = ("Average_Score",  "first"),
            mean_rev_score  = ("Reviewer_Score", "mean"),
            n_reviews       = ("Reviewer_Score", "count"),
            lat             = ("lat",            "mean"),
            lng             = ("lng",            "mean"),
            top_trav_type   = ("traveller_type", safe_mode),
            top_trip_type   = ("trip_type",      safe_mode),
            address         = ("Hotel_Address",  "first"),
            bayesian_score  = ("Reviewer_Score", lambda x:
                                (len(x) * x.mean() + 3 * df["Reviewer_Score"].mean())
                                / (len(x) + 3)),
        )
        .reset_index()
    )

    # Budget tier based on Average_Score (proxy for luxury level)
    # 6.0–8.0  → Budget      (€50–€120/night estimated)
    # 8.0–8.8  → Mid-range   (€120–€250/night)
    # 8.8–10.0 → Luxury      (€250+/night)
    def score_to_tier(s):
        if s < 8.0:  return "budget"
        if s < 8.8:  return "midrange"
        return "luxury"

    tbl["tier"] = tbl["avg_score"].apply(score_to_tier)

    # Traveller type score bonus: how well does this hotel match the user's type?
    # Pre-compute fraction of reviews per traveller type per hotel
    trav_counts = (
        df.groupby(["Hotel_Name", "traveller_type"])
        .size()
        .reset_index(name="cnt")
    )
    trav_total = trav_counts.groupby("Hotel_Name")["cnt"].sum().reset_index(name="total")
    trav_counts = trav_counts.merge(trav_total, on="Hotel_Name")
    trav_counts["frac"] = trav_counts["cnt"] / trav_counts["total"]

    # Pivot to wide format: one column per traveller type
    trav_pivot = trav_counts.pivot_table(
        index="Hotel_Name", columns="traveller_type", values="frac", fill_value=0
    ).reset_index()
    trav_pivot.columns.name = None

    tbl = tbl.merge(trav_pivot, on="Hotel_Name", how="left")

    # Clean hotel name for Unsplash search
    tbl["search_name"] = tbl["Hotel_Name"].str.replace(r"[^a-zA-Z0-9 ]", " ", regex=True)

    return tbl

HOTELS = build_hotel_table()

CITIES = sorted(df["city"].unique().tolist())

BUDGET_TIERS = {
    "budget":   {"label": "Budget",    "emoji": "💰", "desc": "~€50–€120/night"},
    "midrange": {"label": "Mid-range", "emoji": "💳", "desc": "~€120–€250/night"},
    "luxury":   {"label": "Luxury",    "emoji": "✦",  "desc": "€250+/night"},
}

TRAVELLER_TYPES = [
    {"value": "Couple",                      "label": "Couple",             "emoji": "❤️"},
    {"value": "Solo traveler",               "label": "Solo traveller",     "emoji": "🎒"},
    {"value": "Family with young children",  "label": "Family (young kids)","emoji": "👨‍👩‍👦"},
    {"value": "Family with older children",  "label": "Family (teens)",     "emoji": "👨‍👩‍👧‍👦"},
    {"value": "Group",                       "label": "Group",              "emoji": "👥"},
    {"value": "Travelers with friends",      "label": "Friends",            "emoji": "🎉"},
]

TRIP_TYPES = [
    {"value": "Leisure trip",  "label": "Leisure",  "emoji": "🏖️"},
    {"value": "Business trip", "label": "Business", "emoji": "💼"},
]

# ── Recommender logic ─────────────────────────────────────────────────────────
def recommend(city, budget_tier, traveller_type, trip_type, n=6):
    """
    Score hotels and return top-N.
    Scoring = bayesian_score (60%) + traveller_type_match (25%) + trip_type_match (15%)
    """
    pool = HOTELS[
        (HOTELS["city"] == city) &
        (HOTELS["tier"] == budget_tier)
    ].copy()

    if pool.empty:
        # relax tier one step
        all_tiers = ["budget", "midrange", "luxury"]
        idx = all_tiers.index(budget_tier)
        for t in all_tiers:
            pool = HOTELS[(HOTELS["city"] == city) & (HOTELS["tier"] == t)].copy()
            if not pool.empty:
                break

    if pool.empty:
        return []

    # Normalise bayesian_score to [0,1]
    bs_min, bs_max = pool["bayesian_score"].min(), pool["bayesian_score"].max()
    if bs_max > bs_min:
        pool["norm_bayesian"] = (pool["bayesian_score"] - bs_min) / (bs_max - bs_min)
    else:
        pool["norm_bayesian"] = 1.0

    # Traveller type match fraction
    trav_col = traveller_type
    if trav_col in pool.columns:
        pool["trav_match"] = pool[trav_col].fillna(0)
    else:
        pool["trav_match"] = 0.0

    # Trip type match fraction
    trip_counts = (
        df[df["Hotel_Name"].isin(pool["Hotel_Name"])]
        .groupby(["Hotel_Name","trip_type"])
        .size()
        .reset_index(name="cnt")
    )
    trip_total = trip_counts.groupby("Hotel_Name")["cnt"].sum().reset_index(name="total")
    trip_counts = trip_counts.merge(trip_total, on="Hotel_Name")
    trip_counts["frac"] = trip_counts["cnt"] / trip_counts["total"]
    trip_match = trip_counts[trip_counts["trip_type"] == trip_type][["Hotel_Name","frac"]]
    trip_match = trip_match.rename(columns={"frac": "trip_match"})
    pool = pool.merge(trip_match, on="Hotel_Name", how="left")
    pool["trip_match"] = pool["trip_match"].fillna(0)

    # Final score
    pool["final_score"] = (
        0.60 * pool["norm_bayesian"] +
        0.25 * pool["trav_match"] +
        0.15 * pool["trip_match"]
    )

    top = pool.sort_values("final_score", ascending=False).head(n)

    results = []
    for _, row in top.iterrows():
        # Use a reliable placeholder image service
        # Using picsum.photos which provides random hotel/building images
        img_id = hash(row['Hotel_Name']) % 1000  # Generate consistent ID per hotel
        img_url = f"https://picsum.photos/seed/{img_id}/800/500"

        # Explanation text
        why = build_explanation(row, traveller_type, trip_type)

        results.append({
            "name":          row["Hotel_Name"],
            "city":          row["city"],
            "address":       row.get("address", ""),
            "avg_score":     round(float(row["avg_score"]), 1),
            "mean_rev":      round(float(row["mean_rev_score"]), 1),
            "n_reviews":     int(row["n_reviews"]),
            "tier":          BUDGET_TIERS[budget_tier]["label"],
            "final_score":   round(float(row["final_score"]), 3),
            "img_url":       img_url,
            "why":           why,
            "lat":           float(row["lat"]) if not pd.isna(row["lat"]) else None,
            "lng":           float(row["lng"]) if not pd.isna(row["lng"]) else None,
        })

    return results


def build_explanation(row, traveller_type, trip_type):
    trav_labels = {
        "Couple": "couples", "Solo traveler": "solo travellers",
        "Family with young children": "families with young children",
        "Family with older children": "families with older children",
        "Group": "groups", "Travelers with friends": "friends travelling together",
    }
    trav_str = trav_labels.get(traveller_type, traveller_type.lower())
    trip_str = trip_type.replace(" trip", "").lower()

    trav_col = traveller_type
    trav_pct = int(row.get(trav_col, 0) * 100) if trav_col in row.index else 0

    parts = []
    parts.append(f"Rated <strong>{row['avg_score']}/10</strong> overall across {int(row['n_reviews'])} reviews.")

    if trav_pct >= 30:
        parts.append(f"<strong>{trav_pct}%</strong> of reviewers were {trav_str}.")
    elif trav_pct > 0:
        parts.append(f"Visited by {trav_str}.")

    parts.append(f"Popular for <strong>{trip_str}</strong> trips.")
    return " ".join(parts)


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template(
        "index.html",
        cities=CITIES,
        budget_tiers=BUDGET_TIERS,
        traveller_types=TRAVELLER_TYPES,
        trip_types=TRIP_TYPES,
    )


@app.route("/recommend", methods=["POST"])
def get_recommendations():
    data          = request.get_json()
    city          = data.get("city", "London")
    budget_tier   = data.get("budget_tier", "midrange")
    traveller_type = data.get("traveller_type", "Couple")
    trip_type     = data.get("trip_type", "Leisure trip")
    n             = int(data.get("n", 6))

    results = recommend(city, budget_tier, traveller_type, trip_type, n)
    return jsonify({"hotels": results, "count": len(results)})


if __name__ == "__main__":
    print("Starting Hotel Recommender at http://127.0.0.1:5000")
    app.run(debug=True, port=5000)
