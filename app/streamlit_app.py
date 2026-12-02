"""
Hotel Recommender — Streamlit Prototype
Run from the project root:
    streamlit run app/streamlit_app.py
"""

import ast
import re
import warnings
import hashlib
import numpy as np
import pandas as pd
import streamlit as st
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import hstack, csr_matrix

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT      = Path(__file__).resolve().parent.parent
CLEAN_CSV = ROOT / "data" / "cleaned" / "hotels_clean.csv"
STATS_CSV = ROOT / "data" / "cleaned" / "hotel_stats.csv"

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Hotel Recommender",
    page_icon="🏨",
    layout="wide",
)

# ── Load data (cached) ─────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading data ...")
def load_data():
    df = pd.read_csv(CLEAN_CSV)
    hotel_stats = pd.read_csv(STATS_CSV)
    return df, hotel_stats

@st.cache_resource(show_spinner="Building recommendation model ...")
def build_cbf_model(df):
    def safe_mode(x):
        m = x.mode()
        return m.iloc[0] if len(m) else "Unknown"

    hotel_profiles = (
        df.groupby("Hotel_Name")
        .agg(
            city           = ("city",           "first"),
            avg_score      = ("Average_Score",  "mean"),
            mean_rev_score = ("Reviewer_Score", "mean"),
            n_reviews      = ("Reviewer_Score", "count"),
            lat            = ("lat",            "mean"),
            lng            = ("lng",            "mean"),
            trip_type_mode = ("trip_type",      safe_mode),
            trav_type_mode = ("traveller_type", safe_mode),
            pos_text       = ("Positive_Review", lambda x: " ".join(x.dropna().astype(str))),
            neg_text       = ("Negative_Review", lambda x: " ".join(x.dropna().astype(str))),
        )
        .reset_index()
    )
    hotel_profiles["review_text"] = hotel_profiles["pos_text"] + " " + hotel_profiles["neg_text"]

    cat_f = pd.get_dummies(
        hotel_profiles[["city", "trip_type_mode", "trav_type_mode"]],
        prefix=["city", "trip", "trav"]
    ).astype(float)

    num_cols = ["avg_score", "mean_rev_score", "lat", "lng"]
    scaler = MinMaxScaler()
    num_f = pd.DataFrame(
        scaler.fit_transform(hotel_profiles[num_cols].fillna(0)),
        columns=num_cols
    )

    tfidf = TfidfVectorizer(
        max_features=300, stop_words="english",
        ngram_range=(1, 2), min_df=3, sublinear_tf=True
    )
    text_f = tfidf.fit_transform(hotel_profiles["review_text"].fillna(""))

    struct = csr_matrix(pd.concat([cat_f, num_f], axis=1).values * 3.0)
    feat_mat = hstack([struct, text_f])
    sim_mat = cosine_similarity(feat_mat)
    sim_df = pd.DataFrame(
        sim_mat,
        index=hotel_profiles["Hotel_Name"],
        columns=hotel_profiles["Hotel_Name"]
    )
    return hotel_profiles, sim_df

# ── Recommender functions ──────────────────────────────────────────────────────
def cb_recommend(liked_hotels, scores_dict, df, sim_df, hotel_profiles, n=10, city_filter=None):
    reviewed_set = set(liked_hotels)
    agg = pd.Series(0.0, index=sim_df.columns)
    for hotel in liked_hotels:
        if hotel in sim_df.index:
            weight = scores_dict.get(hotel, 8.0) / 10.0
            agg += sim_df.loc[hotel] * weight
    agg[agg.index.isin(reviewed_set)] = 0.0

    if city_filter and city_filter != "Any":
        city_hotels = set(hotel_profiles[hotel_profiles["city"] == city_filter]["Hotel_Name"])
        agg[~agg.index.isin(city_hotels)] = 0.0

    top = agg.sort_values(ascending=False).head(n)
    result = pd.DataFrame({"Hotel_Name": top.index, "cb_score": top.values})
    result = result.merge(
        hotel_profiles[["Hotel_Name", "city", "avg_score", "mean_rev_score", "n_reviews"]],
        on="Hotel_Name", how="left"
    )
    return result.reset_index(drop=True)

def popularity_recommend(reviewed_set, hotel_stats, n=10, city_filter=None):
    cands = hotel_stats[~hotel_stats["Hotel_Name"].isin(reviewed_set)].copy()
    if city_filter and city_filter != "Any":
        cands = cands[cands["city"] == city_filter]
    return (
        cands.sort_values("bayesian_score", ascending=False)
        .head(n)
        [["Hotel_Name", "city", "mean_score", "bayesian_score"]]
        .reset_index(drop=True)
    )

def explain_recommendation(hotel_name, liked_hotels, sim_df, hotel_profiles):
    if not liked_hotels or hotel_name not in sim_df.columns:
        return "Recommended based on overall popularity."
    sims = {h: sim_df.loc[h, hotel_name] for h in liked_hotels if h in sim_df.index}
    if not sims:
        return "No prior ratings available to explain."
    best = max(sims, key=sims.get)
    sim_score = sims[best]
    h_city = hotel_profiles[hotel_profiles["Hotel_Name"] == hotel_name]["city"].values
    b_city = hotel_profiles[hotel_profiles["Hotel_Name"] == best]["city"].values
    city_str = f" Both are in {h_city[0]}." if len(h_city) and len(b_city) and h_city[0] == b_city[0] else ""
    return (
        f"Recommended because it is **{sim_score:.2f} similar** to "
        f"**{best}** (which you liked).{city_str}"
    )

# ── Main UI ────────────────────────────────────────────────────────────────────
st.title("🏨 Hotel Recommender System")
st.markdown(
    "Personalised hotel recommendations based on the **515K European Hotel Reviews** dataset "
    "(Booking.com, CC0 Public Domain)."
)

df, hotel_stats = load_data()
hotel_profiles, sim_df = build_cbf_model(df)

cities     = ["Any"] + sorted(df["city"].unique().tolist())
all_hotels = sorted(df["Hotel_Name"].unique().tolist())

# ── Sidebar ────────────────────────────────────────────────────────────────────
st.sidebar.header("Your Preferences")

city_filter = st.sidebar.selectbox("Preferred destination city", cities)
n_recs = st.sidebar.slider("Number of recommendations", 5, 15, 10)

st.sidebar.markdown("---")
st.sidebar.subheader("Hotels you have visited & liked")
st.sidebar.caption("Select hotels and rate them (1–10) to get personalised results.")

liked_hotels = st.sidebar.multiselect(
    "Select hotels you have visited",
    options=all_hotels,
    default=[],
    placeholder="Type to search ..."
)

scores_dict = {}
for h in liked_hotels:
    score = st.sidebar.slider(f"Your rating for: {h[:40]}...", 1.0, 10.0, 8.5, 0.5, key=f"score_{h}")
    scores_dict[h] = score

# ── Main panel ─────────────────────────────────────────────────────────────────
col1, col2 = st.columns([3, 2])

with col1:
    if liked_hotels:
        st.subheader(f"🎯 Personalised Recommendations (Top {n_recs})")
        st.caption("Content-based filtering — recommends hotels similar to your history.")

        recs = cb_recommend(liked_hotels, scores_dict, df, sim_df, hotel_profiles,
                            n=n_recs, city_filter=city_filter if city_filter != "Any" else None)

        if recs.empty:
            st.warning("No hotels found for this combination. Try removing the city filter.")
        else:
            for i, row in recs.iterrows():
                with st.expander(
                    f"#{i+1}  {row['Hotel_Name']}  —  {row['city']}  "
                    f"⭐ {row['mean_rev_score']:.1f}  ({int(row['n_reviews'])} reviews)"
                ):
                    explanation = explain_recommendation(
                        row["Hotel_Name"], liked_hotels, sim_df, hotel_profiles
                    )
                    st.markdown(explanation)
                    st.markdown(
                        f"**City:** {row['city']}  |  "
                        f"**Avg Score:** {row['avg_score']:.1f}  |  "
                        f"**Reviews:** {int(row['n_reviews'])}  |  "
                        f"**Similarity Score:** {row['cb_score']:.4f}"
                    )
    else:
        st.subheader(f"🌍 Most Popular Hotels (Top {n_recs})")
        st.caption(
            "No hotels selected yet — showing popularity-based recommendations. "
            "Add hotels you have visited in the sidebar to get personalised results."
        )

        pop_recs = popularity_recommend(
            set(), hotel_stats, n=n_recs,
            city_filter=city_filter if city_filter != "Any" else None
        )

        if pop_recs.empty:
            st.warning("No hotels found. Try changing the city filter.")
        else:
            for i, row in pop_recs.iterrows():
                with st.expander(
                    f"#{i+1}  {row['Hotel_Name']}  —  {row['city']}  "
                    f"⭐ {row['mean_score']:.1f}  |  Bayesian: {row['bayesian_score']:.3f}"
                ):
                    st.markdown(
                        f"**City:** {row['city']}  |  "
                        f"**Mean Score:** {row['mean_score']:.2f}  |  "
                        f"**Bayesian Score:** {row['bayesian_score']:.3f}"
                    )
                    st.markdown(
                        "_Recommended because it is highly rated by many reviewers "
                        "(popularity baseline)._"
                    )

with col2:
    st.subheader("📊 Dataset Snapshot")
    n_users  = df["user_id"].nunique()
    n_hotels = df["Hotel_Name"].nunique()
    n_inter  = len(df)
    sparsity = 1 - n_inter / (n_users * n_hotels)

    st.metric("Total reviews", f"{n_inter:,}")
    st.metric("Unique users",  f"{n_users:,}")
    st.metric("Unique hotels", f"{n_hotels:,}")
    st.metric("Matrix sparsity", f"{sparsity*100:.2f}%")

    st.markdown("---")
    st.subheader("🏙️ Reviews by City")
    city_counts = df["city"].value_counts()
    st.bar_chart(city_counts)

    if liked_hotels:
        st.markdown("---")
        st.subheader("Your Review History")
        hist = pd.DataFrame({"Hotel": liked_hotels, "Your Rating": [scores_dict[h] for h in liked_hotels]})
        st.dataframe(hist, use_container_width=True, hide_index=True)

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "**DSA 4060XA — Recommender Systems Project**  |  "
    "Data: 515K Hotel Reviews (Booking.com / Kaggle, CC0)  |  "
    "Model: Content-Based Filtering with cosine similarity"
)

with st.expander("⚠️ Responsible Recommendation Notice"):
    st.markdown("""
**Privacy**  
No real user accounts are used. The synthetic `user_id` in this system is session-only and is never stored or transmitted.

**Fairness & Popularity Bias**  
The dataset is 60% London hotels. Without correction, both models over-recommend London.
Use the city filter to counteract this. The popularity baseline is the most biased — it consistently surfaces the same top-10 high-volume hotels.

**Filter Bubbles**  
Content-based filtering can create filter bubbles — users who liked only Amsterdam hotels
will keep receiving Amsterdam recommendations. The city diversity metric (ILD) in Notebook 04
measures this. Users are encouraged to explore outside their history.

**Cold Start**  
New users (no history) fall back to the popularity baseline automatically.
New hotels with no reviews cannot be recommended by CBF — they receive only SVD-predicted scores.

**Explainability**  
Every recommendation above includes a plain-language explanation referencing the specific hotel that drove the suggestion.

**Data Limitations**  
Reviewer scores are strongly skewed (median 9.6). The system may under-recommend lesser-known hotels
that are genuinely good but have few reviews.
    """)
