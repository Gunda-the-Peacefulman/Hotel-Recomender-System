# Hotel Recommender System
### DSA 4060XA — Recommender Systems | Individual Project

A complete recommender system for European hotel accommodation, built on the
[515K Hotel Reviews dataset](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe)
(Booking.com / Kaggle, CC0 Public Domain).

---

## Project Overview

| Dimension | Detail |
|-----------|--------|
| **Users** | 2,683 (synthetic IDs from reviewer fingerprint) |
| **Items** | 745 hotels across 6 European cities |
| **Interactions** | 11,502 numerical ratings (1–10 scale) |
| **Sparsity** | 99.42% |
| **Cities** | London, Amsterdam, Paris, Barcelona, Milan, Vienna |

---

## Pipeline

```
Raw Data → Cleaning → EDA → Interaction Matrix → Baseline
        → Content-Based Filtering → SVD Matrix Factorization
        → Evaluation → Top-N Recommendations → Streamlit Prototype
```

---

## Models

| Model | Type | Description |
|-------|------|-------------|
| **Popularity Baseline** | Non-personalised | Bayesian average score (IMDb formula) |
| **Content-Based Filtering** | Personalised | Cosine similarity on hotel features + TF-IDF review text |
| **SVD** | Advanced (latent factor) | Matrix factorization via `scikit-surprise` |
| **KNN Collaborative Filtering** | Neighbourhood-based | User–user cosine similarity |

---

## Evaluation Results (K=10)

| Model | Hit Rate | Precision | Recall | NDCG | Coverage | ILD |
|-------|----------|-----------|--------|------|----------|-----|
| Popularity | 0.018 | 0.002 | 0.018 | 0.009 | 0.016 | 0.399 |
| **CBF** | **0.037** | **0.004** | **0.037** | **0.017** | **0.688** | 0.111 |
| SVD | 0.015 | 0.002 | 0.015 | 0.007 | 0.133 | 0.355 |
| KNN-CF | 0.008 | 0.001 | 0.008 | 0.003 | 0.210 | **0.414** |

**SVD error metrics (5-fold CV):** RMSE = 1.200, MAE = 0.872 (scale 2.5–10)

---

## Repository Structure

```
hotel-recommender/
├── data/
│   ├── raw/
│   │   └── Hotel_Reviews.csv        # Download from Kaggle (see below)
│   └── cleaned/
│       ├── hotels_clean.csv         # Cleaned interaction dataset
│       ├── hotel_stats.csv          # Hotel-level aggregated features
│       ├── model_comparison.csv     # Full evaluation results table
│       └── fig_*.png                # All generated figures
├── notebooks/
│   ├── 01_data_acquisition_and_cleaning.ipynb
│   ├── 02_EDA_and_baseline.ipynb
│   ├── 03_content_based_filtering.ipynb
│   └── 04_advanced_model_and_evaluation.ipynb
├── src/
│   └── clean_data.py                # Standalone cleaning script
├── app/
│   └── streamlit_app.py             # Interactive prototype
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Clone and install dependencies

```bash
git clone https://github.com/<your-username>/hotel-recommender.git
cd hotel-recommender
pip install -r requirements.txt
```

### 2. Download the dataset

1. Visit [kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe)
2. Download and extract `Hotel_Reviews.csv`
3. Place it in `data/raw/Hotel_Reviews.csv`

**Or use the Kaggle API:**
```bash
pip install kaggle
# Place kaggle.json in ~/.kaggle/
kaggle datasets download -d jiashenliu/515k-hotel-reviews-data-in-europe -p data/raw/ --unzip
```

### 3. Run the cleaning pipeline

```bash
python src/clean_data.py
```

### 4. Run the notebooks (in order)

```bash
jupyter notebook notebooks/
```

Open and run `01` → `02` → `03` → `04` in sequence.

### 5. Launch the Streamlit prototype

```bash
streamlit run app/streamlit_app.py
```

---

## Responsible Recommendation

The following issues are discussed in the project report and in the app:

| Issue | Detail |
|-------|--------|
| **Cold start** | New users fall back to popularity baseline; new hotels use feature similarity |
| **Popularity bias** | London dominates 60% of reviews — city filter available to counteract this |
| **Filter bubbles** | CBF keeps users near their preferred cities; ILD metric quantifies this |
| **Privacy** | No real user IDs; synthetic fingerprint is session-only and never stored |
| **Fairness** | UK reviewers make up 48% of data; nationalities less represented receive less personalised recommendations |
| **Explainability** | Every recommendation in the app includes a plain-language explanation |

---

## Dataset Source

> Jiashen Liu (2017). *515K Hotel Reviews Data in Europe*.
> Kaggle. [https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe).
> License: CC0 Public Domain. Scraped from Booking.com.
