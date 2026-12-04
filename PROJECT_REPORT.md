# Hotel Recommendation System (StayWell)

DSA 4060XA | Recommender Systems | Individual Project

## 1. Introduction and problem statement

Finding a hotel in a city such as London or Paris can involve comparing hundreds of properties. A high average rating alone does not tell a traveller whether a hotel suits their trip. A family, for example, may have different needs from a solo business traveller.

This project compares four methods of recommending hotels: a popularity baseline, content-based filtering (CBF), matrix factorization (SVD) and neighbourhood collaborative filtering (KNN-CF). The aim is to rank hotels that a user has not previously reviewed and return a short list of relevant options.

The user is a reviewer represented by a derived identifier, the item is a hotel, and the interaction is the numerical score given to that hotel. The public prototype also allows a new visitor to specify their destination, budget category, traveller type and purpose of travel.

## 2. Dataset and data preparation

The source is Jiashen Liu's [515K Hotel Reviews Data in Europe](https://www.kaggle.com/datasets/jiashenliu/515k-hotel-reviews-data-in-europe), published on Kaggle in 2017. It contains real hotel reviews collected from Booking.com and is listed under a CC0 licence.

| Measure | Raw data | Committed cleaned data |
|---|---:|---:|
| Review interactions | 515,738 | 11,502 |
| Hotels | 1,492 | 745 |
| Derived reviewer IDs | 503,779 before filtering | 2,683 |
| Mean reviewer score | 8.395 | 8.905 |

### 2.1 Why create synthetic user IDs?

The source contains reviews but no persistent account identifier. Collaborative filtering and matrix factorization require a way to link a user's ratings across hotels.

The cleaning code constructs a fingerprint using the reviewer's nationality and the first 80 characters of both the positive and negative review. It normalizes the text, joins the fields, hashes the result with MD5 and keeps the first ten hexadecimal characters. This makes the identifier deterministic: the same input produces the same ID.

This is not the same as generating artificial ratings. The ratings and hotels come from the original dataset. Only the reviewer identifiers are derived.

The method has a serious limitation. Different people can write the same short review, particularly when one or both comments are placeholders. Conversely, the same person can write different reviews and receive different IDs. Repeated fingerprints therefore do not establish that the reviews came from the same person. The resulting user histories are proxies for experimentation, not verified customer accounts. Hashing also does not guarantee anonymity.

### 2.2 Cleaning decisions

| Decision | Reason |
|---|---|
| Remove exact duplicates | Avoid counting the same record twice. The raw audit found 526 duplicates. |
| Keep one record per derived user and hotel | Prevent repeated entries from inflating the interaction matrix. The code sorts by parsed date before deduplication. |
| Keep scores between 1 and 10 | Reject values outside the expected rating scale. Observed raw scores range from 2.5 to 10. |
| Replace blank nationality with Unknown | Keep records without treating an empty string as a nationality. |
| Replace No Positive and No Negative with empty text | These are placeholders, not useful review features. |
| Parse address and tags | Produce city, country, traveller type, trip purpose, room type and length of stay for filtering and feature extraction. |
| Fill missing coordinates from the same hotel's median where available | Retain reviews without inventing unrelated hotel locations. |
| Cap nights stayed at 30 | Reduce the influence of unusually long stays; this is a simplifying assumption, not proof that longer stays are invalid. |
| Apply a minimum of two reviews per derived user and five per hotel | Retain some user history for training and enough item observations for scoring. |

The activity filter runs repeatedly because removing users changes hotel counts and vice versa. An earlier notebook run retained only 633 interactions, 158 derived users and 23 hotels. Its saved outputs do not match the current code and committed dataset. This report uses the committed CSV rather than that older output.

The standalone cleaning script and notebooks are included in the repository. The standalone script currently contains a machine-specific root path that must be changed before running on another computer.

## 3. Exploratory analysis

The committed dataset covers six European cities.

| City | Interactions |
|---|---:|
| London | 6,958 |
| Barcelona | 1,183 |
| Amsterdam | 1,179 |
| Paris | 951 |
| Milan | 657 |
| Vienna | 574 |

London accounts for 60.5% of the cleaned reviews. Reviewers labelled United Kingdom account for 7,026 records, or 61.1%. This concentration matters because a model trained on the dataset may learn more about London and common traveller groups than the smaller groups.

The mean rating is 8.905. Most of the retained ratings are positive, so a high predicted rating is not necessarily evidence of a useful ranking.

![Cleaned score distribution](data/cleaned/fig_clean_score_dist.png)

![Reviews per city](data/cleaned/fig_reviews_per_city.png)

The interaction matrix has 2,683 rows and 745 columns, giving 1,998,835 possible user-hotel pairs. Only 11,502 are observed.

Sparsity = 1 - (11,502 / 1,998,835) = 99.42%.

Most cells are empty. Missing ratings are unknown preferences, not negative feedback. The sparsity also makes finding users with overlapping hotel histories difficult.

A separate issue is date quality. The committed CSV contains 6,775 missing review dates (58.9%). This affects the temporal evaluation described in section 7.

## 4. Popularity baseline

The first model ranks hotels by a Bayesian average rather than a plain mean. A hotel with a few excellent reviews should not automatically rank above a hotel with many consistently good reviews.

The score is (vR + mC) / (v + m), where:

- v is the number of reviews for a hotel.
- R is its mean reviewer score.
- C is the mean of the hotel-level average scores.
- m is the 25th percentile of hotel review counts in the baseline notebook.

The score moves hotels with fewer reviews towards the overall mean. Hotels with more reviews depend more heavily on their own ratings.

The baseline removes hotels already reviewed by the selected user and can filter by city. It is useful for new users because it does not need a personal history. Its weakness is that most users receive similar rankings.

![Top hotels](data/cleaned/fig_top10_hotels.png)

## 5. Personalized model: content-based filtering

Content-based filtering compares hotel characteristics rather than requiring many users to review the same hotels. This was a useful alternative given the sparse interaction matrix.

Each hotel is represented by city, common trip type, common traveller type, rating features, coordinates and combined review text. Categorical features are one-hot encoded. Numeric features are scaled with MinMaxScaler so large numeric values do not dominate. TF-IDF extracts up to 300 terms using English stop-word removal and unigrams and bigrams. The evaluation code gives the structured features a weight of three before combining them with the text features.

Cosine similarity measures the similarity of hotel feature vectors. For a user, the model adds similarities to previously reviewed hotels, weighting each contribution by the user's rating divided by ten. It ranks the resulting scores to produce Top-N recommendations. This gives highly rated hotels more influence, although even low ratings contribute positively.

Notebook 03 contains a loop to compare Top-5 recommendations against the popularity baseline for five derived users with at least five reviews. The notebook also compares the overlap of their Top-10 lists. Its outputs are not stored in the current commit; running it is required to see the actual example lists.

![Hotel similarity heatmap](data/cleaned/fig_similarity_heatmap.png)

The model can recommend hotels that are not among the global top-rated properties. It can also concentrate results in one city and return similar hotels repeatedly. For a traveller who has already chosen a destination, city concentration may be useful rather than undesirable.

## 6. Advanced models

### 6.1 Matrix factorization (SVD)

The advanced model uses the Surprise SVD implementation. It learns latent user and hotel vectors and user and item biases from observed ratings. A predicted score combines the global mean, the two biases and the dot product of the learned vectors.

The configuration uses 50 latent factors, 30 training epochs, learning rate 0.005, regularization 0.02 and random seed 42. Regularization limits the size of learned parameters and helps control overfitting.

For Top-N recommendation, the model predicts ratings for candidate hotels the user has not reviewed and sorts them by estimated rating. Notebook 04 includes a loop for the five most active derived users. A NumPy SVD fallback is included for experimentation, but the complete four-model evaluation requires Surprise.

### 6.2 Neighbourhood collaborative filtering

KNN-CF was added as another comparison. It uses user-based cosine similarity with up to 20 neighbours. It estimates a user's hotel preferences from similar users.

This approach depends on shared rating histories. With 99.42% sparsity and uncertain reviewer identities, the overlap between users may be insufficient for reliable predictions.

## 7. Evaluation and model comparison

Notebook 04 sorts the interactions by derived user and review date and holds out one interaction per user. Models are rebuilt on the training data. The held-out hotel is the single relevant item for ranking evaluation. Since the code does not remove missing dates before sorting, many held-out records cannot be confirmed as the most recent review. The split is therefore leave-one-out, but not a reliable chronological evaluation.

The notebook computes results at K=5 and K=10. The table below uses the saved K=10 results in [model_comparison.csv](data/cleaned/model_comparison.csv).

| Model | Hit rate@10 | Precision@10 | Recall@10 | NDCG@10 |
|---|---:|---:|---:|---:|
| Popularity | 0.0183 | 0.0018 | 0.0183 | 0.0091 |
| CBF | **0.0373** | **0.0037** | **0.0373** | **0.0171** |
| SVD | 0.0145 | 0.0015 | 0.0145 | 0.0071 |
| KNN-CF | 0.0082 | 0.0008 | 0.0082 | 0.0034 |

Hit rate is the proportion of users whose held-out hotel appears in the list. Precision divides the number of relevant recommendations by K. Recall measures the proportion of relevant items retrieved. With one relevant item per user, recall equals hit rate. NDCG rewards placing the held-out hotel higher in the list.

CBF has the highest saved hit rate and NDCG. Its hit rate is about twice that of the baseline, but 3.73% is still low in absolute terms. The result supports choosing CBF among these experiments, not claiming that the model is highly accurate.

The saved SVD five-fold rating-prediction results are RMSE 1.1998 and MAE 0.8715 on the 2.5–10 scale. These assess rating prediction, not whether a user will select a recommended hotel.

![Ranking metric comparison](data/cleaned/fig_model_comparison.png)

### 7.1 Beyond accuracy

| Model | Coverage | Novelty | Mean review count | City diversity proxy |
|---|---:|---:|---:|---:|
| Popularity | 0.0161 | 7.0511 | 20.69 | 0.3990 |
| CBF | **0.6882** | 7.0799 | 21.26 | 0.1110 |
| SVD | 0.1331 | 7.3339 | 18.10 | 0.3550 |
| KNN-CF | 0.2097 | **8.0091** | 10.00 | **0.4135** |

These measures use the first 200 test users for computational efficiency. Coverage counts distinct recommended hotels relative to the candidate catalogue. Novelty averages negative log-base-two item popularity. Mean review count indicates exposure to popular hotels. The code's diversity measure is distinct cities divided by recommendation-list length, not conventional pairwise intra-list diversity.

CBF reaches 68.82% of the catalogue in this sample, compared with 1.61% for popularity. KNN-CF offers higher novelty and city diversity but has the weakest ranking scores. CBF has low city diversity and the highest mean review count in the saved table. Choosing a model therefore involves more than selecting the highest ranking score.

![Beyond-accuracy comparison](data/cleaned/fig_beyond_accuracy.png)

The notebook's older written interpretation says SVD wins. The committed numerical results show otherwise. This report follows the CSV. The saved results have not been independently rerun for this report.

## 8. Prototype and responsible recommendation

The [StayWell website](https://hotel-recommender-system-phi.vercel.app) is a Flask application. A visitor selects a city, budget tier, traveller type and trip purpose. The system returns six recommendations by default and displays the score, address, review count and a short explanation.

The live Flask implementation is a separate preference-based ranking heuristic, not the exact CBF or SVD model tested in the notebooks. After filtering by city and estimated budget tier, it combines normalized Bayesian score (60%), traveller-type review share (25%) and trip-type review share (15%). These weights are manually chosen, not learned or validated. The Streamlit prototype remains available in the repository.

Responsible use requires attention to the following issues:

- **Cold start:** The Flask form collects preferences without requiring review history. The popularity baseline provides a history-free alternative.
- **Privacy:** Do not treat text-derived IDs as anonymous accounts. Review text can contain personal information. A deployed system should use consented, pseudonymous account IDs and minimize stored data.
- **Fairness and popularity bias:** London and UK-labelled reviews dominate the cleaned dataset. Compare ranking performance and exposure across cities and traveller groups before deployment at scale.
- **Filter bubbles:** CBF can repeatedly recommend similar hotels. A future ranking step could allow the user to request more varied alternatives.
- **Explainability:** The website describes rating and traveller-type information. Its current trip-purpose explanation is generic and should be tied to measured evidence.
- **Price transparency:** The source lacks nightly prices. Budget tiers are inferred from hotel ratings, so the displayed euro ranges are illustrative, not verified booking prices. If a tier is empty, the app may relax the filter; the current tier label may not reflect that fallback. Images are placeholders, not verified photos of the hotel.

## 9. Limitations

The main limitation is the absence of authentic persistent user identifiers. The derived IDs may merge unrelated reviews or split a genuine person's history. Filtering also discards most of the raw interactions and selects a potentially unrepresentative subset.

Missing dates prevent a dependable time-based split. The supplied aggregate Average_Score feature may contain information from outside the training period, and novelty uses full-dataset popularity. A stricter evaluation should compute all time-sensitive statistics on training data only and test on dated interactions. The experiment does not include an independent validation set for tuning.

The stored data describe historical reviews rather than current prices, availability or hotel conditions. The Flask heuristic has not been evaluated with the same ranking protocol as the notebook models. It demonstrates a usable interface, not proof of real-world booking performance.

Notebook 01 has stale saved outputs, and the later notebooks lack saved execution outputs. A clean run in a documented environment is needed to reproduce the reported figures and retain the five-user example recommendations. The included charts are existing project artifacts, not newly generated results.

## 10. Conclusion and recommendation

Content-based filtering is the preferred experimental model because it has the strongest saved ranking metrics and the broadest catalogue coverage. The advanced SVD model predicts ratings but performs worse at retrieving the held-out hotel. Model complexity did not translate into better ranking in this dataset.

The Flask prototype shows how explicit preferences can support users who have no review history. The next step is to connect a validated ranking model to the interface, obtain data with genuine pseudonymous user identifiers and current price information, and repeat the evaluation using a clean temporal split. Those changes would make the recommendation results more meaningful for actual travellers.

## References

- Liu, J. (2017). [515K Hotel Reviews Data in Europe](https://www.kaggle.com/datasets/jiashenliu/515k-hotel-reviews-data-in-europe). Kaggle.
- [scikit-learn: TF-IDF vectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html).
- [scikit-learn: Cosine similarity](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.cosine_similarity.html).
- [Surprise: Matrix factorization algorithms](https://surprise.readthedocs.io/en/stable/matrix_factorization.html).
- [Surprise: KNN algorithms](https://surprise.readthedocs.io/en/stable/knn_inspired.html).

Project evidence: [cleaning notebook](notebooks/01_data_acquisition_and_cleaning.ipynb), [EDA and baseline](notebooks/02_EDA_and_baseline.ipynb), [content-based model](notebooks/03_content_based_filtering.ipynb), [advanced model and evaluation](notebooks/04_advanced_model_and_evaluation.ipynb), [Flask application](app/flask_app.py) and [saved metrics](data/cleaned/model_comparison.csv).
