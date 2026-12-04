# Hotel Recommendation System (StayWell)

DSA 4060XA | Recommender Systems | Individual Project

StayWell recommends European hotels using historical Booking.com reviews and traveller preferences. The project compares a popularity baseline, content-based filtering, SVD and user-based collaborative filtering.

- [Live Flask website](https://hotel-recommender-system-phi.vercel.app)
- [Final project report](PROJECT_REPORT.md)
- [Evaluation results](data/cleaned/model_comparison.csv)

## Dataset

Source: [515K Hotel Reviews Data in Europe](https://www.kaggle.com/datasets/jiashenliu/515k-hotel-reviews-data-in-europe) by Jiashen Liu (2017), Kaggle, CC0.

| Measure | Committed cleaned dataset |
|---|---:|
| Derived reviewer IDs | 2,683 |
| Hotels | 745 |
| Rating interactions | 11,502 |
| Sparsity | 99.42% |
| Cities | London, Amsterdam, Paris, Barcelona, Milan, Vienna |

## Design decisions

**Why synthetic user IDs?** The dataset does not contain persistent reviewer IDs. I needed a user-item matrix to test collaborative filtering and SVD. The cleaning code hashes nationality and the first 80 characters of each positive and negative review into a deterministic ten-character ID. The ratings are real, but the identifiers are proxies. Different people may share an ID and the same person may receive several IDs. They cannot be treated as verified user histories or guaranteed anonymous identifiers.

**Why filter the data?** Users with only one review cannot supply both training and test interactions. The current cleaning code iteratively keeps derived users with at least two reviews and hotels with at least five. This removes most of the original dataset and can introduce selection bias.

**Why parse the tags and addresses?** Traveller type, trip purpose and city are useful for comparing hotels and collecting preferences in the website. The original data store these fields in text.

**Why use a Bayesian baseline?** An average score based on a small number of reviews is less reliable. Bayesian averaging moves hotels with few reviews towards the overall mean.

**Why content-based filtering?** With a 99.42% sparse matrix, user-to-user rating overlap is limited. Hotel features and review text provide another way to find related hotels. TF-IDF and cosine similarity are used to compare them.

**Why SVD and KNN?** SVD tests whether latent factors can learn useful rating patterns. KNN tests whether similar users provide useful recommendations. Both depend on the quality of the derived user histories.

**Why Flask?** The browser interface lets a new visitor specify preferences without creating an account. It uses a separate 60% Bayesian rating, 25% traveller-type match and 15% trip-type match heuristic. It is not the exact notebook CBF model.

## Results

Saved evaluation at K=10:

| Model | Hit rate | Precision | Recall | NDCG | Coverage | City diversity |
|---|---:|---:|---:|---:|---:|---:|
| Popularity | 0.0183 | 0.0018 | 0.0183 | 0.0091 | 0.0161 | 0.3990 |
| CBF | **0.0373** | **0.0037** | **0.0373** | **0.0171** | **0.6882** | 0.1110 |
| SVD | 0.0145 | 0.0015 | 0.0145 | 0.0071 | 0.1331 | 0.3550 |
| KNN-CF | 0.0082 | 0.0008 | 0.0082 | 0.0034 | 0.2097 | 0.4135 |

SVD rating-prediction results: RMSE 1.1998 and MAE 0.8715.

CBF has the best saved ranking metrics and coverage, but the hit rate is only 3.73%. The diversity measure is a city-count proxy, not standard pairwise ILD. The final report explains the trade-offs.

![Model comparison](data/cleaned/fig_model_comparison.png)

## Repository structure

```text
app/
  flask_app.py
  streamlit_app.py
  templates/index.html
data/cleaned/
  hotels_clean.csv
  hotel_stats.csv
  model_comparison.csv
  fig_*.png
notebooks/
  01_data_acquisition_and_cleaning.ipynb
  02_EDA_and_baseline.ipynb
  03_content_based_filtering.ipynb
  04_advanced_model_and_evaluation.ipynb
src/clean_data.py
index.py
requirements.txt
vercel.json
PROJECT_REPORT.md
```

## Run the website locally

Use Python 3.12. The cleaned data are already in the repository.

```bash
git clone https://github.com/Gunda-the-Peacefulman/Hotel-Recomender-System.git
cd Hotel-Recomender-System
python -m venv .venv
# Activate the virtual environment for your operating system.
python -m pip install -r requirements.txt
python app/flask_app.py
```

Open http://127.0.0.1:5000.

The root requirements file is intentionally limited to Flask deployment dependencies. For notebook experiments, use a separate environment; Surprise may require NumPy 1.x and a C/C++ build toolchain.

```bash
python -m venv .venv-research
# Activate the research environment first.
python -m pip install "numpy<2" pandas scipy scikit-learn matplotlib seaborn jupyter streamlit scikit-surprise
```

The research dependency command is a suggested environment, not a verified lockfile.

For the alternative prototype, run `streamlit run app/streamlit_app.py` in the research environment.

## Reproduce the experiments

1. Download Hotel_Reviews.csv from Kaggle and place it in data/raw/. The raw file is not committed because of its size.
2. Start Jupyter from the notebooks directory and run notebooks 01 to 04 in order. Notebook 01 rebuilds the cleaned CSV; back up the committed results first if comparing runs. Notebook 02 builds hotel statistics and the popularity baseline. Notebook 03 creates the personalized recommendations. Notebook 04 trains the advanced models and writes the evaluation table.
3. Alternatively, update the machine-specific ROOT path in src/clean_data.py before using the standalone cleaner.

The cleaning notebook contains an older saved output with 633 interactions. The committed cleaned CSV has 11,502 interactions, verified directly from that file. Later notebooks have no saved execution outputs. The older interpretation in notebook 04 also disagrees with the saved metrics CSV, which ranks CBF first. The report uses the committed CSVs and identifies these reproducibility gaps; the results need a fresh run to confirm them.

## Limitations

- Derived reviewer IDs do not reliably identify real people.
- 6,775 cleaned records have missing review dates, weakening the temporal holdout.
- London accounts for 60.5% of the cleaned interactions. Smaller cities and traveller groups may be underrepresented.
- The site uses rating-based budget estimates, not actual nightly rates. Hotel images are placeholders.
- The Flask ranking heuristic has not been evaluated using the notebook ranking protocol.

See [PROJECT_REPORT.md](PROJECT_REPORT.md) for the full methodology, results, responsible recommendation discussion and limitations.

## Sources and tools

The dataset is credited above. The project uses pandas, NumPy, scikit-learn, SciPy, Surprise, Matplotlib, Seaborn, Flask and Streamlit. Technical references are listed in the final report.
