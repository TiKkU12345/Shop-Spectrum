# Shopper Spectrum: Customer Segmentation and Product Recommendations
Live app: https://shop-spectrum.streamlit.app/

Two things built from one year of online retail transactions (Dec 2022 to Dec 2023, 541,909 raw rows):

1. **Customer segmentation.** RFM (Recency, Frequency, Monetary) features, log-transformed and clustered with KMeans into four segments: High-Value, Regular, Occasional, At-Risk.
2. **Product recommendations.** Item-based collaborative filtering (cosine similarity on the customer by product purchase matrix).

Both are served by a Streamlit app.

## Screenshots
**Product Recommendations** (input: PARTY BUNTING)

![Product recommendations tab](screenshots/recommendations.png)

**Customer Segmentation** (input: Recency 5, Frequency 20, Monetary 900)

![Customer segmentation tab](screenshots/segmentation.png)

## Files
| Path | What it is |
|---|---|
| `notebooks/shopper_spectrum.ipynb` | Whole analysis with outputs: cleaning, EDA, RFM, clustering, recommender, evaluation, model export |
| `app.py` | Streamlit app (Product Recommendations tab, Customer Segmentation tab) |
| `models/` | Trained artefacts written by the notebook (scaler, KMeans, segment info, recommender neighbours) |
| `outputs/` | Figures and `results_summary.json` |
| `REPORT.md` | Findings, results and the reasoning behind each method choice |
| `screenshots/` | Images used in this README |
| `data/online_retail.csv` | Not in the repo, put it here to re-run the notebook |

## Run
```
pip install -r requirements.txt
streamlit run app.py
```
To retrain, put `online_retail.csv` in `data/` and run the notebook from top to bottom (about half a minute).

## Results
| | |
|---|---|
| Clean data | 392,692 rows, 4,338 customers, 18,532 invoices |
| Clustering | KMeans, k=4, silhouette 0.337, Davies-Bouldin 1.01, stability (adjusted Rand index over 80% subsamples) 0.93 |
| Recommender | 3,130 products; hit rate@10 of 0.175 against 0.042 for "most popular" when hiding one purchase per customer |

| Segment | Customers | Avg recency (days) | Avg purchases | Avg spend | Share of revenue |
|---|---|---|---|---|---|
| High-Value | 699 (16%) | 11 | 13.9 | 8,194 | 64.5% |
| Regular | 1,178 (27%) | 70 | 4.1 | 1,815 | 24.1% |
| Occasional | 826 (19%) | 17 | 2.2 | 556 | 5.2% |
| At-Risk | 1,635 (38%) | 180 | 1.3 | 344 | 6.3% |

## Limitations
* About a quarter of the raw rows have no `CustomerID` and cannot be used for customer-level work.
* The recommender only knows what was bought together. It cannot recommend brand new products, and very popular products appear as neighbours of many items.
* Segment boundaries are soft (silhouette 0.34); the labels describe tendencies.
