# Shopper Spectrum: Report

## 1. Data and cleaning
Source: `online_retail.csv`, 541,909 rows, 8 columns, 1 Dec 2022 to 9 Dec 2023, 38 countries.

| Step | Rows left | Rows removed |
|---|---|---|
| Raw data | 541,909 | |
| Missing CustomerID | 406,829 | 135,080 (24.9%) |
| Cancelled invoices (InvoiceNo starts with C) | 397,924 | 8,905 |
| Quantity <= 0 or UnitPrice <= 0 | 397,884 | 40 |
| Exact duplicate rows | 392,692 | 5,192 |

Clean data: 392,692 rows, 4,338 customers, 18,532 invoices.
Not in the brief but done: non-product stock codes (postage POST, manual M, DOT, bank charges, C2, PADS and similar) are removed from the product recommender and the product rankings, but kept in the customer spend totals, because postage is money the customer really paid.

## 2. Exploratory findings
* The United Kingdom accounts for about 90% of all invoices (89.8%), so the customer base is essentially UK retail plus a long tail of other countries.
* Revenue and invoice counts rise from September and peak in November (Christmas gifting). The last month in the data (December) is partial, it ends on the 9th. There are no invoices on Sundays.
* Invoice values and customer spend are both heavily right-skewed: the median customer spent about 669, the mean about 2,049, and the largest customer about 280,000.
* Figures: `outputs/01` to `outputs/06`.

## 3. RFM features
Recency = days from the customer's last purchase to the last date in the data (9 Dec 2023). Frequency = number of distinct invoices. Monetary = total of Quantity x UnitPrice.

| | mean | median | max | skewness |
|---|---|---|---|---|
| Recency (days) | 92 | 50 | 373 | 1.25 |
| Frequency | 4.3 | 2 | 209 | 12.07 |
| Monetary | 2,049 | 669 | 280,206 | 19.34 |

Frequency and Monetary are far too skewed for distance-based clustering, so the features are transformed with `log1p` and then standardised.
Without the transform, the best split of KMeans (k=2) puts 26 extreme customers in one cluster and 4,312 in the other, with a silhouette of 0.896 that looks excellent but only reflects those outliers. With the transform the split is 1,652 / 2,686 and the silhouette is 0.434.

## 4. Clustering
**Choosing k** (KMeans on log-scaled RFM):

| k | Silhouette | Davies-Bouldin | Inertia |
|---|---|---|---|
| 2 | 0.434 | 0.892 | 6,488 |
| 3 | 0.338 | 1.048 | 4,879 |
| 4 | 0.337 | 1.013 | 3,963 |
| 5 | 0.316 | 0.995 | 3,332 |
| 6 | 0.314 | 1.020 | 2,875 |

The elbow is gentle with no sharp bend. Silhouette is best at k=2 and nearly identical for k=3 and k=4. The brief asks for four business segments, and k=4 costs almost nothing in silhouette compared with k=3, so k=4 is used. This is a business choice supported by the metrics, not a point where the metrics clearly prefer 4.

**Algorithm comparison at k=4:**

| Method | Silhouette | Davies-Bouldin | Note |
|---|---|---|---|
| KMeans | 0.337 | 1.013 | chosen |
| Agglomerative (Ward) | 0.297 | 1.002 | no `predict` for new customers |
| Gaussian mixture | 0.175 | 1.705 | |
| DBSCAN eps=0.3 | 0.127 | 1.851 | 5 clusters, 15.7% of customers marked noise |
| DBSCAN eps=0.5 | 0.299 | 1.054 | only 2 clusters |

**Stability:** refitting on ten random 80% subsamples reproduces the full-data clusters with an adjusted Rand index of 0.93 on average, so the segments are not an accident of one random start.

**Segments** (named by a fixed rule on the cluster centres, see the notebook):

| Segment | Customers | Avg recency (days) | Avg purchases | Avg spend | Median spend | Share of revenue |
|---|---|---|---|---|---|---|
| High-Value | 699 (16.1%) | 11 | 13.9 | 8,194 | 3,750 | 64.5% |
| Regular | 1,178 (27.2%) | 70 | 4.1 | 1,815 | 1,352 | 24.1% |
| Occasional | 826 (19.0%) | 17 | 2.2 | 556 | 480 | 5.2% |
| At-Risk | 1,635 (37.7%) | 180 | 1.3 | 344 | 297 | 6.3% |

* 16% of customers bring about two thirds of the revenue, so losing a High-Value customer matters far more than losing an At-Risk one.
* At-Risk is the largest group (38% of customers) but only 6% of revenue; a win-back campaign is cheap to test but has a limited upside.
* The brief describes Occasional as having "older recency". In this data the oldest, least active group is At-Risk, and the low-activity group that bought recently is Occasional.
* The boundaries are soft (silhouette 0.34, see `outputs/08_cluster_scatter.png`). A customer near a boundary could reasonably belong to either neighbouring segment.

## 5. Recommender
**Design:** customer by product matrix (1 if the customer ever bought the product), 4,333 customers x 3,130 products, 1.95% filled. Products bought by fewer than 5 customers are excluded. Similarity between two products is the cosine of their customer columns. The app serves the 5 nearest neighbours of the chosen product.

**Offline evaluation** (hide one purchase per customer, recompute the similarities without it, check whether it comes back; 3 random seeds):

| Task | Item-based CF (cosine) | Most popular items | Random |
|---|---|---|---|
| Customer's other purchases in, hidden one in the top 10 (hit rate@10) | 0.175 | 0.042 | about 0.003 |
| One product in, top 5 out, another purchase of that customer hit (hit rate@5) | 0.057 | 0.021 | |

The recommender finds the hidden purchase about 4 times more often than the popularity baseline on the basket task and about 2.7 times more often on the single-product task, which is what the app does. The single-product hit rate is low in absolute terms (about 6%) because one product gives little information and the customer's other items could be any of dozens.

**Similarity measure:** cosine (as in the brief), cosine with heavy buyers down-weighted, Jaccard and raw co-occurrence counts were compared.

| Similarity | Basket hit rate@10 | Single-product hit rate@5 |
|---|---|---|
| Cosine (used) | 0.173 | 0.056 |
| Cosine, heavy buyers down-weighted | 0.188 | 0.054 |
| Jaccard | 0.194 | 0.055 |
| Raw co-occurrence count | 0.092 | 0.054 |

On the single-product task (what the app does) the first three are equal within noise, so cosine is kept. Jaccard is slightly better on the basket task. Raw counts are much worse on the basket task because they favour products everyone buys.

**What the results look like.** The neighbours of "REGENCY CAKESTAND 3 TIER" are matching tea set items (teacups, cake tins, teapot), and the neighbours of "WHITE HANGING HEART T-LIGHT HOLDER" are other hanging-heart and heart items. Catalogue coverage is high (the top-5 lists contain 95.8% of all products). One weakness: for mid-popularity items such as "PARTY BUNTING", best-sellers (the cake stand and the heart holder) show up among the neighbours, a known popularity bias of cosine similarity.

## 6. App
`app.py`, two tabs:
* **Product Recommendations:** type a product name, get five recommendations with similarity scores and how many customers bought each. If the name is not exact, it offers matches containing the words, or close spellings, as buttons. Three example products are one click away.
* **Customer Segmentation:** enter Recency, Frequency and Monetary, get the segment, what it means and a suggested action, and a table of typical customers per segment. Values above the training maximum show a warning.

The app was tested headless with Streamlit's test runner: an exact product, a partial name, a misspelt name and nonsense input, and five RFM inputs covering all four segments.

## 7. Method choices and alternatives

| Decision | Chosen | Why | Alternatives |
|---|---|---|---|
| Customers with no ID | Dropped | RFM and collaborative filtering need a customer; an ID cannot be guessed | Keep for product-level statistics, treat each invoice as a guest |
| Duplicate rows | Dropped | Repeated identical lines are most likely entry errors | Keep, some may be genuine repeated scans |
| Non-product codes | Out of recommender, kept in spend | They are not products, but postage is real spend | Remove everywhere, or keep everywhere |
| Frequency | Distinct invoices | The number of shopping trips | Count of lines, number of active days |
| Scaling | `log1p` then StandardScaler | Fixes skew of 12 to 19 so a few giants do not dominate | Winsorise or remove outliers, Yeo-Johnson or Box-Cox, quantile scores, MinMax scaling |
| Clustering | KMeans | Best silhouette, assigns new customers, easy to explain | Agglomerative, Gaussian mixture, DBSCAN or HDBSCAN (tried, worse), K-medoids, rule-based RFM quintile scores |
| k | 4 | Business segments requested, metrics nearly flat from 3 to 4 | k=2 (best silhouette), k=3 |
| Segment names | Rule on cluster centres | Reproducible if the model is retrained | Naming by hand after looking at the table |
| Recommender | Item-based CF, cosine, binary matrix | Matches the brief; no ratings; stable for item to item queries | User-based CF, matrix factorisation (SVD, ALS), association rules (Apriori, FP-growth), content-based on product descriptions, hybrid models |
| Minimum 5 customers per product | Kept | Rarely bought products look falsely similar to everything their few buyers bought | No threshold (hit rate was about the same), higher threshold |
| Evaluation | Hide one purchase, hit rate | Works without ratings and mirrors the app's use | Time-based split, precision@k, recall@k, NDCG, MAP |
| Serving | Precomputed top-20 neighbours | Small file (about 1 MB) and instant answers | Compute similarity on the fly, ship the full similarity matrix |

## 8. Limitations and next steps
* RFM ignores what customers buy, returns and country. Adding product categories or return rates could separate more useful groups.
* Cancelled orders were dropped, not netted against spend, so customers who return a lot look better than they are.
* The recommender is based on co-purchase only. It cannot recommend new products, ignores time (seasonal items are recommended in the wrong season), and shows popularity bias.
* Evaluation is offline with a random hold-out; an A/B test on real shoppers would be the real test.
* Next: a time-based split for the recommender evaluation, an ALS or SVD model to compare against, and a re-run of the segmentation each month to track customers moving between segments.
