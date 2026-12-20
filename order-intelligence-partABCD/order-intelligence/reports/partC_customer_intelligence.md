# Part C: Customer Segmentation, Anomaly Detection, and Restaurant Recommendation

## 1. Customer Segmentation (K-Means, Elbow, and Dunn Index)

The four behavioural features of `data/customers.csv` (`monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share`) were standardised with `StandardScaler` and clustered with `KMeans(n_init=10, random_state=42)` for $K = 2$ to $7$. The Dunn index was computed directly from its definition (minimum inter-cluster Euclidean distance divided by maximum intra-cluster Euclidean distance).

| $K$ | WCSS (Inertia) | Dunn Index | 
| ----- | ----- | ----- | 
| 2 | 3,587.04 | 0.17405 | 
| 3 **(chosen)** | 900.64 | 0.33418 | 
| 4 | 811.79 | 0.01084 | 
| 5 | 741.75 | 0.01377 | 
| 6 | 702.15 | 0.02817 | 
| 7 | 667.21 | 0.02817 | 

**Choice of** $K = 3$**:** WCSS drops steeply from $K=2$ (`3,587.0`) to $K=3$ (`900.6`, a `74.9%` reduction), then flattens into diminishing returns for $K \ge 4$ (`811.8` at $K=4$), forming a sharp elbow at $K=3$. Simultaneously, the Dunn index peaks at $K=3$ (`0.33418`, higher than both $K=2$ and every $K \ge 4$), confirming that three clusters maximise separation relative to intra-cluster diameter.

## 2. Segment Profiles and PCA Dimensionality Reduction

### Unscaled Segment Profiles and Actions ($K = 3$)

| Segment Name | Size (`n`, `%`) | Monthly Orders | Avg Order Value (INR) | Promo Share | Late-Night Share | Recommended Action | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| **Occasional Value Diners** | 842 (46.8%) | 3.06 | 280.62 | 0.101 | 0.054 | Introduce a low-threshold monthly loyalty pass (e.g., free delivery after 4 orders/month) to lift order frequency without heavy discounting. | 
| **Promo-Driven Frequent Orderers** | 620 (34.4%) | 9.01 | 421.31 | 0.451 | 0.097 | Shift from flat blanket coupons to targeted bundle or minimum-basket promos to protect margin while retaining high weekly frequency. | 
| **High-Spend Late-Night Loyalists** | 338 (18.8%) | 5.08 | 647.27 | 0.150 | 0.402 | Prioritise late-night rider allocation (after 10 PM) and offer priority dispatch / curated premium restaurant collections to safeguard high-AOV retention. | 

### PCA Explained Variance (Four Standardised Behavioural Features)

| Component | Explained Variance Ratio | Cumulative Variance Ratio | 
| ----- | ----- | ----- | 
| PC1 | 0.534105 | 0.534105 | 
| PC2 | 0.404573 | 0.938679 | 
| PC3 | 0.033699 | 0.972378 | 
| PC4 | 0.027622 | 1.000000 | 

* **Sum of explained-variance ratios:** `1.000000` (verified equal to `1.0` within `1e-6`).

* **Components required for >= 95% variance:** **`3`** components (`97.24%` cumulative variance).

### Cluster Centroids in 2D PCA Space

| Segment Name | PC1 | PC2 | 
| ----- | ----- | ----- | 
| Occasional Value Diners | \-1.5106 | +0.0398 | 
| Promo-Driven Frequent Orderers | +1.2697 | \-1.2700 | 
| High-Spend Late-Night Loyalists | +1.4340 | +2.2305 | 

**Limitation of PCA for these data:** PCA projects customers onto linear, orthogonal variance-maximising axes, so truncating to two components discards variance in PC3–PC4 that can still separate niche behavioural traits. In addition, each principal component mixes all four behavioural metrics with different weights, making PCA coordinates harder for marketing teams to act on directly than raw thresholds on order frequency, basket value, promo share, and late-night share.

## 3. Anomaly Detection Against `anomaly_truth.csv`

All `11,960` cleaned orders (`data/train.csv` + `data/test.csv`, with missing numeric values median-imputed) were scored against `data/anomaly_truth.csv` (`120` injected anomalies present after Part A impossible-row removal).

| Method | Flagged Count | True Positives | Precision | Recall | F1 | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| (a) Z-score (\` | z | \> 3`on`order_value_inr\`) | 120 | 120 | 1.0000 | 
| (b) IQR rule (`1.5 * IQR` on `order_value_inr`) | 156 | 120 | 0.7692 | 1.0000 | 0.8696 | 
| (c) Isolation Forest (`contamination=0.01`, 5 features) | 120 | 119 | 0.9917 | 0.9917 | 0.9917 | 

## 4. Isolation Forest Contamination Sensitivity and Deployment Decision

| Contamination | Flagged Count | True Positives | Precision | Recall | F1 | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| `0.005` | 60 | 60 | 1.0000 | 0.5000 | 0.6667 | 
| `0.010` | 120 | 119 | 0.9917 | 0.9917 | 0.9917 | 
| `0.020` | 240 | 120 | 0.5000 | 1.0000 | 0.6667 | 

### Deployment Recommendation and Z-Score Limits

Deploy the **Z-score rule** (or **Isolation Forest at `contamination=0.01`** if multivariate basket-distance signals are needed) — on our table, the Z-score rule achieves the highest F1 (`1.0000`, precision `1.0000`, recall `1.0000`), outperforming IQR (`F1=0.8696`) and Isolation Forest (`F1=0.9917`). Normally, z-scores fail under heavy skew or when abundant extreme outliers inflate the sample mean and standard deviation (masking). Although `order_value_inr` is strongly right-skewed (Part A skewness `10.4535`), masking does not defeat the rule here because anomalies are only \~1% of orders and lie far above normal baskets (INR 14,000–40,000 vs. median \~INR 600).

## 5. Item-Based Collaborative Filtering (`interactions.csv`)

* **Matrix sparsity:** `interactions.csv` contains `19,694` ratings across `2,996` active users (`3,000` panel users) and `80` restaurants — sparsity is **`91.79%`** on the 3,000 x 80 panel (`91.78%` over the 2,996 active users).

* **Neighbour prediction rule:** Using an 80/20 random split (`seed=42`), user ratings are mean-centred on training ratings only, and item-item cosine similarity is computed across restaurant columns (unrated entries = `0`). For user $u$ and restaurant $i$, we keep at most `10` restaurants rated by $u$ with strictly positive similarity to $i$ (ties broken by smaller `restaurant_id`) and predict $\bar{r}_u + \frac{\sum s_{ij}(r_{uj} - \bar{r}_u)}{\sum \vert{}s_{ij}\vert{}}$, falling back to $\bar{r}_u$ if no positive-similarity neighbour exists or the global training mean if $u$ has no training ratings.

| Predictor (20% Held-Out Ratings, `seed=42`) | Test RMSE | 
| ----- | ----- | 
| (i) Global-mean predictor (`2.9384`) | 1.1751 | 
| (ii) Item-based collaborative filtering (top-10 positive neighbours) | 1.0055 | 

**Comparison:** The item-based collaborative filter achieves a lower test RMSE (`1.0055` vs. `1.1751`), because even at `91.79%` sparsity, each of the 80 restaurants accumulates roughly 200 training ratings—enough co-rating overlap to capture shared cuisine preferences and shift predictions away from the flat global average.

### Top-5 Unrated Restaurant Recommendations (Refit on All `interactions.csv` Ratings)

Ordered by predicted rating (rounded to 6 decimals, descending) with ties broken by smaller `restaurant_id` ascending. Every restaurant already rated by that user in `interactions.csv` is excluded.

#### User 1 (`7` historical ratings, user mean = `2.1429`)

| Rank | `restaurant_id` | Cuisine | Predicted Rating | 
| ----- | ----- | ----- | ----- | 
| 1 | 71 | Chinese | 2.469076 | 
| 2 | 58 | Chinese | 2.343936 | 
| 3 | 56 | Biryani | 2.288605 | 
| 4 | 46 | Biryani | 2.282392 | 
| 5 | 6 | Chinese | 2.278685 | 

#### User 2 (`6` historical ratings, user mean = `3.0000`)

| Rank | `restaurant_id` | Cuisine | Predicted Rating | 
| ----- | ----- | ----- | ----- | 
| 1 | 42 | Biryani | 4.781524 | 
| 2 | 68 | Biryani | 4.723649 | 
| 3 | 10 | Chinese | 4.698831 | 
| 4 | 8 | Chinese | 4.680101 | 
| 5 | 59 | Biryani | 4.644614 | 

#### User 3 (`3` historical ratings, user mean = `2.6667`)

| Rank | `restaurant_id` | Cuisine | Predicted Rating | 
| ----- | ----- | ----- | ----- | 
| 1 | 1 | Desserts | 4.000000 | 
| 2 | 11 | Pizza | 4.000000 | 
| 3 | 12 | Pizza | 4.000000 | 
| 4 | 13 | Pizza | 4.000000 | 
| 5 | 14 | Desserts | 4.000000 | 
