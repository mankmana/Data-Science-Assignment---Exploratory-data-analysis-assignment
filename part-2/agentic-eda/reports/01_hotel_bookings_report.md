# Hotel Booking Demand: Tabular EDA, Data Preparation and AutoViML Classification

Notebook: [`../notebooks/01_hotel_bookings_eda_automl.ipynb`](../notebooks/01_hotel_bookings_eda_automl.ipynb)

## Step 1: Dataset and Goal

I used the **[Hotel Booking Demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand)** dataset from Kaggle: 119,390 bookings for a City Hotel and a Resort Hotel in Portugal, arriving between 2015 and 2017, with 32 columns.

The goal is to **predict whether a booking will be cancelled, using only information known when the booking is made.** This is a binary classification task, chosen deliberately to differ from the Part 1 Airbnb price regression.

## Step 2: Data Types and Audit

The columns cover many data types:

- **Continuous:** `adr` (average daily rate) and `lead_time`.
- **Counts:** guests, nights, previous bookings.
- **Nominal categoricals:** meal, segment, channel, room, deposit, customer type.
- **High-cardinality categoricals:** `country` (177 values), `agent` (333), `company` (352).
- **Dates:** the arrival date split over four columns.
- **Outcome columns:** the reservation status and its date.

The audit found these problems:

| Issue | Finding |
|---|---|
| Missing values | `company` 94.3 %, `agent` 13.7 %, `country` 0.4 %, `children` 4 rows |
| Duplicates | **31,994 exact duplicates (26.8 %)**, mostly cancelled group blocks (58 % cancel rate vs 26 % for unique rows) |
| Invalid values | 1 negative ADR, 1 ADR of 5,400 €, 180 bookings with zero guests, `Undefined` labels |
| **Target leakage** | `reservation_status` maps 1:1 onto the target; `assigned_room_type` is set at check-in; **all 7,416 bookings with a parking request were kept (0 % cancelled)**, so parking is recorded at arrival |

![Missing values](../artifacts/hotel_bookings/figures/01_missing_values.png)

## Step 3: Automated EDA (AutoViz)

AutoViz detected the binary target, dropped `company` as low-information, and produced distribution, bar, box, scatter and heat-map charts ([folder](../artifacts/hotel_bookings/autoviz/is_canceled/)).

It also mis-typed some columns: it treated `agent` (an ID) as numeric and `lead_time` as categorical. That is why I defined the column types manually.

## Step 4: Manual EDA

- **Overall:** 37 % of bookings are cancelled. The City Hotel cancels more (41.7 %) than the Resort Hotel (27.8 %).
- **Lead time is the strongest single driver.** The cancel rate rises from 9.6 % for bookings made within 7 days to about 68 % for bookings made more than 9 months ahead.

![Lead time](../artifacts/hotel_bookings/figures/05_lead_time_vs_cancellation.png)

- **Non-refundable bookings cancel 99 % of the time.** These are group or agency blocks released in bulk. The Groups segment cancels 61 % of the time and direct bookings only 15 %.

![Categories](../artifacts/hotel_bookings/figures/04_cancel_rate_by_category.png)

- **Seasonality:**
  - Resort cancellations rise from 15 % in January to 33 % in summer, while its median ADR almost quadruples.
  - The City Hotel stays at 37–46 % cancellations all year.

![Seasonality](../artifacts/hotel_bookings/figures/06_seasonality.png)

- **Other drivers:**
  - More special requests mean fewer cancellations (33 % for none, 16 % for 3 or more).
  - One previous cancellation raises the rate to about 76 %.
  - Portuguese (domestic) guests cancel more often than foreign guests.

![History](../artifacts/hotel_bookings/figures/08_history_and_engagement.png)

## Step 5: Cleaning and Imputation

| Step | Rows after |
|---|---|
| Raw | 119,390 |
| Drop exact duplicates | 87,396 |
| Drop leakage columns (status, status date, assigned room, parking) | 87,396 |
| Drop `Undefined` segment/channel rows | 87,391 |
| Drop zero-guest bookings | 87,225 |
| Drop negative or absurd ADR | **87,223** |

Imputation follows the reason each value is missing:

- `children`: filled with 0, the most common value.
- `country`: filled with `"Unknown"`.
- `agent`: filled with `"0"` plus a `booked_via_agent` flag, because a missing agent means the guest booked directly.
- `company`: replaced by a `has_company` flag; the ID column was dropped.
- `meal = Undefined`: merged into `SC` (no meal package).

After cleaning, the cancel rate is **27.5 %** instead of 37 %, because the removed duplicates were mostly cancellations.

## Step 6: Feature Engineering

New features:

- `total_nights`, `total_guests`, `has_children`, `adr_per_guest`, `weekend_night_share`
- arrival date, day-of-week, weekend arrival, booking month, and cyclical month (sin/cos)
- `is_domestic`, `prev_cancel_ratio`, `was_on_waiting_list`, `booked_via_agent`, `has_company`

Encodings fitted on the training set only:

- `country` grouped into the top 20 countries plus `Other`.
- `agent` replaced by its booking frequency.

The calendar year was dropped so the model does not learn year-specific patterns.

## Step 7: Train/Test Split

I used a stratified 80/20 split: 69,778 training rows and 17,445 test rows.

The split happens **before** anomaly removal, clustering and feature selection, so none of those steps ever sees the test set.

## Step 8: Outliers and Anomaly Elimination

- **IQR check:** it would flag 34.6 % of `total_guests` values and every guest with a previous cancellation, which are normal bookings. So IQR is used only to describe the data, not to delete rows.
- **Isolation Forest** (contamination 1 %) flagged **698 training bookings**. Most are repeat corporate or complementary guests with dozens of previous stays and 0 € rates, or extreme multi-room resort bookings. These were **removed from training only**.

![Isolation Forest](../artifacts/hotel_bookings/figures/11_isolation_forest_anomalies.png)

## Step 9: Clustering (K-Means)

I clustered bookings on log-scaled, standardised profile features, without using the target. I chose K = 3 using the elbow and silhouette plots:

| Segment | Size | Profile | Cancel rate |
|---|---|---|---|
| Last-minute / short stays | 17,099 | booked about 12 days ahead, 1.6 nights, most repeat guests | **12 %** |
| Planned couples / solo | 44,889 | booked about 105 days ahead, 4.3 nights | 32 % |
| Families | 7,092 | children on every booking, highest ADR (155 €) | **35 %** |

The segment label became a feature, and AutoViML ranks it in its top 5.

![Segments](../artifacts/hotel_bookings/figures/13_kmeans_segments.png)

## Step 10: Feature Selection

I applied three filters to the 41 candidate features:

- **Near-constant check:** no features dropped.
- **Redundancy (|ρ| > 0.85):** 5 dropped. For example, week number vs month (ρ = 0.995) and previous cancellations vs `prev_cancel_ratio`.
- **Mutual information ≈ 0:** 8 calendar and waiting-list features dropped.

That leaves **29 features**. AutoViML's built-in SULOV and recursive XGBoost selection then kept 19.

![MI](../artifacts/hotel_bookings/figures/14_mutual_information.png)

## Step 11: AutoViML Models

I ran AutoViML four times, once per model family. Each run also builds side models and an ensemble. All scores below are on the 17,445 untouched test bookings:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **XGBoost** | **0.825** | 0.665 | 0.735 | **0.698** | **0.894** |
| CatBoost | 0.814 | 0.638 | 0.751 | 0.690 | 0.888 |
| Random Forest | 0.796 | 0.605 | 0.740 | 0.666 | 0.869 |
| Logistic Regression (L1) | 0.743 | 0.523 | 0.763 | 0.621 | 0.817 |
| Majority-class baseline | 0.725 | – | 0 | 0 | 0.5 |

![Models](../artifacts/hotel_bookings/figures/15_model_comparison.png)
![Best model](../artifacts/hotel_bookings/figures/16_best_model_diagnostics.png)

- XGBoost catches **73 % of cancellations** (3,528 of 4,801) and wrongly flags 14 % of bookings that were kept.
- **Top drivers:** domestic guest, deposit type, special requests, previous-cancellation ratio, K-Means segment, market segment.
- With the leaking parking column still included, ROC-AUC was 0.904. The final **0.894** is the honest score for predictions made at booking time.

Full leaderboard with all side models: [`../artifacts/hotel_bookings/leaderboard.csv`](../artifacts/hotel_bookings/leaderboard.csv)

## Step 12: Conclusions

1. **Cleaning changed the problem.** De-duplication and leakage removal (including the non-obvious parking field) were essential to get honest results.
2. **Each data type was handled for what it is:**
   - missing values that carry meaning became flags;
   - high-cardinality IDs became frequency or top-N encodings;
   - date parts became cyclical features.
3. **Clustering produced a top-5 predictive feature.** Isolation Forest removed atypical training profiles without touching the test set.
4. **AutoViML's XGBoost model is the best:** ROC-AUC 0.894, F1 0.70.
5. **Business reading:** risk is highest for long-lead, online-agency, non-refundable group bookings. It is lowest for direct bookings, repeat guests and guests who make special requests.
