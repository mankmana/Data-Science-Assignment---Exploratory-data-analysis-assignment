# Beijing PM2.5 — Time-Series EDA, Data Preparation and AutoViML Forecasting

Notebook: [`../notebooks/02_beijing_pm25_timeseries_eda_automl.ipynb`](../notebooks/02_beijing_pm25_timeseries_eda_automl.ipynb)

## Step 1: Dataset and Goal

I used the **Beijing PM2.5 dataset** ([UCI #381](https://archive.ics.uci.edu/dataset/381/beijing+pm2+5+data), also on Kaggle). It contains hourly PM2.5 readings from the US Embassy plus weather from Beijing airport, 2010–2014, 43,824 rows.

The goal is to **forecast PM2.5 one hour ahead** using only information available at the current hour. Models are evaluated on all of 2014, which is never seen during training.

The dataset differs from Part 1's traffic data in two ways: the *target itself* has long gaps, and the weather variables include a cumulative wind speed and a categorical wind direction.

## Step 2: Data Audit

- The hourly timeline is complete: 43,824 of 43,824 timestamps, no duplicates.
- PM2.5 is missing for **2,067 hours (4.7 %)**, and how long each gap lasts matters more than the total count:

| Gap length | Gaps | Share of missing hours |
|---|---|---|
| 1 h | 112 | 5 % |
| 2–6 h | 46 | 7 % |
| 7–24 h | 36 | 23 % |
| 25–72 h | 13 | 31 % |
| > 72 h | 7 | 34 % |

- Missingness is mostly in 2010–2012; 2013–2014 are about 99 % complete.
- Validity checks found 2 readings of exactly 0 (sensor dropout) and 1 row where dew point is above temperature (impossible). The 125 readings above 500 µg/m³ are extreme but real pollution events.

![Missingness](../artifacts/beijing_pm25/figures/01_missingness.png)

## Step 3: Automated EDA (AutoViz)

AutoViz produced distribution, scatter, heat-map and time-series charts in 8 seconds. Its automatic typing labelled continuous dew point as *categorical*, so I defined the column types manually instead.

Charts: [`../artifacts/beijing_pm25/autoviz/pm25/`](../artifacts/beijing_pm25/autoviz/pm25/)

## Step 4: Manual EDA

- On **51.8 % of days** the mean exceeds China's 24-h standard (75 µg/m³).
- PM2.5 is right-skewed; `log1p` makes it roughly symmetric.

![Series](../artifacts/beijing_pm25/figures/02_full_series.png)

- **Seasonality:** pollution is worst in the winter heating season and lowest on spring/summer afternoons. There is no weekly cycle.

![Hour x month](../artifacts/beijing_pm25/figures/05_hour_month_heatmap_and_years.png)

- **Weather drives pollution:**
  - North-west wind brings clean air; calm or south-east wind traps pollution.
  - PM2.5 falls as wind speed rises and rises with dew point (humidity).

![Weather](../artifacts/beijing_pm25/figures/06_weather_relationships.png)

- **STL decomposition:** there is no long-term trend. The annual cycle explains ~28 % of variance, and **72 % is short-term weather episodes**.
- **ACF:** lag-1 ≈ 0.96, lag-24 ≈ 0.40, lag-168 ≈ 0.

![ACF](../artifacts/beijing_pm25/figures/09_acf_pacf.png)

## Step 5: Cleaning

- Zero readings were set to missing (2 rows).
- Dew point was clipped to temperature (1 row).
- The 24 leading hours with no reading were trimmed.
- The original observations were kept in a separate column, so every model is scored only on real measurements.

## Step 6: Imputation by Experiment

I hid known values in artificial gaps of 1–72 hours and compared five imputation methods:

| Gap | Forward fill | Linear | Seasonal profile | Weather model | **Blend** |
|---|---|---|---|---|---|
| 1 h | 12.6 | **8.6** | 63.1 | 30.2 | 17.7 |
| 6 h | 25.9 | **17.2** | 55.3 | 27.0 | 18.6 |
| 12 h | 37.5 | 22.4 | 49.5 | 28.3 | **22.1** |
| 24 h | 45.2 | 35.0 | 54.4 | 33.7 | **28.7** |
| 72 h | 96.2 | 60.4 | 77.6 | 49.3 | **45.2** |

*(MAE in µg/m³)*

**Policy:** gaps of ≤ 6 h use linear interpolation (252 hours). Longer gaps use the **blend of linear interpolation and a weather-based gradient-boosting model** (1,793 hours). Every imputed hour is flagged.

![Imputation](../artifacts/beijing_pm25/figures/10_imputation_experiment.png)
![Example](../artifacts/beijing_pm25/figures/11_imputation_example.png)

## Step 7: Anomaly Detection and Elimination

- **Hampel filter + isolation rule:** a reading counts as a one-hour spike if it is more than 3× *both* of its neighbours. 9 such spikes were found:
  - **8 are sensor glitches.** They were replaced by interpolation and excluded as targets.
  - **1 was kept:** a spike on the night of Chinese New Year 2011 (fireworks).
- **Isolation Forest (0.5 %, 219 hours):** these are rainy, windy summer storms with *low* pollution. They are real weather, so they were kept.

![Spikes](../artifacts/beijing_pm25/figures/12_spike_examples.png)

## Step 8: Clustering — Weather Regimes

K-Means on weather only (K = 4, silhouette 0.38), fitted on 2010–2013:

| Regime (weather) | Share of hours | Median PM2.5 |
|---|---|---|
| NW wind, cold, dry | 33 % of hours | **32** |
| NE wind | 11 % | 55 |
| SE wind, warm, humid | 35 % | 93 |
| Calm / variable | 21 % | **100** |

PM2.5 was not used in the clustering, yet the regimes differ threefold in pollution. The regime label was added as a feature.

![Regimes](../artifacts/beijing_pm25/figures/14_weather_regimes.png)

## Step 9: Feature Engineering and Selection

I built 43 features:
- PM2.5 lags (1–48 h), rolling means, standard deviations and maxima, an exponentially weighted mean, and momentum (recent changes).
- Current weather and its 3-hour changes, dew-point depression, wind change and north-west wind share.
- Cyclical hour/month encodings, the weather regime, and imputation flags.

Selection, fitted on training years only:
- **Redundancy (|ρ| > 0.95):** 7 dropped.
- **Mutual information ≈ 0:** 6 dropped (day-of-week, weekend, rain/snow hours, …).
- **Result: 30 features.** AutoViML's SULOV + recursive XGBoost reduced these to 18.

![MI](../artifacts/beijing_pm25/figures/15_mutual_information.png)

## Step 10: AutoViML Models

- Training data: 2010–2013 (33,039 hours).
- Test data: 2014 (8,659 hours).
- AutoViML was run four times (Linear, Random Forest, XGBoost, CatBoost), each with side models and an ensemble.

| Model | RMSE | MAE | Skill vs persistence |
|---|---|---|---|
| **CatBoost run – ensemble** | **20.53** | **11.32** | **+5.8 %** |
| CatBoost (main) | 20.75 | 11.47 | +4.8 % |
| Linear SVR (main) | 21.12 | 11.53 | +3.1 % |
| XGBoost (main) | 21.20 | 12.07 | +2.7 % |
| Persistence baseline | 21.79 | 11.87 | 0 |
| Random Forest (main) | 29.69 | 19.04 | −36 % |
| Seasonal naive baseline | 99.04 | 67.48 | −354 % |

![Models](../artifacts/beijing_pm25/figures/16_model_comparison.png)
![Forecast](../artifacts/beijing_pm25/figures/17_forecast_examples.png)

Full leaderboard: [`../artifacts/beijing_pm25/leaderboard.csv`](../artifacts/beijing_pm25/leaderboard.csv)

## Step 11: Conclusions

1. **Data preparation was decided by evidence.**
   - The imputation method depends on gap length, chosen by experiment.
   - Anomaly handling removes sensor glitches but keeps real events (fireworks, storms).
2. **Meteorology controls Beijing air quality.** Weather-only clusters separate clean from polluted air.
3. **The best model (CatBoost ensemble) beats persistence by ~6 %.**
   - Every model shows R² ≈ 0.95, but persistence alone already scores 0.946, so R² hides how small the gain is.
   - At a one-hour horizon the current value contains most of the information.
4. **Next steps:**
   - Forecast 6–24 h ahead, where weather features should add more value.
   - Use weather forecasts as inputs.
   - Validate with a rolling-origin approach (train on all data up to a date, test on the period after it, then move that date forward and repeat).
