# Part 2: EDA, Data Preparation and AutoML (AutoViML) on Two New Kaggle Datasets

Part 2 covers two datasets that differ from Part 1 (Airbnb and Metro traffic):

| | (i) Tabular | (ii) Time series |
|---|---|---|
| Dataset | [Hotel Booking Demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) | [Beijing PM2.5](https://archive.ics.uci.edu/dataset/381/beijing+pm2+5+data) (UCI, also on Kaggle) |
| Size | 119,390 bookings × 32 columns | 43,824 hourly rows × 13 columns |
| Task | Classify whether a booking will be cancelled (`is_canceled`) | Forecast PM2.5 one hour ahead |
| Main data problems | 27 % duplicates, target leakage, `NULL` strings, a 94 %-missing column, impossible values, high-cardinality IDs | Target missing in gaps of up to 6.5 days, sensor glitches vs real spikes, heavy tails |
| Best AutoViML model | **XGBoost: ROC-AUC 0.894, F1 0.70** | **CatBoost ensemble: RMSE 20.5 µg/m³, 6 % better than the persistence baseline** |

## What each notebook covers

Both notebooks follow the same structure, and each section ends with written insights:

1. **EDA and visualisation**
   - Automated EDA with **AutoViz**.
   - Manual, question-driven plots.
   - A data audit: types, missing values, duplicates, validity and leakage.
2. **Cleaning and preparation**
   - Duplicates, invalid values and leakage removal.
   - Imputation chosen per column. For the time series it was chosen by a *masking experiment*: known values were hidden and each method's error measured.
   - **Anomaly elimination**: IQR, Isolation Forest, and a Hampel filter for spikes.
   - **Clustering**: K-Means booking segments and weather regimes; each cluster label became a model feature.
   - Feature engineering, then **feature selection** (near-constant, correlation redundancy, mutual information).
3. **Modelling with AutoViML**
   - Four runs per dataset: Linear, Random Forest, XGBoost and CatBoost, each with side models and an ensemble.
   - Scored on an untouched test set: a stratified split for the hotels, the whole of 2014 for PM2.5.
   - Compared against baselines.

## Folder layout

```
part-2/
├── README.md                     ← this file
├── requirements.txt              ← pinned environment (AutoViML needs older library versions)
└── agentic-eda/
    ├── notebooks/
    │   ├── 01_hotel_bookings_eda_automl.ipynb          (executed, with outputs)
    │   └── 02_beijing_pm25_timeseries_eda_automl.ipynb (executed, with outputs)
    ├── reports/
    │   ├── 01_hotel_bookings_report.md                 ← step-by-step findings with figures
    │   └── 02_beijing_pm25_report.md
    ├── artifacts/
    │   ├── hotel_bookings/  figures/, autoviz/, leaderboard.csv
    │   └── beijing_pm25/    figures/, autoviz/, leaderboard.csv
    ├── prompts/agent_workflow.md                       ← how the coding agent was used, decisions made
    └── data/                                           ← downloaded automatically, git-ignored
```

## Use of a coding agent

As the assignment allows, the notebooks were built with a coding agent (Claude Code). [`agentic-eda/prompts/agent_workflow.md`](agentic-eda/prompts/agent_workflow.md) explains:
- the prompt;
- each step the agent took, including environment fixes needed for AutoViML;
- every data-science judgement call: leakage, duplicates, the imputation experiment, and keeping real anomalies.

Every number in the reports comes from the executed notebook outputs.

## How to run

```bash
cd part-2
uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r requirements.txt
cd agentic-eda/notebooks
../../.venv/bin/jupyter nbconvert --to notebook --execute --inplace 01_hotel_bookings_eda_automl.ipynb   # ~35 min
../../.venv/bin/jupyter nbconvert --to notebook --execute --inplace 02_beijing_pm25_timeseries_eda_automl.ipynb  # ~25 min
```

The notebooks were executed locally on Python 3.11. Each has a commented `pip install` cell for Google Colab; that path has **not** been tested.
