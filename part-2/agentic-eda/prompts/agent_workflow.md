# How the coding agent was used (Part 2)

The assignment allows a coding agent if what it did is explained clearly. This file records the prompt, the steps the agent (Claude Code) took, and the decisions it made, so every result in the notebooks can be traced back.

## 1. Prompt given to the agent

> You are a data scientist, act like one. Your goal is to do EDA, visualization and data preparation and processing of popular Kaggle datasets that need to be cleaned and build models.
> Pick data sets one each: (i) tabular with a diverse set of data types, (ii) time series.
> For each: (a) detailed EDA and visualization, then detailed preprocessing and cleaning (auto EDA + manual insights allowed); (b) clustering and anomaly elimination, data imputation, all data-preparation steps including feature processing and feature selection; (c) build various ML models using AutoML — AutoViML.
> Use Kaggle datasets other than Airbnb and Traffic so the data is diverse, and store the project in part 2 of the repo.

## 2. What the agent did, step by step

| # | Step | What happened |
|---|---|---|
| 1 | Read the repo | Looked at the Part 1 notebooks and reports (Airbnb regression, Metro traffic time series, H2O AutoML) so Part 2 would be **different**, not a copy |
| 2 | Chose datasets | **Hotel Booking Demand** (classification, many data types, messy) and **Beijing PM2.5** (hourly time series with long gaps in the target). Reasons are in each notebook's intro |
| 3 | Profiled the raw data *before* designing the notebooks | Found the problems the cleaning plan is built around: target-leakage columns, 32k duplicates, `NULL` strings, a 94 %-missing column, impossible values (hotel); 214 gaps up to 155 h, zero readings, 0.965 lag-1 autocorrelation (PM2.5) |
| 4 | Built the environment | AutoViML 0.1.800 does not import on current libraries. Fixed in turn: NumPy/pandas binary mismatch, removed `IPython.core.display.display`, missing `networkx`, missing `pkg_resources`, removed `scipy.interp`, AutoViz's `plt.style.use("seaborn")` (patched with a style alias instead of downgrading matplotlib), and HoloViews failing on NumPy ≥ 1.25. Final pins: `part-2/requirements.txt` |
| 5 | Smoke-tested the tools | Ran AutoViML with all four `Boosting_Flag` values on a sample to learn its output format, and AutoViz to learn where it saves charts |
| 6 | Wrote and executed the notebooks | Each notebook was executed top to bottom; every number in the reports comes from those outputs |
| 7 | Wrote insights from the outputs | The insight cells were written after reading the executed outputs, then the notebooks were re-executed so text and numbers match |
| 8 | Wrote reports | `reports/` holds a step-by-step write-up per dataset with the figures |

## 3. Key judgement calls (the "data scientist" part)

**Hotel bookings**
- Dropped `reservation_status`, `reservation_status_date` (they record the outcome) and `assigned_room_type` (set at check-in). Keeping them would give near-perfect but useless models.
- Caught a less obvious leak after the first modelling run: `required_car_parking_spaces` was the top XGBoost feature. A check showed **all 7,416 bookings with a parking request were kept (0 % cancellations)**, which only happens if the field is recorded on arrival. It was removed and the notebook re-run, so the final scores are lower but honest.
- Removed exact duplicates. There is no booking ID, so they cannot be told apart from export duplicates, and with a random split they would land in both train and test.
- Imputation follows the reason a value is missing: a missing `agent` means "booked directly", so it becomes a flag rather than a mode fill; `company` (94 % missing) becomes a flag.
- Split before outlier removal, clustering and feature selection, so nothing is fitted on the test set. Isolation Forest anomalies are removed from **train only**.

**Beijing PM2.5**
- Imputation was chosen by **experiment**: real values were hidden in artificial gaps of 1–72 h and five methods were scored. Short gaps use interpolation; long gaps use the method that won the experiment.
- Spikes are not deleted blindly. A one-hour spike more than 3× both neighbours is treated as a sensor glitch, except on Chinese New Year (fireworks), when it is real.
- The model is never trained or scored on imputed targets; imputed values are only used as lag inputs.
- Evaluation is a chronological hold-out (all of 2014) against persistence and seasonal-naive baselines, because AutoViML's internal validation is not designed for time series.

## 4. Reproducing

```bash
cd part-2
uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r requirements.txt
cd agentic-eda/notebooks
../../.venv/bin/jupyter nbconvert --to notebook --execute --inplace 01_hotel_bookings_eda_automl.ipynb
../../.venv/bin/jupyter nbconvert --to notebook --execute --inplace 02_beijing_pm25_timeseries_eda_automl.ipynb
```

The notebooks download their data automatically into `agentic-eda/data/` (git-ignored).
