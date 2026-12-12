# HDB Resale Price Analysis & Prediction

What drives the price of a resale HDB flat in Singapore, and how accurately can we predict it?

This project analyses every HDB resale transaction since January 2017 (public data from data.gov.sg), explores how town, flat type, floor level and remaining lease affect price, and compares machine-learning models that estimate a flat's resale price.

## Business questions

1. How have resale prices moved since 2017?
2. Which towns are the most and least expensive, both in total price and per square metre?
3. How much does remaining lease reduce a flat's value?
4. Do higher floors command a premium?
5. Can a model predict resale price within a useful margin of error?

## Data

| | |
|---|---|
| Source | [HDB Resale Flat Prices (Jan 2017 onwards), data.gov.sg](https://data.gov.sg/datasets/d_8b84c4ee58e3cfc0ece0d773c8ca6abc/view) |
| Granularity | One row per resale transaction |
| Key columns | month, town, flat_type, storey_range, floor_area_sqm, flat_model, lease_commence_date, remaining_lease, resale_price |

The raw data is not committed to this repo. `src/download_data.py` fetches it.

## Approach

1. **Cleaning** (`src/prepare.py`): parse remaining lease ("61 years 04 months" → 61.33), convert storey ranges to midpoints, and remove duplicates and invalid rows.
2. **Feature engineering**: flat age, price per sqm, region (North / North-East / East / West / Central), months since start (to capture the market trend).
3. **EDA** (`src/eda.py`): price trend, town ranking, flat-type spread, lease decay, floor premium.
4. **Modelling** (`src/train.py`): a baseline (median price by flat type) compared against Linear Regression, Random Forest and XGBoost.
   - **Time-based split**: the models train on older sales and are tested on the most recent 12 months. A random split would let the model "see the future" and overstate accuracy.
   - Metrics: MAE, RMSE, MAPE, R².

## Results

<!-- Fill this in after running src/train.py (numbers come from reports/model_results.csv) -->

| Model | MAE (S$) | MAPE (%) | R² |
|---|---|---|---|
| Baseline (median by flat type) | | | |
| Linear Regression | | | |
| Random Forest | | | |
| XGBoost | | | |

![Price trend](reports/figures/01_price_trend.png)
![Price by town](reports/figures/02_price_by_town.png)
![Lease vs price](reports/figures/04_lease_vs_price_sqm.png)
![Actual vs predicted](reports/figures/06_actual_vs_predicted.png)
![Feature importance](reports/figures/07_feature_importance.png)

## Key insights

<!-- Write 3–5 bullets in plain English once you've looked at the charts, e.g.:
- Median resale price rose X% between 2017 and 2025.
- Flats with < 60 years of lease left sell at roughly S$X less per sqm.
- Each extra ~3 floors adds about S$X per sqm.
- The best model predicts within ~X% of the actual price on unseen recent sales.
-->

## How to run

```bash
git clone https://github.com/<your-username>/hdb-resale-price-analysis.git
cd hdb-resale-price-analysis
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
./run_all.sh            # or run the four scripts in src/ one by one
```

## Project structure

```
├── data/
│   ├── raw/            # downloaded CSV (git-ignored)
│   └── processed/      # cleaned CSV (git-ignored)
├── reports/
│   ├── figures/        # charts produced by eda.py and train.py
│   ├── model_results.csv
│   └── town_summary.csv
├── src/
│   ├── download_data.py
│   ├── prepare.py
│   ├── eda.py
│   └── train.py
├── requirements.txt
└── run_all.sh
```

## Next steps

- Add distance to the nearest MRT station and to the CBD (using OneMap geocoding).
- Build a small Streamlit app where users enter flat details and get a price estimate.
- Tune XGBoost with cross-validation and explain predictions with SHAP.

## Author

Anirudh Sriram, MSc Data Science & Machine Learning, NUS
