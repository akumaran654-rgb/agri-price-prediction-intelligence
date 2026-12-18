# AI-Powered Agricultural Price Intelligence Platform

A runnable academic prototype for tomato and onion price analysis and short-term forecasting.

## Run on Windows

1. Install Python 3.10 or newer from https://www.python.org/downloads/
2. Extract this ZIP.
3. Open Command Prompt in the extracted `agri_price_intelligence` folder.
4. Create and activate a virtual environment (recommended):

   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```

5. Install packages:

   ```bash
   pip install -r requirements.txt
   ```

6. Start the application:

   ```bash
   streamlit run app.py
   ```

7. Streamlit will show a local address, usually http://localhost:8501. Open it in your browser.

## Included demonstration data

`data/sample_market_prices.csv` contains reproducible, synthetic example prices for:
- Tomato and Onion
- Chennai, Coimbatore and Madurai
- Daily records from 2023-01-01 to 2026-12-15

IMPORTANT: The included values are synthetic demonstration data. They are NOT live market rates and must not be presented as actual mandi prices.

## Use real data

Upload a CSV from the sidebar with these exact columns:

| Column | Meaning | Example |
|---|---|---|
| date | Observation date | 2026-12-15 |
| crop | Crop name | Tomato |
| market | Market/mandi name | Koyambedu |
| modal_price | Modal price in INR per quintal | 2500 |

Use verified historical market data, ideally daily observations over at least 6-12 months per crop and market. Ensure units are consistent.

## Model

The prototype uses Random Forest Regression with:
- Previous-day, 7-day and 14-day prices
- 7-day and 14-day rolling averages
- Day of week, month and day of year

It evaluates on a chronological 80/20 split and recursively predicts the selected forecast horizon. This is a baseline academic model; validate it against simple baselines (last-value and 7-day average) before claiming performance.

## Suggested final-year extensions

1. Connect a verified market-price data source or daily CSV ingestion.
2. Add weather and rainfall features from a reliable source.
3. Add farmer/retailer login and alert notifications.
4. Add transport distance and estimated logistics cost.
5. Add IoT storage temperature/humidity sensors to study post-harvest loss.
6. Compare Random Forest with XGBoost, ARIMA or Prophet using time-based validation.

## Limitations

The sample data is synthetic, so forecasts are for software demonstration only. The model does not know real supply, demand, arrivals, weather, transport disruption or government interventions unless those inputs are added. Do not use its output alone to decide when or where to sell produce.
