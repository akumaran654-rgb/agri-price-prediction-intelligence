import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from pathlib import Path

st.set_page_config(page_title="Agri Price Intelligence", page_icon="🌱", layout="wide")
st.title("🌱 AI-Powered Agricultural Price Intelligence")
st.caption("Tomato & Onion • Market analytics • 7-day price forecasting")

DATA_PATH = Path(__file__).parent / "data" / "sample_market_prices.csv"

@st.cache_data
def load_sample():
    return pd.read_csv(DATA_PATH, parse_dates=["date"])

def validate_data(data):
    required = {"date", "crop", "market", "modal_price"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError("CSV missing required columns: " + ", ".join(sorted(missing)))
    data = data.copy()
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["modal_price"] = pd.to_numeric(data["modal_price"], errors="coerce")
    data = data.dropna(subset=["date", "crop", "market", "modal_price"])
    data = data[data["modal_price"] > 0]
    data["crop"] = data["crop"].astype(str).str.title()
    data["market"] = data["market"].astype(str)
    return data.sort_values("date")

def make_features(series):
    s = series.sort_values("date").copy()
    s["lag_1"] = s["modal_price"].shift(1)
    s["lag_7"] = s["modal_price"].shift(7)
    s["lag_14"] = s["modal_price"].shift(14)
    s["rolling_7"] = s["modal_price"].shift(1).rolling(7).mean()
    s["rolling_14"] = s["modal_price"].shift(1).rolling(14).mean()
    s["day_of_week"] = s["date"].dt.dayofweek
    s["month"] = s["date"].dt.month
    s["day_of_year"] = s["date"].dt.dayofyear
    return s.dropna()

FEATURES = ["lag_1", "lag_7", "lag_14", "rolling_7", "rolling_14",
            "day_of_week", "month", "day_of_year"]

def train_and_forecast(series, horizon=7):
    series = series.sort_values("date").reset_index(drop=True)
    featured = make_features(series)
    if len(featured) < 45:
        raise ValueError("At least 60 daily observations are recommended for a forecast.")
    split = max(1, int(len(featured) * 0.8))
    train, test = featured.iloc[:split], featured.iloc[split:]
    model = RandomForestRegressor(n_estimators=250, max_depth=10,
                                  min_samples_leaf=2, random_state=42,
                                  n_jobs=-1)
    model.fit(train[FEATURES], train["modal_price"])
    metrics = None
    if len(test):
        pred_test = model.predict(test[FEATURES])
        metrics = {
            "mae": mean_absolute_error(test["modal_price"], pred_test),
            "rmse": np.sqrt(mean_squared_error(test["modal_price"], pred_test))
        }
    # Refit on all available labelled observations before forecasting
    model.fit(featured[FEATURES], featured["modal_price"])
    history = list(series["modal_price"].astype(float))
    last_date = series["date"].max()
    forecasts = []
    for step in range(1, horizon + 1):
        next_date = last_date + pd.Timedelta(days=step)
        x = pd.DataFrame([{
            "lag_1": history[-1],
            "lag_7": history[-7],
            "lag_14": history[-14],
            "rolling_7": float(np.mean(history[-7:])),
            "rolling_14": float(np.mean(history[-14:])),
            "day_of_week": next_date.dayofweek,
            "month": next_date.month,
            "day_of_year": next_date.dayofyear
        }])
        value = max(0, float(model.predict(x[FEATURES])[0]))
        forecasts.append({"date": next_date, "predicted_price": round(value, 2)})
        history.append(value)
    return pd.DataFrame(forecasts), metrics

with st.sidebar:
    st.header("⚙️ Controls")
    uploaded = st.file_uploader("Upload your market-price CSV (optional)", type=["csv"])
    st.markdown("Required columns: `date`, `crop`, `market`, `modal_price`")
    st.caption("Sample data is illustrative, not live mandi pricing.")
    horizon = st.slider("Forecast horizon (days)", 1, 14, 7)

try:
    raw = pd.read_csv(uploaded) if uploaded is not None else load_sample()
    data = validate_data(raw)
except Exception as exc:
    st.error(f"Could not load data: {exc}")
    st.stop()

if data.empty:
    st.error("No valid price records found.")
    st.stop()

crops = sorted(data["crop"].unique().tolist())
markets = sorted(data["market"].unique().tolist())
c1, c2 = st.columns(2)
with c1:
    crop = st.selectbox("Select crop", crops, index=crops.index("Tomato") if "Tomato" in crops else 0)
with c2:
    market = st.selectbox("Select market", markets)

subset = data[(data["crop"] == crop) & (data["market"] == market)].sort_values("date")
if subset.empty:
    st.warning("No records for this crop and market.")
    st.stop()

try:
    forecast, metrics = train_and_forecast(subset, horizon)
except Exception as exc:
    st.error(str(exc))
    st.stop()

latest = subset.iloc[-1]
next_price = forecast.iloc[0]["predicted_price"]
change = ((next_price - latest["modal_price"]) / latest["modal_price"]) * 100
m1, m2, m3, m4 = st.columns(4)
m1.metric("Latest recorded price", f"₹{latest['modal_price']:,.0f}", "per quintal")
m2.metric("Next-day prediction", f"₹{next_price:,.0f}", f"{change:+.1f}%")
m3.metric("Forecast period", f"{horizon} days")
m4.metric("Records available", f"{len(subset):,}")

st.subheader(f"{crop} price forecast — {market}")
history_view = subset.tail(90)[["date", "modal_price"]].rename(columns={"modal_price": "Price"})
history_view["Type"] = "Historical"
future_view = forecast.rename(columns={"predicted_price": "Price"}).copy()
future_view["Type"] = "Predicted"
plot_data = pd.concat([history_view, future_view[["date", "Price", "Type"]]], ignore_index=True)
fig = px.line(plot_data, x="date", y="Price", color="Type",
              markers=True, labels={"date": "Date", "Price": "Price (INR/quintal)"})
fig.update_layout(legend_title_text="", hovermode="x unified")
st.plotly_chart(fig, use_container_width=True)

left, right = st.columns([1, 1])
with left:
    st.subheader("Predicted prices")
    st.dataframe(forecast.rename(columns={"date": "Date", "predicted_price": "Predicted INR/quintal"}),
                 use_container_width=True, hide_index=True)
with right:
    st.subheader("Model evaluation")
    if metrics:
        st.metric("Mean Absolute Error (MAE)", f"₹{metrics['mae']:,.1f}/quintal")
        st.metric("Root Mean Squared Error (RMSE)", f"₹{metrics['rmse']:,.1f}/quintal")
        st.caption("Evaluation uses a chronological hold-out set; results depend on the uploaded data.")
    else:
        st.info("More records are needed for hold-out evaluation.")

st.subheader("Market comparison")
latest_by_market = (data[data["crop"] == crop].sort_values("date")
                    .groupby("market", as_index=False).tail(1)
                    .sort_values("modal_price"))
compare_fig = px.bar(latest_by_market, x="market", y="modal_price",
                     labels={"market": "Market", "modal_price": "Latest recorded INR/quintal"},
                     title=f"Latest available {crop} price by market")
st.plotly_chart(compare_fig, use_container_width=True)

if change > 2:
    st.info("Trend signal: the model forecasts an increase. This is a statistical signal, not a guaranteed selling recommendation.")
elif change < -2:
    st.info("Trend signal: the model forecasts a decrease. This is a statistical signal, not a guaranteed selling recommendation.")
else:
    st.info("Trend signal: the model forecasts a relatively stable next-day price.")

st.caption("Academic prototype only. Predictions are estimates, not financial or agricultural guarantees. Replace the sample CSV with verified market data before real-world use.")
