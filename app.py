"""Historical stock price analysis with the supplied LSTM."""

from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import streamlit as st
import yfinance as yf

MODEL = Path(__file__).with_name("Stock Prediction Model.keras")


@st.cache_resource
def load_network():
    from keras.models import load_model

    return load_model(MODEL, compile=False, safe_mode=True)


def compare(close, model):
    prices = close.dropna().astype(float)
    split = int(len(prices) * 0.8)
    if split < 100 or not np.isfinite(prices).all() or not prices.index.is_unique:
        raise ValueError("Provide at least 125 valid prices with unique dates.")
    if not prices.index.is_monotonic_increasing:
        raise ValueError("Prices must be in chronological order.")
    values = prices.to_numpy().reshape(-1, 1)
    scaler = MinMaxScaler().fit(values[:split])
    scaled = scaler.transform(values[split - 100 :]).ravel()
    x = np.lib.stride_tricks.sliding_window_view(scaled[:-1], 100)
    estimates = model.predict(x[..., None].astype("float32"), verbose=0)
    return pd.DataFrame(
        {
            "Actual": values[split:, 0],
            "LSTM": scaler.inverse_transform(estimates).ravel(),
            "Previous close": values[split - 1 : -1, 0],
        },
        index=prices.index[split:],
    )


def chart(data):
    fig, ax = plt.subplots(figsize=(11, 4), layout="constrained")
    data.plot(ax=ax, color=["#136a77", "#de662d", "#7356b4"])
    ax.set_ylabel("Price")
    ax.grid(alpha=0.18)
    st.pyplot(fig)
    plt.close(fig)


def main():
    st.title("Stock Price Prediction")
    st.caption("Historical comparison · 100-session LSTM · one step at a time")
    source = st.radio(
        "Price source", ["Yahoo Finance", "Synthetic demo"], horizontal=True
    )
    if source == "Yahoo Finance":
        symbol = st.text_input("Ticker", "MDB").strip().upper()
        if not re.fullmatch(r"[A-Z0-9.^=-]{1,20}", symbol):
            st.warning("Enter one ticker symbol.")
            return
        if not st.button("Load prices"):
            return
        try:
            data = yf.download(
                symbol,
                start="2015-03-01",
                end="2025-03-01",
                auto_adjust=True,
                progress=False,
                multi_level_index=False,
            )
            close = data["Close"].dropna().sort_index()
        except Exception:
            st.error(
                "Market data unavailable. Check the ticker or try the synthetic demo."
            )
            return
    else:
        dates = pd.bdate_range("2022-01-03", periods=500)
        close = pd.Series(
            100 + np.arange(500) * 0.04 + 5 * np.sin(np.arange(500) / 12),
            index=dates,
            name="Close",
        )
        st.info("Generated values for testing only.")
    if len(close) < 125:
        st.warning("Insufficient history. Try another ticker or the demo.")
        return
    with st.expander("Closing prices"):
        st.dataframe(close)
    for windows in [(50,), (50, 100), (100, 200)]:
        if len(close) >= max(windows):
            st.subheader(
                "Moving averages · " + " / ".join(map(str, windows)) + " sessions"
            )
            lines = close.to_frame("Close")
            for window in windows:
                lines[f"MA {window}"] = close.rolling(window).mean()
            chart(lines)
    if not MODEL.is_file():
        st.error("The Keras model is missing from the app directory.")
        return
    result = compare(close, load_network())
    st.subheader("Actual and predicted closes")
    st.caption(
        "The training history of these weights is unknown. This is a historical replay."
    )
    chart(result)
    st.dataframe(result)


if __name__ == "__main__":
    main()
