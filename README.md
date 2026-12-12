# Stock Price Prediction Model

A Streamlit dashboard that compares historical closing prices with one-step predictions from a four-layer LSTM. A previous-close baseline shows how the network compares with simply carrying the last price forward.

![Python 3.11](https://img.shields.io/badge/Python-3.11-1f6eb3) ![Streamlit](https://img.shields.io/badge/UI-Streamlit-374151) ![TensorFlow](https://img.shields.io/badge/ML-TensorFlow-087e83)

## Features

- Retrieve adjusted closing prices for a single ticker through yfinance.
- Inspect 50-, 100- and 200-session moving averages where history permits.
- Run the bundled Keras model with 100 previous closes per prediction.
- Compare the model, observed price and previous close on matching dates.
- Run a deterministic synthetic example without a market data connection.

## Application Preview

![Streamlit chart and dated table comparing actual, LSTM and previous closing prices on generated data](preview.png)

The synthetic demo generates 500 observations and displays the final 100 predictions. The orange line follows the network output. The teal and blue lines show the generated series and its previous value.

## Prediction Flow

### Price History

1. Select **Synthetic demo** for a reproducible run, or choose **Yahoo Finance** and enter a ticker such as `MDB`.
2. For a ticker, click **Load prices**. The request starts on March 1, 2015 and ends before March 1, 2025.
3. Expand **Closing prices** to inspect the input. The dashboard requires at least 125 valid observations.

### Historical Replay

1. Fit a MinMax scaler to the earliest 80% of closes.
2. Form each input from the preceding 100 observed closes. The first window ends immediately before the final 20% begins.
3. Run the saved network and invert the scaling to recover price units.
4. Align predictions with their target dates. Compare each with the actual close and the preceding session’s close.

## Architecture

```mermaid
flowchart TD
    A[Yahoo Finance] --> C[Closing prices]
    B[Synthetic series] --> C
    C --> D[Moving averages]
    C --> E[Chronological split and scaling]
    E --> F[100-session windows]
    F --> G[Four LSTM layers and dense output]
    G --> H[Inverse scaling]
    C --> I[Actual and previous close]
    I --> J[Aligned chart and table]
    H --> J
    D --> K[Streamlit dashboard]
    J --> K
```

## Technology Stack

- Python 3.11 and Streamlit
- TensorFlow 2.18.1 and Keras 3.9.0
- NumPy, pandas and scikit-learn
- Matplotlib and yfinance

## Installation and Execution

```sh
git clone https://github.com/sanchit2905/stockpredictionmodel.git
cd stockpredictionmodel
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python -m streamlit run app.py --server.address 127.0.0.1
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. Open the local URL printed by Streamlit. The first run loads TensorFlow and the saved network. If the data provider is unavailable, switch to the synthetic demo.

## Model and Evaluation

The model accepts batches shaped `(samples, 100, 1)`. Four LSTM layers alternate with dropout before a dense output. The dashboard runs inference only.

The supplied archive contains no training script, fitted scaler or training dates. The replay fits a new scaler to the earlier observations. The weights may have seen some displayed dates during training, so the chart cannot establish out-of-sample performance. Each step uses observed history. No multi-day forecast or trading return is implied.

## Project Structure

```text
stockpredictionmodel/
├── app.py                        Dashboard, windowing and inference
├── Stock Prediction Model.keras  Saved network and weights
├── test_app.py                   Scaling, alignment and inference tests
├── preview.png                   Synthetic replay
├── requirements.txt
└── README.md
```

## Security

Load model files only from trusted sources. The app uses Keras safe mode and resolves the model relative to the script. Ticker requests go to Yahoo Finance. The repository contains no downloaded market history.

## Author

Sanchit Narang · Portfolio version

B.Tech - Artificial Intelligence & Machine Learning

Original project and model source — [Ayesha Khurana, Stock Price Prediction](https://github.com/ayeshakhurana/Stock-Price-Prediction/tree/8af5e949eb04f81c172de100cb410141625bba1f). This version preserves the supplied weights and updates the replay, price scaling and comparison charts.
