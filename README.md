# Microsoft Stock Forecast

Jupyter notebook project that explores historical Microsoft (MSFT) daily prices and trains a stacked LSTM model in TensorFlow/Keras to forecast future price behavior from past sequences.

## What’s in the notebook

- **Data loading & cleaning** — CSV with OHLCV and ticker; dates parsed and sorted.
- **Exploratory analysis** — summary statistics, time series plots of close price, and moving averages (20 / 50 / 200 day).
- **Feature preparation** — values scaled with `StandardScaler`; sliding **60-day windows** turned into sequences for the LSTM (the model uses multiple columns per timestep, not only close).
- **Train / test split** — **80% / 20%** chronological split; sequences built separately on train and test portions.
- **Model** — `Sequential`: two LSTM layers (64 units each), **Dropout 0.2** after each LSTM, then a **Dense(1)** head; **Adam** optimizer, **MSE** loss.
- **Training** — example run uses **20 epochs**, **batch size 32**, with validation on the test sequences.
- **Evaluation & forecasting** — test-set predictions, direction-style accuracy on returns, plots of actual vs predicted, and **multi-step ahead** forecasts by rolling the last window forward.

## Requirements

- Python 3.x  
- `tensorflow` (with `keras`)  
- `pandas`, `numpy`  
- `scikit-learn`  
- `matplotlib`, `seaborn`  
- Jupyter (or VS Code / Cursor with Jupyter support)


## Data

The notebook expects a CSV named **`MicrosoftStock.csv`** with columns such as: `index`, `date`, `open`, `high`, `low`, `close`, `volume`, `Name` (MSFT daily history from roughly **2013** onward in the bundled dataset, ~1,250+ trading days).

**Path:** the notebook currently loads the file with an absolute Windows path. Before running, either:

- Place `MicrosoftStock.csv` next to the notebook and change the `pd.read_csv(...)` path to a **relative** path (e.g. `"MicrosoftStock.csv"` or `"../CSV_files/MicrosoftStock.csv"`), or  
- Update the path to match your machine.

## How to run

1. Clone or copy this folder (and the CSV if it lives elsewhere).  
2. Open `Microsoft-Stock-Forecast.ipynb` in Jupyter or Cursor.  
3. Adjust the CSV path in the data-loading cell.  
4. Run all cells (training may take a few minutes depending on hardware).

## Disclaimer

This project is for **learning and experimentation**. Stock markets are noisy and non-stationary; past patterns do not guarantee future results. Nothing here is financial advice.

## License

Add a license if you publish the repo (e.g. MIT). The notebook and data usage should comply with your data source’s terms.
