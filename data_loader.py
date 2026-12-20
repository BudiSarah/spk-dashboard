"""
data_loader.py
Loads all data sources for the SPK Dashboard at startup.
Call load_all_data() once and pass the resulting dict to chart functions.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

# ── Root paths ────────────────────────────────────────────────────────────────
DATA_DIR = Path(__file__).parent / "data"

T1_CSV    = DATA_DIR / "Number of foreign tourist visits per month to Indonesia according to the entrance, 2008 - now, 2026.csv"
T2_JSON   = DATA_DIR / "tahap2_results.json"
T2_CSV    = DATA_DIR / "PJME_hourly.csv"
T2_SARIMA = DATA_DIR / "sarima_preds.csv"
T2_HW     = DATA_DIR / "hw_preds.csv"
T3_JSON   = DATA_DIR / "tahap3_results.json"


# ── Hardcoded values from notebook outputs ────────────────────────────────────

FORECAST_MONTHS = pd.date_range("2026-11-01", periods=12, freq="MS")

T1_FORECASTS_HARDCODED = {
    "Air": pd.Series(
        [879480, 955905, 874734, 856902, 854204, 890793,
         926251, 960271, 1125286, 1116004, 1039558, 991127],
        index=FORECAST_MONTHS,
        name="Visits",
    ),
    "Sea": pd.Series(
        [255046, 335713, 258863, 247786, 263587, 236764,
         249488, 284171, 241685, 263571, 250314, 243345],
        index=FORECAST_MONTHS,
        name="Visits",
    ),
    "Land": pd.Series(
        [114689] * 12,
        index=FORECAST_MONTHS,
        name="Visits",
    ),
}

# 27 model × entry combinations (from notebook cell output)
_T1_METRICS_RAW = [
    # (Entry, Model, MAE, RMSE, MAPE)
    ("Air",  "MA-3",          116400, 129239, 12.64),
    ("Air",  "MA-12",         101537, 127706, 10.98),
    ("Air",  "WMA-12",        116701, 140838, 12.74),
    ("Air",  "SES",           111693, 135591, 12.69),
    ("Air",  "Holt",          113895, 134561, 13.14),
    ("Air",  "HW-Add",        121326, 138398, 14.41),
    ("Air",  "HW-Mul",         47397,  60569,  5.63),
    ("Air",  "ARIMA(2,1,2)",  113973, 137812, 12.98),
    ("Air",  "ARIMA-auto",     81381,  91729,  9.40),
    ("Sea",  "MA-3",           32022,  39845, 11.26),
    ("Sea",  "MA-12",          26040,  38081,  8.79),
    ("Sea",  "WMA-12",         27381,  37703,  9.40),
    ("Sea",  "SES",            26388,  35772,  8.88),
    ("Sea",  "Holt",           26064,  34386,  8.94),
    ("Sea",  "HW-Add",         19706,  21946,  7.22),
    ("Sea",  "HW-Mul",         17574,  23091,  6.36),
    ("Sea",  "ARIMA(1,1,1)",   26399,  35744,  8.89),
    ("Sea",  "ARIMA-auto",     19705,  24073,  7.04),
    ("Land", "MA-3",           15681,  18694, 12.38),
    ("Land", "MA-12",          14041,  17112, 10.81),
    ("Land", "WMA-12",         13959,  16805, 10.91),
    ("Land", "SES",            12675,  15616, 10.09),
    ("Land", "Holt",           13559,  18008, 11.05),
    ("Land", "HW-Add",         14748,  17009, 12.00),
    ("Land", "HW-Mul",         12740,  14125, 10.15),
    ("Land", "ARIMA(1,1,1)",   12683,  15594, 10.09),
    ("Land", "ARIMA-auto",     15097,  18523, 12.26),
]

# LSTM loss history (epochs 1–10, from notebook output)
LSTM_LOSS = {
    "train": [0.04153, 0.03302, 0.02601, 0.01540, 0.00903,
              0.00883, 0.00869, 0.00832, 0.00808, 0.00761],
    "val":   [0.13340, 0.11493, 0.06996, 0.03207, 0.02742,
              0.03125, 0.03197, 0.03290, 0.03258, 0.02829],
    "best_epoch": 5,
}


# ── Loader functions ───────────────────────────────────────────────────────────

def _load_t1_csv() -> pd.DataFrame:
    df = pd.read_csv(T1_CSV)
    # Keep only three aggregate entry points, drop Annual rows
    keep_entries = {
        "A. Air Entry (Total)":  "Air",
        "B. Sea Entry (Total)":  "Sea",
        "C. Land Entry (Total)": "Land",
    }
    df = df[df["Entry_Point"].isin(keep_entries)]
    df = df[df["Month"] != "Annual"].copy()

    # Build DatetimeIndex from Year + Month name
    month_map = {
        "January": 1, "February": 2, "March": 3, "April": 4,
        "May": 5, "June": 6, "July": 7, "August": 8,
        "September": 9, "October": 10, "November": 11, "December": 12,
    }
    df["month_num"] = df["Month"].map(month_map)
    df["Date"] = pd.to_datetime(
        df["Year"].astype(str) + "-" + df["month_num"].astype(str) + "-01"
    )
    df["Entry"] = df["Entry_Point"].map(keep_entries)
    df = df[["Date", "Entry", "Visits"]].sort_values("Date").reset_index(drop=True)
    return df


def _load_t2_pjme():
    """Returns (daily_df, test_hourly_df, test_start)."""
    df = pd.read_csv(T2_CSV, parse_dates=["Datetime"], index_col="Datetime")
    df = df.sort_index()
    col = df.columns[0]  # PJME_MW
    series = df[col].resample("h").mean().interpolate("linear")

    # Daily mean for the full-series chart
    daily = series.resample("D").mean().reset_index()
    daily.columns = ["Date", "MW"]

    # Last 720 hours = test set
    test = series.iloc[-720:].reset_index()
    test.columns = ["Datetime", "MW"]

    # 1 year of hourly data for the heatmap
    heatmap_data = series.iloc[-8760:].copy()

    return daily, test, heatmap_data


def _load_predictions(path: Path) -> pd.Series | None:
    if not path.exists():
        return None
    df = pd.read_csv(path, parse_dates=["Datetime"], index_col="Datetime")
    return df.iloc[:, 0]


def load_all_data() -> dict:
    """Load all data sources. Returns a dict ready for chart functions."""
    print("Loading data sources…")

    t1_csv = _load_t1_csv()
    print(f"  T1 CSV       : {len(t1_csv)} rows, entries={t1_csv['Entry'].unique().tolist()}")

    t1_metrics = pd.DataFrame(
        _T1_METRICS_RAW, columns=["Entry", "Model", "MAE", "RMSE", "MAPE"]
    )
    print(f"  T1 metrics   : {len(t1_metrics)} model-entry combinations")

    with open(T2_JSON, encoding="utf-8") as f:
        t2_results = json.load(f)
    print(f"  T2 results   : {list(t2_results['results'].keys())}")

    t2_pjme_daily, t2_pjme_test, t2_pjme_heatmap = _load_t2_pjme()
    print(f"  T2 PJME      : {len(t2_pjme_daily)} daily rows, test={len(t2_pjme_test)} hrs")

    t2_sarima = _load_predictions(T2_SARIMA)
    t2_hw     = _load_predictions(T2_HW)
    print(f"  T2 SARIMA    : {'loaded' if t2_sarima is not None else 'NOT FOUND — run export_tahap2_preds.py'}")
    print(f"  T2 HW        : {'loaded' if t2_hw is not None else 'NOT FOUND — run export_tahap2_preds.py'}")

    with open(T3_JSON, encoding="utf-8") as f:
        t3_results = json.load(f)
    print(f"  T3 results   : zones={t3_results['topsis']['zones']}")

    print("Data loading complete.\n")
    return {
        "t1_csv":          t1_csv,
        "t1_metrics":      t1_metrics,
        "t1_forecasts":    T1_FORECASTS_HARDCODED,
        "lstm_loss":       LSTM_LOSS,
        "t2_results":      t2_results,
        "t2_pjme_daily":   t2_pjme_daily,
        "t2_pjme_test":    t2_pjme_test,
        "t2_pjme_heatmap": t2_pjme_heatmap,
        "t2_sarima":       t2_sarima,
        "t2_hw":           t2_hw,
        "t3_results":      t3_results,
    }


if __name__ == "__main__":
    d = load_all_data()
    print("Keys:", list(d.keys()))
