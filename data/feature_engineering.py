# File: agitrader/data/feature_engineering.py

import pandas as pd
import matplotlib.pyplot as plt
import os

def build_features(
    consolidated_csv: str,
    features_csv: str,
    bin_size_ms: int = 100
):
    """
    From the merged NBBO+DEEP table, compute an enriched feature set:
      - bid_price, ask_price, bid_size, ask_size
      - mid_price, spread, vol_imbalance
      - last_trade_price, trade_volume, trade_flag
      - price momentum: mid_diff, mid_return
      - rolling means (1s & 5s) and volatilities (1s & 5s)

    Drops all initial rows until the first non-zero bid & ask, so training
    and plots start with a valid market state.
    """
    # Read & index
    df = pd.read_csv(consolidated_csv, parse_dates=["timestamp"])
    df.set_index("timestamp", inplace=True)

    # Drop warm-up: wait until both bid and ask have arrived
    first_valid = df[(df.bid_price > 0) & (df.ask_price > 0)].index.min()
    df = df.loc[first_valid:]

    # Level-1 features
    df["mid_price"]     = (df["bid_price"] + df["ask_price"]) / 2
    df["spread"]        = df["ask_price"] - df["bid_price"]
    df["vol_imbalance"] = (df["bid_size"] - df["ask_size"]) \
                          / (df["bid_size"] + df["ask_size"] + 1e-6)

    # Price momentum
    df["mid_diff"]   = df["mid_price"].diff()
    df["mid_return"] = df["mid_diff"] / df["mid_price"].shift(1)

    # Rolling statistics
    win_1s = max(1, 1000 // bin_size_ms)
    win_5s = max(1, 5000 // bin_size_ms)
    df["mv_1s"]  = df["mid_price"].rolling(win_1s, min_periods=1).mean()
    df["mv_5s"]  = df["mid_price"].rolling(win_5s, min_periods=1).mean()
    df["vol_1s"] = df["mid_return"].rolling(win_1s, min_periods=1).std()
    df["vol_5s"] = df["mid_return"].rolling(win_5s, min_periods=1).std()

    # Assemble final feature set
    features = [
        "bid_price", "ask_price", "bid_size", "ask_size",
        "mid_price", "spread", "vol_imbalance",
        "last_trade_price", "trade_volume", "trade_flag",
        "mid_diff", "mid_return", "mv_1s", "mv_5s", "vol_1s", "vol_5s"
    ]
    feature_df = df[features].reset_index()

    # Write out
    os.makedirs(os.path.dirname(features_csv), exist_ok=True)
    feature_df.to_csv(features_csv, index=False)
    print(f"Features ({len(features)}) written to {features_csv}")


def _downsample_for_plot(df, max_points=5000):
    n = len(df)
    if n > max_points:
        step = max(1, n // max_points)
        return df.iloc[::step]
    return df

def plot_mid_price(
    features_csv: str,
    start: str = None,
    end: str = None,
    title: str = "Mid-Price Over Time",
    max_points: int = 5000
):
    df = pd.read_csv(features_csv, parse_dates=["timestamp"])
    if start or end:
        df = df.set_index("timestamp").loc[start:end].reset_index()
    df2 = _downsample_for_plot(df, max_points)

    plt.figure(figsize=(12, 4))
    plt.plot(df2["timestamp"], df2["mid_price"], label="Mid Price")
    plt.title(title)
    plt.ylabel("Price")
    plt.xlabel("Time")
    plt.tight_layout()
    plt.show()

def plot_trades(
    features_csv: str,
    start: str = None,
    end: str = None,
    title: str = "Mid Price with Trades",
    max_points: int = 5000
):
    df = pd.read_csv(features_csv, parse_dates=["timestamp"])
    if start or end:
        df = df.set_index("timestamp").loc[start:end].reset_index()
    df2 = _downsample_for_plot(df, max_points)
    trades = df[df["trade_flag"] == 1]

    plt.figure(figsize=(12, 4))
    plt.plot(df2["timestamp"], df2["mid_price"], label="Mid Price", alpha=0.7)
    plt.scatter(trades["timestamp"], trades["last_trade_price"],
                color="red", s=10, label="Trades")
    plt.title(title)
    plt.ylabel("Price")
    plt.xlabel("Time")
    plt.legend()
    plt.tight_layout()
    plt.show()

def plot_trades_window(
    features_csv: str,
    start: str,
    end:   str,
    max_points: int = 2000,
    title: str = "Zoomed Mid Price with Trades"
):
    """
    Plot mid_price + trade markers over [start, end], dropping invalid rows.
    - Slices to [start, end].
    - Drops NaN/Inf in mid_price.
    - Down‐samples to at most max_points.
    - Auto‐pads y‐axis by 2%.
    """
    import pandas as pd
    import matplotlib.pyplot as plt
    import numpy as np

    # 1) Load & slice
    df = (
        pd.read_csv(features_csv, parse_dates=["timestamp"])
          .set_index("timestamp")
          .loc[start:end]
          .reset_index()
    )

    # 2) Drop any non-finite mid_price
    df = df[np.isfinite(df["mid_price"])]

    # 3) Down‐sample if too many points
    n = len(df)
    if n > max_points:
        step = max(1, n // max_points)
        df = df.iloc[::step].reset_index(drop=True)

    if df.empty:
        print("No valid mid_price data in that window.")
        return

    # 4) Plot
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(df["timestamp"], df["mid_price"], label="Mid Price", lw=1.5)

    trades = df[df["trade_flag"] == 1]
    if not trades.empty:
        ax.scatter(
            trades["timestamp"],
            trades["last_trade_price"],
            color="red", s=20, label="Trades", zorder=3
        )

    # 5) Auto‐scale y‐axis
    y_min, y_max = df["mid_price"].min(), df["mid_price"].max()
    pad = (y_max - y_min) * 0.02
    ax.set_ylim(y_min - pad, y_max + pad)

    ax.set_title(title)
    ax.set_xlabel("Time")
    ax.set_ylabel("Price")
    ax.legend(loc="upper left")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    consolidate_path = "./consolidated/AAPL_20250407_100ms_merged.csv"
    features_path   = "./training_data/AAPL_20250407_100ms_features.csv"
    build_features(consolidate_path, features_path)
    plot_mid_price(features_path)
    plot_trades(features_path)
