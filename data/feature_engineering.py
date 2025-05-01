# File: agitrader/data/feature_engineering.py

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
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
    # Format time stamp as index w millisecond resolution
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="ISO8601")
    df.set_index("timestamp", inplace=True)

    # Fix timezone
    df.index = df.index.tz_convert('America/New_York')

    # Drop warm-up: wait until both bid and ask have arrived
    first_valid = df[(df.bid_price > 0) & (df.ask_price > 0)].index.min()
    df = df.loc[first_valid:]

    # Drop data after end of trading day (4:00 PM)
    df = df.between_time("09:30", "16:00")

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
    if n <= max_points:
        return df
    step = n // max_points
    downsampled = df.iloc[::step]
    # Always explicitly include the very first row (09:30) if missing
    if not downsampled.index.isin([df.index[0]]).any():
        downsampled = pd.concat([df.iloc[[0]], downsampled]).sort_index()
    return downsampled

def _threshold_filter(df, price_column="mid_price", min_change=0.01):
    """Skip consecutive points if price movement is too small."""
    if df.empty:
        return df
    diffs = df[price_column].diff().abs()
    mask = (diffs > min_change) | diffs.isna()
    return df[mask]

def plot_mid_price(
    features_csv: str,
    start: str = None,
    end: str = None,
    title: str = "Mid-Price Over Time",
    max_points: int = 5000
):
    df = pd.read_csv(features_csv, parse_dates=["timestamp"])

    df["timestamp"] = pd.to_datetime(df["timestamp"], format='ISO8601')
    df["timestamp"] = df["timestamp"].dt.tz_convert("America/New_York")

    if start or end:
        df = df.set_index("timestamp").loc[start:end].reset_index()

    df2 = _downsample_for_plot(df, max_points)

    df2 = _threshold_filter(df2, price_column="mid_price", min_change=0.01)

    df2["timestamp"] = df2["timestamp"].dt.round('15s')

    plt.figure(figsize=(12, 4))
    ax = plt.gca()

    ax.xaxis.set_major_formatter(
        mdates.DateFormatter('%H:%M', tz=df2["timestamp"].dt.tz)
    )

    ax.plot(df2["timestamp"], df2["mid_price"], label="Mid Price")

    ax.set_xlim(df2["timestamp"].min(), df2["timestamp"].max())
    ax.xaxis.set_major_locator(mdates.MinuteLocator(interval=15))

    ax.set_title(title)
    ax.set_ylabel("Price")
    ax.set_xlabel("Time")
    ax.legend()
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
    df["timestamp"] = pd.to_datetime(df["timestamp"], format='ISO8601')
    df["timestamp"] = df["timestamp"].dt.tz_convert("America/New_York")

    if start or end:
        df = df.set_index("timestamp").loc[start:end].reset_index()

    df2 = _downsample_for_plot(df, max_points)
    df2 = _threshold_filter(df2, price_column="mid_price", min_change=0.01)

    df2["timestamp"] = df2["timestamp"].dt.round('15s')

    trades = df[df["trade_flag"] == 1]

    plt.figure(figsize=(12, 4))
    ax = plt.gca()
    
    ax.xaxis.set_major_formatter(
        mdates.DateFormatter('%H:%M', tz=df2["timestamp"].dt.tz)
    )

    ax.plot(df2["timestamp"], df2["mid_price"], label="Mid Price", alpha=0.7)
    ax.scatter(
        trades["timestamp"],
        trades["last_trade_price"],
        color="red", s=10, label="Trades", zorder=3
    )

    ax.set_xlim(df2["timestamp"].min(), df2["timestamp"].max())
    ax.xaxis.set_major_locator(mdates.MinuteLocator(interval=15))

    ax.set_title(title)
    ax.set_ylabel("Price")
    ax.set_xlabel("Time")
    ax.legend()
    plt.tight_layout()
    plt.show()

def plot_trades_window(
    features_csv: str,
    start: str,
    end: str,
    max_points: int = 2000,
    title: str = "Zoomed Mid Price with Trades"
):
    """
    Plot mid_price + trade markers over [start, end], optimized for performance and timezone consistency.
    - Slices to [start, end] in New York time.
    - Drops invalid rows.
    - Down-samples to at most `max_points`.
    """
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    import numpy as np

    # Load + ensure tz-aware timestamps in America/New_York
    df = pd.read_csv(features_csv, parse_dates=["timestamp"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="ISO8601")
    df["timestamp"] = df["timestamp"].dt.tz_convert("America/New_York")

    # Slice to window
    df = df.set_index("timestamp").loc[start:end].reset_index()

    # Drop invalid mid_price values
    df = df[np.isfinite(df["mid_price"])]
    if df.empty:
        print("No valid mid_price data in that window.")
        return

    # Downsample if too many points
    if len(df) > max_points:
        step = len(df) // max_points
        df = df.iloc[::step].reset_index(drop=True)

    # Plot
    fig, ax = plt.subplots(figsize=(12, 4))

    # Apply localized formatter with timezone
    ax.xaxis.set_major_locator(mdates.SecondLocator(interval=5))
    ax.xaxis.set_major_formatter(
        mdates.DateFormatter('%H:%M:%S', tz=df["timestamp"].dt.tz)
    )

    ax.plot(df["timestamp"], df["mid_price"], label="Mid Price", lw=1.5)

    trades = df[df["trade_flag"] == 1]
    if not trades.empty:
        ax.scatter(
            trades["timestamp"],
            trades["last_trade_price"],
            color="red", s=20, label="Trades", zorder=3
        )

    # Y-axis auto padding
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
