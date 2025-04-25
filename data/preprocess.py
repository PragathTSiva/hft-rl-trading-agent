# selector.py

import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt

def fetch_daily_summary(ticker: str, start: str, end: str) -> pd.DataFrame:
    """
    Fetch daily OHLCV and compute volatility and activity.
    """
    df = yf.download(ticker, start=start, end=end, interval="1d")
    df['Date'] = df.index
    df['Range'] = df['High'] - df['Low']
    df['Volatility'] = df['Range'] / df['Open']
    df['Activity'] = df['Volatility'] * df['Volume']
    return df[['Date', 'Open', 'High', 'Low', 'Close', 'Volume', 'Volatility', 'Activity']]

def get_top_n_days(df: pd.DataFrame, metric: str = 'Activity', n: int = 5) -> pd.DataFrame:
    """
    Return top N days by a chosen metric.
    """
    return df.sort_values(by=metric, ascending=False).head(n).reset_index(drop=True)

def plot_metric(df: pd.DataFrame, metric: str, title: str = None):
    """
    Plot a metric (e.g., Activity or Volatility) over the time period.
    """
    if title is None:
        title = f"{metric} Over Time"
    df.plot(x='Date', y=metric, kind='line', figsize=(12, 4), title=title)
    plt.tight_layout()
    plt.show()

def plot_top_days_bar(df: pd.DataFrame, metric: str):
    """
    Bar plot of top N days by a given metric.
    """
    df.plot(x='Date', y=metric, kind='bar', title=f"Top Days by {metric}")
    plt.ylabel(metric)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()
