# selector.py

import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt

def fetch_daily_summary(ticker: str, start: str, end: str) -> pd.DataFrame:
    """
    Fetch daily OHLCV data from yfinance and compute volatility/activity.
    """
    df = yf.download(ticker, start=start, end=end, interval="1d", auto_adjust=False)

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.reset_index(inplace=True)  

    df.dropna(subset=['Open', 'High', 'Low', 'Close', 'Volume'], inplace=True)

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

def compute_balance_score(df):
    df['Return'] = df['Close'] / df['Open'] - 1
    df['Range'] = df['High'] - df['Low']
    df['Volatility'] = df['Range'] / df['Open']
    df['AbsReturn'] = df['Return'].abs()

    # Balanced = Not too volatile, not too trending
    df['BalanceScore'] = (1 / (1 + df['AbsReturn'])) * df['Volume'] * (1 / (1 + df['Volatility'] - 0.02)**2)

    return df.sort_values(by='BalanceScore', ascending=False)

def plot_intraday_summary(ticker: str, date: str):
    """
    Fetch and plot intraday price and volume for a given day (5m granularity).
    """
    import datetime
    start_dt = datetime.datetime.strptime(date, "%Y-%m-%d")
    end_dt = start_dt + datetime.timedelta(days=1)

    df = yf.download(ticker, start=start_dt, end=end_dt, interval="5m", auto_adjust=False)

    if df.empty:
        print(f"No intraday data available for {date}")
        return

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.reset_index(inplace=True)

    if 'Close' not in df.columns or 'Volume' not in df.columns:
        print(f"Missing 'Close' or 'Volume' in data for {date}. Columns were: {df.columns.tolist()}")
        return

    df = df.dropna(subset=["Close", "Volume"])
    df["Volume"] = df["Volume"].astype(float)

    fig, ax = plt.subplots(2, 1, figsize=(12, 6), sharex=True)

    ax[0].plot(df['Datetime'], df['Close'], label='Price', color='blue')
    ax[0].set_title(f'{ticker} Price on {date}')
    ax[0].set_ylabel("Price")

    ax[1].bar(df['Datetime'], df['Volume'], label='Volume', color='orange')
    ax[1].set_title(f'{ticker} Volume on {date}')
    ax[1].set_ylabel("Volume")
    ax[1].set_xlabel("Time")

    plt.tight_layout()
    plt.show()


