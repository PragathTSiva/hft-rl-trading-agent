# File: agitrader/data/consolidate.py

import pandas as pd
import glob, os

def consolidate_streams(
    tops_dir: str,
    deep_dir: str,
    out_csv: str
):
    """
    Read all TOPS snapshot CSVs (fixed 100 ms cadence) and all DEEP resampled CSVs,
    merge into one time‐indexed table, forward‐fill persistent state, and write
    a single consolidated CSV.
    """

    # Load TOPS snapshots
    tops_files = sorted(glob.glob(os.path.join(tops_dir, "*snap*.csv")))
    if not tops_files:
        raise FileNotFoundError(f"No TOPS files in {tops_dir}")
    tops = pd.concat([
        pd.read_csv(f, parse_dates=["timestamp"]) for f in tops_files
    ], ignore_index=True).set_index("timestamp")

    # Load DEEP bins
    deep_files = sorted(glob.glob(os.path.join(deep_dir, "*ds*.csv")))
    if deep_files:
        deep = pd.concat([
            pd.read_csv(f, parse_dates=["timestamp"]) for f in deep_files
        ], ignore_index=True).set_index("timestamp")
    else:
        # empty placeholder
        deep = pd.DataFrame(index=tops.index, columns=["price","size","type"])

    # Merge
    merged = tops.join(deep, how="left")

    # FILL‐FORWARD PERSISTENT STATE
    # Carry last known bid/ask through gaps
    merged[["bid_price","bid_size","ask_price","ask_size"]] = \
        merged[["bid_price","bid_size","ask_price","ask_size"]].ffill()

    # Trade price: only consider actual trades, then forward‐fill
    merged["trade_price_only"] = merged["price"].where(merged["type"] == "trade_report")
    merged["last_trade_price"] = merged["trade_price_only"].ffill()
    merged.drop(columns="trade_price_only", inplace=True)

    # Zero‐fill trade volume when no trade occurred
    merged["trade_volume"] = merged["size"].fillna(0)

    # Flag real trades
    merged["trade_flag"] = (merged["type"] == "trade_report").astype(int)

    # Write out
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    merged.reset_index().to_csv(out_csv, index=False)
    print(f"Consolidated {len(tops_files)} TOPS + {len(deep_files)} DEEP → {out_csv}")


if __name__ == "__main__":
    consolidate_streams(
        tops_dir="./processed_tops_snaps",
        deep_dir="./processed_deep_ds",
        out_csv="./consolidated/AAPL_20250407_100ms_merged.csv"
    )
