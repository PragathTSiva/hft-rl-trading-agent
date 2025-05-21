import os
import glob
import pandas as pd
from typing import List

class Consolidator:
    """
    Consolidate TOPS and DEEP streams into a merged 100 ms timeline with:
      - forward-filled bid/ask book
      - mid_price, spread
      - volume imbalance
      - last_trade_price, trade_volume, trade_flag
      - price velocity (delta mid_price)
    """
    def __init__(self, tops_dir: str, deep_dir: str):
        self.tops_dir = tops_dir
        self.deep_dir = deep_dir

    def consolidate(self, out_csv: str):
        # 1) Load TOPS snapshots
        tops_files = sorted(glob.glob(os.path.join(self.tops_dir, "*snap*.csv")))
        if not tops_files:
            raise FileNotFoundError(f"No TOPS files in {self.tops_dir}")
        tops = pd.concat([
            pd.read_csv(f, parse_dates=["timestamp"]) for f in tops_files
        ], ignore_index=True).set_index("timestamp")

        # 2) Load DEEP bins (or empty DataFrame)
        deep_files = sorted(glob.glob(os.path.join(self.deep_dir, "*ds*.csv")))
        if deep_files:
            deep = pd.concat([
                pd.read_csv(f, parse_dates=["timestamp"]) for f in deep_files
            ], ignore_index=True).set_index("timestamp")
        else:
            # create empty deep frame with expected columns
            deep = pd.DataFrame(index=tops.index, columns=["price", "size", "type"])

        # 3) Merge and forward-fill
        merged = tops.join(deep, how="left")
        for col in ["bid_price","bid_size","ask_price","ask_size"]:
            merged[col] = merged[col].ffill()

        # 4) Last trade price, volume & flag
        merged["trade_price_only"] = merged["price"].where(merged["type"] == "trade_report")
        merged["last_trade_price"] = merged["trade_price_only"].ffill()
        merged["trade_volume"]     = merged["size"].fillna(0).astype(float)
        merged["trade_flag"]       = (merged["type"] == "trade_report").astype(int)
        merged.drop(columns=["price", "size", "type", "trade_price_only"], inplace=True)

        # 5) Compute derived features
        merged["mid_price"]           = (merged["bid_price"] + merged["ask_price"]) / 2
        merged["spread"]              = merged["ask_price"] - merged["bid_price"]
        merged["volume_imbalance"]    = (
            merged["bid_size"] - merged["ask_size"]
        ) / (merged["bid_size"] + merged["ask_size"] + 1e-8)
        merged["price_velocity"]      = merged["mid_price"].diff().fillna(0)

        # 6) Write out
        os.makedirs(os.path.dirname(out_csv), exist_ok=True)
        merged.reset_index().to_csv(out_csv, index=False)
        print(f"Consolidated {len(tops_files)} TOPS + {len(deep_files)} DEEP → {out_csv}")

class DepthSnapshotter:
    """
    Builds K-level LOB snapshots on a fixed ms cadence from raw PRL and trade CSVs.
    Also computes mid_price, spread, volume_imbalance and price_velocity.
    """
    def __init__(self, prl_csv: str, trd_csv: str, depth: int = 5, ms: int = 100):
        self.prl_csv = prl_csv
        self.trd_csv = trd_csv
        self.depth   = depth
        self.ms      = ms

    def snapshot(self, out_csv: str):
        # Read and parse timestamps, ensure UTC-aware
        prl = pd.read_csv(self.prl_csv, parse_dates=["timestamp"])
        prl["timestamp"] = pd.to_datetime(prl["timestamp"], utc=True)
        trd = pd.read_csv(self.trd_csv, parse_dates=["timestamp"])
        trd["timestamp"] = pd.to_datetime(trd["timestamp"], utc=True)

        # build time bins
        start = min(prl["timestamp"].min(), trd["timestamp"].min()).floor(f"{self.ms}ms")
        end   = max(prl["timestamp"].max(), trd["timestamp"].max()).ceil(f"{self.ms}ms")
        bins  = pd.date_range(start, end, freq=f"{self.ms}ms", tz="UTC")

        bids, asks = {}, {}
        last_trade_price = None
        snapshots = []
        prev_mid = None

        for t0 in bins:
            t1 = t0 + pd.Timedelta(milliseconds=self.ms)

            # PRL updates
            mask_prl = (prl["timestamp"] >= t0) & (prl["timestamp"] < t1)
            for _, row in prl.loc[mask_prl].iterrows():
                price, size, ask_flag = row.Price, row.Size, row.ASK
                book = asks if ask_flag else bids
                if size > 0:
                    book[price] = size
                else:
                    book.pop(price, None)
            # trim top-K
            for (book, rev) in [(bids, True), (asks, False)]:
                keys = sorted(book.keys(), reverse=rev)
                for k in keys[self.depth:]:
                    book.pop(k, None)

            # TRD aggregation
            mask_trd = (trd["timestamp"] >= t0) & (trd["timestamp"] < t1)
            slice_trd = trd.loc[mask_trd]
            if not slice_trd.empty:
                last_trade_price = slice_trd.Price.iloc[-1]
                trade_vol = slice_trd.Size.sum()
                trade_flag = 1
            else:
                trade_vol  = 0
                trade_flag = 0

            # snapshot
            row = {"timestamp": t0}
            bid_levels = sorted(bids.items(), key=lambda x: -x[0])[:self.depth]
            ask_levels = sorted(asks.items(), key=lambda x:  x[0])[:self.depth]
            for i in range(self.depth):
                row[f"bid_price_{i+1}"], row[f"bid_size_{i+1}"] = bid_levels[i] if i < len(bid_levels) else (0, 0)
                row[f"ask_price_{i+1}"], row[f"ask_size_{i+1}"] = ask_levels[i] if i < len(ask_levels) else (0, 0)
            row.update({
                "last_trade_price":   last_trade_price or 0,
                "trade_volume":       trade_vol,
                "trade_flag":         trade_flag
            })
            # derived features
            mid = (row["bid_price_1"] + row["ask_price_1"]) / 2
            row["mid_price"]        = mid
            row["spread"]           = row["ask_price_1"] - row["bid_price_1"]
            row["volume_imbalance"] = (row["bid_size_1"] - row["ask_size_1"]) / \
                                        (row["bid_size_1"] + row["ask_size_1"] + 1e-8)
            row["price_velocity"]   = 0.0 if prev_mid is None else mid - prev_mid
            prev_mid = mid

            snapshots.append(row)

        df_snap = pd.DataFrame(snapshots)
        os.makedirs(os.path.dirname(out_csv), exist_ok=True)
        df_snap.to_csv(out_csv, index=False)
        print(f"Depth snapshots written to {out_csv}")

