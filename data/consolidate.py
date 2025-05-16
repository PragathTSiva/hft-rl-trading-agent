import os
import glob
import pandas as pd


class Consolidator:
    """
    Consolidate TOPS and DEEP streams into a merged 100 ms timeline with forward-filled book state
    and trade flags/volumes.
    """
    def __init__(self, tops_dir: str, deep_dir: str):
        self.tops_dir = tops_dir
        self.deep_dir = deep_dir

    def consolidate(self, out_csv: str):
        # Load TOPS snapshots
        tops_files = sorted(glob.glob(os.path.join(self.tops_dir, "*snap*.csv")))
        if not tops_files:
            raise FileNotFoundError(f"No TOPS files in {self.tops_dir}")
        tops = pd.concat([
            pd.read_csv(f, parse_dates=["timestamp"]) for f in tops_files
        ], ignore_index=True).set_index("timestamp")

        # Load DEEP bins
        deep_files = sorted(glob.glob(os.path.join(self.deep_dir, "*ds*.csv")))
        if deep_files:
            deep = pd.concat([
                pd.read_csv(f, parse_dates=["timestamp"]) for f in deep_files
            ], ignore_index=True).set_index("timestamp")
        else:
            deep = pd.DataFrame(index=tops.index, columns=["price", "size", "type"]).

        # Merge
        merged = tops.join(deep, how="left")

        # Forward-fill book state
        merged[["bid_price","bid_size","ask_price","ask_size"]] = \
            merged[["bid_price","bid_size","ask_price","ask_size"]].ffill()

        # Last trade price
        merged["trade_price_only"] = merged["price"].where(merged["type"] == "trade_report")
        merged["last_trade_price"] = merged["trade_price_only"].ffill()
        merged.drop(columns="trade_price_only", inplace=True)

        # Trade volume and flag
        merged["trade_volume"] = merged["size"].fillna(0)
        merged["trade_flag"] = (merged["type"] == "trade_report").astype(int)

        # Write
        os.makedirs(os.path.dirname(out_csv), exist_ok=True)
        merged.reset_index().to_csv(out_csv, index=False)
        print(f"Consolidated {len(tops_files)} TOPS + {len(deep_files)} DEEP → {out_csv}")


class DepthSnapshotter:
    """
    Builds K-level LOB snapshots on a fixed ms cadence from raw PRL and trade CSVs.
    """
    def __init__(self, prl_csv: str, trd_csv: str, depth: int = 5, ms: int = 100):
        self.prl_csv = prl_csv
        self.trd_csv = trd_csv
        self.depth = depth
        self.ms = ms

    def snapshot(self, out_csv: str):
        # read raw events
        prl = pd.read_csv(self.prl_csv, parse_dates=["timestamp"], utc=True)
        trd = pd.read_csv(self.trd_csv, parse_dates=["timestamp"], utc=True)

        # build time bins
        start = min(prl["timestamp"].min(), trd["timestamp"].min()).floor(f"{self.ms}ms")
        end = max(prl["timestamp"].max(), trd["timestamp"].max()).ceil(f"{self.ms}ms")
        bins = pd.date_range(start, end, freq=f"{self.ms}ms")

        # init book dicts
        bids = {}
        asks = {}
        snapshots = []
        last_trade_price = None

        for t0 in bins:
            t1 = t0 + pd.Timedelta(milliseconds=self.ms)
            # apply PRL updates
            for _, row in prl[(prl.timestamp >= t0) & (prl.timestamp < t1)].iterrows():
                price, size, ask_flag = row['Price'], row['Size'], row['ASK']
                book = asks if ask_flag else bids
                if size > 0:
                    book[price] = size
                else:
                    book.pop(price, None)
                # keep only top-K
                sorted_keys = sorted(book.keys(), reverse=not ask_flag)
                for k in sorted_keys[self.depth:]:
                    book.pop(k, None)

            # aggregate trades
            trd_slice = trd[(trd.timestamp >= t0) & (trd.timestamp < t1)]
            if not trd_slice.empty:
                last_trade_price = trd_slice['Price'].iloc[-1]
                trade_vol = trd_slice['Size'].sum()
                trade_flag = 1
            else:
                trade_vol = 0
                trade_flag = 0

            # snapshot levels
            row = {'timestamp': t0}
            for side, book in [('bid', bids), ('ask', asks)]:
                levels = sorted(book.items(), key=lambda x: -x[0] if side=='bid' else x[0])
                for lvl in range(self.depth):
                    price_key = f"{side}_price_{lvl+1}"
                    size_key = f"{side}_size_{lvl+1}"
                    if lvl < len(levels):
                        row[price_key], row[size_key] = levels[lvl]
                    else:
                        row[price_key], row[size_key] = 0, 0

            # add trades
            row['last_trade_price'] = last_trade_price if last_trade_price is not None else 0
            row['trade_volume'] = trade_vol
            row['trade_flag'] = trade_flag
            snapshots.append(row)

        df_snap = pd.DataFrame(snapshots).set_index('timestamp')
        os.makedirs(os.path.dirname(out_csv), exist_ok=True)
        df_snap.reset_index().to_csv(out_csv, index=False)
        print(f"Depth snapshots written to {out_csv}")


if __name__ == '__main__':
    # example usage
    c = Consolidator(
        tops_dir='./processed_tops_snaps',
        deep_dir='./processed_deep_ds'
    )
    c.consolidate(out_csv='./consolidated/AAPL_100ms_merged.csv')

    ds = DepthSnapshotter(
        prl_csv='./data/test_data_letter/A_prl.csv',
        trd_csv='./data/test_data_letter/A_trd.csv',
        depth=5,
        ms=100
    )
    ds.snapshot(out_csv='./parsed/A_depth_100ms_AAPL.csv')
