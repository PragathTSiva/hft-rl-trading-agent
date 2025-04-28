# File: agitrader/data/parse_iex_deep.py

from iex_parser import Parser, DEEP_1_0
import pandas as pd
import os

def parse_iex_deep_to_csv(
    pcap_path: str,
    output_dir: str,
    symbol_filter: str = "AAPL",
    downsample_ms: int = 100,    # ms per bin
    checkpoint_size: int = 25000,# raw events before flush
    max_messages: int = None     # for testing, stop after N raw events
):
    """
    Parse IEX DEEP1.0 pcap, downsample and checkpoint CSV slices.

    - Reads price_level_update & trade_report messages.
    - Buffers raw events, resamples to fixed bins of `downsample_ms`.
    - Every `checkpoint_size` bins, writes a CSV.
    - Stops early if max_messages is set.
    """
    os.makedirs(output_dir, exist_ok=True)
    buffer = []
    total = 0
    chunk = 0

    print(f"DEEP parser: {pcap_path}")
    print(f" Checkpoint every {checkpoint_size} events → downsample {downsample_ms}ms\n")

    with Parser(pcap_path, DEEP_1_0) as reader:
        for i, msg in enumerate(reader, start=1):
            if i % 100000 == 0:
                print(f"[DEEP] scanned {i:,} packets, buffered {total:,} events so far…")
            # symbol filter
            if 'symbol' not in msg:
                continue
            sym = msg['symbol'].decode('ascii').strip()
            if sym != symbol_filter:
                continue

            mtype = msg.get('type')
            if mtype not in ('price_level_update', 'trade_report'):
                continue

            # build record
            rec = {
                "timestamp": msg['timestamp'],
                "type":      mtype,
                "price":     float(msg.get('price', 0)) if msg.get('price') else None,
                "size":      int(msg.get('size', 0))  if msg.get('size')  else None,
            }
            if mtype == 'price_level_update':
                rec['side'] = msg.get('side', b'').decode('ascii')
            buffer.append(rec)

            total += 1

            # check for flush or early stop
            if total % checkpoint_size == 0 or (max_messages is not None and total >= max_messages):
                df = pd.DataFrame(buffer)
                df['timestamp'] = pd.to_datetime(df['timestamp'])
                df.set_index('timestamp', inplace=True)

                df_ds = df.resample(f"{downsample_ms}ms").agg({
                    'price': 'last',
                    'size':  'sum',
                    'type':  'last'
                }).dropna(subset=['price']).reset_index()

                out_path = os.path.join(output_dir, f"{symbol_filter}_deep_ds{chunk:03d}.csv")
                df_ds.to_csv(out_path, index=False)
                print(f"DEEP chunk {chunk} → {len(df_ds)} rows → {out_path}")

                buffer.clear()
                chunk += 1

                if max_messages is not None and total >= max_messages:
                    print("DEEP test limit reached\n")
                    break

    print(f"\nDEEP parsing complete: {total} raw events → {chunk} chunks.\n")


if __name__ == "__main__":
    # Full‐day run parameters
    parse_iex_deep_to_csv(
        pcap_path="data_feeds_20250407_20250407_IEXTP1_DEEP1.0.pcap.gz",
        output_dir="./processed_deep_ds",
        symbol_filter="AAPL",
        downsample_ms=100,      # 100 ms bins
        checkpoint_size=25000,  # 25k events per CSV (~1.4h)
        max_messages=None       # parse entire file
    )
