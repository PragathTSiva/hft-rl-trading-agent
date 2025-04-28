# File: agitrader/data/parse_iex_tops.py

from iex_parser import Parser, TOPS_1_6
import pandas as pd
import os

def parse_iex_tops_to_csv(
    pcap_path: str,
    output_dir: str,
    symbol_filter: str = "AAPL",
    downsample_ms: int = 100,       # ms between snapshots
    checkpoint_size: int = 50_000,  # snapshots per CSV
    max_messages: int = None        # raw quote updates to process before exit
):
    """
    Parse IEX TOPS1.6 pcap and emit NBBO snapshots at fixed intervals.

    - Takes raw quote_update messages, maintains the last bid/ask state.
    - Emits one snapshot every `downsample_ms` ms.
    - Checkpoints every `checkpoint_size` snapshots into CSVs.
    - If max_messages is set, stops after processing that many raw updates.
    """
    os.makedirs(output_dir, exist_ok=True)

    # NBBO state
    bid_price = bid_size = None
    ask_price = ask_size = None

    snapshots = []
    raw_count = 0
    chunk_id = 0
    next_snapshot = None

    print(f"TOPS parser: {pcap_path}")
    print(f", snapshots every {downsample_ms}ms, CSV chunk size={checkpoint_size}, max_messages={max_messages}\n")

    with Parser(pcap_path, TOPS_1_6) as reader:
        for i, msg in enumerate(reader, start=1):
            if i % 100000 == 0:
                print(f"[TOPS] scanned {i:,} packets, captured {raw_count:,} updates so far…")
            # Only handle quote_update messages
            if msg.get('type') != 'quote_update' or 'symbol' not in msg:
                continue

            # Filter by ticker
            sym = msg['symbol'].decode('ascii').strip()
            if sym != symbol_filter:
                continue

            # Update raw count and NBBO state
            raw_count += 1

            bid_price = float(msg['bid_price'])
            bid_size  = int(msg['bid_size'])
            ask_price = float(msg['ask_price'])
            ask_size  = int(msg['ask_size'])

            # Initialize next_snapshot on first valid update
            ts = pd.Timestamp(msg['timestamp'])
            if next_snapshot is None:
                # Align first snapshot to the downsample grid
                floor_ts = ts.floor(f"{downsample_ms}ms")
                next_snapshot = floor_ts

            # Emit snapshots at each interval up to current msg time
            while ts >= next_snapshot:
                snapshots.append({
                    "timestamp": next_snapshot,
                    "bid_price": bid_price,
                    "bid_size":  bid_size,
                    "ask_price": ask_price,
                    "ask_size":  ask_size
                })
                next_snapshot += pd.Timedelta(milliseconds=downsample_ms)

                # Checkpoint full snapshot buffer
                if len(snapshots) >= checkpoint_size:
                    df = pd.DataFrame(snapshots)
                    path = os.path.join(output_dir, f"{symbol_filter}_tops_snap{chunk_id:03d}.csv")
                    df.to_csv(path, index=False)
                    print(f"Emitted {len(snapshots)} snapshots → {path}")
                    snapshots.clear()
                    chunk_id += 1

            # Stop early if requested
            if max_messages and raw_count >= max_messages:
                print(f"\nReached max_messages={max_messages}, stopping early.\n")
                break

    # Final flush of any remaining snapshots
    if snapshots:
        df = pd.DataFrame(snapshots)
        path = os.path.join(output_dir, f"{symbol_filter}_tops_snap{chunk_id:03d}.csv")
        df.to_csv(path, index=False)
        print(f"Final {len(snapshots)} snapshots → {path}")

    print(f"\nTOPS parsing complete: {raw_count} raw updates, {chunk_id+1} snapshot chunks.\n")


if __name__ == "__main__":
    parse_iex_tops_to_csv(
        pcap_path="data_feeds_20250407_20250407_IEXTP1_TOPS1.6.pcap.gz",
        output_dir="./processed_tops_snaps",
        symbol_filter="AAPL",
        downsample_ms=100,    
        checkpoint_size=25000,    
        max_messages=None
    )
