from iex_parser import Parser, DEEP_1_0
import pandas as pd
import os

def parse_iex_deep_to_csv(
    pcap_path,
    output_dir,
    symbol_filter="AAPL",
    downsample_ms=100,
    max_messages=None
):
    os.makedirs(output_dir, exist_ok=True)

    print(f"Starting parse of {pcap_path}...")

    events = []
    message_count = 0

    # Track latest best bid/ask quotes
    current_bid_price = None
    current_bid_size = None
    current_ask_price = None
    current_ask_size = None

    with Parser(pcap_path, DEEP_1_0) as reader:
        for i, message in enumerate(reader):
            if i % 500 == 0:
                print(f"Parsed {i} packets... {message_count} saved relevant events...")

            try:
                if 'symbol' not in message:
                    continue

                symbol = message['symbol'].decode('ascii').strip()

                if symbol != symbol_filter:
                    continue

                # Update current bid/ask snapshot
                if message['type'] == 'quote_update':
                    if message.get('bid_price') is not None:
                        current_bid_price = float(message['bid_price'])
                    if message.get('bid_size') is not None:
                        current_bid_size = int(message['bid_size'])
                    if message.get('ask_price') is not None:
                        current_ask_price = float(message['ask_price'])
                    if message.get('ask_size') is not None:
                        current_ask_size = int(message['ask_size'])

                # Save events (both trades and quotes)
                if message['type'] in ['trade_report', 'quote_update']:
                    events.append({
                        "timestamp": message['timestamp'],
                        "symbol": symbol,
                        "type": message['type'],
                        "price": float(message.get('price', 0)) if 'price' in message else None,
                        "size": int(message.get('size', 0)) if 'size' in message else None,
                        "side": message.get('side', b'').decode('ascii') if 'side' in message else None,
                        "bid_price": current_bid_price,
                        "bid_size": current_bid_size,
                        "ask_price": current_ask_price,
                        "ask_size": current_ask_size
                    })

                    message_count += 1
                    if max_messages and message_count >= max_messages:
                        print(f"⚡ Max message limit {max_messages} reached — stopping early.")
                        break

            except Exception as e:
                continue

    df = pd.DataFrame(events)

    if df.empty:
        print("No events found.")
        return

    df.set_index("timestamp", inplace=True)

    if len(df) < 1000:
        # If too few rows, skip grouping entirely
        df_resampled = df.reset_index()
    else:
        df_resampled = (
            df.groupby(pd.Grouper(freq=f"{downsample_ms}ms"))
            .agg({
                "price": "last",
                "size": "sum",
                "side": lambda x: x.value_counts().idxmax() if not x.dropna().empty else '',
                "type": lambda x: x.value_counts().idxmax() if not x.dropna().empty else '',
                "bid_price": "last",
                "bid_size": "last",
                "ask_price": "last",
                "ask_size": "last"
            })
            .reset_index()
        )

    output_path = os.path.join(output_dir, f"{symbol_filter}_deep_processed.csv")
    df_resampled.to_csv(output_path, index=False)
    print(f"Saved CSV to {output_path}")

# Example usage (test mode)
if __name__ == "__main__":
    parse_iex_deep_to_csv(
        pcap_path="data_feeds_20250407_20250407_IEXTP1_DEEP1.0.pcap.gz",
        output_dir="./processed_data",
        symbol_filter="AAPL",
        downsample_ms=100,
        max_messages=None  # For testing
    )
