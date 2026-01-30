import json
import sys

def read_updated_list(path):
    """
    Expects CSV-like:
    Ticker,Company Name
    AAPL,Apple Inc.
    ...
    Returns set(['AAPL', ...])
    """
    keep = set()
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.lstrip("\ufeff").strip()
            if not line:
                continue
            if i == 0 and "ticker" in line.lower():
                # header
                continue
            if line.lower().startswith("continued"):
                continue
            parts = line.split(",", 1)
            ticker = parts[0].strip().upper()
            keep.add(ticker)
    return keep


def main(big_json_path, updated_list_path, output_path):
    # load big json
    with open(big_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # load updated tickers
    keep_tickers = read_updated_list(updated_list_path)
    print(f"[INFO] updated list has {len(keep_tickers)} tickers")

    filtered = {}
    kept = 0
    removed = 0

    for ticker, payload in data.items():
        up_ticker = ticker.upper()
        if up_ticker in keep_tickers:
            filtered[ticker] = payload
            kept += 1
            print(f"[KEEP] {ticker} in updated list — kept")
        else:
            removed += 1
            print(f"[DROP] {ticker} NOT in updated list — removed")

    # write out
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(filtered, f, indent=2, ensure_ascii=False)

    print(f"\n[DONE] kept {kept}, removed {removed}. Wrote to {output_path}")


if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Usage: python filter.py big_companies.json updated_company_list.txt filtered.json")
        sys.exit(1)

    main(sys.argv[1], sys.argv[2], sys.argv[3])
