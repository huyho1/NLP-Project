import os
import json
import pandas as pd
import re
import gc

BASE_DIR = "Datasets"
JSON_FILE = os.path.join(BASE_DIR, "companyinfo.json")
CSV_FILE  = os.path.join(BASE_DIR, "filtered_reddit.csv")
UNUSABLE_FILE = os.path.join(BASE_DIR, "unusable_stocks.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "companies")
COUNT_FILE = os.path.join(BASE_DIR, "company_post_counts.csv")

os.makedirs(OUTPUT_DIR, exist_ok=True)

if os.path.exists(UNUSABLE_FILE):
    unusable_df = pd.read_csv(UNUSABLE_FILE)
    unusable_tickers = set(unusable_df["Ticker"].dropna().str.upper())
    print(f"Loaded {len(unusable_tickers)} unusable tickers")
else:
    unusable_tickers = set()
    print("No unusable_stocks.csv found — not skipping any tickers")

with open(JSON_FILE, "r", encoding="utf-8") as f:
    companies = json.load(f)

CHUNK_SIZE = 200_000
post_counts = {}

for key, info in companies.items():
    ticker = info.get("ticker", key).upper()

    if ticker in unusable_tickers:
        print(f"Skipping {ticker} — unusable stock")
        post_counts[ticker] = 0
        continue

    keywords = set()
    fields = [
        key,
        ticker,
        info.get("name", ""),
        *info.get("aliases", []),
        info.get("industry", ""),
        *info.get("founders", []),
        *info.get("key_people", []),
        *info.get("subsidiaries", []),
        *info.get("products", [])
    ]

    for term in fields:
        if isinstance(term, str):
            term = term.strip()
            if len(term) > 1:
                keywords.add(term.lower())

    escaped = [re.escape(k) for k in keywords]
    pattern = r"\b(?:{})\b".format("|".join(escaped))

    print(f"\nSearching for {ticker} with {len(escaped)} keywords")

    first_write = True
    total_rows = 0
    output_file = None

    for chunk in pd.read_csv(CSV_FILE, chunksize=CHUNK_SIZE, dtype=str):
        chunk["body"] = chunk["body"].fillna("").str.lower()
        matches = chunk[chunk["body"].str.contains(pattern, regex=True, na=False)]

        if not matches.empty:
            if output_file is None:
                company_folder = os.path.join(OUTPUT_DIR, ticker)
                os.makedirs(company_folder, exist_ok=True)
                output_file = os.path.join(company_folder, f"{ticker}_posts.csv")

            total_rows += len(matches)
            matches.to_csv(output_file, mode="a", header=first_write, index=False)
            first_write = False

        del chunk, matches
        gc.collect()

    print(f"{ticker} Completed — {total_rows} rows saved")

    post_counts[ticker] = total_rows
    gc.collect()

pd.DataFrame([
    {"Ticker": t, "Rows": count} for t, count in post_counts.items()
]).to_csv(COUNT_FILE, index=False)

print(f"\nSaved company post counts to {COUNT_FILE}")