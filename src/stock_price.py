import pandas as pd
import yfinance as yf
import time

df = pd.read_csv("Datasets/company_list.csv")
tickers = df["Ticker"].dropna().unique().tolist()

start = "2012-01-01"
end = "2016-03-01"

all_data = pd.DataFrame()
unusable = []

for ticker in tickers:
    print(f"Fetching {ticker}...")
    try:
        stock = yf.Ticker(ticker).history(start=start, end=end)

        if stock.empty:
            print(f"  No data for {ticker}")
            unusable.append(ticker)
            continue

        # If ANY missing 'Close' values exist → unusable
        if stock["Close"].isna().any():
            print(f"  Missing data detected for {ticker}")
            unusable.append(ticker)
            continue

        # Good stock: add to main dataset
        all_data[ticker] = stock["Close"]

        time.sleep(0.2)

    except Exception as e:
        print(f"  Error fetching {ticker}: {e}")
        unusable.append(ticker)

# Final formatting for the usable dataset
all_data.reset_index(inplace=True)
all_data.rename(columns={"Date": "date"}, inplace=True)

# Save usable data
all_data.to_csv("./Datasets/stock_prices.csv", index=False)
print("Saved stock_prices.csv")

# Save unusable tickers
pd.DataFrame({"Ticker": unusable}).to_csv("./Datasets/unusable_stocks.csv", index=False)
print("Saved unusable_stocks.csv")

print("Done")