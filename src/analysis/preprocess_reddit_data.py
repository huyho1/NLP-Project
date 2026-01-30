"""
Reddit Data Preprocessing Script - Fixed
"""

import pandas as pd
import re
from datetime import datetime, timedelta
import yfinance as yf
import numpy as np

class RedditDataPreprocessor:
    def __init__(self, reddit_csv_path):
        self.df = pd.read_csv(reddit_csv_path)
        self.df = self.df.rename(columns={"body":"text"})
        
        # FIX 1: Convert created_utc to numeric first, handle errors
        self.df["created_utc"] = pd.to_numeric(self.df["created_utc"], errors='coerce')
        self.df = self.df.dropna(subset=['created_utc'])  # Drop bad timestamps
        self.df["date"] = pd.to_datetime(self.df["created_utc"], unit="s", utc=True).dt.tz_convert(None)
        
        print(f"Loaded {len(self.df)} Reddit comments")

    def download_stock_prices(self, start_date=None, end_date=None):
        if start_date is None:
            start_date = pd.to_datetime(self.df['date']).min() - timedelta(days=30)
        if end_date is None:
            end_date = pd.to_datetime(self.df['date']).max() + timedelta(days=90)

        tickers = self.df['tickers'].unique()
        print(f"\nDownloading price data for {len(tickers)} tickers...")

        price_data = []
        failed_tickers = []

        for ticker in tickers:
            try:
                print(f"  Downloading {ticker}...", end=' ')
                stock = yf.Ticker(ticker)
                hist = stock.history(start=start_date, end=end_date)

                if len(hist) > 0:
                    hist['ticker'] = ticker
                    hist.reset_index(inplace=True)
                    hist['Date'] = pd.to_datetime(hist['Date']).dt.tz_localize(None)
                    price_data.append(hist[['Date', 'ticker', 'Close']])
                    print(f"({len(hist)} days)")
                else:
                    failed_tickers.append(ticker)
                    print("(no data)")

            except Exception as e:
                failed_tickers.append(ticker)
                print(f"(error)")

        if len(price_data) > 0:
            self.price_df = pd.concat(price_data, ignore_index=True)
            self.price_df.columns = ['date', 'ticker', 'close_price']
            self.price_df['date'] = pd.to_datetime(self.price_df['date']).dt.tz_localize(None)
            print(f"\nSuccessfully downloaded data for {len(tickers) - len(failed_tickers)} tickers")

            if failed_tickers:
                self.df = self.df[~self.df['tickers'].isin(failed_tickers)]
        else:
            raise ValueError("Could not download any stock price data")

        return self.price_df

    def calculate_price_movements(self, time_horizons):
        self.df['date'] = pd.to_datetime(self.df['date']).dt.tz_localize(None).dt.normalize()
        self.price_df['date'] = pd.to_datetime(self.price_df['date']).dt.tz_localize(None).dt.normalize()

        merged = self.df.merge(self.price_df, left_on=['date', 'tickers'], right_on=['date', 'ticker'], how='left')
        merged = merged.rename(columns={'close_price': 'price_0'})

        for horizon in time_horizons:
            future_prices = []
            for idx, row in merged.iterrows():
                future_date = row['date'] + timedelta(days=horizon)
                future_price = self.price_df[
                    (self.price_df['ticker'] == row['tickers']) &
                    (self.price_df['date'] >= future_date)
                ]['close_price'].values

                if len(future_price) > 0:
                    future_prices.append(future_price[0])
                else:
                    future_prices.append(np.nan)

            merged[f'price_{horizon}d'] = future_prices
            merged[f'change_{horizon}d'] = ((merged[f'price_{horizon}d'] - merged['price_0']) / merged['price_0'] * 100)

        self.df = merged
        print(f"\nCalculated price movements for {len(time_horizons)} time horizons")
        return self.df

    def create_labels(self, price_threshold_pct=3, time_horizon=5):
        change_col = f'change_{time_horizon}d'
        if change_col not in self.df.columns:
            raise ValueError(f"Price changes not calculated for {time_horizon} days.")

        def classify_movement(change):
            if pd.isna(change):
                return None
            elif change > price_threshold_pct:
                return 'OP'
            elif change < -price_threshold_pct:
                return 'UP'
            else:
                return 'N'

        self.df['label'] = self.df[change_col].apply(classify_movement)
        self.df = self.df.dropna(subset=['label'])

        print(f"\nLabel distribution (threshold={price_threshold_pct}%, horizon={time_horizon}d):")
        print(self.df['label'].value_counts())
        return self.df

    def clean_comments(self):
        print("\nCleaning comment text...")
        self.df['text'] = self.df['text'].str.replace(r'http\S+|www.\S+', '', regex=True)
        self.df['text'] = self.df['text'].str.replace(r'\S+@\S+', '', regex=True)
        self.df['text'] = self.df['text'].str.replace(r'@\w+', '', regex=True)
        self.df['text'] = self.df['text'].str.replace(r'([!?.]){2,}', r'\1', regex=True)
        self.df['text'] = self.df['text'].str.replace(r'\s+', ' ', regex=True).str.strip()
        
        initial_count = len(self.df)
        self.df = self.df[self.df['text'].str.len() >= 20]
        print(f"Removed {initial_count - len(self.df)} short comments")
        print(f"Final dataset size: {len(self.df)} comments")
        return self.df

    def save_processed_data(self, output_path):
        columns_to_save = ['created_utc', 'date', 'text', 'tickers', 'subreddit', 'score', 'controversiality', 'author', 'price_0', 'label']
        change_cols = [col for col in self.df.columns if col.startswith('change_')]
        columns_to_save.extend(change_cols)
        
        save_df = self.df[columns_to_save]
        save_df.to_csv(output_path, index=False)
        print(f"\nSaved processed data to: {output_path}")
        return save_df

# FIX 2: Updated main to process multiple tickers with correct horizons
def main(tickers=None, time_horizons=[1,2,5,10,20]):
    import os
    
    if tickers is None:
        companies_dir = '../Datasets/companies/'
        tickers = [d for d in os.listdir(companies_dir) 
                  if os.path.isdir(os.path.join(companies_dir, d))]
        print(f"Found {len(tickers)} companies to process")
    
    if isinstance(tickers, str):
        tickers = [tickers]
    
    for i, ticker in enumerate(tickers, 1):
        print(f"\n{'='*80}")
        print(f"Processing {i}/{len(tickers)}: {ticker}")
        print(f"{'='*80}")
        
        try:
            data_path = f'../Datasets/companies/{ticker}/{ticker}_posts.csv'
            
            preprocessor = RedditDataPreprocessor(data_path)
            preprocessor.df['tickers'] = ticker
            
            preprocessor.download_stock_prices()
            preprocessor.calculate_price_movements(time_horizons=time_horizons)
            preprocessor.create_labels(price_threshold_pct=3, time_horizon=5)  # FIX 3: Use 5 instead of 8
            preprocessor.clean_comments()
            
            output_file = f'../results/{ticker}_processed.csv'
            preprocessor.save_processed_data(output_file)
            
            print(f"✓ {ticker} complete!")
            
        except Exception as e:
            print(f"✗ {ticker} failed: {str(e)}")
            continue

if __name__ == "__main__":
    # Option 1: Specific tickers
    # main(tickers=['AAPL', 'GOOG', 'TGT'])
    
    # Option 2: All companies
    main()
    
    # Option 3: Single company
    # main(tickers='AAPL')
    
    # Option 4: From config
    # from config import GRID_SEARCH
    # main(tickers=GRID_SEARCH['tickers'])