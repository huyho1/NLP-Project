#!/usr/bin/env python3
"""
Reddit Stock Sentiment - Preprocessing Pipeline
Filters companies and preprocesses data with comprehensive statistics
"""

import pandas as pd
import numpy as np
import os
import re
import sys
from datetime import datetime, timedelta
import yfinance as yf
import time
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ============================================================================
# CONFIGURATION
# ============================================================================

CONFIG = {
    'min_samples': 500,
    'max_samples': 50000,  # Cap at 50k for training speed
    'min_ticker_length': 3,
    'time_horizons': [1, 2, 3],
    'label_horizon': 3,
    'price_threshold_pct': 3,
    'min_comment_length': 20,
    'random_seed': 42,  # For reproducible sampling
    
    # Paths
    'input_dir': '../Datasets/companies/',
    'output_dir': '../data_preprocessed/',
    'log_dir': '../logs/',
    'stats_dir': '../data_statistics/',
}

# ============================================================================
# SETUP DIRECTORIES
# ============================================================================

def setup_directories():
    """Create all necessary directories"""
    for dir_path in [CONFIG['output_dir'], CONFIG['log_dir'], CONFIG['stats_dir']]:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
    print("✓ Directories created")

# ============================================================================
# LOGGING
# ============================================================================

class Logger:
    def __init__(self):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file = f"{CONFIG['log_dir']}preprocessing_{timestamp}.log"
        self.start_time = time.time()
        
        with open(self.log_file, 'w') as f:
            f.write(f"{'='*80}\n")
            f.write(f"REDDIT SENTIMENT PREPROCESSING LOG\n")
            f.write(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"{'='*80}\n\n")
    
    def log(self, message, print_console=True):
        """Log to both file and console"""
        with open(self.log_file, 'a') as f:
            f.write(message + '\n')
        if print_console:
            print(message)
    
    def log_company(self, ticker, status, reason, details=None):
        """Log company processing result"""
        self.log(f"\n{'='*80}")
        self.log(f"COMPANY: {ticker}")
        self.log(f"  Status: {'✓ PROCESSED' if status == 'processed' else '✗ REJECTED'}")
        self.log(f"  Reason: {reason}")
        
        if details:
            for key, value in details.items():
                self.log(f"  {key}: {value}")
        self.log(f"{'='*80}")
    
    def finalize(self):
        """Write final statistics to log"""
        elapsed = time.time() - self.start_time
        self.log(f"\n{'='*80}")
        self.log(f"PREPROCESSING COMPLETED")
        self.log(f"Total time: {elapsed/60:.1f} minutes")
        self.log(f"{'='*80}")

# ============================================================================
# REDDIT DATA PREPROCESSOR
# ============================================================================

class RedditDataPreprocessor:
    def __init__(self, reddit_csv_path, ticker):
        self.ticker = ticker
        self.df = pd.read_csv(reddit_csv_path)
        self.df = self.df.rename(columns={"body": "text"})
        
        # Convert timestamps
        self.df["created_utc"] = pd.to_numeric(self.df["created_utc"], errors='coerce')
        self.df = self.df.dropna(subset=['created_utc'])
        self.df["date"] = pd.to_datetime(self.df["created_utc"], unit="s", utc=True).dt.tz_convert(None)
        self.df['tickers'] = ticker
        
        self.processing_time = 0
        self.stats = {}

    def download_stock_prices(self, start_date=None, end_date=None):
        """Download historical prices"""
        if start_date is None:
            start_date = pd.to_datetime(self.df['date']).min() - timedelta(days=30)
        if end_date is None:
            end_date = pd.to_datetime(self.df['date']).max() + timedelta(days=90)

        try:
            stock = yf.Ticker(self.ticker)
            hist = stock.history(start=start_date, end=end_date)

            if len(hist) == 0:
                raise ValueError("No price data available")

            hist['ticker'] = self.ticker
            hist.reset_index(inplace=True)
            hist['Date'] = pd.to_datetime(hist['Date']).dt.tz_localize(None)
            
            self.price_df = hist[['Date', 'ticker', 'Close']].copy()
            self.price_df.columns = ['date', 'ticker', 'close_price']
            self.price_df['date'] = pd.to_datetime(self.price_df['date']).dt.tz_localize(None)
            
            self.stats['price_days'] = len(hist)
            return True

        except Exception as e:
            raise ValueError(f"Price download failed: {str(e)}")

    def calculate_price_movements(self, time_horizons):
        """Calculate price changes for multiple horizons"""
        self.df['date'] = pd.to_datetime(self.df['date']).dt.tz_localize(None).dt.normalize()
        self.price_df['date'] = pd.to_datetime(self.price_df['date']).dt.tz_localize(None).dt.normalize()

        # Merge with current prices
        merged = self.df.merge(
            self.price_df, 
            left_on=['date', 'tickers'], 
            right_on=['date', 'ticker'], 
            how='left'
        )
        merged = merged.rename(columns={'close_price': 'price_0'})

        # Calculate future price changes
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
            merged[f'change_{horizon}d'] = (
                (merged[f'price_{horizon}d'] - merged['price_0']) / merged['price_0'] * 100
            )

        self.df = merged
        return self.df

    def create_labels(self, price_threshold_pct, time_horizon):
        """Create sentiment labels based on price movement"""
        change_col = f'change_{time_horizon}d'
        
        if change_col not in self.df.columns:
            raise ValueError(f"Price changes not calculated for {time_horizon} days")

        def classify_movement(change):
            if pd.isna(change):
                return None
            elif change > price_threshold_pct:
                return 'OP'  # Outperform (Bullish)
            elif change < -price_threshold_pct:
                return 'UP'  # Underperform (Bearish)
            else:
                return 'N'   # Neutral

        self.df['label'] = self.df[change_col].apply(classify_movement)
        self.df = self.df.dropna(subset=['label'])
        
        # Store label statistics
        label_counts = self.df['label'].value_counts()
        self.stats['op_count'] = label_counts.get('OP', 0)
        self.stats['n_count'] = label_counts.get('N', 0)
        self.stats['up_count'] = label_counts.get('UP', 0)
        
        return self.df

    def clean_comments(self):
        """Clean and filter comment text"""
        # Text cleaning
        self.df['text'] = self.df['text'].str.replace(r'http\S+|www.\S+', '', regex=True)
        self.df['text'] = self.df['text'].str.replace(r'\S+@\S+', '', regex=True)
        self.df['text'] = self.df['text'].str.replace(r'@\w+', '', regex=True)
        self.df['text'] = self.df['text'].str.replace(r'([!?.]){2,}', r'\1', regex=True)
        self.df['text'] = self.df['text'].str.replace(r'\s+', ' ', regex=True).str.strip()
        
        # Filter short comments
        initial_count = len(self.df)
        self.df = self.df[self.df['text'].str.len() >= CONFIG['min_comment_length']]
        self.stats['removed_short'] = initial_count - len(self.df)
        
        return self.df

    def save_processed_data(self, output_path):
        """Save processed data"""
        columns_to_save = [
            'created_utc', 'date', 'text', 'tickers', 
            'subreddit', 'score', 'controversiality', 'author',
            'price_0', 'label'
        ]
        
        # Add change columns
        change_cols = [col for col in self.df.columns if col.startswith('change_')]
        columns_to_save.extend(change_cols)
        
        save_df = self.df[columns_to_save]
        save_df.to_csv(output_path, index=False)
        
        self.stats['final_samples'] = len(save_df)
        return save_df

# ============================================================================
# FILTERING & PROCESSING
# ============================================================================

def should_process_company(ticker, sample_count):
    """Check if company meets filtering criteria"""
    
    # Check ticker length
    if len(ticker) < CONFIG['min_ticker_length']:
        return False, f"Ticker too short ({len(ticker)} < {CONFIG['min_ticker_length']})"
    
    # Check minimum sample count
    if sample_count < CONFIG['min_samples']:
        return False, f"Too few samples ({sample_count:,} < {CONFIG['min_samples']:,})"
    
    # NO max check here - we'll sample down to 50k after loading if needed
    
    return True, "Passed filters"

def process_all_companies(logger):
    """Main processing loop"""
    
    # Initialize tracking
    results = []
    processed_count = 0
    rejected_count = 0
    
    # Get all companies
    companies_dir = CONFIG['input_dir']
    all_tickers = [d for d in os.listdir(companies_dir) 
                   if os.path.isdir(os.path.join(companies_dir, d))]
    
    logger.log(f"\nFound {len(all_tickers)} companies to analyze\n")
    
    # Process each company
    for i, ticker in enumerate(all_tickers, 1):
        print(f"\n[{i}/{len(all_tickers)}] Processing {ticker}...")
        start_time = time.time()
        
        try:
            # Load data to check sample count
            data_path = f'{companies_dir}{ticker}/{ticker}_posts.csv'
            
            if not os.path.exists(data_path):
                logger.log_company(ticker, 'rejected', 'File not found', {})
                results.append({
                    'ticker': ticker,
                    'status': 'rejected',
                    'reason': 'file_not_found',
                    'samples': 0,
                    'ticker_length': len(ticker),
                    'processing_time_sec': 0
                })
                rejected_count += 1
                continue
            
            # Quick sample count
            df_temp = pd.read_csv(data_path)
            sample_count = len(df_temp)
            del df_temp
            
            # Check filters
            should_process, reason = should_process_company(ticker, sample_count)
            
            if not should_process:
                logger.log_company(ticker, 'rejected', reason, {
                    'Samples': f"{sample_count:,}",
                    'Ticker length': len(ticker)
                })
                
                results.append({
                    'ticker': ticker,
                    'status': 'rejected',
                    'reason': reason,
                    'samples': sample_count,
                    'ticker_length': len(ticker),
                    'processing_time_sec': 0,
                    'op_count': 0,
                    'n_count': 0,
                    'up_count': 0
                })
                rejected_count += 1
                continue
            
            # PROCESS COMPANY
            preprocessor = RedditDataPreprocessor(data_path, ticker)
            
            # Apply 50k cap with quality-based sampling (with fallback)
            if len(preprocessor.df) > CONFIG['max_samples']:
                original_count = len(preprocessor.df)
                
                try:
                    # Try quality-based sampling by score
                    preprocessor.df = preprocessor.df.nlargest(CONFIG['max_samples'], 'score')
                    print(f"  → Sampled top {CONFIG['max_samples']:,} by score (from {original_count:,})")
                except (KeyError, TypeError, ValueError):
                    # Fallback to random sampling if score column missing or wrong dtype
                    preprocessor.df = preprocessor.df.sample(
                        n=CONFIG['max_samples'], 
                        random_state=CONFIG['random_seed']
                    )
                    print(f"  → Random sample {CONFIG['max_samples']:,} (from {original_count:,}, seed={CONFIG['random_seed']})")
            
            # Download prices
            preprocessor.download_stock_prices()
            
            # Calculate movements
            preprocessor.calculate_price_movements(
                time_horizons=CONFIG['time_horizons']
            )
            
            # Create labels
            preprocessor.create_labels(
                price_threshold_pct=CONFIG['price_threshold_pct'],
                time_horizon=CONFIG['label_horizon']
            )
            
            # Clean comments
            preprocessor.clean_comments()
            
            # Save
            output_path = f"{CONFIG['output_dir']}{ticker}_processed.csv"
            preprocessor.save_processed_data(output_path)
            
            # Calculate processing time
            processing_time = time.time() - start_time
            
            # Log success
            logger.log_company(ticker, 'processed', 'Success', {
                'Samples': f"{sample_count:,}",
                'Ticker length': len(ticker),
                'Labels': f"OP={preprocessor.stats['op_count']}, N={preprocessor.stats['n_count']}, UP={preprocessor.stats['up_count']}",
                'Price days': preprocessor.stats['price_days'],
                'Processing time': f"{processing_time:.1f}s"
            })
            
            # Store results
            results.append({
                'ticker': ticker,
                'status': 'processed',
                'reason': 'success',
                'samples': sample_count,
                'ticker_length': len(ticker),
                'op_count': preprocessor.stats['op_count'],
                'n_count': preprocessor.stats['n_count'],
                'up_count': preprocessor.stats['up_count'],
                'price_days': preprocessor.stats['price_days'],
                'processing_time_sec': processing_time
            })
            processed_count += 1
            
            print(f"  ✓ {ticker} processed successfully ({processing_time:.1f}s)")
            
        except Exception as e:
            processing_time = time.time() - start_time
            error_msg = str(e)
            
            logger.log_company(ticker, 'rejected', f'Error: {error_msg}', {
                'Processing time': f"{processing_time:.1f}s"
            })
            
            results.append({
                'ticker': ticker,
                'status': 'rejected',
                'reason': f'error: {error_msg}',
                'samples': sample_count if 'sample_count' in locals() else 0,
                'ticker_length': len(ticker),
                'processing_time_sec': processing_time,
                'op_count': 0,
                'n_count': 0,
                'up_count': 0
            })
            rejected_count += 1
            
            print(f"  ✗ {ticker} failed: {error_msg}")
            continue
    
    logger.log(f"\n{'='*80}")
    logger.log(f"PROCESSING SUMMARY")
    logger.log(f"{'='*80}")
    logger.log(f"Total companies: {len(all_tickers)}")
    logger.log(f"Processed: {processed_count}")
    logger.log(f"Rejected: {rejected_count}")
    logger.log(f"{'='*80}\n")
    
    return pd.DataFrame(results)

# ============================================================================
# STATISTICS & VISUALIZATION
# ============================================================================

def generate_statistics(results_df, logger):
    """Generate comprehensive statistics"""
    
    logger.log("\nGenerating statistics...")
    
    # 1. Save processing summary
    summary_path = f"{CONFIG['stats_dir']}processing_summary.csv"
    results_df.to_csv(summary_path, index=False)
    logger.log(f"  ✓ Saved: {summary_path}")
    
    # 2. Save accepted companies only
    accepted = results_df[results_df['status'] == 'processed']
    accepted_path = f"{CONFIG['stats_dir']}accepted_companies.csv"
    accepted.to_csv(accepted_path, index=False)
    logger.log(f"  ✓ Saved: {accepted_path}")
    
    # 3. Generate text statistics
    stats_text = f"""{'='*80}
PREPROCESSING STATISTICS
{'='*80}

Total companies scanned: {len(results_df)}
Processed successfully: {len(accepted)}
Rejected: {len(results_df) - len(accepted)}

Rejection Reasons:
"""
    
    rejected = results_df[results_df['status'] == 'rejected']
    for reason in rejected['reason'].value_counts().items():
        stats_text += f"  - {reason[0]}: {reason[1]}\n"
    
    if len(accepted) > 0:
        stats_text += f"""
Data Summary:
  Total samples processed: {accepted['samples'].sum():,}
  Average samples/company: {accepted['samples'].mean():.0f}
  Total processing time: {accepted['processing_time_sec'].sum()/60:.1f} minutes

Label Distribution (all companies):
  OP (Bullish): {accepted['op_count'].sum():,} ({accepted['op_count'].sum()/accepted[['op_count','n_count','up_count']].sum().sum()*100:.1f}%)
  N (Neutral): {accepted['n_count'].sum():,} ({accepted['n_count'].sum()/accepted[['op_count','n_count','up_count']].sum().sum()*100:.1f}%)
  UP (Bearish): {accepted['up_count'].sum():,} ({accepted['up_count'].sum()/accepted[['op_count','n_count','up_count']].sum().sum()*100:.1f}%)

Configuration:
  Time Horizons: {CONFIG['time_horizons']} days
  Price Threshold: {CONFIG['price_threshold_pct']}%
  Label Horizon: {CONFIG['label_horizon']} days
  Sample Range: {CONFIG['min_samples']:,} - {CONFIG['max_samples']:,}
  Min Ticker Length: {CONFIG['min_ticker_length']}
"""
    
    stats_path = f"{CONFIG['stats_dir']}processing_stats.txt"
    with open(stats_path, 'w') as f:
        f.write(stats_text)
    logger.log(f"  ✓ Saved: {stats_path}")
    
    # 4. Ticker length analysis
    ticker_analysis = results_df.groupby('ticker_length').agg({
        'ticker': 'count',
        'samples': 'mean'
    }).reset_index()
    ticker_analysis.columns = ['ticker_length', 'company_count', 'avg_samples']
    ticker_analysis['rejected_count'] = rejected.groupby('ticker_length').size().reindex(ticker_analysis['ticker_length'], fill_value=0).values
    
    ticker_path = f"{CONFIG['stats_dir']}ticker_analysis.csv"
    ticker_analysis.to_csv(ticker_path, index=False)
    logger.log(f"  ✓ Saved: {ticker_path}")

def generate_visualizations(results_df, logger):
    """Generate visualization plots"""
    
    logger.log("\nGenerating visualizations...")
    
    sns.set_style("whitegrid")
    
    # 1. Sample Distribution
    fig, ax = plt.subplots(figsize=(12, 6))
    
    bins = np.logspace(0, 6, 50)
    ax.hist(results_df['samples'], bins=bins, alpha=0.7, color='steelblue', edgecolor='black')
    ax.axvline(CONFIG['min_samples'], color='green', linestyle='--', linewidth=2, label=f'Min: {CONFIG["min_samples"]}')
    ax.axvline(CONFIG['max_samples'], color='red', linestyle='--', linewidth=2, label=f'Max: {CONFIG["max_samples"]}')
    
    ax.set_xscale('log')
    ax.set_xlabel('Sample Count (log scale)', fontsize=12)
    ax.set_ylabel('Number of Companies', fontsize=12)
    ax.set_title('Company Sample Distribution', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    sample_dist_path = f"{CONFIG['stats_dir']}sample_distribution.png"
    plt.savefig(sample_dist_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.log(f"  ✓ Saved: {sample_dist_path}")
    
    # 2. Label Distribution (only processed companies)
    accepted = results_df[results_df['status'] == 'processed'].copy()
    
    if len(accepted) > 0:
        fig, ax = plt.subplots(figsize=(14, 8))
        
        # Sort by total samples
        accepted = accepted.sort_values('samples', ascending=False)
        
        x = np.arange(len(accepted))
        width = 0.8
        
        ax.bar(x, accepted['op_count'], width, label='OP (Bullish)', color='green', alpha=0.8)
        ax.bar(x, accepted['n_count'], width, bottom=accepted['op_count'], 
               label='N (Neutral)', color='gray', alpha=0.8)
        ax.bar(x, accepted['up_count'], width, 
               bottom=accepted['op_count'] + accepted['n_count'],
               label='UP (Bearish)', color='red', alpha=0.8)
        
        ax.set_xlabel('Company', fontsize=12)
        ax.set_ylabel('Sample Count', fontsize=12)
        ax.set_title('Label Distribution by Company', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(accepted['ticker'], rotation=90, fontsize=8)
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        label_dist_path = f"{CONFIG['stats_dir']}label_distribution.png"
        plt.savefig(label_dist_path, dpi=300, bbox_inches='tight')
        plt.close()
        logger.log(f"  ✓ Saved: {label_dist_path}")
        
        # 3. Processing Timeline
        fig, ax = plt.subplots(figsize=(14, 6))
        
        ax.barh(accepted['ticker'], accepted['processing_time_sec'], color='steelblue', alpha=0.8)
        ax.set_xlabel('Processing Time (seconds)', fontsize=12)
        ax.set_ylabel('Company', fontsize=12)
        ax.set_title('Processing Time per Company', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        timeline_path = f"{CONFIG['stats_dir']}processing_timeline.png"
        plt.savefig(timeline_path, dpi=300, bbox_inches='tight')
        plt.close()
        logger.log(f"  ✓ Saved: {timeline_path}")

# ============================================================================
# MAIN
# ============================================================================

def main():
    """Main preprocessing pipeline"""
    
    print("="*80)
    print("REDDIT SENTIMENT PREPROCESSING PIPELINE")
    print("="*80)
    print(f"\nConfiguration:")
    print(f"  Sample range: {CONFIG['min_samples']:,} - {CONFIG['max_samples']:,}")
    print(f"  Min ticker length: {CONFIG['min_ticker_length']}")
    print(f"  Time horizons: {CONFIG['time_horizons']} days")
    print(f"  Label horizon: {CONFIG['label_horizon']} days")
    print(f"  Price threshold: {CONFIG['price_threshold_pct']}%")
    print("="*80)
    
    # Setup
    setup_directories()
    logger = Logger()
    
    # Process all companies
    results_df = process_all_companies(logger)
    
    # Generate statistics
    generate_statistics(results_df, logger)
    
    # Generate visualizations
    generate_visualizations(results_df, logger)
    
    # Finalize
    logger.finalize()
    
    print("\n" + "="*80)
    print("PREPROCESSING COMPLETE!")
    print("="*80)
    print(f"\nOutput directories:")
    print(f"  - Processed data: {CONFIG['output_dir']}")
    print(f"  - Statistics: {CONFIG['stats_dir']}")
    print(f"  - Logs: {CONFIG['log_dir']}")
    print("\nCheck logs and statistics for detailed results.")
    print("="*80)

if __name__ == "__main__":
    main()