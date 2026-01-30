"""
Visualize model performance across horizons and thresholds
Advanced analysis with publication-quality plots
Uses config.py for settings
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
from config import PATHS

def plot_results(results_csv=None):
    """Create publication-quality visualizations"""
    
    # Use config path if not specified
    if results_csv is None:
        results_csv = f"{PATHS['results_dir']}evaluation_horizons.csv"
    
    if not os.path.exists(results_csv):
        print(f"✗ File not found: {results_csv}")
        print("Run evaluate_all_horizons.py first!")
        return
    
    df = pd.read_csv(results_csv)
    print(f"Loaded {len(df)} evaluation results")
    
    # Set style
    plt.style.use('seaborn-v0_8-darkgrid')
    sns.set_palette("husl")
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. F1 Score by Time Horizon
    ax1 = axes[0, 0]
    for threshold in sorted(df['threshold'].unique()):
        data = df.groupby(['horizon', 'threshold'])['f1_weighted'].mean().reset_index()
        data_thresh = data[data['threshold'] == threshold]
        ax1.plot(data_thresh['horizon'], data_thresh['f1_weighted'], 
                marker='o', label=f'{threshold}%', linewidth=2)
    
    ax1.set_xlabel('Time Horizon (days)', fontsize=12)
    ax1.set_ylabel('Weighted F1 Score', fontsize=12)
    ax1.set_title('Model Performance by Time Horizon', fontsize=14, fontweight='bold')
    ax1.legend(title='Threshold')
    ax1.grid(True, alpha=0.3)
    ax1.axhline(y=0.33, color='r', linestyle='--', label='Random', alpha=0.5)
    
    # 2. F1 Score by Threshold
    ax2 = axes[0, 1]
    for horizon in sorted(df['horizon'].unique()):
        data = df.groupby(['horizon', 'threshold'])['f1_weighted'].mean().reset_index()
        data_hor = data[data['horizon'] == horizon]
        ax2.plot(data_hor['threshold'], data_hor['f1_weighted'], 
                marker='s', label=f'{horizon}d', linewidth=2)
    
    ax2.set_xlabel('Price Threshold (%)', fontsize=12)
    ax2.set_ylabel('Weighted F1 Score', fontsize=12)
    ax2.set_title('Model Performance by Price Threshold', fontsize=14, fontweight='bold')
    ax2.legend(title='Horizon')
    ax2.grid(True, alpha=0.3)
    ax2.axhline(y=0.33, color='r', linestyle='--', alpha=0.5)
    
    # 3. Heatmap: F1 scores
    ax3 = axes[1, 0]
    pivot = df.groupby(['horizon', 'threshold'])['f1_weighted'].mean().reset_index()
    pivot_table = pivot.pivot(index='horizon', columns='threshold', values='f1_weighted')
    sns.heatmap(pivot_table, annot=True, fmt='.3f', cmap='RdYlGn', 
                vmin=0.3, vmax=0.7, ax=ax3, cbar_kws={'label': 'F1 Score'})
    ax3.set_xlabel('Price Threshold (%)', fontsize=12)
    ax3.set_ylabel('Time Horizon (days)', fontsize=12)
    ax3.set_title('F1 Score Heatmap (Averaged)', fontsize=14, fontweight='bold')
    
    # 4. Model comparison by company
    ax4 = axes[1, 1]
    comparison = df.groupby(['ticker', 'model'])['f1_weighted'].mean().reset_index()
    
    tickers = sorted(comparison['ticker'].unique())
    x = np.arange(len(tickers))
    width = 0.35
    
    models = sorted(comparison['model'].unique())
    for i, model in enumerate(models):
        model_data = comparison[comparison['model'] == model]
        # Reorder to match tickers order
        model_vals = [model_data[model_data['ticker']==t]['f1_weighted'].values[0] 
                     if len(model_data[model_data['ticker']==t]) > 0 else 0 
                     for t in tickers]
        offset = width * (i - len(models)/2 + 0.5)
        ax4.bar(x + offset, model_vals, width, label=model, alpha=0.8)
    
    ax4.set_xlabel('Company', fontsize=12)
    ax4.set_ylabel('Average F1 Score', fontsize=12)
    ax4.set_title('Model Comparison by Company', fontsize=14, fontweight='bold')
    ax4.set_xticks(x)
    ax4.set_xticklabels(tickers)
    ax4.legend()
    ax4.grid(True, alpha=0.3, axis='y')
    ax4.axhline(y=0.33, color='r', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    
    output_file = f"{PATHS['results_dir']}performance_analysis.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved visualization to: {output_file}")
    
    # Summary statistics
    print("\n" + "="*80)
    print("PERFORMANCE SUMMARY")
    print("="*80)
    
    print(f"\nBest configuration:")
    best = df.loc[df['f1_weighted'].idxmax()]
    print(f"  Ticker: {best['ticker']}")
    print(f"  Model: {best['model']}")
    print(f"  Horizon: {best['horizon']}d")
    print(f"  Threshold: {best['threshold']}%")
    print(f"  F1 Score: {best['f1_weighted']:.4f}")
    print(f"  Precision: {best['precision']:.4f}")
    
    print(f"\nWorst configuration:")
    worst = df.loc[df['f1_weighted'].idxmin()]
    print(f"  Ticker: {worst['ticker']}")
    print(f"  Model: {worst['model']}")
    print(f"  Horizon: {worst['horizon']}d")
    print(f"  Threshold: {worst['threshold']}%")
    print(f"  F1 Score: {worst['f1_weighted']:.4f}")
    
    print(f"\nOverall statistics:")
    print(f"  Mean F1: {df['f1_weighted'].mean():.4f}")
    print(f"  Std F1: {df['f1_weighted'].std():.4f}")
    print(f"  Min F1: {df['f1_weighted'].min():.4f}")
    print(f"  Max F1: {df['f1_weighted'].max():.4f}")
    
    print(f"\nBest settings by category:")
    print(f"  Best horizon: {df.groupby('horizon')['f1_weighted'].mean().idxmax()}d (F1={df.groupby('horizon')['f1_weighted'].mean().max():.3f})")
    print(f"  Best threshold: {df.groupby('threshold')['f1_weighted'].mean().idxmax()}% (F1={df.groupby('threshold')['f1_weighted'].mean().max():.3f})")
    print(f"  Best model: {df.groupby('model')['f1_weighted'].mean().idxmax()} (F1={df.groupby('model')['f1_weighted'].mean().max():.3f})")
    print(f"  Best ticker: {df.groupby('ticker')['f1_weighted'].mean().idxmax()} (F1={df.groupby('ticker')['f1_weighted'].mean().max():.3f})")
    
    # Create additional detailed plots
    create_detailed_plots(df)


def create_detailed_plots(df):
    """Create additional detailed analysis plots"""
    
    # Plot 1: Per-company performance breakdown
    fig, ax = plt.subplots(figsize=(12, 6))
    
    for ticker in df['ticker'].unique():
        ticker_data = df[df['ticker'] == ticker].groupby('horizon')['f1_weighted'].mean()
        ax.plot(ticker_data.index, ticker_data.values, marker='o', label=ticker, linewidth=2)
    
    ax.set_xlabel('Time Horizon (days)', fontsize=12)
    ax.set_ylabel('Average F1 Score', fontsize=12)
    ax.set_title('Company-Specific Performance Across Horizons', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0.33, color='r', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    output_file = f"{PATHS['results_dir']}company_comparison.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_file}")
    
    # Plot 2: Model performance distribution
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for model in df['model'].unique():
        model_data = df[df['model'] == model]['f1_weighted']
        ax.hist(model_data, alpha=0.6, label=model, bins=20)
    
    ax.set_xlabel('F1 Score', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title('F1 Score Distribution by Model', fontsize=14, fontweight='bold')
    ax.legend()
    ax.axvline(x=0.33, color='r', linestyle='--', alpha=0.5)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    output_file = f"{PATHS['results_dir']}f1_distribution.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_file}")


if __name__ == "__main__":
    # Uses config.py automatically
    plot_results()