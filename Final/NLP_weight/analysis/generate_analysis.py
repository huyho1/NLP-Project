#!/usr/bin/env python3
"""
Universal Model Analysis & Visualization
Generates comprehensive analysis across horizons, thresholds, and companies
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from config_training import PATHS

# ============================================================================
# CONFIGURATION
# ============================================================================

ANALYSIS_CONFIG = {
    'horizons': [1, 2, 3],  # Days ahead to test
    'thresholds': [1, 3, 5, 7],  # Price thresholds (%)
    'predictions_dir': PATHS['predictions_dir'],
    'data_dir': PATHS['data_dir'],
    'output_dir': '../analysis_results/',
}

# Filtering thresholds (should match preprocessing)
FILTERING_THRESHOLDS = {
    'min_samples': 500,
    'max_samples': 50000,  # Increased to keep AAPL, GOOG, etc.
    'min_ticker_length': 3,
}

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def relabel_data(df, threshold, horizon):
    """
    Recalculate labels based on different threshold and horizon
    
    Args:
        df: DataFrame with price changes
        threshold: Price threshold percentage
        horizon: Time horizon in days
    
    Returns:
        Array of new labels
    """
    change_col = f'change_{horizon}d'
    
    if change_col not in df.columns:
        raise ValueError(f"Column {change_col} not found in data")
    
    def classify(change):
        if pd.isna(change):
            return None
        elif change > threshold:
            return 'OP'  # Outperform
        elif change < -threshold:
            return 'UP'  # Underperform
        else:
            return 'N'   # Neutral
    
    labels = df[change_col].apply(classify)
    return labels.dropna()

def load_test_data():
    """Load original test data with all horizons"""
    print("Loading test data...")
    
    # Load predictions
    test_tickers = np.load(f"{ANALYSIS_CONFIG['predictions_dir']}test_tickers.npy", 
                          allow_pickle=True)
    
    # Load original data to get price changes
    # Reconstruct test set from preprocessed files
    all_data = []
    unique_tickers = np.unique(test_tickers)
    
    for ticker in unique_tickers:
        filepath = f"{ANALYSIS_CONFIG['data_dir']}{ticker}_processed.csv"
        if os.path.exists(filepath):
            df = pd.read_csv(filepath)
            df['ticker'] = ticker
            all_data.append(df)
    
    combined = pd.concat(all_data, ignore_index=True)
    
    # Split same way as training (80/20)
    from sklearn.model_selection import train_test_split
    _, test_df = train_test_split(
        combined,
        test_size=0.2,
        random_state=42,
        stratify=combined['label']
    )
    
    print(f"✓ Loaded {len(test_df)} test samples from {len(unique_tickers)} companies")
    
    return test_df

# ============================================================================
# ANALYSIS FUNCTIONS
# ============================================================================

def analyze_all_configurations():
    """
    Comprehensive analysis across all configurations
    Returns DataFrame with all results
    """
    
    print("\n" + "="*80)
    print("UNIVERSAL MODEL ANALYSIS")
    print("="*80)
    
    # Load predictions and metadata
    roberta_preds = np.load(f"{ANALYSIS_CONFIG['predictions_dir']}roberta_predictions.npy")
    finbert_preds = np.load(f"{ANALYSIS_CONFIG['predictions_dir']}finbert_predictions.npy")
    true_labels_saved = np.load(f"{ANALYSIS_CONFIG['predictions_dir']}true_labels.npy")
    test_tickers = np.load(f"{ANALYSIS_CONFIG['predictions_dir']}test_tickers.npy", allow_pickle=True)
    
    n_samples = len(roberta_preds)
    
    print(f"✓ Loaded {n_samples} test samples")
    print(f"✓ Predictions shape: {roberta_preds.shape}")
    print(f"✓ Unique companies: {len(np.unique(test_tickers))}")
    
    # Load original preprocessed data to get price changes
    print("\nLoading preprocessed data for price changes...")
    all_data = []
    for ticker in np.unique(test_tickers):
        filepath = f"{ANALYSIS_CONFIG['data_dir']}{ticker}_processed.csv"
        if os.path.exists(filepath):
            df = pd.read_csv(filepath)
            df['ticker'] = ticker
            all_data.append(df)
    
    if not all_data:
        raise ValueError("No preprocessed data found!")
    
    combined = pd.concat(all_data, ignore_index=True)
    
    # Match test samples by creating same split
    from sklearn.model_selection import train_test_split
    _, test_df = train_test_split(
        combined,
        test_size=0.2,
        random_state=42,
        stratify=combined['label']
    )
    
    # Ensure lengths match
    if len(test_df) != n_samples:
        print(f"⚠ Warning: test_df ({len(test_df)}) != predictions ({n_samples})")
        min_len = min(len(test_df), n_samples)
        test_df = test_df.iloc[:min_len].reset_index(drop=True)
        roberta_preds = roberta_preds[:min_len]
        finbert_preds = finbert_preds[:min_len]
        test_tickers = test_tickers[:min_len]
        print(f"✓ Trimmed to {min_len} samples")
    
    test_df = test_df.reset_index(drop=True)
    
    # Results storage
    results = []
    total_configs = len(ANALYSIS_CONFIG['horizons']) * len(ANALYSIS_CONFIG['thresholds'])
    
    for current, (horizon, threshold) in enumerate(
        [(h, t) for h in ANALYSIS_CONFIG['horizons'] for t in ANALYSIS_CONFIG['thresholds']], 1
    ):
        print(f"\n[{current}/{total_configs}] Testing horizon={horizon}d, threshold={threshold}%")
        
        # Relabel based on price changes
        try:
            new_labels = relabel_data(test_df, threshold, horizon)
        except Exception as e:
            print(f"  ✗ Skipping: {str(e)}")
            continue
        
        # Get valid mask where labels exist
        valid_mask = test_df.index.isin(new_labels.index)
        valid_idx = np.where(valid_mask)[0]
        
        if len(valid_idx) < 100:
            print(f"  ✗ Too few samples ({len(valid_idx)})")
            continue
        
        # Extract valid predictions
        valid_roberta = roberta_preds[valid_idx]
        valid_finbert = finbert_preds[valid_idx]
        valid_tickers = test_tickers[valid_idx]
        
        # Convert labels
        label_map = {'UP': 0, 'N': 1, 'OP': 2}
        true_labels = np.array([label_map[l] for l in new_labels.values])
        
        pred_roberta = np.argmax(valid_roberta, axis=1)
        pred_finbert = np.argmax(valid_finbert, axis=1)
        
        # Ensemble
        ensemble_probs = 0.6 * valid_finbert + 0.4 * valid_roberta
        pred_ensemble = np.argmax(ensemble_probs, axis=1)
        
        # Overall scores
        for model_name, predictions in [('RoBERTa', pred_roberta), 
                                       ('FinBERT', pred_finbert),
                                       ('Ensemble', pred_ensemble)]:
            
            f1_w = f1_score(true_labels, predictions, average='weighted', zero_division=0)
            f1_m = f1_score(true_labels, predictions, average='macro', zero_division=0)
            
            results.append({
                'model': model_name, 'horizon': horizon, 'threshold': threshold,
                'ticker': 'ALL', 'f1_weighted': f1_w, 'f1_macro': f1_m,
                'n_samples': len(true_labels)
            })
            
            print(f"  {model_name}: F1={f1_w:.4f}")
        
        # Per-company
        for ticker in np.unique(valid_tickers):
            ticker_mask = valid_tickers == ticker
            ticker_idx = np.where(ticker_mask)[0]
            
            if len(ticker_idx) < 10:
                continue
            
            t_true = true_labels[ticker_idx]
            t_r = pred_roberta[ticker_idx]
            t_f = pred_finbert[ticker_idx]
            t_e = pred_ensemble[ticker_idx]
            
            for model_name, preds in [('RoBERTa', t_r), ('FinBERT', t_f), ('Ensemble', t_e)]:
                f1_w = f1_score(t_true, preds, average='weighted', zero_division=0)
                f1_m = f1_score(t_true, preds, average='macro', zero_division=0)
                
                results.append({
                    'model': model_name, 'horizon': horizon, 'threshold': threshold,
                    'ticker': ticker, 'f1_weighted': f1_w, 'f1_macro': f1_m,
                    'n_samples': len(t_true)
                })
    
    results_df = pd.DataFrame(results)
    print(f"\n✓ Analysis complete: {len(results_df)} results")
    
    return results_df

# ============================================================================
# VISUALIZATION
# ============================================================================

def create_visualizations(results_df):
    """Generate all analysis plots"""
    
    os.makedirs(ANALYSIS_CONFIG['output_dir'], exist_ok=True)
    
    # Filter to overall results
    overall = results_df[results_df['ticker'] == 'ALL']
    per_company = results_df[results_df['ticker'] != 'ALL']
    
    print("\nGenerating visualizations...")
    
    # ==== Plot 1: Model Comparison ====
    fig, ax = plt.subplots(figsize=(10, 6))
    
    model_avg = overall.groupby('model')['f1_weighted'].mean().sort_values(ascending=False)
    colors = ['#2ecc71' if i == 0 else '#3498db' for i in range(len(model_avg))]
    bars = ax.bar(model_avg.index, model_avg.values, color=colors, alpha=0.8)
    
    ax.axhline(y=0.33, color='r', linestyle='--', alpha=0.5, label='Random Baseline')
    ax.axhline(y=0.50, color='orange', linestyle='--', alpha=0.5, label='Paper Baseline')
    
    ax.set_ylabel('Average F1 Score', fontsize=12)
    ax.set_title('Model Comparison (RoBERTa vs FinBERT vs Ensemble)', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add values on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f"{ANALYSIS_CONFIG['output_dir']}model_comparison.png", dpi=300, bbox_inches='tight')
    print("  ✓ model_comparison.png")
    
    # ==== Plot 2: Performance by Horizon ====
    fig, ax = plt.subplots(figsize=(12, 6))
    
    for threshold in sorted(overall['threshold'].unique()):
        data = overall[overall['threshold'] == threshold].groupby('horizon')['f1_weighted'].mean()
        ax.plot(data.index, data.values, marker='o', label=f'{threshold}%', linewidth=2)
    
    ax.set_xlabel('Time Horizon (days)', fontsize=12)
    ax.set_ylabel('Weighted F1 Score', fontsize=12)
    ax.set_title('Model Performance by Time Horizon', fontsize=14, fontweight='bold')
    ax.legend(title='Threshold')
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0.33, color='r', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(f"{ANALYSIS_CONFIG['output_dir']}performance_by_horizon.png", dpi=300, bbox_inches='tight')
    print("  ✓ performance_by_horizon.png")
    
    # ==== Plot 3: Performance by Threshold ====
    fig, ax = plt.subplots(figsize=(12, 6))
    
    for horizon in sorted(overall['horizon'].unique()):
        data = overall[overall['horizon'] == horizon].groupby('threshold')['f1_weighted'].mean()
        ax.plot(data.index, data.values, marker='s', label=f'{horizon}d', linewidth=2)
    
    ax.set_xlabel('Price Threshold (%)', fontsize=12)
    ax.set_ylabel('Weighted F1 Score', fontsize=12)
    ax.set_title('Model Performance by Price Threshold', fontsize=14, fontweight='bold')
    ax.legend(title='Horizon')
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0.33, color='r', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(f"{ANALYSIS_CONFIG['output_dir']}performance_by_threshold.png", dpi=300, bbox_inches='tight')
    print("  ✓ performance_by_threshold.png")
    
    # ==== Plot 4: Heatmap ====
    fig, ax = plt.subplots(figsize=(10, 8))
    
    pivot = overall.groupby(['horizon', 'threshold'])['f1_weighted'].mean().reset_index()
    pivot_table = pivot.pivot(index='horizon', columns='threshold', values='f1_weighted')
    
    sns.heatmap(pivot_table, annot=True, fmt='.3f', cmap='RdYlGn',
                vmin=0.3, vmax=0.8, ax=ax, cbar_kws={'label': 'F1 Score'})
    ax.set_xlabel('Price Threshold (%)', fontsize=12)
    ax.set_ylabel('Time Horizon (days)', fontsize=12)
    ax.set_title('F1 Score Heatmap (Averaged Across Models)', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f"{ANALYSIS_CONFIG['output_dir']}heatmap.png", dpi=300, bbox_inches='tight')
    print("  ✓ heatmap.png")
    
    # ==== Plot 5: Individual Company Plots (Separate Files) ====
    print("\n  Generating per-company plots...")
    
    company_dir = f"{ANALYSIS_CONFIG['output_dir']}companies/"
    os.makedirs(company_dir, exist_ok=True)
    
    companies_to_plot = per_company.groupby('ticker')['n_samples'].sum().nlargest(20).index
    
    for i, ticker in enumerate(companies_to_plot, 1):
        company_data = per_company[per_company['ticker'] == ticker]
        
        if len(company_data) == 0:
            continue
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(f'{ticker} - Comprehensive Analysis', fontsize=16, fontweight='bold')
        
        # Plot 1: Performance by Horizon
        ax1 = axes[0, 0]
        for model in ['RoBERTa', 'FinBERT', 'Ensemble']:
            data = company_data[company_data['model'] == model].groupby('horizon')['f1_weighted'].mean()
            if len(data) > 0:
                ax1.plot(data.index, data.values, marker='o', label=model, linewidth=2)
        ax1.set_xlabel('Time Horizon (days)')
        ax1.set_ylabel('F1 Score')
        ax1.set_title('Performance by Time Horizon')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.axhline(y=0.33, color='r', linestyle='--', alpha=0.5)
        
        # Plot 2: Performance by Threshold
        ax2 = axes[0, 1]
        for model in ['RoBERTa', 'FinBERT', 'Ensemble']:
            data = company_data[company_data['model'] == model].groupby('threshold')['f1_weighted'].mean()
            if len(data) > 0:
                ax2.plot(data.index, data.values, marker='s', label=model, linewidth=2)
        ax2.set_xlabel('Price Threshold (%)')
        ax2.set_ylabel('F1 Score')
        ax2.set_title('Performance by Threshold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.axhline(y=0.33, color='r', linestyle='--', alpha=0.5)
        
        # Plot 3: Model Comparison (Average)
        ax3 = axes[1, 0]
        model_avg = company_data.groupby('model')['f1_weighted'].mean().sort_values(ascending=False)
        colors = ['#2ecc71', '#3498db', '#e74c3c'][:len(model_avg)]
        bars = ax3.bar(model_avg.index, model_avg.values, color=colors, alpha=0.8)
        ax3.set_ylabel('Average F1 Score')
        ax3.set_title('Model Comparison')
        ax3.axhline(y=0.33, color='r', linestyle='--', alpha=0.5)
        ax3.grid(True, alpha=0.3, axis='y')
        
        for bar in bars:
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=10)
        
        # Plot 4: Configuration Heatmap
        ax4 = axes[1, 1]
        # Get average across models for heatmap
        heatmap_data = company_data.groupby(['horizon', 'threshold'])['f1_weighted'].mean().reset_index()
        if len(heatmap_data) > 0:
            pivot = heatmap_data.pivot(index='horizon', columns='threshold', values='f1_weighted')
            sns.heatmap(pivot, annot=True, fmt='.3f', cmap='RdYlGn',
                       vmin=0.3, vmax=0.8, ax=ax4, cbar_kws={'label': 'F1'})
            ax4.set_title('Configuration Heatmap')
        
        plt.tight_layout()
        plt.savefig(f"{company_dir}{ticker}_analysis.png", dpi=200, bbox_inches='tight')
        plt.close()
        
        if i % 5 == 0:
            print(f"    Generated {i}/{len(companies_to_plot)} company plots...")
    
    print(f"  ✓ Generated {len(companies_to_plot)} individual company plots in {company_dir}")
    
    # ==== Plot 6: Top Companies Summary (Clean) ====
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Get top 15 companies by average F1
    top_companies = per_company.groupby('ticker').agg({
        'f1_weighted': 'mean',
        'n_samples': 'sum'
    }).sort_values('f1_weighted', ascending=False).head(15)
    
    colors = ['#2ecc71' if x >= 0.5 else '#e74c3c' for x in top_companies['f1_weighted']]
    
    bars = ax.barh(range(len(top_companies)), top_companies['f1_weighted'], color=colors, alpha=0.8)
    ax.set_yticks(range(len(top_companies)))
    ax.set_yticklabels(top_companies.index)
    ax.set_xlabel('Average F1 Score', fontsize=12)
    ax.set_title('Top 15 Companies by Average F1 Score', fontsize=14, fontweight='bold')
    ax.axvline(x=0.33, color='gray', linestyle='--', alpha=0.5, label='Random')
    ax.axvline(x=0.50, color='orange', linestyle='--', alpha=0.5, label='Paper Avg')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='x')
    
    # Add sample counts as text
    for i, (idx, row) in enumerate(top_companies.iterrows()):
        ax.text(row['f1_weighted'] + 0.01, i, f"n={int(row['n_samples'])}",
               va='center', fontsize=9, color='gray')
    
    plt.tight_layout()
    plt.savefig(f"{ANALYSIS_CONFIG['output_dir']}top_companies_clean.png", dpi=300, bbox_inches='tight')
    print("  ✓ top_companies_clean.png")

# ============================================================================
# SAVE RESULTS
# ============================================================================

def save_results(results_df):
    """Save results to CSV files"""
    
    os.makedirs(ANALYSIS_CONFIG['output_dir'], exist_ok=True)
    
    print("\nSaving results...")
    
    # 1. Complete results
    results_df.to_csv(f"{ANALYSIS_CONFIG['output_dir']}results_complete.csv", index=False)
    print("  ✓ results_complete.csv")
    
    # 2. Overall results
    overall = results_df[results_df['ticker'] == 'ALL']
    overall.to_csv(f"{ANALYSIS_CONFIG['output_dir']}results_overall.csv", index=False)
    print("  ✓ results_overall.csv")
    
    # 3. Per-company results
    per_company = results_df[results_df['ticker'] != 'ALL']
    per_company.to_csv(f"{ANALYSIS_CONFIG['output_dir']}results_per_company.csv", index=False)
    print("  ✓ results_per_company.csv")
    
    # 4. Summary statistics
    summary = {
        'By Model': overall.groupby('model')['f1_weighted'].agg(['mean', 'std', 'min', 'max']),
        'By Horizon': overall.groupby('horizon')['f1_weighted'].agg(['mean', 'std', 'min', 'max']),
        'By Threshold': overall.groupby('threshold')['f1_weighted'].agg(['mean', 'std', 'min', 'max']),
        'By Company': per_company.groupby('ticker')['f1_weighted'].agg(['mean', 'std', 'count'])
    }
    
    with pd.ExcelWriter(f"{ANALYSIS_CONFIG['output_dir']}summary_statistics.xlsx") as writer:
        for sheet_name, data in summary.items():
            data.to_excel(writer, sheet_name=sheet_name)
    
    print("  ✓ summary_statistics.xlsx")

# ============================================================================
# MAIN
# ============================================================================

def main():
    print("="*80)
    print("UNIVERSAL MODEL COMPREHENSIVE ANALYSIS")
    print("="*80)
    print(f"\nConfiguration:")
    print(f"  Horizons: {ANALYSIS_CONFIG['horizons']}")
    print(f"  Thresholds: {ANALYSIS_CONFIG['thresholds']}")
    print(f"  Output: {ANALYSIS_CONFIG['output_dir']}")
    
    # Run analysis
    results_df = analyze_all_configurations()
    
    # Save results
    save_results(results_df)
    
    # Create visualizations
    create_visualizations(results_df)
    
    # Print summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    
    overall = results_df[results_df['ticker'] == 'ALL']
    
    best = overall.loc[overall['f1_weighted'].idxmax()]
    print(f"\nBest Configuration:")
    print(f"  Model: {best['model']}")
    print(f"  Horizon: {best['horizon']} days")
    print(f"  Threshold: {best['threshold']}%")
    print(f"  F1 Score: {best['f1_weighted']:.4f}")
    
    print(f"\nAverage by Model:")
    for model in ['RoBERTa', 'FinBERT', 'Ensemble']:
        avg = overall[overall['model'] == model]['f1_weighted'].mean()
        print(f"  {model}: {avg:.4f}")
    
    print(f"\nAverage by Horizon:")
    for horizon in ANALYSIS_CONFIG['horizons']:
        avg = overall[overall['horizon'] == horizon]['f1_weighted'].mean()
        print(f"  {horizon} days: {avg:.4f}")
    
    print(f"\nAverage by Threshold:")
    for threshold in ANALYSIS_CONFIG['thresholds']:
        avg = overall[overall['threshold'] == threshold]['f1_weighted'].mean()
        print(f"  {threshold}%: {avg:.4f}")
    
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE!")
    print("="*80)
    print(f"\nResults saved to: {ANALYSIS_CONFIG['output_dir']}")

if __name__ == "__main__":
    main()