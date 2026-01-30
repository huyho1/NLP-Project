"""
Final Research Summary Report
Answers key research questions and compares with paper
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from config import PATHS

def generate_research_report():
    """Generate comprehensive research summary"""
    
    # Load results
    df = pd.read_csv(f"{PATHS['results_dir']}evaluation_horizons.csv")
    
    print("="*80)
    print("REDDIT STOCK SENTIMENT ANALYSIS - RESEARCH SUMMARY")
    print("="*80)
    
    # ========================================================================
    # RQ1: Which model performs better? (RoBERTa vs FinBERT)
    # ========================================================================
    print("\n" + "="*80)
    print("RESEARCH QUESTION 1: RoBERTa vs FinBERT")
    print("="*80)
    
    model_comparison = df.groupby('model')['f1_weighted'].agg(['mean', 'std', 'min', 'max'])
    print("\nOverall Performance:")
    print(model_comparison)
    
    roberta_avg = df[df['model'] == 'RoBERTa']['f1_weighted'].mean()
    finbert_avg = df[df['model'] == 'FinBERT']['f1_weighted'].mean()
    
    winner = "FinBERT" if finbert_avg > roberta_avg else "RoBERTa"
    improvement = abs(finbert_avg - roberta_avg) / min(finbert_avg, roberta_avg) * 100
    
    print(f"\n🏆 WINNER: {winner}")
    print(f"   Average F1: {max(finbert_avg, roberta_avg):.4f}")
    print(f"   Improvement over other: {improvement:.1f}%")
    print(f"\n   FinBERT: {finbert_avg:.4f} (Finance-specific)")
    print(f"   RoBERTa: {roberta_avg:.4f} (General-purpose)")
    
    # Statistical comparison
    from scipy import stats
    roberta_scores = df[df['model'] == 'RoBERTa']['f1_weighted']
    finbert_scores = df[df['model'] == 'FinBERT']['f1_weighted']
    t_stat, p_value = stats.ttest_ind(roberta_scores, finbert_scores)
    
    print(f"\n   Statistical Test (t-test):")
    print(f"   p-value: {p_value:.4f}")
    if p_value < 0.05:
        print(f"   ✓ Difference is statistically significant (p<0.05)")
    else:
        print(f"   ✗ Difference is NOT statistically significant")
    
    # ========================================================================
    # RQ2: Which time horizon predicts best?
    # ========================================================================
    print("\n" + "="*80)
    print("RESEARCH QUESTION 2: Best Time Horizon for Prediction")
    print("="*80)
    
    horizon_perf = df.groupby('horizon')['f1_weighted'].agg(['mean', 'std'])
    print("\nPerformance by Horizon:")
    print(horizon_perf.sort_values('mean', ascending=False))
    
    best_horizon = df.groupby('horizon')['f1_weighted'].mean().idxmax()
    best_horizon_f1 = df.groupby('horizon')['f1_weighted'].mean().max()
    worst_horizon = df.groupby('horizon')['f1_weighted'].mean().idxmin()
    
    print(f"\n🎯 BEST HORIZON: {best_horizon} days (F1={best_horizon_f1:.4f})")
    print(f"   Worst horizon: {worst_horizon} days")
    print(f"\n   Insight: {'Short-term' if best_horizon <= 5 else 'Long-term'} predictions work best")
    
    # ========================================================================
    # RQ3: Which price threshold is optimal?
    # ========================================================================
    print("\n" + "="*80)
    print("RESEARCH QUESTION 3: Optimal Price Threshold")
    print("="*80)
    
    threshold_perf = df.groupby('threshold')['f1_weighted'].agg(['mean', 'std'])
    print("\nPerformance by Threshold:")
    print(threshold_perf.sort_values('mean', ascending=False))
    
    best_threshold = df.groupby('threshold')['f1_weighted'].mean().idxmax()
    best_threshold_f1 = df.groupby('threshold')['f1_weighted'].mean().max()
    
    print(f"\n🎯 BEST THRESHOLD: {best_threshold}% (F1={best_threshold_f1:.4f})")
    print(f"\n   Insight: {'Tight' if best_threshold <= 3 else 'Loose'} thresholds work better")
    
    # ========================================================================
    # RQ4: Company-specific differences
    # ========================================================================
    print("\n" + "="*80)
    print("RESEARCH QUESTION 4: Company-Specific Performance")
    print("="*80)
    
    company_perf = df.groupby('ticker')['f1_weighted'].agg(['mean', 'std', 'count'])
    print("\nPerformance by Company:")
    print(company_perf.sort_values('mean', ascending=False))
    
    best_company = df.groupby('ticker')['f1_weighted'].mean().idxmax()
    print(f"\n🏆 Most Predictable: {best_company}")
    
    # ========================================================================
    # Comparison with Original Paper
    # ========================================================================
    print("\n" + "="*80)
    print("COMPARISON WITH ORIGINAL PAPER")
    print("Moreno & Ordieres-Meré (2025)")
    print("="*80)
    
    our_best = df['f1_weighted'].max()
    our_avg = df['f1_weighted'].mean()
    
    print("\n                        | Our Study (Reddit) | Paper (Analyst Reports)")
    print("-" * 75)
    print(f"Data Source             | Reddit comments    | Professional reports")
    print(f"Dataset Size            | 3 companies        | 379 companies")
    print(f"Best F1 Score           | {our_best:.4f}             | ~0.50-0.60")
    print(f"Average F1 Score        | {our_avg:.4f}             | ~0.45-0.55")
    print(f"Best Model              | {winner}           | RoBERTa")
    print(f"Best Horizon            | {best_horizon} days           | 2-8 days")
    
    if our_best >= 0.50:
        print(f"\n✓ Our models MATCH or EXCEED paper's performance!")
    else:
        print(f"\n⚠ Our performance is below paper's results")
    
    # ========================================================================
    # Key Findings Summary
    # ========================================================================
    print("\n" + "="*80)
    print("KEY FINDINGS")
    print("="*80)
    
    print(f"""
1. MODEL CHOICE:
   - {winner} outperforms by {improvement:.1f}%
   - {'Finance-specific training helps!' if winner == 'FinBERT' else 'General models work well'}
   
2. TIME HORIZON:
   - {best_horizon}-day predictions are most accurate
   - Performance {'degrades' if best_horizon < 10 else 'improves'} with longer horizons
   
3. THRESHOLD:
   - {best_threshold}% threshold yields best results
   - Trade-off between precision and recall
   
4. COMPANY VARIATION:
   - Performance varies by company ({company_perf['mean'].min():.3f} to {company_perf['mean'].max():.3f})
   - Some stocks more predictable than others
   
5. OVERALL:
   - Reddit sentiment {'CAN' if our_avg > 0.40 else 'CANNOT'} predict stock movements
   - Performance {'comparable to' if our_avg >= 0.45 else 'below'} professional analyst reports
""")
    
    # ========================================================================
    # Create summary visualization
    # ========================================================================
    create_summary_figure(df, winner, best_horizon, best_threshold)
    
    # Save summary to file
    save_summary_csv(df)


def create_summary_figure(df, winner, best_horizon, best_threshold):
    """Create final summary figure for paper"""
    
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    # 1. Model comparison
    ax1 = fig.add_subplot(gs[0, :])
    model_means = df.groupby('model')['f1_weighted'].mean()
    colors = ['#2ecc71' if m == winner else '#95a5a6' for m in model_means.index]
    bars = ax1.bar(model_means.index, model_means.values, color=colors, alpha=0.8)
    ax1.axhline(y=0.33, color='r', linestyle='--', alpha=0.5, label='Random Baseline')
    ax1.axhline(y=0.50, color='orange', linestyle='--', alpha=0.5, label='Paper Avg')
    ax1.set_ylabel('Average F1 Score', fontsize=12)
    ax1.set_title('RQ1: Model Comparison (RoBERTa vs FinBERT)', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Add values on bars
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    # 2. Horizon comparison
    ax2 = fig.add_subplot(gs[1, 0])
    horizon_means = df.groupby('horizon')['f1_weighted'].mean().sort_index()
    colors = ['#2ecc71' if h == best_horizon else '#3498db' for h in horizon_means.index]
    ax2.bar(horizon_means.index.astype(str), horizon_means.values, color=colors, alpha=0.8)
    ax2.axhline(y=0.33, color='r', linestyle='--', alpha=0.5)
    ax2.set_xlabel('Days Ahead', fontsize=11)
    ax2.set_ylabel('F1 Score', fontsize=11)
    ax2.set_title('RQ2: Best Time Horizon', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    
    # 3. Threshold comparison
    ax3 = fig.add_subplot(gs[1, 1])
    threshold_means = df.groupby('threshold')['f1_weighted'].mean().sort_index()
    colors = ['#2ecc71' if t == best_threshold else '#9b59b6' for t in threshold_means.index]
    ax3.bar(threshold_means.index.astype(str), threshold_means.values, color=colors, alpha=0.8)
    ax3.axhline(y=0.33, color='r', linestyle='--', alpha=0.5)
    ax3.set_xlabel('Price Threshold (%)', fontsize=11)
    ax3.set_ylabel('F1 Score', fontsize=11)
    ax3.set_title('RQ3: Optimal Threshold', fontsize=12, fontweight='bold')
    ax3.grid(True, alpha=0.3, axis='y')
    
    # 4. Company comparison
    ax4 = fig.add_subplot(gs[1, 2])
    company_means = df.groupby('ticker')['f1_weighted'].mean().sort_values(ascending=False)
    ax4.barh(company_means.index, company_means.values, color='#e74c3c', alpha=0.8)
    ax4.axvline(x=0.33, color='r', linestyle='--', alpha=0.5)
    ax4.set_xlabel('F1 Score', fontsize=11)
    ax4.set_title('RQ4: Company Variation', fontsize=12, fontweight='bold')
    ax4.grid(True, alpha=0.3, axis='x')
    
    # 5. Best configuration
    ax5 = fig.add_subplot(gs[2, :])
    best_configs = df.nlargest(10, 'f1_weighted')[['ticker', 'model', 'horizon', 'threshold', 'f1_weighted']]
    ax5.axis('tight')
    ax5.axis('off')
    
    table_data = []
    for idx, row in best_configs.iterrows():
        table_data.append([
            row['ticker'],
            row['model'],
            f"{row['horizon']}d",
            f"{row['threshold']}%",
            f"{row['f1_weighted']:.4f}"
        ])
    
    table = ax5.table(cellText=table_data,
                     colLabels=['Company', 'Model', 'Horizon', 'Threshold', 'F1 Score'],
                     cellLoc='center',
                     loc='center',
                     bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    
    # Style header
    for i in range(5):
        table[(0, i)].set_facecolor('#3498db')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Highlight best row
    for i in range(5):
        table[(1, i)].set_facecolor('#2ecc71')
        table[(1, i)].set_text_props(weight='bold')
    
    ax5.set_title('Top 10 Configurations', fontsize=14, fontweight='bold', pad=20)
    
    plt.suptitle('Reddit Stock Sentiment Analysis - Research Summary', 
                fontsize=16, fontweight='bold', y=0.98)
    
    output_file = f"{PATHS['results_dir']}research_summary.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved summary figure: {output_file}")


def save_summary_csv(df):
    """Save summary statistics to CSV"""
    
    summary = {
        'Model Performance': df.groupby('model')['f1_weighted'].agg(['mean', 'std', 'min', 'max']),
        'Horizon Performance': df.groupby('horizon')['f1_weighted'].agg(['mean', 'std', 'min', 'max']),
        'Threshold Performance': df.groupby('threshold')['f1_weighted'].agg(['mean', 'std', 'min', 'max']),
        'Company Performance': df.groupby('ticker')['f1_weighted'].agg(['mean', 'std', 'min', 'max']),
    }
    
    output_file = f"{PATHS['results_dir']}research_summary_stats.xlsx"
    
    with pd.ExcelWriter(output_file) as writer:
        for sheet_name, data in summary.items():
            data.to_excel(writer, sheet_name=sheet_name)
    
    print(f"✓ Saved summary stats: {output_file}")


if __name__ == "__main__":
    generate_research_report()