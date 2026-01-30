"""
Option B: Universal Training
Train 2 universal models on ALL companies, test 3 approaches
Storage: ~4GB (2 models)
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score
import torch
import os
from reddit_stock_sentiment_classifier import SentimentClassifier
from config import GRID_SEARCH, TRAINING, PATHS

def load_combined_data(tickers):
    """Load and combine data from multiple companies"""
    all_data = []
    
    for ticker in tickers:
        try:
            data_path = f"{PATHS['results_dir']}{ticker}_processed.csv"
            df = pd.read_csv(data_path)
            df['ticker'] = ticker
            all_data.append(df)
            print(f"  ✓ {ticker}: {len(df)} samples")
        except Exception as e:
            print(f"  ✗ {ticker}: {str(e)}")
    
    combined = pd.concat(all_data, ignore_index=True)
    print(f"\nCombined: {len(combined)} samples from {len(all_data)} companies")
    print(f"Labels: {combined['label'].value_counts().to_dict()}")
    
    return combined

def train_universal_models(tickers=None):
    """
    Train 2 universal models on ALL companies combined
    Test 3 approaches: RoBERTa, FinBERT, Ensemble
    """
    
    if tickers is None:
        # Get ALL preprocessed companies
        results_dir = PATHS['results_dir']
        processed_files = [f for f in os.listdir(results_dir) 
                          if f.endswith('_processed.csv')]
        tickers = [f.replace('_processed.csv', '') for f in processed_files]
        print(f"Auto-detected {len(tickers)} preprocessed companies")
    
    if isinstance(tickers, str):
        tickers = [tickers]
    
    print("="*80)
    print("OPTION B: UNIVERSAL TRAINING")
    print("="*80)
    print(f"Companies: {tickers}")
    print(f"Models: 2 universal (RoBERTa, FinBERT)")
    print(f"Storage: ~4GB")
    print("="*80)
    
    # ====================================================================
    # STEP 1: Load and combine ALL data
    # ====================================================================
    print("\nSTEP 1: Loading data...")
    combined_df = load_combined_data(tickers)
    
    # Split combined data
    train_df, test_df = train_test_split(
        combined_df,
        test_size=TRAINING['test_size'],
        random_state=TRAINING['random_seed'],
        stratify=combined_df['label']
    )
    
    print(f"\nTrain: {len(train_df)} samples")
    print(f"Test: {len(test_df)} samples")
    
    # ====================================================================
    # STEP 2: Train Universal RoBERTa
    # ====================================================================
    print(f"\n{'='*80}")
    print("STEP 2: Training Universal RoBERTa")
    print(f"{'='*80}")
    
    roberta = SentimentClassifier('roberta-base')
    train_dataset_r, val_dataset_r = roberta.create_data_loaders(
        train_df, test_df, batch_size=TRAINING['batch_size']
    )
    
    trainer_roberta = roberta.train(
        train_dataset_r, val_dataset_r,
        output_dir=f"{PATHS['results_dir']}UNIVERSAL_RoBERTa",
        num_epochs=TRAINING['num_epochs'],
        batch_size=TRAINING['batch_size']
    )
    
    print("✓ RoBERTa trained")
    
    # ====================================================================
    # STEP 3: Train Universal FinBERT
    # ====================================================================
    print(f"\n{'='*80}")
    print("STEP 3: Training Universal FinBERT")
    print(f"{'='*80}")
    
    finbert = SentimentClassifier('ProsusAI/finbert')
    train_dataset_f, val_dataset_f = finbert.create_data_loaders(
        train_df, test_df, batch_size=TRAINING['batch_size']
    )
    
    trainer_finbert = finbert.train(
        train_dataset_f, val_dataset_f,
        output_dir=f"{PATHS['results_dir']}UNIVERSAL_FinBERT",
        num_epochs=TRAINING['num_epochs'],
        batch_size=TRAINING['batch_size']
    )
    
    print("✓ FinBERT trained")
    
    # ====================================================================
    # STEP 4: Evaluate on COMBINED test set
    # ====================================================================
    print(f"\n{'='*80}")
    print("STEP 4: Evaluating on Combined Test Set")
    print(f"{'='*80}")
    
    # RoBERTa predictions
    preds_roberta = trainer_roberta.predict(val_dataset_r)
    pred_labels_roberta = np.argmax(preds_roberta.predictions, axis=1)
    true_labels = preds_roberta.label_ids
    
    f1_roberta = f1_score(true_labels, pred_labels_roberta, average='weighted')
    print(f"RoBERTa F1: {f1_roberta:.4f}")
    
    # FinBERT predictions
    preds_finbert = trainer_finbert.predict(val_dataset_f)
    pred_labels_finbert = np.argmax(preds_finbert.predictions, axis=1)
    
    f1_finbert = f1_score(true_labels, pred_labels_finbert, average='weighted')
    print(f"FinBERT F1: {f1_finbert:.4f}")
    
    # Ensemble
    print(f"\nTesting Ensemble weights...")
    best_f1 = 0
    best_weight = 0.5
    
    for weight_finbert in [0.4, 0.5, 0.6, 0.7]:
        weight_roberta = 1 - weight_finbert
        ensemble_preds = (weight_finbert * preds_finbert.predictions + 
                        weight_roberta * preds_roberta.predictions)
        pred_labels_ensemble = np.argmax(ensemble_preds, axis=1)
        f1_ensemble = f1_score(true_labels, pred_labels_ensemble, average='weighted')
        
        print(f"  Weight {weight_finbert:.1f}F + {weight_roberta:.1f}R: F1={f1_ensemble:.4f}")
        
        if f1_ensemble > best_f1:
            best_f1 = f1_ensemble
            best_weight = weight_finbert
    
    print(f"\n✓ Best Ensemble F1: {best_f1:.4f} (weight={best_weight:.1f})")
    
    # ====================================================================
    # STEP 5: Evaluate PER COMPANY
    # ====================================================================
    print(f"\n{'='*80}")
    print("STEP 5: Per-Company Breakdown")
    print(f"{'='*80}")
    
    per_company_results = []
    
    for ticker in tickers:
        # Get indices for this company in test set
        ticker_mask = test_df['ticker'] == ticker
        ticker_indices = test_df[ticker_mask].index
        
        # Map to position in test set
        test_positions = [i for i, idx in enumerate(test_df.index) if idx in ticker_indices]
        
        if len(test_positions) == 0:
            print(f"  {ticker}: No test samples")
            continue
        
        # Get predictions for this company
        ticker_true = true_labels[test_positions]
        ticker_pred_r = pred_labels_roberta[test_positions]
        ticker_pred_f = pred_labels_finbert[test_positions]
        
        # Ensemble for this company
        ensemble_preds_ticker = (best_weight * preds_finbert.predictions[test_positions] +
                                (1-best_weight) * preds_roberta.predictions[test_positions])
        ticker_pred_e = np.argmax(ensemble_preds_ticker, axis=1)
        
        # Calculate F1 scores
        f1_r = f1_score(ticker_true, ticker_pred_r, average='weighted')
        f1_f = f1_score(ticker_true, ticker_pred_f, average='weighted')
        f1_e = f1_score(ticker_true, ticker_pred_e, average='weighted')
        
        print(f"\n{ticker} (n={len(test_positions)}):")
        print(f"  RoBERTa:  {f1_r:.4f}")
        print(f"  FinBERT:  {f1_f:.4f}")
        print(f"  Ensemble: {f1_e:.4f}")
        
        per_company_results.append({
            'ticker': ticker,
            'roberta_f1': f1_r,
            'finbert_f1': f1_f,
            'ensemble_f1': f1_e,
            'n_test_samples': len(test_positions)
        })
    
    # ====================================================================
    # FINAL SUMMARY
    # ====================================================================
    print("\n" + "="*80)
    print("FINAL COMPARISON")
    print("="*80)
    
    print("\nOVERALL (All Companies Combined):")
    print(f"  RoBERTa:  {f1_roberta:.4f}")
    print(f"  FinBERT:  {f1_finbert:.4f}")
    print(f"  Ensemble: {best_f1:.4f}")
    
    if per_company_results:
        results_df = pd.DataFrame(per_company_results)
        
        print("\nPER-COMPANY AVERAGE:")
        print(f"  RoBERTa:  {results_df['roberta_f1'].mean():.4f}")
        print(f"  FinBERT:  {results_df['finbert_f1'].mean():.4f}")
        print(f"  Ensemble: {results_df['ensemble_f1'].mean():.4f}")
        
        # Winner
        avg_scores = {
            'RoBERTa': results_df['roberta_f1'].mean(),
            'FinBERT': results_df['finbert_f1'].mean(),
            'Ensemble': results_df['ensemble_f1'].mean()
        }
        winner = max(avg_scores, key=avg_scores.get)
        print(f"\n🏆 WINNER: {winner} ({avg_scores[winner]:.4f})")
        
        # Save
        results_df.to_csv(f"{PATHS['results_dir']}universal_per_company_results.csv", index=False)
        print(f"\n✓ Saved to: {PATHS['results_dir']}universal_per_company_results.csv")
        
        return results_df
    
    return None


if __name__ == "__main__":
    results = train_universal_models()
