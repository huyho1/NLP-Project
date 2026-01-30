#!/usr/bin/env python3
"""
Universal Model Training Script
Trains RoBERTa, FinBERT, or evaluates Ensemble

Usage:
    python train_model.py --model roberta
    python train_model.py --model finbert
    python train_model.py --model ensemble
"""

import argparse
import os
import sys
import time
from datetime import datetime
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, classification_report
import torch
import torch.nn as nn
from transformers import Trainer

# Import local modules
from reddit_stock_sentiment_classifier import SentimentClassifier
from config_training import MODELS, TRAINING, ENSEMBLE, PATHS, FILTERING, LOGGING, CLASS_IMBALANCE

# ============================================================================
# CUSTOM TRAINER WITH CLASS WEIGHTS
# ============================================================================

class WeightedTrainer(Trainer):
    """Custom Trainer that supports class weights for imbalanced data"""
    
    def __init__(self, class_weights=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights
        
    def compute_loss(self, model, inputs, return_outputs=False):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        
        if self.class_weights is not None:
            # Use weighted cross entropy loss
            weights = torch.tensor(
                [self.class_weights[i] for i in range(len(self.class_weights))],
                dtype=torch.float
            ).to(logits.device)
            
            loss_fct = nn.CrossEntropyLoss(weight=weights)
            loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
        else:
            # Standard cross entropy loss
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
        
        return (loss, outputs) if return_outputs else loss

# ============================================================================
# DATA LOADING
# ============================================================================

def load_combined_data(use_filtered=False):
    """Load and combine preprocessed data"""
    
    print("\n" + "="*80)
    print("LOADING DATA")
    print("="*80)
    
    # Load all preprocessed files (preprocessing already filtered)
    data_dir = PATHS['data_dir']
    all_files = [f for f in os.listdir(data_dir) if f.endswith('_processed.csv')]
    tickers = [f.replace('_processed.csv', '') for f in all_files]
    print(f"✓ Found {len(tickers)} preprocessed companies")
    
    # Load data
    all_data = []
    loaded_count = 0
    
    for ticker in tickers:
        try:
            filepath = f"{PATHS['data_dir']}{ticker}_processed.csv"
            df = pd.read_csv(filepath)
            df['ticker'] = ticker
            all_data.append(df)
            loaded_count += 1
            print(f"  ✓ {ticker}: {len(df):,} samples")
        except Exception as e:
            print(f"  ✗ {ticker}: {str(e)}")
    
    if len(all_data) == 0:
        raise ValueError("No data loaded! Check data directory.")
    
    # Combine
    combined = pd.concat(all_data, ignore_index=True)
    
    print(f"\n{'='*80}")
    print(f"DATA SUMMARY")
    print(f"{'='*80}")
    print(f"Companies loaded: {loaded_count}")
    print(f"Total samples: {len(combined):,}")
    print(f"Label distribution: {dict(combined['label'].value_counts())}")
    print(f"{'='*80}\n")
    
    return combined

# ============================================================================
# TRAINING FUNCTIONS
# ============================================================================

def train_roberta(combined_df, test_mode=False):
    """Train RoBERTa model"""
    
    print("\n" + "="*80)
    print("TRAINING: RoBERTa")
    print("="*80)
    
    model_name = MODELS['roberta']
    print(f"Model: {model_name}")
    print(f"Epochs: {TRAINING['num_epochs']}")
    print(f"Batch size: {TRAINING['batch_size']}")
    
    # Split data
    train_df, test_df = train_test_split(
        combined_df,
        test_size=TRAINING['test_size'],
        random_state=TRAINING['random_seed'],
        stratify=combined_df['label']
    )
    
    print(f"\nTrain samples: {len(train_df):,}")
    print(f"Test samples: {len(test_df):,}")
    
    # Auto-calculate class weights based on actual training data
    class_weights = None
    if CLASS_IMBALANCE['use_weights']:
        print(f"\nCalculating class weights...")
        
        # Count samples per class
        label_counts = train_df['label'].value_counts()
        n_total = len(train_df)
        
        # Inverse frequency weighting
        label_to_idx = {'UP': 0, 'N': 1, 'OP': 2}
        class_weights = {}
        
        for label, idx in label_to_idx.items():
            n_class = label_counts.get(label, 1)  # Avoid division by zero
            weight = n_total / (len(label_to_idx) * n_class)
            class_weights[idx] = weight
        
        print(f"\nClass distribution and weights:")
        for label, idx in label_to_idx.items():
            count = label_counts.get(label, 0)
            pct = count / n_total * 100
            weight = class_weights[idx]
            print(f"  {label}: {count:,} ({pct:.1f}%) → weight: {weight:.2f}")
        
        print(f"\n✓ Auto-calculated weights: {class_weights}")
    
    # Calculate expected time
    iterations_per_epoch = len(train_df) // TRAINING['batch_size']
    total_iterations = iterations_per_epoch * TRAINING['num_epochs']
    estimated_hours = (total_iterations / 5.5) / 3600
    print(f"\nEstimated time: {estimated_hours:.1f} hours")
    print(f"  ({iterations_per_epoch:,} iterations/epoch × {TRAINING['num_epochs']} epochs)")
    
    if test_mode:
        print("\n⚠ TEST MODE: Using only 100 samples")
        train_df = train_df.head(100)
        test_df = test_df.head(20)
    
    # Initialize classifier
    start_time = time.time()
    classifier = SentimentClassifier(model_name)
    
    # Create datasets
    train_dataset, val_dataset = classifier.create_data_loaders(
        train_df, test_df, 
        batch_size=TRAINING['batch_size']
    )
    
    # Train
    output_dir = f"{PATHS['models_dir']}UNIVERSAL_RoBERTa"
    os.makedirs(output_dir, exist_ok=True)
    
    trainer = classifier.train(
        train_dataset, val_dataset,
        output_dir=output_dir,
        num_epochs=TRAINING['num_epochs'],
        batch_size=TRAINING['batch_size']
    )
    
    # Evaluate
    print("\n" + "="*80)
    print("EVALUATION")
    print("="*80)
    
    predictions = trainer.predict(val_dataset)
    pred_labels = np.argmax(predictions.predictions, axis=1)
    true_labels = predictions.label_ids
    
    f1 = f1_score(true_labels, pred_labels, average='weighted')
    
    print(f"\nRoBERTa F1 Score: {f1:.4f}")
    print(f"Training time: {(time.time() - start_time)/60:.1f} minutes")
    
    # Save predictions
    os.makedirs(PATHS['predictions_dir'], exist_ok=True)
    np.save(f"{PATHS['predictions_dir']}roberta_predictions.npy", predictions.predictions)
    np.save(f"{PATHS['predictions_dir']}true_labels.npy", true_labels)
    np.save(f"{PATHS['predictions_dir']}test_tickers.npy", test_df['ticker'].values)
    
    print(f"\n✓ Model saved to: {output_dir}")
    print(f"✓ Predictions saved to: {PATHS['predictions_dir']}")
    print("="*80)
    
    return f1

def train_finbert(combined_df, test_mode=False):
    """Train FinBERT model"""
    
    print("\n" + "="*80)
    print("TRAINING: FinBERT")
    print("="*80)
    
    model_name = MODELS['finbert']
    print(f"Model: {model_name}")
    print(f"Epochs: {TRAINING['num_epochs']}")
    print(f"Batch size: {TRAINING['batch_size']}")
    
    # Split data (same split as RoBERTa)
    train_df, test_df = train_test_split(
        combined_df,
        test_size=TRAINING['test_size'],
        random_state=TRAINING['random_seed'],
        stratify=combined_df['label']
    )
    
    print(f"\nTrain samples: {len(train_df):,}")
    print(f"Test samples: {len(test_df):,}")
    
    # Calculate expected time
    iterations_per_epoch = len(train_df) // TRAINING['batch_size']
    total_iterations = iterations_per_epoch * TRAINING['num_epochs']
    estimated_hours = (total_iterations / 5.5) / 3600
    print(f"\nEstimated time: {estimated_hours:.1f} hours")
    print(f"  ({iterations_per_epoch:,} iterations/epoch × {TRAINING['num_epochs']} epochs)")
    
    if test_mode:
        print("\n⚠ TEST MODE: Using only 100 samples")
        train_df = train_df.head(100)
        test_df = test_df.head(20)
    
    # Initialize classifier
    start_time = time.time()
    classifier = SentimentClassifier(model_name)
    
    # Create datasets
    train_dataset, val_dataset = classifier.create_data_loaders(
        train_df, test_df,
        batch_size=TRAINING['batch_size']
    )
    
    # Train
    output_dir = f"{PATHS['models_dir']}UNIVERSAL_FinBERT"
    os.makedirs(output_dir, exist_ok=True)
    
    trainer = classifier.train(
        train_dataset, val_dataset,
        output_dir=output_dir,
        num_epochs=TRAINING['num_epochs'],
        batch_size=TRAINING['batch_size']
    )
    
    # Evaluate
    print("\n" + "="*80)
    print("EVALUATION")
    print("="*80)
    
    predictions = trainer.predict(val_dataset)
    pred_labels = np.argmax(predictions.predictions, axis=1)
    true_labels = predictions.label_ids
    
    f1 = f1_score(true_labels, pred_labels, average='weighted')
    
    print(f"\nFinBERT F1 Score: {f1:.4f}")
    print(f"Training time: {(time.time() - start_time)/60:.1f} minutes")
    
    # Save predictions
    os.makedirs(PATHS['predictions_dir'], exist_ok=True)
    np.save(f"{PATHS['predictions_dir']}finbert_predictions.npy", predictions.predictions)
    np.save(f"{PATHS['predictions_dir']}true_labels.npy", true_labels)
    np.save(f"{PATHS['predictions_dir']}test_tickers.npy", test_df['ticker'].values)
    
    print(f"\n✓ Model saved to: {output_dir}")
    print(f"✓ Predictions saved to: {PATHS['predictions_dir']}")
    print("="*80)
    
    return f1

def evaluate_ensemble():
    """Evaluate ensemble of RoBERTa and FinBERT"""
    
    print("\n" + "="*80)
    print("ENSEMBLE EVALUATION")
    print("="*80)
    
    # Check if predictions exist
    roberta_path = f"{PATHS['predictions_dir']}roberta_predictions.npy"
    finbert_path = f"{PATHS['predictions_dir']}finbert_predictions.npy"
    labels_path = f"{PATHS['predictions_dir']}true_labels.npy"
    
    if not all([os.path.exists(p) for p in [roberta_path, finbert_path, labels_path]]):
        print("ERROR: Missing prediction files!")
        print(f"  RoBERTa: {os.path.exists(roberta_path)}")
        print(f"  FinBERT: {os.path.exists(finbert_path)}")
        print(f"  Labels: {os.path.exists(labels_path)}")
        print("\nRun RoBERTa and FinBERT training first!")
        return None
    
    # Load predictions
    print("Loading predictions...")
    roberta_preds = np.load(roberta_path)
    finbert_preds = np.load(finbert_path)
    true_labels = np.load(labels_path)
    
    print(f"✓ Loaded {len(true_labels):,} test samples")
    
    # Individual F1 scores
    roberta_pred_labels = np.argmax(roberta_preds, axis=1)
    finbert_pred_labels = np.argmax(finbert_preds, axis=1)
    
    f1_roberta = f1_score(true_labels, roberta_pred_labels, average='weighted')
    f1_finbert = f1_score(true_labels, finbert_pred_labels, average='weighted')
    
    print("\n" + "="*80)
    print("INDIVIDUAL MODEL PERFORMANCE")
    print("="*80)
    print(f"RoBERTa F1:  {f1_roberta:.4f}")
    print(f"FinBERT F1:  {f1_finbert:.4f}")
    
    # Test ensemble weights
    print("\n" + "="*80)
    print("ENSEMBLE WEIGHT OPTIMIZATION")
    print("="*80)
    
    best_f1 = 0
    best_weight = 0.5
    results = []
    
    for weight_finbert in ENSEMBLE['weights_to_test']:
        weight_roberta = 1 - weight_finbert
        
        ensemble_preds = weight_finbert * finbert_preds + weight_roberta * roberta_preds
        ensemble_pred_labels = np.argmax(ensemble_preds, axis=1)
        
        f1_ensemble = f1_score(true_labels, ensemble_pred_labels, average='weighted')
        
        print(f"  Weight {weight_finbert:.1f}F + {weight_roberta:.1f}R: F1={f1_ensemble:.4f}")
        
        results.append({
            'weight_finbert': weight_finbert,
            'weight_roberta': weight_roberta,
            'f1_score': f1_ensemble
        })
        
        if f1_ensemble > best_f1:
            best_f1 = f1_ensemble
            best_weight = weight_finbert
            best_ensemble_preds = ensemble_pred_labels
    
    # Final results
    print("\n" + "="*80)
    print("FINAL RESULTS")
    print("="*80)
    print(f"RoBERTa:     {f1_roberta:.4f}")
    print(f"FinBERT:     {f1_finbert:.4f}")
    print(f"Ensemble:    {best_f1:.4f} ✓ BEST")
    print(f"Best weight: {best_weight:.1f} FinBERT + {1-best_weight:.1f} RoBERTa")
    
    improvement = ((best_f1 - max(f1_roberta, f1_finbert)) / max(f1_roberta, f1_finbert) * 100)
    print(f"Improvement: +{improvement:.1f}%")
    
    # Save results
    results_df = pd.DataFrame(results)
    results_df.to_csv(f"{PATHS['predictions_dir']}ensemble_weights.csv", index=False)
    
    summary = {
        'roberta_f1': f1_roberta,
        'finbert_f1': f1_finbert,
        'ensemble_f1': best_f1,
        'best_weight': best_weight
    }
    pd.DataFrame([summary]).to_csv(f"{PATHS['predictions_dir']}final_summary.csv", index=False)
    
    print(f"\n✓ Results saved to: {PATHS['predictions_dir']}")
    
    # Classification report
    print("\n" + "="*80)
    print("CLASSIFICATION REPORT (Best Ensemble)")
    print("="*80)
    print(classification_report(true_labels, best_ensemble_preds, 
                                target_names=['UP', 'N', 'OP']))
    print("="*80)
    
    return best_f1

# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Train universal sentiment models',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python train_model.py --model roberta
  python train_model.py --model finbert
  python train_model.py --model ensemble
  python train_model.py --model roberta --test  # Quick test mode
        """
    )
    
    parser.add_argument(
        '--model',
        type=str,
        required=True,
        choices=['roberta', 'finbert', 'ensemble'],
        help='Model to train or evaluate'
    )
    
    parser.add_argument(
        '--test',
        action='store_true',
        help='Test mode: use only 100 samples for quick validation'
    )
    
    parser.add_argument(
        '--no-filter',
        action='store_true',
        help='Use all companies instead of filtered list'
    )
    
    args = parser.parse_args()
    
    print("="*80)
    print("UNIVERSAL MODEL TRAINING")
    print("="*80)
    print(f"Model: {args.model.upper()}")
    print(f"Test mode: {args.test}")
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80)
    
    # Validate environment
    if torch.cuda.is_available():
        print(f"\n✓ GPU available: {torch.cuda.get_device_name(0)}")
        print(f"✓ GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        print("\n⚠ WARNING: No GPU detected! Training will be very slow.")
    
    try:
        if args.model == 'ensemble':
            # Ensemble doesn't need to load data
            result = evaluate_ensemble()
        else:
            # Load data for training
            use_filtered = not args.no_filter
            combined_df = load_combined_data(use_filtered=use_filtered)
            
            # Train model
            if args.model == 'roberta':
                result = train_roberta(combined_df, test_mode=args.test)
            elif args.model == 'finbert':
                result = train_finbert(combined_df, test_mode=args.test)
        
        print("\n" + "="*80)
        print("✓ TRAINING COMPLETE")
        print("="*80)
        
        return 0
        
    except Exception as e:
        print("\n" + "="*80)
        print("✗ ERROR")
        print("="*80)
        print(f"{str(e)}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)