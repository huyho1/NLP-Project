"""
Training Configuration for Reddit Sentiment Analysis
Centralized settings for model training
"""

# ============================================================================
# MODEL CONFIGURATION
# ============================================================================

MODELS = {
    'roberta': 'roberta-base',
    'finbert': 'ProsusAI/finbert',
}

# ============================================================================
# TRAINING HYPERPARAMETERS
# ============================================================================

TRAINING = {
    'num_epochs': 3,              # Quick training (reduced from 10)
    'batch_size': 16,
    'learning_rate': 2e-5,
    'warmup_steps': 500,
    'weight_decay': 0.01,
    'max_length': 512,
    'test_size': 0.2,
    'random_seed': 42,
    'save_total_limit': 2,        # Keep only best 2 checkpoints
}

# ============================================================================
# CLASS IMBALANCE HANDLING
# ============================================================================

CLASS_IMBALANCE = {
    'use_weights': True,  # Enable class weighting
    
    # Weights are AUTO-CALCULATED during training based on actual data distribution
    # Formula: weight[class] = n_total / (n_classes × n_samples[class])
    # This ensures minority classes get higher penalty when misclassified
    
    # Note: Weights encourage model to focus on minority classes
    # Trade-off: Better minority F1, but more false positives
}

# ============================================================================
# ENSEMBLE CONFIGURATION
# ============================================================================

ENSEMBLE = {
    'weights_to_test': [0.3, 0.4, 0.5, 0.6, 0.7, 0.8],  # FinBERT weights
    'default_weight': 0.6,        # Default: 0.6 FinBERT + 0.4 RoBERTa
}

# ============================================================================
# PATHS
# ============================================================================

PATHS = {
    'data_dir': '../data_preprocessed/',      # Preprocessed data
    'models_dir': '../models_trained/',       # Trained models
    'predictions_dir': '../predictions/',     # Prediction outputs
    'logs_dir': '../logs/',                   # Training logs
}

# ============================================================================
# FILTERING (for loading companies)
# ============================================================================

FILTERING = {
    'use_filtered': False,                   # Preprocessing already filtered
    'min_samples': 500,
    'max_samples': 50000,  # Increased to keep major companies (AAPL, GOOG, etc.)
    'min_ticker_length': 3,
}

# ============================================================================
# LOGGING & MONITORING
# ============================================================================

LOGGING = {
    'logging_steps': 10,
    'eval_strategy': 'epoch',
    'save_strategy': 'epoch',
    'load_best_model_at_end': True,
    'disable_wandb': True,
}

# ============================================================================
# SLURM CONFIGURATION
# ============================================================================

SLURM = {
    'partition': 'short',
    'account': 'dkorkin',
    'time': '23:59:59',
    'mem': '32G',
    'cpus': 4,
    'gpus': 1,
    'gpu_type': 'L40S',
    'email': 'dguevaraapaza@wpi.edu',
}

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_model_name(model_type):
    """Get HuggingFace model name"""
    return MODELS.get(model_type.lower())

def get_output_dir(model_type):
    """Get output directory for model"""
    import os
    model_dir = f"{PATHS['models_dir']}UNIVERSAL_{model_type.upper()}"
    os.makedirs(model_dir, exist_ok=True)
    return model_dir

def get_predictions_path(model_type):
    """Get path for saving predictions"""
    import os
    os.makedirs(PATHS['predictions_dir'], exist_ok=True)
    return f"{PATHS['predictions_dir']}{model_type.lower()}_predictions.npy"

def validate_config():
    """Validate configuration"""
    import os
    
    issues = []
    
    # Check data directory exists
    if not os.path.exists(PATHS['data_dir']):
        issues.append(f"Data directory not found: {PATHS['data_dir']}")
    
    # Check for preprocessed files
    if os.path.exists(PATHS['data_dir']):
        csv_files = [f for f in os.listdir(PATHS['data_dir']) 
                    if f.endswith('_processed.csv')]
        if len(csv_files) == 0:
            issues.append("No preprocessed CSV files found")
    
    if issues:
        print("Configuration Issues:")
        for issue in issues:
            print(f"  ⚠ {issue}")
        return False
    
    print("✓ Configuration validated")
    return True

if __name__ == "__main__":
    print("="*80)
    print("TRAINING CONFIGURATION")
    print("="*80)
    print(f"\nModels: {list(MODELS.keys())}")
    print(f"Epochs: {TRAINING['num_epochs']}")
    print(f"Batch size: {TRAINING['batch_size']}")
    print(f"\nData directory: {PATHS['data_dir']}")
    print(f"Models output: {PATHS['models_dir']}")
    print(f"Predictions output: {PATHS['predictions_dir']}")
    print("\n" + "="*80)
    
    validate_config()