"""
Configuration file for Reddit Stock Sentiment Analysis
"""

# ============================================================================
# PATHS
# ============================================================================

PATHS = {
    'data_dir': '../Datasets/companies/',
    'results_dir': '../results/',
    'logs_dir': '../logs/',
}

# ============================================================================
# DATA PREPROCESSING
# ============================================================================

PREPROCESSING = {
    'time_horizons': [1, 2, 3, 4, 5],     # Days ahead for price prediction
    'price_threshold_pct': 3,             # % for OP/UP classification
    'label_horizon': 3,                   # Which horizon to use for labels
    'min_comment_length': 20,             # Minimum characters
}

# ============================================================================
# MODELS
# ============================================================================

MODELS = {
    'roberta': 'roberta-base',
    'finbert': 'ProsusAI/finbert',
}

TRAINING_MODES = {
    'individual': ['roberta', 'finbert'],
    'ensemble': ['roberta', 'finbert']
}

# ============================================================================
# TRAINING
# ============================================================================

TRAINING = {
    'num_epochs': 10,
    'batch_size': 16,
    'learning_rate': 2e-5,
    'warmup_steps': 500,
    'weight_decay': 0.01,
    'max_length': 512,
    'test_size': 0.2,
    'random_seed': 42,
}

# ============================================================================
# GRID SEARCH
# ============================================================================

GRID_SEARCH = {
    'tickers': None,  # None = all companies
}