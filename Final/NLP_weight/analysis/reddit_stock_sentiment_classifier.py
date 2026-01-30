"""
Reddit Stock Sentiment Classification
Adapted from: "Predicting stock price trends using language models to extract
the sentiment from analyst reports"

This script implements sentiment classification on Reddit comments about stocks.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    RobertaTokenizer, RobertaForSequenceClassification,
    BertTokenizer, BertForSequenceClassification,
    AutoTokenizer, AutoModelForSequenceClassification,
    TrainingArguments, Trainer
)
import warnings
import os

os.environ['WANDB_DISABLED'] = 'true'
warnings.filterwarnings('ignore')

# ============================================================================
# 1. PYTORCH DATASET FOR TRANSFORMERS
# ============================================================================

class RedditCommentDataset(Dataset):
    """PyTorch Dataset for Reddit comments"""

    def __init__(self, texts, labels, tokenizer, max_length=512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

        # Label encoding: OP=2 (positive), N=1 (neutral), UP=0 (negative)
        self.label_map = {'UP': 0, 'N': 1, 'OP': 2}

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts.iloc[idx])
        label = self.label_map[self.labels.iloc[idx]]

        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }


# ============================================================================
# 2. MODEL TRAINING
# ============================================================================

class SentimentClassifier:
    """
    Wrapper class for training sentiment classification models
    Supports: RoBERTa, FinBERT, and GPT-style models
    """

    def __init__(self, model_name='roberta-base', num_labels=3):
        """
        Initialize the classifier

        Args:
            model_name: Name of the pretrained model
                       - 'roberta-base' for RoBERTa
                       - 'ProsusAI/finbert' for FinBERT
                       - Custom fine-tuned models
            num_labels: Number of classification labels (default: 3 for UP/N/OP)
        """
        self.model_name = model_name
        self.num_labels = num_labels

        # Load tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_labels
        )

        # Move to GPU if available
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)

    def create_data_loaders(self, train_df, val_df, batch_size=16):
        """Create PyTorch DataLoaders"""
        train_dataset = RedditCommentDataset(
            train_df['text'].reset_index(drop=True),
            train_df['label'].reset_index(drop=True),
            self.tokenizer
        )

        val_dataset = RedditCommentDataset(
            val_df['text'].reset_index(drop=True),
            val_df['label'].reset_index(drop=True),
            self.tokenizer
        )

        return train_dataset, val_dataset

    def train(self, train_dataset, val_dataset, output_dir='./results',
              num_epochs=10, batch_size=16):
        """
        Train the model using Hugging Face Trainer

        Following paper's methodology: 10 epochs, batch size 16
        """
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=num_epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            warmup_steps=500,
            weight_decay=0.01,
            logging_dir='./logs',
            logging_steps=10,
            eval_strategy='epoch',
            save_strategy='epoch',
            load_best_model_at_end=True,
            save_total_limit=2,  # Keep only best 2 checkpoints
        )

        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            compute_metrics=self.compute_metrics
        )

        trainer.train()

        # Explicitly save the final model
        print(f"\nSaving final model to {output_dir}...")
        trainer.save_model(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        print("Model saved successfully")

        return trainer

    @staticmethod
    def compute_metrics(eval_pred):
        """Compute metrics for evaluation (Weighted F1 Score from paper)"""
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=1)

        # Calculate weighted F1 score (Equation 7 from paper)
        f1_weighted = f1_score(labels, predictions, average='weighted')

        return {
            'f1_weighted': f1_weighted,
            'f1_macro': f1_score(labels, predictions, average='macro'),
        }

    def predict(self, texts):
        """Make predictions on new texts"""
        self.model.eval()
        predictions = []

        for text in texts:
            encoding = self.tokenizer(
                text,
                add_special_tokens=True,
                max_length=512,
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model(**encoding)
                prediction = torch.argmax(outputs.logits, dim=1).item()
                predictions.append(prediction)

        # Convert back to labels
        label_map_inv = {0: 'UP', 1: 'N', 2: 'OP'}
        return [label_map_inv[p] for p in predictions]
    

def main(tickers=None):
    """
    Train models for one or multiple companies
    
    Args:
        tickers: List of tickers or None to process all
    """
    import os
    
    # If no tickers specified, get all processed files
    if tickers is None:
        results_dir = '../results/'
        processed_files = [f for f in os.listdir(results_dir) if f.endswith('_processed.csv')]
        tickers = [f.replace('_processed.csv', '') for f in processed_files]
        print(f"Found {len(tickers)} processed companies")
    
    # Ensure tickers is a list
    if isinstance(tickers, str):
        tickers = [tickers]
    
    # Process each ticker
    for i, ticker in enumerate(tickers, 1):
        print(f"\n{'='*80}")
        print(f"Training {i}/{len(tickers)}: {ticker}")
        print(f"{'='*80}")
        
        try:
            # Load preprocessed data
            data_path = f'../results/{ticker}_processed.csv'
            df = pd.read_csv(data_path)
            
            print(f"Loaded {len(df)} comments")
            print(f"Labels: {df['label'].value_counts().to_dict()}")
            
            # Split data
            train_df, test_df = train_test_split(
                df, test_size=0.2, random_state=42, stratify=df['label']
            )
            
            # Train models
            models = {'RoBERTa': 'roberta-base', 'FinBERT': 'ProsusAI/finbert'}
            
            for model_name, model_path in models.items():
                print(f"\nTraining {model_name}...")
                
                classifier = SentimentClassifier(model_name=model_path)
                train_dataset, val_dataset = classifier.create_data_loaders(train_df, test_df)
                
                trainer = classifier.train(
                    train_dataset, val_dataset,
                    output_dir=f'../results/{ticker}_{model_name}',
                    num_epochs=10
                )
                
                predictions = trainer.predict(val_dataset)
                pred_labels = np.argmax(predictions.predictions, axis=1)
                f1 = f1_score(predictions.label_ids, pred_labels, average='weighted')
                
                print(f"{model_name} F1: {f1:.4f}")
            
            print(f"{ticker} complete!")
            
        except Exception as e:
            print(f"{ticker} failed: {str(e)}")
            continue

if __name__ == "__main__":
    # Option 1: Train on all companies
    main()
    
    # Option 2: Or specific ones:
    # main(tickers=['AA', 'AAPL', 'MSFT'])

    # Option 3: From config
    # from config import GRID_SEARCH
    # main(tickers=GRID_SEARCH['tickers'])