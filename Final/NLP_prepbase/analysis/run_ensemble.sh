#!/bin/bash
#SBATCH -p short
#SBATCH -A dkorkin
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --ntasks-per-node=8
#SBATCH --gpus-per-node=1
#SBATCH --gres=gpu:1
#SBATCH -C "L40S"
#SBATCH --time=23:59:59
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=dguevaraapaza@wpi.edu
#SBATCH --job-name=ensemble_eval
#SBATCH --output=../logs/ensemble_%j.out
#SBATCH --error=../logs/ensemble_%j.err
#SBATCH --mem=16G

echo "========================================================================"
echo "ENSEMBLE EVALUATION"
echo "========================================================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Start time: $(date)"
echo ""

# Activate conda
source ~/miniconda3/bin/activate reddit_sentiment

# Go to analysis directory
cd ~/NLP_codefirst/analysis

# Set environment
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
export WANDB_DISABLED=true

# Check if predictions exist
echo "Checking for prediction files..."

ROBERTA_PREDS="../predictions/roberta_predictions.npy"
FINBERT_PREDS="../predictions/finbert_predictions.npy"

if [ ! -f "$ROBERTA_PREDS" ]; then
    echo "ERROR: RoBERTa predictions not found!"
    echo "  Expected: $ROBERTA_PREDS"
    echo "  Run: sbatch run_roberta.sh first"
    exit 1
fi

if [ ! -f "$FINBERT_PREDS" ]; then
    echo "ERROR: FinBERT predictions not found!"
    echo "  Expected: $FINBERT_PREDS"
    echo "  Run: sbatch run_finbert.sh first"
    exit 1
fi

echo "✓ Both prediction files found"
echo ""

# Run ensemble evaluation
echo "Evaluating ensemble..."
python train_model.py --model ensemble

EXIT_CODE=$?

echo ""
echo "========================================================================"
if [ $EXIT_CODE -eq 0 ]; then
    echo "✓ ENSEMBLE EVALUATION COMPLETE"
    echo "========================================================================"
    echo ""
    echo "Results saved to:"
    echo "  - ../predictions/ensemble_weights.csv"
    echo "  - ../predictions/final_summary.csv"
    echo ""
    echo "View results:"
    echo "  cat ../predictions/final_summary.csv"
else
    echo "✗ ENSEMBLE EVALUATION FAILED"
    echo "========================================================================"
    echo "Check error log: ../logs/ensemble_${SLURM_JOB_ID}.err"
fi

echo "End time: $(date)"
echo "========================================================================"

exit $EXIT_CODE
