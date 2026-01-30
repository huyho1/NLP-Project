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
#SBATCH --job-name=train_roberta
#SBATCH --output=../logs/roberta_%j.out
#SBATCH --error=../logs/roberta_%j.err
#SBATCH --mem=32G

echo "========================================================================"
echo "TRAINING: RoBERTa Universal Model"
echo "========================================================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Start time: $(date)"
echo ""

# Load modules
source /etc/profile.d/modules.sh
module load cuda12.2

# Activate conda
source ~/miniconda3/bin/activate reddit_sentiment

# Go to analysis directory
cd ~/NLP_codefirst/analysis

# Create output directories
mkdir -p ../models_trained ../predictions ../logs

# Set environment
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
export WANDB_DISABLED=true

# Train RoBERTa
echo "Starting RoBERTa training..."
python train_model.py --model roberta

EXIT_CODE=$?

echo ""
echo "========================================================================"
if [ $EXIT_CODE -eq 0 ]; then
    echo "✓ RoBERTa TRAINING COMPLETE"
    echo "========================================================================"
    echo ""
    echo "Model saved to: ../models_trained/UNIVERSAL_RoBERTa/"
    echo "Predictions saved to: ../predictions/roberta_predictions.npy"
    echo ""
    echo "Next step: Train FinBERT or run ensemble evaluation"
else
    echo "✗ RoBERTa TRAINING FAILED"
    echo "========================================================================"
    echo "Check error log: ../logs/roberta_${SLURM_JOB_ID}.err"
fi

echo "End time: $(date)"
echo "========================================================================"

exit $EXIT_CODE
