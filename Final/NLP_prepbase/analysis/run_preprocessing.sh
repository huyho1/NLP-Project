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
#SBATCH --mail-type=END,FAIL,REQUEUE
#SBATCH --mail-user=dguevaraapaza@wpi.edu
#SBATCH --job-name=preprocess_reddit
#SBATCH --output=../logs/preprocess_%j.out
#SBATCH --error=../logs/preprocess_%j.err
#SBATCH --mem=32G

# === Enable modules and load CUDA ===
source /etc/profile.d/modules.sh
module load cuda12.2

# Activate conda environment
source ~/miniconda3/bin/activate reddit_sentiment

# Go to analysis directory
cd ~/NLP_codefirst/analysis

echo "========================================================================"
echo "REDDIT SENTIMENT - DATA PREPROCESSING"
echo "========================================================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Start time: $(date)"
echo ""

# Create directories
mkdir -p ../data_preprocessed ../data_statistics

# Run preprocessing
echo "Starting preprocessing pipeline..."
python run_preprocessing.py

EXIT_CODE=$?

echo ""
echo "========================================================================"
if [ $EXIT_CODE -eq 0 ]; then
    echo "PREPROCESSING COMPLETED SUCCESSFULLY"
    echo "========================================================================"
    echo ""
    echo "Output files:"
    echo "  - Processed data: ../data_preprocessed/*.csv"
    echo "  - Statistics: ../data_statistics/*.csv, *.png"
    echo "  - Logs: ../logs/preprocess_*.log"
    echo ""
    echo "Next steps:"
    echo "  1. Review statistics: ls -lh ../data_statistics/"
    echo "  2. Check log: cat ../logs/preprocess_*.log"
    echo "  3. Run training: sbatch run_training.sh"
else
    echo "PREPROCESSING FAILED"
    echo "========================================================================"
    echo ""
    echo "Check error log: cat ../logs/preprocess_${SLURM_JOB_ID}.err"
fi

echo ""
echo "End time: $(date)"
echo "========================================================================"

exit $EXIT_CODE