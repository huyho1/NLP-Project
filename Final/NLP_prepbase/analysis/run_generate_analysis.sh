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
#SBATCH --job-name=generate_analisis
#SBATCH --output=../logs/analisis_%j.out
#SBATCH --error=../logs/analisis_%j.err
#SBATCH --mem=32G

echo "========================================================================"
echo "GENERATING ANALYSIS"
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

# Run the analysis script
python generate_analysis.py

echo "End time: $(date)"
echo "========================================================================"