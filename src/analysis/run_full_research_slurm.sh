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
#SBATCH --job-name=reddit_sentiment
#SBATCH --output=../logs/research_%j.out
#SBATCH --error=../logs/research_%j.err
#SBATCH --mem=32G


echo "========================================================================"
echo "REDDIT SENTIMENT ANALYSIS - FULL RESEARCH PIPELINE"
echo "========================================================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Start time: $(date)"
echo ""

# === Enable modules and load CUDA ===
source /etc/profile.d/modules.sh
module load cuda12.2

# Activate conda environment
source ~/miniconda3/bin/activate reddit_sentiment

# Change to working directory
# cd ~/NLP-Final_davo/src/analysis

# Disable WandB
export WANDB_DISABLED=true

# ========================================================================
# STEP 1: PREPROCESSING
# ========================================================================
echo ""
echo "========================================================================"
echo "STEP 1: Preprocessing Data"
echo "========================================================================"
echo ""

# run preporcessing
python preprocess_reddit_data.py

PROCESSED_COUNT=$(ls -1 ../results/*_processed.csv 2>/dev/null | wc -l)

if [ $PROCESSED_COUNT -gt 0 ]; then
    echo "Found $PROCESSED_COUNT preprocessed files - skipping"
else
    python preprocess_reddit_data.py
    if [ $? -ne 0 ]; then
        echo "ERROR: Preprocessing failed"
        exit 1
    fi
fi

# ========================================================================
# STEP 2: TRAINING (Choose ONE of these)
# ========================================================================
echo ""
echo "========================================================================"
echo "STEP 2: Model Training"
echo "========================================================================"
echo ""

# run Universal models (recommended)
python train_universal_comparison.py

if [ $? -ne 0 ]; then
    echo "ERROR: Training failed"
    exit 1
fi

# ========================================================================
# STEP 3: EVALUATION (Optional - only if using per-company models)
# ========================================================================
# echo ""
# echo "========================================================================"
# echo "STEP 3: Evaluation Across Horizons (Optional)"
# echo "========================================================================"
# echo ""

# # Only needed if you used reddit_stock_sentiment_classifier.py
# # python evaluate_all_horizons.py

# echo "Skipping (not needed for universal models)"

# ========================================================================
# STEP 4: VISUALIZATION (Optional)
# ========================================================================
echo ""
echo "========================================================================"
echo "STEP 4: Generate Visualizations (Optional)"
echo "========================================================================"
echo ""

# python visualize_advanced.py

echo "Skipping (can run separately later)"

# ========================================================================
# STEP 5: RESEARCH SUMMARY (Optional)
# ========================================================================
echo ""
echo "========================================================================"
echo "STEP 5: Generate Research Summary (Optional)"
echo "========================================================================"
echo ""

# python generate_research_summary.py

echo "Skipping (can run separately later)"

# ========================================================================
# DONE
# ========================================================================
echo ""
echo "========================================================================"
echo "PIPELINE COMPLETE"
echo "========================================================================"
echo ""
echo "End time: $(date)"
echo ""
echo "Output files:"
echo "  - ../results/UNIVERSAL_RoBERTa/"
echo "  - ../results/UNIVERSAL_FinBERT/"
echo "  - ../results/universal_per_company_results.csv"
echo ""
