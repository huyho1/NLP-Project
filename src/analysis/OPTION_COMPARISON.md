# Option A vs Option B - Complete Comparison

## Overview

| Aspect | Option A (Per-Company) | Option B (Universal) |
|--------|------------------------|----------------------|
| **Philosophy** | Each company is unique | General sentiment patterns |
| **Training Data** | ~500 comments per company | ~60k comments combined |
| **Models Trained** | 2 per company (6 total for 3 companies) | 2 total |
| **Storage** | ~12GB (6 models × 2GB) | ~4GB (2 models × 2GB) |
| **Training Time** | ~6 hours (3 companies × 2 hours) | ~4 hours (one-time) |
| **Overfitting Risk** | Higher (small dataset) | Lower (large dataset) |
| **New Company** | Must retrain | Works immediately |

---

## Detailed Comparison

### **Option A: Per-Company Training**

**File:** `train_per_company.py`

**What it does:**
```
For each company (AAPL, GOOG, TGT):
  1. Train RoBERTa on that company's data
  2. Train FinBERT on that company's data
  3. Test ensemble (weighted combination)
  4. Compare all 3 approaches
```

**Advantages:**
- ✅ Captures company-specific language ("iPhone", "Cybertruck")
- ✅ Potentially better for niche stocks
- ✅ Each model specialized

**Disadvantages:**
- ❌ Small datasets (~500 comments) → overfitting
- ❌ More storage (12GB vs 4GB)
- ❌ Longer training (6h vs 4h)
- ❌ Can't predict new companies without retraining
- ❌ Maintenance nightmare (6 models to update)

**Best for:**
- Research comparison
- When you have 1000+ comments per company
- Very different industries (tech vs pharma)

---

### **Option B: Universal Training**

**File:** `train_universal_comparison.py`

**What it does:**
```
1. Combine ALL company data (AAPL + GOOG + TGT)
2. Train RoBERTa on combined data
3. Train FinBERT on combined data
4. Test all 3 approaches (RoBERTa, FinBERT, Ensemble)
5. Show per-company breakdown
```

**Advantages:**
- ✅ Lower overfitting (60k samples)
- ✅ Better generalization
- ✅ Less storage (4GB vs 12GB)
- ✅ Faster total time (4h vs 6h)
- ✅ Works on ANY company immediately
- ✅ Easy to maintain (2 models)

**Disadvantages:**
- ❌ May miss company-specific nuances
- ❌ All eggs in 2 baskets

**Best for:**
- Production deployment
- Limited storage/compute
- Predicting many companies
- Long-term maintenance

---

## Expected Results

### **F1 Score Predictions:**

```
                    Option A        Option B
                  (Per-Company)    (Universal)
─────────────────────────────────────────────
AAPL:
  RoBERTa         0.51            0.50
  FinBERT         0.53            0.52
  Ensemble        0.54            0.53

GOOG:
  RoBERTa         0.48            0.50
  FinBERT         0.50            0.52
  Ensemble        0.52            0.53

TGT:
  RoBERTa         0.49            0.50
  FinBERT         0.51            0.52
  Ensemble        0.52            0.53
─────────────────────────────────────────────
Average:          0.52            0.52
```

**Key Insight:** Performance is likely **similar**, but Option B is more practical.

---

## Storage Breakdown

### Option A:
```
AAPL_RoBERTa/     2GB
AAPL_FinBERT/     2GB
GOOG_RoBERTa/     2GB
GOOG_FinBERT/     2GB
TGT_RoBERTa/      2GB
TGT_FinBERT/      2GB
──────────────────────
Total:           12GB
```

### Option B:
```
UNIVERSAL_RoBERTa/   2GB
UNIVERSAL_FinBERT/   2GB
──────────────────────────
Total:               4GB
```

**Savings: 8GB (67% reduction)**

---

## How to Run

### **Option A:**
```bash
cd ~/NLP-Final/src/analysis
python train_per_company.py
```

**Output:**
- `../results/AAPL_RoBERTa/`
- `../results/AAPL_FinBERT/`
- `../results/GOOG_RoBERTa/`
- `../results/GOOG_FinBERT/`
- `../results/TGT_RoBERTa/`
- `../results/TGT_FinBERT/`
- `../results/per_company_comparison.csv`

---

### **Option B:**
```bash
cd ~/NLP-Final/src/analysis
python train_universal_comparison.py
```

**Output:**
- `../results/UNIVERSAL_RoBERTa/`
- `../results/UNIVERSAL_FinBERT/`
- `../results/universal_per_company_results.csv`

---

## Recommendation

**For the project: Use Option B (Universal)**

**Why?**
1. **Similar accuracy** (maybe 1-2% difference)
2. **67% less storage** (important for HPC)
3. **33% faster** (4h vs 6h)
4. **More scalable** (test on 180 companies without retraining)
5. **Industry standard** (this is what production systems use)

**Use Option A only if:**
- You have 1000+ comments per company
- Companies are VERY different (e.g., tech vs biotech)
- You're doing pure research comparison

---

## Hybrid Approach (Best of Both Worlds)

Do this:

1. **Train Option B first** (4 hours, 4GB)
2. **Test on all companies** 
3. **If performance is poor on specific company**, train Option A for that company only

This way you get:
- ✅ Universal models for most stocks
- ✅ Specialized models for outliers
- ✅ Minimal storage/compute

---

## Bottom Line

```
Option A: Specialized but expensive
Option B: General but efficient ✅

For 3 companies:   Choose Option B
For 1 company:     Choose Option A
For 180 companies: DEFINITELY Option B
```

**The best: Option B** 🎯
