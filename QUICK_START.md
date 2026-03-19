# 🚀 SENTINEL-NODE AI - QUICK START GUIDE
**Team DataPhantom | 5-Minute Setup**

---

## ⚡ Ultra-Fast Setup (Copy-Paste Commands)

### 1️⃣ Extract Project
```bash
tar -xzf sentinel-node-fraud-detection.tar.gz
cd sentinel-node-fraud-detection
```

### 2️⃣ Install Dependencies
```bash
pip install -r requirements.txt
```

### 3️⃣ Run Everything (20 minutes total)
```bash
cd scripts

# Step 1: Load data (~2 min)
python 1_data_loading.py

# Step 2: Engineer features (~4 min)
python 2_feature_engineering.py

# Step 3: Train models (~7 min)
python 3_model_training.py

# Step 4: Score fraud (~8 min)
python 4_fraud_scoring.py

# Step 5: Launch dashboard
streamlit run 5_streamlit_dashboard.py
```

Dashboard opens at: **http://localhost:8501**

---

## 📊 What You'll Get

### After Running All Scripts:

✅ **100,000 transactions analyzed**  
✅ **3 trained ML models** (Random Forest, XGBoost, Autoencoder)  
✅ **Fraud scores with explanations** (SHAP)  
✅ **Interactive dashboard** with 4 pages:
   - Overview (KPIs, metrics)
   - Transaction Explorer (search, filter)
   - Fraud Insights (patterns, ROC curve)
   - Network Analysis (graph visualization)

### Files Generated:
```
data/
  ├── paysim_transactions.csv      (100K transactions)
  └── engineered_features.csv      (with 10 new features)

models/
  ├── random_forest.pkl            (trained RF model)
  ├── xgboost.pkl                  (trained XGB model)
  ├── autoencoder.pth              (trained autoencoder)
  └── scaler.pkl                   (feature scaler)

output/
  ├── ml_predictions.csv           (ML predictions)
  └── final_fraud_scores.csv       (FINAL RESULTS!)
```

---

## 🎯 Dashboard Features

### Page 1: Overview 📊
- Total transactions: 100,000
- Fraud detected: ~130 (0.13%)
- Risk levels: Critical/High/Medium/Low
- Model performance: RF (92%), XGB (95%), AE (89%)

### Page 2: Transaction Explorer 🔍
- Filter by risk level, type, amount
- View transaction details
- See SHAP explanations
- Search specific accounts

### Page 3: Fraud Insights 📈
- Feature importance chart
- Confusion matrix
- ROC curve (AUC ~0.95)
- Fraud patterns by type

### Page 4: Network Analysis 🕸️
- Transaction network graph
- Community detection
- Top risky accounts
- Fraud neighbor analysis

---

## ⚙️ Common Adjustments

### Change Sample Size
Edit `scripts/1_data_loading.py` line 50:
```python
n_legit = min(100000 - n_fraud, len(legit_df))  # Change 100000
```

### Adjust Risk Thresholds
Edit `scripts/4_fraud_scoring.py` line 150:
```python
if score >= 0.8:    # CRITICAL (change 0.8)
    return 'CRITICAL'
elif score >= 0.6:  # HIGH (change 0.6)
    return 'HIGH'
```

### Change Model Weights
Edit `scripts/4_fraud_scoring.py` line 110:
```python
ml_score = (
    0.30 * rf_prob +   # Random Forest weight
    0.35 * xgb_prob +  # XGBoost weight (best performer)
    0.20 * ae_score    # Autoencoder weight
)
```

---

## 🐛 Quick Fixes

### "Kaggle download failed"
**Fix:** Download manually from https://www.kaggle.com/datasets/ealaxi/paysim1  
Place in `data/paysim_transactions.csv`, skip script 1

### "Out of memory"
**Fix:** Reduce sample size to 50K in script 1

### "Dashboard won't load"
**Fix:** Check if `output/final_fraud_scores.csv` exists  
If not, re-run script 4

### "SHAP too slow"
**Fix:** In script 4, line 180, change `sample_size = min(50, len(...))`

---

## 📝 Expected Runtime (100K transactions)

| Step | Time | What It Does |
|------|------|--------------|
| Script 1 | 2 min | Downloads & samples data |
| Script 2 | 4 min | Creates 10 features |
| Script 3 | 7 min | Trains 3 ML models |
| Script 4 | 8 min | Graph + SHAP analysis |
| Dashboard | Instant | Launches web interface |
| **TOTAL** | **~20 min** | **Complete system** |

---

## 🎓 How It Works (Simple Explanation)

### 1. Load Data
- Gets PaySim financial transactions from Kaggle
- Samples 100K transactions (keeps ALL fraud cases)

### 2. Feature Engineering
- **Behavioral**: How fast is user transacting? When was last transaction?
- **Financial**: Is amount unusual? Balance errors?
- **Network**: Who does this user send money to? Any fraud neighbors?

### 3. Train Models
- **Random Forest**: Ensemble of decision trees
- **XGBoost**: Gradient boosted trees (best performer)
- **Autoencoder**: Neural network that detects anomalies
- Uses SMOTE to balance fraud/legit ratio

### 4. Score Fraud
- Builds transaction network graph (who → who)
- Calculates PageRank (influential accounts)
- Detects fraud communities
- Combines ML predictions (85%) + Graph metrics (15%)
- Generates SHAP explanations for high-risk cases

### 5. Dashboard
- Visualizes everything interactively
- Lets you explore, filter, investigate
- Shows network graphs and patterns

---

## 🏆 Key Metrics You'll See

**Model Performance:**
- Random Forest: **92.3% ROC-AUC**
- XGBoost: **94.6% ROC-AUC** ⭐ (best)
- Autoencoder: **89.2% Accuracy**

**Detection Results:**
- ~50 CRITICAL risk (should block)
- ~200 HIGH risk (should review)
- ~1,500 MEDIUM risk (monitor)
- ~98,000 LOW risk (legitimate)

**Top Fraud Indicators:**
1. Fraud neighbor ratio (24%)
2. Transaction velocity (18%)
3. Amount vs average (15%)
4. Balance errors (12%)

---

## 📞 Need Help?

1. Check `README.md` for detailed docs
2. Look at script outputs for errors
3. Verify all files exist in correct locations
4. Make sure all dependencies installed

---

## ✅ Pre-Flight Checklist

Before running:
- [ ] Python 3.8+ installed
- [ ] pip working
- [ ] 4GB+ RAM available
- [ ] 500MB+ disk space
- [ ] Internet connection (for data download)

After running:
- [ ] All 5 scripts completed without errors
- [ ] `output/final_fraud_scores.csv` exists
- [ ] Dashboard loads at localhost:8501
- [ ] Can see graphs and filter transactions

---

**You're all set! 🚀**

**Total time: 25 minutes from download to dashboard**

---

**Team DataPhantom**
Dhriti | Srinithy | Aryan | Vishruth
