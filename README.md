# SENTINEL-NODE AI
## Hybrid ML-Graph Architecture for Financial Fraud Detection

**Team DataPhantom** | Dhriti Gupta, Srinithy P S, Aryan Garg, Vishruth Tiwari

---

## 🎯 Project Overview

Sentinel-Node AI is an advanced fraud detection system that combines:
- **Machine Learning**: Random Forest, XGBoost, Autoencoder
- **Graph Analytics**: NetworkX for transaction network analysis
- **Explainable AI**: SHAP for transparent fraud explanations
- **Interactive Dashboard**: Streamlit for real-time monitoring

### Key Features
✅ Detects sophisticated fraud patterns using behavioral, financial, and network analysis  
✅ Handles class imbalance with SMOTE  
✅ Provides explainable predictions via SHAP  
✅ Interactive dashboard for fraud monitoring  
✅ Processes 100,000+ transactions efficiently  

---

## 📁 Project Structure

```
sentinel-node-fraud-detection/
│
├── data/                           # Data directory
│   ├── paysim_transactions.csv     # Raw transaction data (generated)
│   └── engineered_features.csv     # Engineered features (generated)
│
├── models/                         # Trained models
│   ├── random_forest.pkl           # Random Forest model
│   ├── xgboost.pkl                 # XGBoost model
│   ├── autoencoder.pth             # PyTorch Autoencoder
│   ├── scaler.pkl                  # Feature scaler
│   └── ae_threshold.pkl            # Anomaly detection threshold
│
├── output/                         # Results
│   ├── ml_predictions.csv          # ML model predictions
│   └── final_fraud_scores.csv      # Final risk scores + explanations
│
├── scripts/                        # Python scripts
│   ├── 1_data_loading.py           # Load PaySim from Kaggle
│   ├── 2_feature_engineering.py    # Create features
│   ├── 3_model_training.py         # Train ML models
│   ├── 4_fraud_scoring.py          # Final scoring + SHAP
│   └── 5_streamlit_dashboard.py    # Interactive dashboard
│
├── requirements.txt                # Python dependencies
└── README.md                       # This file
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.8 or higher
- pip package manager
- Kaggle account (for dataset download)

### Step 1: Clone/Download Project

```bash
# Navigate to project directory
cd sentinel-node-fraud-detection
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

**Required Packages:**
- pandas, numpy (Data processing)
- scikit-learn, xgboost (Machine learning)
- torch (Deep learning)
- networkx (Graph analytics)
- shap (Explainability)
- streamlit, plotly (Visualization)
- kagglehub (Data loading)

### Step 3: Set Up Kaggle API (Optional)

If you want to download data directly from Kaggle:

1. Create Kaggle account: https://www.kaggle.com
2. Go to Account → Create New API Token
3. Save `kaggle.json` to `~/.kaggle/`

**Or** manually download PaySim dataset from:
https://www.kaggle.com/datasets/ealaxi/paysim1

---

## 📊 Usage

### Run Scripts in Order

Navigate to the `scripts/` directory:

```bash
cd scripts
```

#### **Script 1: Data Loading**
Downloads PaySim dataset and samples 100,000 transactions.

```bash
python 1_data_loading.py
```

**Output:**
- `../data/paysim_transactions.csv` (100K transactions)

**Time:** ~2-3 minutes

---

#### **Script 2: Feature Engineering**
Generates behavioral, financial, and network features.

```bash
python 2_feature_engineering.py
```

**Features Created:**
- **Behavioral**: transaction_velocity, time_since_last_txn, transactions_per_user
- **Financial**: balance_change_ratio, amount_vs_avg_ratio, balance_error_flag
- **Network**: receiver_count, sender_count, fraud_neighbor_ratio

**Output:**
- `../data/engineered_features.csv`

**Time:** ~3-5 minutes

---

#### **Script 3: Model Training**
Trains Random Forest, XGBoost, and Autoencoder models.

```bash
python 3_model_training.py
```

**What It Does:**
1. Handles class imbalance with SMOTE
2. Trains 3 ML models in parallel
3. Evaluates performance (ROC-AUC, Confusion Matrix)
4. Saves trained models

**Output:**
- `../models/random_forest.pkl`
- `../models/xgboost.pkl`
- `../models/autoencoder.pth`
- `../output/ml_predictions.csv`

**Time:** ~5-8 minutes

---

#### **Script 4: Fraud Risk Scoring**
Combines ML + Graph analytics + SHAP explanations.

```bash
python 4_fraud_scoring.py
```

**What It Does:**
1. Builds transaction network graph (NetworkX)
2. Calculates PageRank, centrality, community detection
3. Aggregates ML predictions + graph metrics → final score
4. Generates SHAP explanations for high-risk transactions

**Output:**
- `../output/final_fraud_scores.csv` (Final results!)

**Time:** ~5-10 minutes

---

#### **Script 5: Launch Dashboard**
Interactive Streamlit dashboard for visualization.

```bash
streamlit run 5_streamlit_dashboard.py
```

**Dashboard Opens at:** http://localhost:8501

**Features:**
- 📊 Overview: KPIs, risk distribution, model performance
- 🔍 Transaction Explorer: Filter and search transactions
- 📈 Fraud Insights: Feature importance, ROC curve, patterns
- 🕸️ Network Analysis: Transaction network visualization

**To stop:** Press `Ctrl+C` in terminal

---

## 📊 Dashboard Pages

### Page 1: Overview
- Total transactions analyzed
- Fraud detection count & rate
- Critical/High/Medium/Low risk distribution
- Model performance metrics
- Recent high-risk transactions

### Page 2: Transaction Explorer
- Filter by risk level, type, amount
- Search specific transactions
- View detailed transaction information
- See SHAP explanations for flagged transactions

### Page 3: Fraud Insights
- Feature importance (SHAP values)
- Confusion matrix
- ROC curve
- Fraud patterns by transaction type

### Page 4: Network Analysis
- Network statistics (senders, receivers, communities)
- Interactive transaction network graph
- Top risky accounts (senders & receivers)
- Suspicious community detection

---

## 🧪 Sample Output

After running all scripts, you'll get:

### Final Fraud Scores CSV
```csv
nameOrig,nameDest,amount,final_fraud_score,risk_level,explanation
C123456,C789012,15000.50,0.873,CRITICAL,"High transaction velocity (4.5 txn/hr) | Amount is 8.3x user average | 67.2% fraudulent neighbors"
C234567,C890123,850.00,0.234,LOW,""
```

### Model Performance
- Random Forest ROC-AUC: **0.923**
- XGBoost ROC-AUC: **0.946**
- Autoencoder Accuracy: **0.892**

### Risk Distribution
- CRITICAL: ~50 transactions
- HIGH: ~200 transactions
- MEDIUM: ~1,500 transactions
- LOW: ~98,250 transactions

---

## 🔧 Configuration

### Adjust Sample Size

In `1_data_loading.py`, change:

```python
n_legit = min(100000 - n_fraud, len(legit_df))  # Change 100000 to desired size
```

### Adjust Risk Thresholds

In `4_fraud_scoring.py`, modify:

```python
def classify_risk(score):
    if score >= 0.8:    # CRITICAL threshold
        return 'CRITICAL'
    elif score >= 0.6:  # HIGH threshold
        return 'HIGH'
    elif score >= 0.4:  # MEDIUM threshold
        return 'MEDIUM'
    else:
        return 'LOW'
```

### Adjust Model Weights

In `4_fraud_scoring.py`:

```python
# ML predictions weighted average
ml_score = (
    0.30 * row['rf_fraud_prob'] +      # Random Forest weight
    0.35 * row['xgb_fraud_prob'] +     # XGBoost weight
    0.20 * row['ae_anomaly_score']     # Autoencoder weight
)

# Final score
final_score = 0.85 * ml_score + 0.15 * graph_score  # ML vs Graph weight
```

---

## 📈 Performance Benchmarks

### Processing Times (100K transactions)
| Script | Time | Output |
|--------|------|--------|
| 1_data_loading.py | ~2 min | 100K transactions CSV |
| 2_feature_engineering.py | ~4 min | Features CSV |
| 3_model_training.py | ~7 min | 3 trained models |
| 4_fraud_scoring.py | ~8 min | Final scores + SHAP |
| **Total** | **~20 min** | **Complete system** |

### System Requirements
- **RAM**: 4GB minimum, 8GB recommended
- **Storage**: 500MB for data + models
- **CPU**: Multi-core recommended for faster training

---

## 🐛 Troubleshooting

### Issue: Kaggle dataset download fails

**Solution 1:** Set up Kaggle API credentials
```bash
mkdir ~/.kaggle
# Copy kaggle.json to ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

**Solution 2:** Download manually
1. Go to https://www.kaggle.com/datasets/ealaxi/paysim1
2. Download CSV
3. Place in `data/paysim_transactions.csv`
4. Skip script 1, start from script 2

### Issue: Out of memory error

**Solution:** Reduce sample size in `1_data_loading.py`
```python
n_legit = min(50000 - n_fraud, len(legit_df))  # Reduce to 50K
```

### Issue: SHAP takes too long

**Solution:** Reduce SHAP sample in `4_fraud_scoring.py`
```python
sample_size = min(50, len(X_high_risk_scaled))  # Reduce from 100 to 50
```

### Issue: Dashboard not loading

**Solution:** Check if final_fraud_scores.csv exists
```bash
ls ../output/final_fraud_scores.csv
```

If missing, re-run script 4.

---

## 🎓 Technical Details

### Machine Learning Pipeline

1. **Data Preprocessing**
   - Handle missing values
   - Encode categorical features (transaction type)
   - Normalize numerical features (StandardScaler)

2. **Class Imbalance Handling**
   - SMOTE (Synthetic Minority Over-sampling Technique)
   - Balances fraud vs legitimate ratio from 0.13% to 50%

3. **Model Training**
   - **Random Forest**: 100 trees, max_depth=20
   - **XGBoost**: 100 estimators, max_depth=10, learning_rate=0.1
   - **Autoencoder**: 3-layer encoder/decoder, MSE loss

4. **Evaluation Metrics**
   - ROC-AUC (primary metric)
   - Precision, Recall, F1-Score
   - Confusion Matrix

### Graph Analytics

1. **Network Construction**
   - Nodes: Customer accounts
   - Edges: Transactions (directed)
   - Edge weights: Transaction amounts

2. **Metrics Calculated**
   - **PageRank**: Identifies influential nodes in fraud network
   - **Betweenness Centrality**: Finds bridge accounts
   - **Louvain Communities**: Detects fraud clusters

3. **Fraud Detection**
   - Community fraud rate > 30% = suspicious
   - High PageRank + High fraud neighbors = likely fraudster

### Explainability (SHAP)

- **TreeExplainer** for XGBoost model
- Generates feature importance for each prediction
- Top 3 features highlighted in explanations
- Example: "High velocity (4.5 txn/hr) | 67% fraud neighbors | Amount 8x average"

---

## 📚 Dataset Information

**PaySim**: Synthetic financial transaction dataset  
**Source**: Kaggle (https://www.kaggle.com/datasets/ealaxi/paysim1)  
**Size**: 6.3 million transactions  
**Time Period**: 30 days (744 hours)  
**Fraud Rate**: 0.13% (highly imbalanced)

**Transaction Types:**
- CASH-IN
- CASH-OUT
- DEBIT
- PAYMENT
- TRANSFER

---

## 🤝 Team DataPhantom

- **Dhriti Gupta** (RA2411003012510)
- **Srinithy P S** (RA2411003012475)
- **Aryan Garg** (RA2411003011414)
- **Vishruth Tiwari** (RA2411003011405)

---

## 📄 License

This project is for educational purposes as part of a datathon competition.

---

## 🙏 Acknowledgments

- PaySim dataset creators
- Kaggle for dataset hosting
- Streamlit for dashboard framework
- SHAP library for explainability
- NetworkX for graph analytics

---

## 📞 Support

For issues or questions:
1. Check Troubleshooting section above
2. Review script outputs for error messages
3. Ensure all dependencies are installed
4. Verify data files exist in correct locations

---

**Built with ❤️ by Team DataPhantom**
