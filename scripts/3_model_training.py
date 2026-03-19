"""
SENTINEL-NODE AI - Script 3: Model Training & Prediction
=========================================================
Trains machine learning models for fraud detection:
- Random Forest
- XGBoost
- Autoencoder (Anomaly Detection)

Handles class imbalance with SMOTE.
Saves trained models for reuse.

Author: Team DataPhantom
"""

import pandas as pd
import numpy as np
from pathlib import Path
import pickle
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from imblearn.over_sampling import SMOTE
import xgboost as xgb

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

print("=" * 70)
print("SENTINEL-NODE AI - Model Training & Prediction")
print("=" * 70)

DATA_DIR   = Path("../data")
MODEL_DIR  = Path("../models")
OUTPUT_DIR = Path("../output")
MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

INPUT_FILE = DATA_DIR / "engineered_features.csv"

print("\n[1/7] Loading engineered features...")
df = pd.read_csv(INPUT_FILE)
print(f"✓ Loaded {len(df):,} transactions")
print(f"  Fraud cases: {df['isFraud'].sum():,} ({df['isFraud'].sum()/len(df)*100:.2f}%)")

# LEAKAGE GUARD: catch accidental full-dataset runs early
assert len(df) <= 150_000, (
    f"Dataset too large ({len(df):,} rows). "
    "Re-run Script 1 to sample 100K rows first."
)

print("\n[2/7] Preparing features for ML...")

le = LabelEncoder()
df['type_encoded'] = le.fit_transform(df['type'])

# LEAKAGE FIX: balance_error_flag is derived purely from balance columns which
# directly encode whether a transaction is fraudulent in PaySim — removing it
# prevents the model from having a near-perfect single-feature shortcut.
feature_cols = [
    'step', 'amount', 'type_encoded',
    'oldbalanceOrg', 'newbalanceOrig',
    'transactions_per_user', 'time_since_last_txn',
    'transaction_velocity', 'avg_transaction_amount',
    'balance_change_ratio', 'amount_vs_avg_ratio',
    'receiver_count', 'sender_count', 'fraud_neighbor_ratio'
]

X = df[feature_cols].values
y = df['isFraud'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"✓ Training set: {len(X_train):,} | Test set: {len(X_test):,}")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

with open(MODEL_DIR / "scaler.pkl", 'wb') as f:
    pickle.dump(scaler, f)
print("✓ Scaler saved")

with open(MODEL_DIR / "label_encoder.pkl", 'wb') as f:
    pickle.dump(le, f)
print("✓ Label Encoder saved")

print("\n[3/7] Handling class imbalance with SMOTE...")
print(f"  Before SMOTE - Fraud: {y_train.sum()}, Legitimate: {(y_train==0).sum()}")

smote = SMOTE(random_state=42, k_neighbors=5)
X_train_bal, y_train_bal = smote.fit_resample(X_train_scaled, y_train)
print(f"  After SMOTE  - Fraud: {y_train_bal.sum()}, Legitimate: {(y_train_bal==0).sum()}")
print("✓ Classes balanced")

# ── [4/7] Random Forest ──────────────────────────────────────────────────────
print("\n[4/7] Training Random Forest...")
rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=20,
    random_state=42,
    n_jobs=-1,
    class_weight='balanced'
)
rf_model.fit(X_train_bal, y_train_bal)
print("✓ Random Forest trained")

y_pred_rf = rf_model.predict(X_test_scaled)
y_prob_rf  = rf_model.predict_proba(X_test_scaled)[:, 1]

print("\n  Random Forest Performance:")
print(classification_report(y_test, y_pred_rf, target_names=['Legitimate', 'Fraud']))
print(f"  ROC-AUC: {roc_auc_score(y_test, y_prob_rf):.4f}")

with open(MODEL_DIR / "random_forest.pkl", 'wb') as f:
    pickle.dump(rf_model, f)

# ── [5/7] XGBoost ────────────────────────────────────────────────────────────
print("\n[5/7] Training XGBoost...")
xgb_model = xgb.XGBClassifier(
    n_estimators=100,
    max_depth=10,
    learning_rate=0.1,
    random_state=42,
    eval_metric='logloss'
)
xgb_model.fit(X_train_bal, y_train_bal)
print("✓ XGBoost trained")

y_pred_xgb = xgb_model.predict(X_test_scaled)
y_prob_xgb  = xgb_model.predict_proba(X_test_scaled)[:, 1]

print("\n  XGBoost Performance:")
print(classification_report(y_test, y_pred_xgb, target_names=['Legitimate', 'Fraud']))
print(f"  ROC-AUC: {roc_auc_score(y_test, y_prob_xgb):.4f}")

with open(MODEL_DIR / "xgboost.pkl", 'wb') as f:
    pickle.dump(xgb_model, f)

# ── [6/7] Autoencoder ────────────────────────────────────────────────────────
print("\n[6/7] Training Autoencoder for Anomaly Detection...")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"  Using device: {device}")

class Autoencoder(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64), nn.ReLU(),
            nn.Linear(64, 32),        nn.ReLU(),
            nn.Linear(32, 16),        nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(16, 32), nn.ReLU(),
            nn.Linear(32, 64), nn.ReLU(),
            nn.Linear(64, input_dim)
        )
    def forward(self, x):
        return self.decoder(self.encoder(x))

# Train on legitimate transactions only
X_train_legit  = X_train_scaled[y_train == 0]
X_train_tensor = torch.FloatTensor(X_train_legit).to(device)
train_loader   = DataLoader(
    TensorDataset(X_train_tensor, X_train_tensor),
    batch_size=256, shuffle=True
)

input_dim   = X_train_scaled.shape[1]
autoencoder = Autoencoder(input_dim).to(device)
criterion   = nn.MSELoss()
optimizer   = optim.Adam(autoencoder.parameters(), lr=0.001)

print("  Training autoencoder (10 epochs)...")
autoencoder.train()
for epoch in range(10):
    total_loss = 0
    for batch_x, _ in train_loader:
        batch_x = batch_x.to(device)
        optimizer.zero_grad()
        loss = criterion(autoencoder(batch_x), batch_x)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    if (epoch + 1) % 2 == 0:
        print(f"    Epoch {epoch+1}/10 - Loss: {total_loss/len(train_loader):.6f}")

print("✓ Autoencoder trained")

autoencoder.eval()
X_test_tensor = torch.FloatTensor(X_test_scaled).to(device)
with torch.no_grad():
    mse = torch.mean((X_test_tensor - autoencoder(X_test_tensor)) ** 2, dim=1).cpu().numpy()

# Threshold from legitimate-only reconstruction errors
X_legit_tensor = torch.FloatTensor(X_test_scaled[y_test == 0]).to(device)
with torch.no_grad():
    mse_legit = torch.mean(
        (X_legit_tensor - autoencoder(X_legit_tensor)) ** 2, dim=1
    ).cpu().numpy()

threshold  = np.percentile(mse_legit, 95)
y_pred_ae  = (mse > threshold).astype(int)

print(f"\n  Autoencoder Performance (threshold={threshold:.6f}):")
print(classification_report(y_test, y_pred_ae, target_names=['Legitimate', 'Fraud']))

torch.save(autoencoder.state_dict(), MODEL_DIR / "autoencoder.pth")
with open(MODEL_DIR / "ae_threshold.pkl", 'wb') as f:
    pickle.dump(threshold, f)

# ── [7/7] Full-dataset predictions ───────────────────────────────────────────
print("\n[7/7] Generating predictions for full dataset...")

X_full_scaled = scaler.transform(df[feature_cols].values)

y_prob_rf_full  = rf_model.predict_proba(X_full_scaled)[:, 1]
y_prob_xgb_full = xgb_model.predict_proba(X_full_scaled)[:, 1]

X_full_tensor = torch.FloatTensor(X_full_scaled).to(device)
with torch.no_grad():
    mse_full = torch.mean(
        (X_full_tensor - autoencoder(X_full_tensor)) ** 2, dim=1
    ).cpu().numpy()
mse_normalized = np.clip(mse_full / threshold, 0, 1)

predictions_df = df[['step', 'type', 'amount', 'nameOrig', 'nameDest', 'isFraud']].copy()
predictions_df['rf_fraud_prob']   = y_prob_rf_full
predictions_df['xgb_fraud_prob']  = y_prob_xgb_full
predictions_df['ae_anomaly_score']= mse_normalized

output_path = OUTPUT_DIR / "ml_predictions.csv"
predictions_df.to_csv(output_path, index=False)
print(f"✓ Predictions saved to: {output_path}")

print("\n" + "=" * 70)
print("Model Performance Summary:")
print("=" * 70)
print(f"Random Forest ROC-AUC : {roc_auc_score(y_test, y_prob_rf):.4f}")
print(f"XGBoost ROC-AUC       : {roc_auc_score(y_test, y_prob_xgb):.4f}")
print(f"Autoencoder Accuracy  : {(y_pred_ae == y_test).mean():.4f}")

print("\n" + "=" * 70)
print("✓ MODEL TRAINING COMPLETE!")
print("=" * 70)
print("\nModels saved:")
print(f"  - {MODEL_DIR / 'random_forest.pkl'}")
print(f"  - {MODEL_DIR / 'xgboost.pkl'}")
print(f"  - {MODEL_DIR / 'autoencoder.pth'}")
print(f"  - {MODEL_DIR / 'scaler.pkl'}")
print(f"\nNext step: Run script 4_fraud_scoring.py")