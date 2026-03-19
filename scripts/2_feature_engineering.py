"""
SENTINEL-NODE AI - Script 2: Feature Engineering
=================================================
Extracts behavioral, financial, and network features from raw transactions.

Features Generated:
- Behavioral: transaction velocity, frequency, time patterns
- Financial: balance anomalies, amount ratios
- Network: sender/receiver counts, relationship patterns

Author: Team DataPhantom
"""

import pandas as pd
import numpy as np
from pathlib import Path

print("=" * 70)
print("SENTINEL-NODE AI - Feature Engineering")
print("=" * 70)

# Paths
DATA_DIR = Path("../data")
INPUT_FILE  = DATA_DIR / "paysim_transactions.csv"
OUTPUT_FILE = DATA_DIR / "engineered_features.csv"

print("\n[1/4] Loading transaction data...")
df = pd.read_csv(INPUT_FILE)
print(f"✓ Loaded {len(df):,} transactions")

# Sort once upfront for all sequential features
df = df.sort_values(['nameOrig', 'step']).reset_index(drop=True)

# ============================================================
print("\n[2/4] Engineering Behavioral Features...")
# ============================================================

df['transactions_per_user'] = df.groupby('nameOrig')['step'].transform('count')
df['time_since_last_txn']   = df.groupby('nameOrig')['step'].diff().fillna(0)
df['avg_transaction_amount']= df.groupby('nameOrig')['amount'].transform('mean')
df['transaction_velocity']  = df['transactions_per_user'] / 24.0

print("✓ Behavioral features complete")

# ============================================================
print("\n[3/4] Engineering Financial Anomaly Features...")
# ============================================================

df['balance_change_ratio'] = np.where(
    df['amount'] > 0,
    (df['oldbalanceOrg'] - df['newbalanceOrig']) / df['amount'],
    0
)
df['amount_vs_avg_ratio'] = np.where(
    df['avg_transaction_amount'] > 0,
    df['amount'] / df['avg_transaction_amount'],
    1.0
)
df['balance_error_flag'] = (
    np.abs((df['oldbalanceOrg'] - df['newbalanceOrig']) - df['amount']) > 0.01
).astype(int)

print("✓ Financial features complete")

# ============================================================
print("\n[4/4] Engineering Network Features...")
# ============================================================

df['receiver_count'] = df.groupby('nameOrig')['nameDest'].transform('nunique')
df['sender_count']   = df.groupby('nameDest')['nameOrig'].transform('nunique')

# LEAKAGE FIX: The original fraud_neighbor_ratio used df['isFraud'] to identify
# fraud-linked accounts, then put that feature back into the same rows used for
# training. The model could directly "see" the label through this feature,
# causing ROC-AUC = 1.0000 (perfect memorisation, not generalisation).
#
# Fix: compute a purely structural network feature instead — the fraction of a
# sender's destinations that have HIGH incoming-sender counts (i.e. accounts
# that receive money from many different people, a pattern associated with
# money mule / aggregator accounts). This uses only transaction graph structure,
# with zero reference to isFraud.

print("  → Calculating network concentration ratio (leakage-free)...")

# Per-destination: how many unique senders send to it
dest_sender_count = df.groupby('nameDest')['nameOrig'].nunique()

# Flag destinations that are in the top 10% by incoming sender diversity
threshold_high_fan_in = dest_sender_count.quantile(0.90)
high_fan_in_accounts  = set(dest_sender_count[dest_sender_count >= threshold_high_fan_in].index)

# For each transaction, is this destination a high-fan-in account?
df['_dest_high_fan_in'] = df['nameDest'].isin(high_fan_in_accounts).astype(float)

# Per sender: fraction of their destinations that are high-fan-in
df['fraud_neighbor_ratio'] = df.groupby('nameOrig')['_dest_high_fan_in'].transform('mean')
df.drop(columns=['_dest_high_fan_in'], inplace=True)

print("✓ Network features complete")

# ============================================================
# Finalise
# ============================================================
feature_columns = [
    'step', 'type', 'amount', 'nameOrig', 'nameDest',
    'oldbalanceOrg', 'newbalanceOrig', 'oldbalanceDest', 'newbalanceDest',
    'transactions_per_user', 'time_since_last_txn', 'transaction_velocity', 'avg_transaction_amount',
    'balance_change_ratio', 'amount_vs_avg_ratio', 'balance_error_flag',
    'receiver_count', 'sender_count', 'fraud_neighbor_ratio',
    'isFraud'
]

df_features = df[feature_columns].copy()
df_features = df_features.replace([np.inf, -np.inf], 0).fillna(0)

print("\n" + "=" * 70)
print("Saving engineered features...")
print("=" * 70)
df_features.to_csv(OUTPUT_FILE, index=False)
print(f"✓ Saved to: {OUTPUT_FILE}")

print("\n" + "=" * 70)
print("Sample Engineered Features:")
print("=" * 70)
print(df_features.head(5))

print("\n" + "=" * 70)
print("✓ FEATURE ENGINEERING COMPLETE!")
print("=" * 70)
print(f"\nNext step: Run script 3_model_training.py")