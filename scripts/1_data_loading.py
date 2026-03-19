"""
SENTINEL-NODE AI - Script 1: Data Loading
==========================================
Loads PaySim financial transaction dataset from Kaggle.
Samples 100,000 transactions for faster processing.

Author: Team DataPhantom
"""

import pandas as pd
import numpy as np
import kagglehub
from kagglehub import KaggleDatasetAdapter
import os
from pathlib import Path

print("=" * 70)
print("SENTINEL-NODE AI - Data Loading")
print("=" * 70)

# Create directories
DATA_DIR = Path("../data")
DATA_DIR.mkdir(exist_ok=True)

print("\n[1/3] Downloading PaySim dataset from Kaggle...")
print("      (This may take a few minutes on first run)")

try:
    # Load dataset from Kaggle
    df = kagglehub.load_dataset(
        KaggleDatasetAdapter.PANDAS,
        "ealaxi/paysim1",
        "",  # Load all files
    )
    
    print(f"✓ Dataset loaded successfully!")
    print(f"  Total transactions: {len(df):,}")
    print(f"  Columns: {list(df.columns)}")
    
except Exception as e:
    print(f"✗ Error loading from Kaggle: {e}")
    print("\nTrying alternative: Loading from local CSV if available...")
    
    # Fallback: Check if already downloaded
    csv_files = list(Path("~/.cache/kagglehub/datasets/").expanduser().rglob("*.csv"))
    if csv_files:
        df = pd.read_csv(csv_files[0])
        print(f"✓ Loaded from cache: {csv_files[0]}")
    else:
        raise Exception("Could not load dataset. Please download manually.")

print("\n[2/3] Sampling transactions for processing...")

# Get fraud and legitimate transactions separately
fraud_df = df[df['isFraud'] == 1]
legit_df = df[df['isFraud'] == 0]

print(f"  Fraud transactions: {len(fraud_df):,} ({len(fraud_df)/len(df)*100:.2f}%)")
print(f"  Legitimate transactions: {len(legit_df):,}")

# Sample: Keep ALL fraud (since it's rare) + random legitimate
n_fraud = len(fraud_df)
n_legit = min(100000 - n_fraud, len(legit_df))  # Target ~100K total

sampled_legit = legit_df.sample(n=n_legit, random_state=42)
sampled_df = pd.concat([fraud_df, sampled_legit], ignore_index=True)

# Shuffle
sampled_df = sampled_df.sample(frac=1, random_state=42).reset_index(drop=True)

print(f"\n  Sampled dataset size: {len(sampled_df):,} transactions")
print(f"  Fraud in sample: {sampled_df['isFraud'].sum():,} ({sampled_df['isFraud'].sum()/len(sampled_df)*100:.2f}%)")

print("\n[3/3] Saving sampled dataset...")

# Save to CSV
output_path = DATA_DIR / "paysim_transactions.csv"
sampled_df.to_csv(output_path, index=False)

print(f"✓ Saved to: {output_path}")

# Display sample
print("\n" + "=" * 70)
print("Sample Transactions:")
print("=" * 70)
print(sampled_df.head(10))

print("\n" + "=" * 70)
print("Dataset Statistics:")
print("=" * 70)
print(sampled_df.describe())

print("\n" + "=" * 70)
print("Transaction Types:")
print("=" * 70)
print(sampled_df['type'].value_counts())

print("\n" + "=" * 70)
print("✓ DATA LOADING COMPLETE!")
print("=" * 70)
print(f"\nNext step: Run script 2_feature_engineering.py")
