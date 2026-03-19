"""
SENTINEL-NODE AI - Script 4: Fraud Risk Scoring
================================================
Combines ML predictions with graph analytics to generate final fraud scores.
Uses SHAP for explainability on high-risk transactions.

Author: Team DataPhantom
"""

import pandas as pd
import numpy as np
import networkx as nx
from pathlib import Path
import pickle
import warnings
warnings.filterwarnings('ignore')

import shap
from tqdm import tqdm

print("=" * 70)
print("SENTINEL-NODE AI - Fraud Risk Scoring")
print("=" * 70)

# Paths
DATA_DIR = Path("../data")
MODEL_DIR = Path("../models")
OUTPUT_DIR = Path("../output")

INPUT_FILE = OUTPUT_DIR / "ml_predictions.csv"
FEATURES_FILE = DATA_DIR / "engineered_features.csv"

print("\n[1/5] Loading predictions and features...")
predictions_df = pd.read_csv(INPUT_FILE)
features_df = pd.read_csv(FEATURES_FILE)

print(f"✓ Loaded {len(predictions_df):,} transactions")

print("\n[2/5] Building transaction network graph...")
print("  (Using subset of 50,000 transactions for graph analysis)")

# Sample transactions for graph (full graph too large)
graph_sample = predictions_df.sample(n=min(50000, len(predictions_df)), random_state=42)

# Build directed graph
G = nx.DiGraph()

print("  → Adding nodes and edges...")
for _, row in tqdm(graph_sample.iterrows(), total=len(graph_sample), desc="  Building graph"):
    G.add_edge(
        row['nameOrig'],
        row['nameDest'],
        weight=row['amount'],
        fraud=row['isFraud']
    )

print(f"✓ Graph built: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges")

print("\n[3/5] Calculating graph metrics (FAST MODE)...")

# 1. PageRank
print("  → Calculating PageRank...")
pagerank = nx.pagerank(G, weight='weight')

# 2. Degree Centrality (Instant replacement for Betweenness)
print("  → Calculating Degree Centrality...")
centrality = nx.degree_centrality(G)

# 3. Community Detection
print("  → Detecting communities...")
G_undirected = G.to_undirected()
from networkx.algorithms import community
communities = community.louvain_communities(G_undirected)
node_to_community = {node: i for i, comm in enumerate(communities) for node in comm}

# Map back to main dataframe
predictions_df['pagerank_orig'] = predictions_df['nameOrig'].map(pagerank).fillna(0)
predictions_df['centrality_orig'] = predictions_df['nameOrig'].map(centrality).fillna(0)
predictions_df['community_id'] = predictions_df['nameOrig'].map(node_to_community).fillna(-1)

# BUG FIX: community_fraud_rate was never computed but was used in calculate_final_score.
# Calculate the fraud rate for each detected community and map it back.
print("  → Calculating community fraud rates...")
community_fraud_rates = {}
for comm_id, nodes in enumerate(communities):
    comm_mask = predictions_df['nameOrig'].isin(nodes)
    if comm_mask.sum() > 0:
        community_fraud_rates[comm_id] = predictions_df.loc[comm_mask, 'isFraud'].mean()
    else:
        community_fraud_rates[comm_id] = 0.0

predictions_df['community_fraud_rate'] = predictions_df['community_id'].map(community_fraud_rates).fillna(0)

print("✓ Graph metrics calculated")


print("\n[4/5] Calculating final fraud risk scores...")

# Weighted combination of signals
def calculate_final_score(row):
    # ML predictions weighted average (85% weight)
    ml_score = (
        0.30 * row['rf_fraud_prob'] +
        0.35 * row['xgb_fraud_prob'] +
        0.20 * row['ae_anomaly_score']
    )
    
    # Graph-based risk (15% weight)
    graph_score = (
        0.40 * row['community_fraud_rate'] +
        0.30 * min(row['pagerank_orig'] * 1000, 1.0) +
        0.30 * min(row['centrality_orig'] * 100, 1.0)
    )
    
    # Final score
    final_score = 0.85 * ml_score + 0.15 * graph_score
    
    return final_score

predictions_df['final_fraud_score'] = predictions_df.apply(calculate_final_score, axis=1)

# Classify risk levels
def classify_risk(score):
    if score >= 0.75:
        return 'CRITICAL'
    elif score >= 0.55:
        return 'HIGH'
    elif score >= 0.4:
        return 'MEDIUM'
    else:
        return 'LOW'

predictions_df['risk_level'] = predictions_df['final_fraud_score'].apply(classify_risk)
predictions_df['should_block'] = predictions_df['final_fraud_score'] >= 0.8
predictions_df['should_review'] = predictions_df['final_fraud_score'] >= 0.6

print("✓ Risk scores calculated")

print("\n  Risk Distribution:")
print(predictions_df['risk_level'].value_counts())

# [5/5] Generating SHAP explanations for high-risk transactions...
print(f"\n[5/5] Generating SHAP explanations for high-risk transactions...")

high_risk_df = predictions_df[predictions_df['risk_level'].isin(['HIGH', 'CRITICAL'])]

if len(high_risk_df) > 0:
    # Sample for speed
    high_risk_df_sample = high_risk_df.sample(n=min(100, len(high_risk_df)), random_state=42)
    print(f"  → Explaining {len(high_risk_df_sample)} transactions...")
    
    # Define exact order used in Script 3
    feature_cols_training = [
        'step', 'amount', 'type_encoded', 'oldbalanceOrg', 'newbalanceOrig',
        'transactions_per_user', 'time_since_last_txn', 'transaction_velocity', 'avg_transaction_amount',
        'balance_change_ratio', 'amount_vs_avg_ratio', 'balance_error_flag',
        'receiver_count', 'sender_count', 'fraud_neighbor_ratio'
    ]

    # Merge logic with explicit overlap handling
    high_risk_with_features = high_risk_df_sample.merge(
        features_df,
        on=['nameOrig', 'nameDest', 'step', 'amount'],
        how='left',
        suffixes=('', '_feat')
    )

    # FIX: If 'type' was renamed to 'type_x' or 'type_feat', bring it back
    if 'type' not in high_risk_with_features.columns:
        if 'type_x' in high_risk_with_features.columns:
            high_risk_with_features.rename(columns={'type_x': 'type'}, inplace=True)
        elif 'type_feat' in high_risk_with_features.columns:
            high_risk_with_features.rename(columns={'type_feat': 'type'}, inplace=True)

    # Re-encode using the saved LabelEncoder
    with open(MODEL_DIR / "label_encoder.pkl", "rb") as f:
        le = pickle.load(f)
    
    high_risk_with_features['type_encoded'] = le.transform(high_risk_with_features['type'])
    
    # Final data prep for SHAP
    X_shap = high_risk_with_features[feature_cols_training].fillna(0)
    
    with open(MODEL_DIR / "random_forest.pkl", "rb") as f:
        rf_model = pickle.load(f)
        
    explainer = shap.TreeExplainer(rf_model)
    shap_values = explainer.shap_values(X_shap)

    # BUG FIX 1: sample_size was undefined — derive it from the sample
    sample_size = len(high_risk_df_sample)

    # BUG FIX 2: numeric_features was undefined — use the training feature list
    numeric_features = feature_cols_training

    # BUG FIX 3: X_high_risk was undefined — use the numpy array from X_shap
    X_high_risk = X_shap.values

    # Get top 3 features for each transaction
    explanations = []
    for i in range(sample_size):
        # BUG FIX 4: shap_values[i] is wrong for binary RandomForest.
        # TreeExplainer returns a list of 2 arrays (one per class).
        # shap_values[1] is the fraud class; index [i] gets the i-th sample.
        shap_vals = shap_values[1][i]
        
        # Get top 3 features by absolute SHAP value
        top_indices = np.argsort(np.abs(shap_vals))[-3:][::-1]
        
        explanation_parts = []
        for idx in top_indices:
            feature_name = numeric_features[idx]
            feature_value = X_high_risk[i, idx]
            shap_val = shap_vals[idx]
            
            # Create human-readable explanation
            if feature_name == 'transaction_velocity':
                exp = f"High transaction velocity ({feature_value:.2f} txn/hr)"
            elif feature_name == 'amount_vs_avg_ratio':
                exp = f"Amount is {feature_value:.1f}x user average"
            elif feature_name == 'fraud_neighbor_ratio':
                exp = f"{feature_value*100:.1f}% fraudulent neighbors"
            elif feature_name == 'community_fraud_rate':
                exp = f"Community has {feature_value*100:.1f}% fraud rate"
            else:
                exp = f"{feature_name}: {feature_value:.2f}"
            
            explanation_parts.append(exp)
        
        explanations.append(" | ".join(explanation_parts))
    
    # BUG FIX 5: The original code overwrote high_risk_df_sample here with a new
    # .iloc[:sample_size] copy, losing the merged feature data needed for the merge below.
    # Just assign explanations directly to the already-correct high_risk_df_sample.
    high_risk_df_sample = high_risk_df_sample.copy()
    high_risk_df_sample['explanation'] = explanations
    
    # Merge explanations back to main dataframe
    predictions_df = predictions_df.merge(
        high_risk_df_sample[['nameOrig', 'nameDest', 'step', 'explanation']],
        on=['nameOrig', 'nameDest', 'step'],
        how='left'
    )
    
    print("✓ SHAP explanations generated")
else:
    print("  No high-risk transactions found")
    predictions_df['explanation'] = ""

# Save final results
output_path = OUTPUT_DIR / "final_fraud_scores.csv"
predictions_df.to_csv(output_path, index=False)

print(f"\n✓ Final scores saved to: {output_path}")

print("\n" + "=" * 70)
print("Fraud Detection Summary:")
print("=" * 70)
print(f"Total transactions analyzed: {len(predictions_df):,}")
print(f"CRITICAL risk: {(predictions_df['risk_level'] == 'CRITICAL').sum():,}")
print(f"HIGH risk: {(predictions_df['risk_level'] == 'HIGH').sum():,}")
print(f"MEDIUM risk: {(predictions_df['risk_level'] == 'MEDIUM').sum():,}")
print(f"LOW risk: {(predictions_df['risk_level'] == 'LOW').sum():,}")
print(f"\nTransactions to block: {predictions_df['should_block'].sum():,}")
print(f"Transactions to review: {predictions_df['should_review'].sum():,}")

# Show sample high-risk transactions
if len(predictions_df[predictions_df['risk_level'].isin(['HIGH', 'CRITICAL'])]) > 0:
    print("\n" + "=" * 70)
    print("Sample High-Risk Transactions:")
    print("=" * 70)
    high_risk_sample = predictions_df[predictions_df['risk_level'].isin(['HIGH', 'CRITICAL'])].head(5)
    print(high_risk_sample[['amount', 'risk_level', 'final_fraud_score', 'explanation']])

print("\n" + "=" * 70)
print("✓ FRAUD SCORING COMPLETE!")
print("=" * 70)
print(f"\nNext step: Run script 5_streamlit_dashboard.py")
print("           Command: streamlit run scripts/5_streamlit_dashboard.py")