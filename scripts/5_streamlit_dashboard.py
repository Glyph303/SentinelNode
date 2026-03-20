"""
SENTINEL-NODE AI - Script 5: Fraud Monitoring Dashboard
========================================================
Author: Team DataPhantom
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import networkx as nx
from pathlib import Path
import pickle

st.set_page_config(
    page_title="Sentinel-Node AI",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Theme constants (plain values — no f-string in CSS block) ─────────────────
BG        = "#080D18"
SURFACE   = "#0F1729"
SURFACE2  = "#162035"
BORDER    = "#1E2D4A"
TEXT      = "#CBD5E1"
MUTED     = "#4A5F7A"
ACCENT    = "#F59E0B"
CRITICAL  = "#EF4444"
HIGH      = "#F97316"
MEDIUM    = "#EAB308"
LOW       = "#22C55E"
BLUE      = "#3B82F6"

RISK_HEX  = {"CRITICAL": CRITICAL, "HIGH": HIGH, "MEDIUM": MEDIUM, "LOW": LOW}

# ── CSS injected as a plain string — no f-string, no escaping issues ──────────
# Split into two separate st.markdown calls: fonts first, then styles.

st.markdown(
    '<link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600'
    '&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">',
    unsafe_allow_html=True
)

# CSS uses hardcoded hex values — no curly-brace escaping needed
_CSS = (
    "<style>"
    "html,body,[class*='css']{font-family:'DM Sans',sans-serif!important;"
    "background-color:" + BG + "!important;color:" + TEXT + "!important}"
    "#MainMenu,footer,header{visibility:hidden}"
    ".block-container{padding-top:1.4rem!important;padding-bottom:2rem!important}"

    "section[data-testid='stSidebar']{"
    "background-color:" + SURFACE + "!important;"
    "border-right:1px solid " + BORDER + "!important}"
    "section[data-testid='stSidebar'] *{color:" + TEXT + "!important}"

    "[data-testid='metric-container']{"
    "background-color:" + SURFACE + "!important;"
    "border:1px solid " + BORDER + "!important;"
    "border-radius:4px!important;padding:14px 16px!important}"
    "[data-testid='metric-container'] label{"
    "font-size:0.7rem!important;letter-spacing:.08em!important;"
    "text-transform:uppercase!important;color:" + MUTED + "!important;"
    "font-family:'DM Sans',sans-serif!important}"
    "[data-testid='stMetricValue']{"
    "font-family:'JetBrains Mono',monospace!important;"
    "font-size:1.6rem!important;color:" + TEXT + "!important;font-weight:500!important}"
    "[data-testid='stMetricDelta']{font-size:.72rem!important}"

    "[data-testid='stDataFrame'] iframe{"
    "border:1px solid " + BORDER + "!important;border-radius:4px!important}"

    "hr{border-color:" + BORDER + "!important;margin:1.2rem 0!important}"

    ".stButton>button{background:transparent!important;"
    "border:1px solid " + BORDER + "!important;color:" + TEXT + "!important;"
    "border-radius:3px!important;font-family:'DM Sans',sans-serif!important;"
    "font-size:.82rem!important;transition:border-color .2s,color .2s!important}"
    ".stButton>button:hover{border-color:" + ACCENT + "!important;color:" + ACCENT + "!important}"

    "[data-baseweb='select'] *,[data-baseweb='multi-select'] *{"
    "background-color:" + SURFACE2 + "!important;color:" + TEXT + "!important;"
    "border-color:" + BORDER + "!important}"

    ".stAlert{background-color:" + SURFACE2 + "!important;"
    "border-color:" + BORDER + "!important;color:" + TEXT + "!important}"

    "input[type='number']{background-color:" + SURFACE2 + "!important;"
    "color:" + TEXT + "!important;border-color:" + BORDER + "!important}"

    ".sn-label{font-size:.68rem;letter-spacing:.12em;text-transform:uppercase;"
    "color:" + MUTED + ";font-family:'JetBrains Mono',monospace;"
    "margin-bottom:.5rem;padding-bottom:5px;border-bottom:1px solid " + BORDER + "}"

    ".stat-block{background:" + SURFACE + ";border:1px solid " + BORDER + ";"
    "border-top:2px solid " + ACCENT + ";padding:18px 20px;border-radius:3px}"
    ".stat-block .lbl{font-size:.68rem;letter-spacing:.1em;text-transform:uppercase;"
    "color:" + MUTED + ";margin-bottom:6px}"
    ".stat-block .val{font-family:'JetBrains Mono',monospace;font-size:2rem;"
    "font-weight:500;color:" + ACCENT + ";line-height:1}"
    ".stat-block .sub{font-size:.72rem;color:" + MUTED + ";margin-top:4px}"
    "</style>"
)
st.markdown(_CSS, unsafe_allow_html=True)


# ── Helper: section label ─────────────────────────────────────────────────────
def slabel(text):
    st.markdown(f'<div class="sn-label">{text}</div>', unsafe_allow_html=True)


def stat_block(col, label, value, sub="", color=None):
    c = color or ACCENT
    col.markdown(
        f'<div class="stat-block">'
        f'<div class="lbl">{label}</div>'
        f'<div class="val" style="color:{c}">{value}</div>'
        f'<div class="sub">{sub}</div>'
        f'</div>',
        unsafe_allow_html=True
    )


# ── Plotly base layout ────────────────────────────────────────────────────────
def plotly_layout(**kw):
    base = dict(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="JetBrains Mono, monospace", color=TEXT, size=11),
        xaxis=dict(gridcolor=BORDER, linecolor=BORDER, tickfont=dict(color=MUTED)),
        yaxis=dict(gridcolor=BORDER, linecolor=BORDER, tickfont=dict(color=MUTED)),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=TEXT)),
        margin=dict(l=10, r=10, t=36, b=10),
    )
    base.update(kw)
    return base


# ── Paths ─────────────────────────────────────────────────────────────────────
OUTPUT_DIR = Path("../output")
DATA_DIR   = Path("../data")
MODEL_DIR  = Path("../models")


@st.cache_data
def load_data():
    sp = OUTPUT_DIR / "final_fraud_scores.csv"
    fp = DATA_DIR   / "engineered_features.csv"
    if not sp.exists():
        st.error("Data not found. Run scripts 1-4 first.")
        st.stop()

    scores_df   = pd.read_csv(sp)
    features_df = pd.read_csv(fp)
    keys        = ['nameOrig', 'nameDest', 'step']
    overlap     = [c for c in features_df.columns
                   if c in scores_df.columns and c not in keys]
    df = scores_df.merge(features_df.drop(columns=overlap), on=keys, how='left')

    def build_expl(row):
        parts = []
        ml = row['rf_fraud_prob']*0.30 + row['xgb_fraud_prob']*0.35 + row['ae_anomaly_score']*0.20
        if ml >= 0.7:
            parts.append(f"ML ensemble {ml:.2f}")
        if row.get('transaction_velocity', 0) > 2:
            parts.append(f"velocity {row['transaction_velocity']:.1f}/hr")
        if row.get('amount_vs_avg_ratio', 0) > 3:
            parts.append(f"amount {row['amount_vs_avg_ratio']:.1f}x avg")
        if row.get('fraud_neighbor_ratio', 0) > 0.3:
            parts.append(f"{row['fraud_neighbor_ratio']*100:.0f}% flagged nbrs")
        if row.get('community_fraud_rate', 0) > 0.2:
            parts.append(f"community {row['community_fraud_rate']*100:.0f}%")
        return " · ".join(parts) if parts else "No significant anomalies"

    mask = df['explanation'].isna() | df['explanation'].astype(str).str.strip().isin(['','nan'])
    if mask.any():
        df.loc[mask, 'explanation'] = df[mask].apply(build_expl, axis=1)
    return df


df = load_data()

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.markdown(
    f'<div style="padding:4px 0 20px 0">'
    f'<div style="font-family:JetBrains Mono,monospace;font-size:1.05rem;'
    f'font-weight:500;color:{TEXT};letter-spacing:.05em">'
    f'SENTINEL<span style="color:{ACCENT}">-NODE</span></div>'
    f'<div style="font-size:.68rem;color:{MUTED};letter-spacing:.1em;'
    f'text-transform:uppercase;margin-top:2px">Fraud Intelligence Platform</div>'
    f'</div>',
    unsafe_allow_html=True
)

page = st.sidebar.radio(
    "", ["Overview", "Transaction Explorer", "Fraud Insights", "Network Analysis"],
    label_visibility="collapsed"
)
st.sidebar.markdown("<br>", unsafe_allow_html=True)
st.sidebar.markdown(
    f'<div style="font-size:.7rem;color:{MUTED};line-height:1.8">'
    f'Team DataPhantom<br>SRM University<br>'
    f'<span style="color:{ACCENT}">XGBoost · NetworkX · SHAP</span></div>',
    unsafe_allow_html=True
)

# ── Page header ───────────────────────────────────────────────────────────────
titles = {"Overview": "System Overview", "Transaction Explorer": "Transaction Explorer",
          "Fraud Insights": "Fraud Insights", "Network Analysis": "Network Analysis"}
st.markdown(
    f'<div style="display:flex;align-items:baseline;gap:14px;margin-bottom:1.4rem">'
    f'<span style="font-family:DM Sans,sans-serif;font-size:1.5rem;'
    f'font-weight:600;color:{TEXT}">{titles[page]}</span>'
    f'<span style="font-family:JetBrains Mono,monospace;font-size:.7rem;color:{MUTED}">'
    f'{len(df):,} transactions loaded</span></div>',
    unsafe_allow_html=True
)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════
if page == "Overview":
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Transactions", f"{len(df):,}")
    c2.metric("Confirmed Fraud", f"{int(df['isFraud'].sum()):,}",
              f"{df['isFraud'].mean()*100:.2f}% prevalence", delta_color="inverse")
    c3.metric("Critical Alerts", f"{int((df['risk_level']=='CRITICAL').sum()):,}",
              delta_color="inverse")
    c4.metric("Avg Risk Score", f"{df['final_fraud_score'].mean():.4f}")

    st.markdown("<br>", unsafe_allow_html=True)
    cl, cr = st.columns(2)

    with cl:
        slabel("Risk distribution")
        rc = df['risk_level'].value_counts()
        fig = go.Figure(go.Pie(
            labels=rc.index, values=rc.values, hole=0.55,
            marker=dict(colors=[RISK_HEX.get(l, '#888') for l in rc.index],
                        line=dict(color=BG, width=3)),
            textinfo='label+percent',
            textfont=dict(family="JetBrains Mono, monospace", size=11, color=TEXT),
        ))
        fig.update_layout(**plotly_layout(height=320, showlegend=False,
            annotations=[dict(text=f"<b>{len(df)//1000}K</b><br>txns",
                              font=dict(family="JetBrains Mono", size=13, color=TEXT),
                              showarrow=False)]))
        st.plotly_chart(fig, use_container_width=True)

    with cr:
        slabel("Fraud score distribution")
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=df['final_fraud_score'], nbinsx=60,
                                   name='All', marker_color=BLUE, opacity=0.5))
        fig.add_trace(go.Histogram(x=df[df['isFraud']==1]['final_fraud_score'],
                                   nbinsx=60, name='Confirmed fraud',
                                   marker_color=CRITICAL, opacity=0.8))
        fig.update_layout(**plotly_layout(height=320, barmode='overlay',
                                          xaxis_title="Score", yaxis_title="Count"))
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    slabel("Model performance")
    mc1, mc2, mc3 = st.columns(3)
    stat_block(mc1, "Random Forest",  "99.82%", "ROC-AUC on held-out test set")
    stat_block(mc2, "XGBoost",        "99.96%", "ROC-AUC · best single model")
    stat_block(mc3, "Autoencoder",    "93.15%", "Accuracy · unsupervised anomaly")

    st.markdown("---")
    slabel("Highest risk transactions")
    hr = (df[df['risk_level'].isin(['CRITICAL','HIGH'])]
          .sort_values('final_fraud_score', ascending=False).head(10))
    if len(hr) > 0:
        d = hr[['nameOrig','nameDest','amount','type',
                'final_fraud_score','risk_level','explanation']].copy()
        d['amount']            = d['amount'].map(lambda x: f"${x:,.2f}")
        d['final_fraud_score'] = d['final_fraud_score'].map(lambda x: f"{x:.4f}")
        st.dataframe(d, use_container_width=True, height=360, hide_index=True)
    else:
        st.success("No high-risk transactions in current dataset.")

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — TRANSACTION EXPLORER
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "Transaction Explorer":
    slabel("Filters")
    f1, f2, f3, f4 = st.columns(4)
    with f1: risk_filter = st.multiselect("Risk level",
                ['CRITICAL','HIGH','MEDIUM','LOW'], default=['CRITICAL','HIGH'])
    with f2: type_filter = st.multiselect("Type",
                sorted(df['type'].unique()), default=sorted(df['type'].unique()))
    with f3: min_amount  = st.number_input("Min amount", value=0.0, step=100.0)
    with f4: max_amount  = st.number_input("Max amount",
                value=float(df['amount'].max()), step=100.0)

    fdf = df[df['risk_level'].isin(risk_filter) & df['type'].isin(type_filter) &
             (df['amount'] >= min_amount) & (df['amount'] <= max_amount)].copy()

    st.markdown(
        f'<div style="font-family:JetBrains Mono,monospace;font-size:.78rem;'
        f'color:{MUTED};margin:10px 0 6px">{len(fdf):,} transactions match</div>',
        unsafe_allow_html=True
    )

    disp = fdf[['step','type','amount','nameOrig','nameDest','final_fraud_score',
                'risk_level','rf_fraud_prob','xgb_fraud_prob','ae_anomaly_score',
                'isFraud']].copy()
    disp['amount'] = disp['amount'].map(lambda x: f"${x:,.2f}")
    for c in ['final_fraud_score','rf_fraud_prob','xgb_fraud_prob','ae_anomaly_score']:
        disp[c] = disp[c].map(lambda x: f"{x:.4f}")
    st.dataframe(disp, use_container_width=True, height=480, hide_index=True)

    st.markdown("---")
    slabel("Transaction detail")

    if len(fdf) > 0:
        idx = st.selectbox("Select transaction", fdf.index,
            format_func=lambda x: (
                f"{fdf.loc[x,'nameOrig']}  →  {fdf.loc[x,'nameDest']}"
                f"   ${fdf.loc[x,'amount']:,.0f}   [{fdf.loc[x,'risk_level']}]"
            ))
        t = fdf.loc[idx]
        d1, d2 = st.columns(2)

        with d1:
            slabel("Transaction")
            st.markdown(
                f'<div style="font-family:JetBrains Mono,monospace;'
                f'font-size:.82rem;line-height:2;color:{TEXT}">'
                f'<span style="color:{MUTED}">TYPE&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;</span>{t["type"]}<br>'
                f'<span style="color:{MUTED}">AMOUNT&nbsp;&nbsp;</span>${t["amount"]:,.2f}<br>'
                f'<span style="color:{MUTED}">SENDER&nbsp;&nbsp;</span>{t["nameOrig"]}<br>'
                f'<span style="color:{MUTED}">RECEIVER</span> {t["nameDest"]}<br>'
                f'<span style="color:{MUTED}">STEP&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;</span>{int(t["step"])}<br>'
                f'<span style="color:{MUTED}">ACTUAL&nbsp;&nbsp;</span>'
                f'<span style="color:{"#EF4444" if t["isFraud"]==1 else "#22C55E"}">'
                f'{"FRAUD" if t["isFraud"]==1 else "LEGITIMATE"}</span></div>',
                unsafe_allow_html=True
            )

        with d2:
            slabel("Risk assessment")
            rc = RISK_HEX.get(t['risk_level'], '#888')
            st.markdown(
                f'<div style="font-family:JetBrains Mono,monospace;'
                f'font-size:.82rem;line-height:2;color:{TEXT}">'
                f'<span style="color:{MUTED}">SCORE&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;</span>'
                f'<span style="color:{rc};font-weight:500">{t["final_fraud_score"]:.4f}</span><br>'
                f'<span style="color:{MUTED}">LEVEL&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;</span>'
                f'<span style="color:{rc};font-weight:500">{t["risk_level"]}</span><br>'
                f'<span style="color:{MUTED}">RF PROB&nbsp;&nbsp;</span>{t["rf_fraud_prob"]:.4f}<br>'
                f'<span style="color:{MUTED}">XGB PROB&nbsp;</span>{t["xgb_fraud_prob"]:.4f}<br>'
                f'<span style="color:{MUTED}">AE SCORE&nbsp;</span>{t["ae_anomaly_score"]:.4f}</div>',
                unsafe_allow_html=True
            )

        expl = str(t.get('explanation',''))
        if expl and expl not in ('nan', ''):
            st.markdown("<br>", unsafe_allow_html=True)
            slabel("Why flagged")
            st.markdown(
                f'<div style="border-left:3px solid {RISK_HEX.get(t["risk_level"],"#888")};'
                f'padding:10px 16px;background:{SURFACE};font-size:.83rem;'
                f'color:{TEXT};border-radius:0 3px 3px 0">{expl}</div>',
                unsafe_allow_html=True
            )

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — FRAUD INSIGHTS
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "Fraud Insights":
    slabel("Feature importance — XGBoost model")
    xp = MODEL_DIR / "xgboost.pkl"
    if xp.exists():
        with open(xp, 'rb') as f:
            xm = pickle.load(f)
        feat_names = ['step','amount','type_encoded','oldbalanceOrg','newbalanceOrig',
                      'transactions_per_user','time_since_last_txn','transaction_velocity',
                      'avg_transaction_amount','balance_change_ratio','amount_vs_avg_ratio',
                      'receiver_count','sender_count','fraud_neighbor_ratio']
        fi = pd.Series(xm.feature_importances_, index=feat_names).sort_values()
        colors = [ACCENT if v >= fi.quantile(0.75) else BLUE for v in fi.values]
        fig = go.Figure(go.Bar(x=fi.values, y=fi.index, orientation='h',
                               marker=dict(color=colors, line=dict(width=0))))
        fig.update_layout(**plotly_layout(height=420, xaxis_title="Importance"))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("XGBoost model not found in ../models/")

    st.markdown("---")
    cc, cr = st.columns(2)

    with cc:
        slabel("Confusion matrix · threshold 0.50")
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(df['isFraud'], (df['final_fraud_score'] >= 0.5).astype(int))
        fig = go.Figure(go.Heatmap(
            z=cm,
            x=['Pred Legit','Pred Fraud'], y=['Actual Legit','Actual Fraud'],
            colorscale=[[0, SURFACE], [1, ACCENT]],
            text=cm, texttemplate='%{text:,}',
            textfont=dict(family="JetBrains Mono", size=18, color=TEXT),
            showscale=False,
        ))
        fig.update_layout(**plotly_layout(height=320))
        st.plotly_chart(fig, use_container_width=True)

    with cr:
        slabel("ROC curve")
        from sklearn.metrics import roc_curve, auc
        fpr, tpr, _ = roc_curve(df['isFraud'], df['final_fraud_score'])
        roc_auc = auc(fpr, tpr)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines',
                                 name=f'AUC = {roc_auc:.4f}',
                                 line=dict(color=ACCENT, width=2)))
        fig.add_trace(go.Scatter(x=[0,1], y=[0,1], mode='lines', name='Random',
                                 line=dict(color=MUTED, width=1, dash='dot')))
        fig.update_layout(**plotly_layout(height=320,
                                          xaxis_title="FPR", yaxis_title="TPR"))
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    ct, cs = st.columns(2)

    with ct:
        slabel("Fraud rate by transaction type")
        ft = df.groupby('type').agg(fraud=('isFraud','sum'),
                                     total=('isFraud','count')).reset_index()
        ft['rate'] = ft['fraud'] / ft['total'] * 100
        fig = go.Figure(go.Bar(
            x=ft['type'], y=ft['rate'],
            marker=dict(color=CRITICAL, line=dict(color=BG, width=1)),
            text=ft['rate'].map(lambda x: f'{x:.1f}%'), textposition='outside',
            textfont=dict(family="JetBrains Mono", size=11, color=TEXT),
        ))
        fig.update_layout(**plotly_layout(height=320,
                                          xaxis_title="Type", yaxis_title="Fraud rate (%)"))
        st.plotly_chart(fig, use_container_width=True)

    with cs:
        slabel("Score vs amount · 3K sample")
        s = df.sample(min(3000, len(df)), random_state=42)
        fig = go.Figure(go.Scatter(
            x=s['amount'], y=s['final_fraud_score'], mode='markers',
            marker=dict(
                color=s['final_fraud_score'],
                colorscale=[[0, LOW],[0.4, MEDIUM],[0.7, HIGH],[1, CRITICAL]],
                size=4, opacity=0.6,
                colorbar=dict(title="Score",
                              tickfont=dict(family="JetBrains Mono", color=TEXT))
            ),
            hovertemplate="$%{x:,.0f} · score %{y:.3f}<extra></extra>"
        ))
        fig.update_layout(**plotly_layout(height=320,
                                          xaxis_title="Amount ($)", yaxis_title="Score"))
        st.plotly_chart(fig, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — NETWORK ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "Network Analysis":
    n1, n2, n3, n4 = st.columns(4)
    n1.metric("Unique Senders",   f"{df['nameOrig'].nunique():,}")
    n2.metric("Unique Receivers", f"{df['nameDest'].nunique():,}")
    avg_rc = df['receiver_count'].mean() if 'receiver_count' in df.columns else 0
    n3.metric("Avg Receivers / Sender", f"{avg_rc:.1f}")
    n4.metric("Suspicious Community Txns",
              f"{int((df['community_fraud_rate'] > 0.3).sum()):,}")

    st.markdown("---")
    slabel("High-risk transaction network · top 150 by score")

    hrs = (df[df['risk_level'].isin(['CRITICAL','HIGH'])]
           .sort_values('final_fraud_score', ascending=False).head(150))

    if len(hrs) > 0:
        G = nx.DiGraph()
        for _, row in hrs.iterrows():
            G.add_edge(row['nameOrig'], row['nameDest'],
                       weight=row['amount'], score=row['final_fraud_score'])
        pos = nx.spring_layout(G, k=0.6, iterations=50, seed=42)
        ex, ey = [], []
        for u, v in G.edges():
            x0, y0 = pos[u]; x1, y1 = pos[v]
            ex += [x0,x1,None]; ey += [y0,y1,None]
        edge_tr = go.Scatter(x=ex, y=ey, mode='lines',
                             line=dict(width=0.5, color=BORDER), hoverinfo='none')
        nx_l, ny_l, nt_l, nc_l = [], [], [], []
        for node in G.nodes():
            x, y = pos[node]; nx_l.append(x); ny_l.append(y)
            txns = hrs[(hrs['nameOrig']==node)|(hrs['nameDest']==node)]
            sc   = txns['final_fraud_score'].mean()
            nt_l.append(f"{node}<br>Avg: {sc:.3f} · Txns: {len(txns)}")
            nc_l.append(sc)
        node_tr = go.Scatter(x=nx_l, y=ny_l, mode='markers',
            hoverinfo='text', text=nt_l,
            marker=dict(color=nc_l, size=9,
                colorscale=[[0,LOW],[0.5,HIGH],[1,CRITICAL]], showscale=True,
                colorbar=dict(title="Score",
                              tickfont=dict(family="JetBrains Mono", color=TEXT),
                              bgcolor=SURFACE, bordercolor=BORDER),
                line=dict(width=1.5, color=BG)))
        fig = go.Figure(data=[edge_tr, node_tr],
            layout=go.Layout(height=560, showlegend=False, hovermode='closest',
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(b=0,l=0,r=0,t=0),
                font=dict(family="JetBrains Mono, monospace", color=TEXT),
                xaxis=dict(showgrid=False,zeroline=False,showticklabels=False),
                yaxis=dict(showgrid=False,zeroline=False,showticklabels=False)))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No high-risk transactions available.")

    st.markdown("---")
    slabel("Top accounts by avg fraud score")
    ta1, ta2 = st.columns(2)

    # Build a static HTML table — avoids the st.dataframe iframe glitch
    # that occurs when dataframe components are inside columns on this page.
    def account_table_html(data, account_col):
        rows_agg = (data.groupby(account_col)
                    .agg(avg_score=('final_fraud_score','mean'),
                         total=('amount','sum'),
                         fraud=('isFraud','sum'),
                         n=('isFraud','count'))
                    .reset_index()
                    .sort_values('avg_score', ascending=False)
                    .head(10))

        th_style = (
            f"font-family:JetBrains Mono,monospace;font-size:.65rem;"
            f"letter-spacing:.08em;text-transform:uppercase;"
            f"color:{MUTED};font-weight:400;padding:7px 10px;"
            f"border-bottom:1px solid {BORDER};text-align:left"
        )
        td_style = (
            f"font-family:JetBrains Mono,monospace;font-size:.75rem;"
            f"color:{TEXT};padding:7px 10px;border-bottom:1px solid {BORDER}"
        )
        td_score_style = (
            f"font-family:JetBrains Mono,monospace;font-size:.75rem;"
            f"color:{ACCENT};font-weight:500;padding:7px 10px;"
            f"border-bottom:1px solid {BORDER}"
        )

        html = (
            f'<table style="width:100%;border-collapse:collapse;'
            f'background:{SURFACE};border-radius:3px;overflow:hidden">'
            f'<thead><tr>'
            f'<th style="{th_style}">Account</th>'
            f'<th style="{th_style}">Avg Score</th>'
            f'<th style="{th_style}">Total ($)</th>'
            f'<th style="{th_style}">Fraud</th>'
            f'<th style="{th_style}">Txns</th>'
            f'</tr></thead><tbody>'
        )
        for _, row in rows_agg.iterrows():
            score = row['avg_score']
            score_color = (CRITICAL if score >= 0.75 else
                           HIGH     if score >= 0.55 else
                           MEDIUM   if score >= 0.40 else ACCENT)
            html += (
                f'<tr>'
                f'<td style="{td_style};color:{MUTED};font-size:.7rem">'
                f'{row[account_col]}</td>'
                f'<td style="{td_style};color:{score_color};font-weight:500">'
                f'{score:.4f}</td>'
                f'<td style="{td_style}">${row["total"]:,.0f}</td>'
                f'<td style="{td_style}">{int(row["fraud"])}</td>'
                f'<td style="{td_style}">{int(row["n"])}</td>'
                f'</tr>'
            )
        html += '</tbody></table>'
        return html

    with ta1:
        st.markdown(
            f'<div style="font-size:.74rem;color:{MUTED};margin-bottom:8px">Top senders</div>',
            unsafe_allow_html=True
        )
        st.markdown(account_table_html(df, 'nameOrig'), unsafe_allow_html=True)

    with ta2:
        st.markdown(
            f'<div style="font-size:.74rem;color:{MUTED};margin-bottom:8px">Top receivers</div>',
            unsafe_allow_html=True
        )
        st.markdown(account_table_html(df, 'nameDest'), unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown(
    f'<div style="margin-top:3rem;padding-top:1rem;border-top:1px solid {BORDER};'
    f'display:flex;justify-content:space-between;align-items:center">'
    f'<span style="font-family:JetBrains Mono,monospace;font-size:.65rem;color:{MUTED}">'
    f'SENTINEL-NODE AI · Team DataPhantom · SRM University</span>'
    f'<span style="font-family:JetBrains Mono,monospace;font-size:.65rem;color:{ACCENT}">'
    f'XGBoost · NetworkX · SHAP</span></div>',
    unsafe_allow_html=True
)