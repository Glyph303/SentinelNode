"""
SENTINEL-NODE AI - Script 6: Real-Time Transaction Simulator
=============================================================
STANDALONE — zero changes to scripts 1-5.
Run: streamlit run 6_realtime_demo.py
Author: Team DataPhantom
"""

import warnings
warnings.filterwarnings("ignore", message="Tried to instantiate class '__path__._path'")

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import pickle, time, random, string
from pathlib import Path
from datetime import datetime

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

st.set_page_config(
    page_title="Sentinel-Node AI · Live",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Theme (plain constants — matches script 5) ────────────────────────────────
BG       = "#080D18"
SURFACE  = "#0F1729"
SURFACE2 = "#162035"
BORDER   = "#1E2D4A"
TEXT     = "#CBD5E1"
MUTED    = "#4A5F7A"
ACCENT   = "#F59E0B"
CRITICAL = "#EF4444"
HIGH     = "#F97316"
MEDIUM   = "#EAB308"
LOW      = "#22C55E"
BLUE     = "#3B82F6"
RISK_HEX = {"CRITICAL": CRITICAL, "HIGH": HIGH, "MEDIUM": MEDIUM, "LOW": LOW}

# ── CSS — plain string concatenation, no f-string, no escaping issues ─────────
st.markdown(
    '<link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600'
    '&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">',
    unsafe_allow_html=True
)

_CSS = (
    "<style>"
    "html,body,[class*='css']{font-family:'DM Sans',sans-serif!important;"
    "background-color:" + BG + "!important;color:" + TEXT + "!important}"
    "#MainMenu,footer,header{visibility:hidden}"
    ".block-container{padding-top:1.2rem!important}"

    "section[data-testid='stSidebar']{"
    "background-color:" + SURFACE + "!important;"
    "border-right:1px solid " + BORDER + "!important}"
    "section[data-testid='stSidebar'] *{color:" + TEXT + "!important}"

    "[data-testid='metric-container']{"
    "background-color:" + SURFACE + "!important;"
    "border:1px solid " + BORDER + "!important;"
    "border-radius:4px!important;padding:12px 14px!important}"
    "[data-testid='metric-container'] label{"
    "font-size:.68rem!important;letter-spacing:.08em!important;"
    "text-transform:uppercase!important;color:" + MUTED + "!important}"
    "[data-testid='stMetricValue']{"
    "font-family:'JetBrains Mono',monospace!important;"
    "font-size:1.5rem!important;color:" + TEXT + "!important}"
    "[data-testid='stMetricDelta']{font-size:.7rem!important}"

    "hr{border-color:" + BORDER + "!important;margin:1rem 0!important}"

    ".stButton>button{background:transparent!important;"
    "border:1px solid " + BORDER + "!important;color:" + TEXT + "!important;"
    "border-radius:3px!important;font-family:'DM Sans',sans-serif!important;"
    "font-size:.82rem!important;transition:border-color .15s,color .15s!important}"
    ".stButton>button:hover{border-color:" + ACCENT + "!important;"
    "color:" + ACCENT + "!important}"

    ".stSlider *{color:" + TEXT + "!important}"

    ".stAlert{background-color:" + SURFACE2 + "!important;"
    "border-color:" + BORDER + "!important;color:" + TEXT + "!important}"

    "[data-testid='stDataFrame'] iframe{"
    "border:1px solid " + BORDER + "!important;border-radius:3px!important}"

    ".sn-label{font-size:.67rem;letter-spacing:.12em;text-transform:uppercase;"
    "color:" + MUTED + ";font-family:'JetBrains Mono',monospace;"
    "margin-bottom:.5rem;padding-bottom:5px;"
    "border-bottom:1px solid " + BORDER + "}"
    "</style>"
)
st.markdown(_CSS, unsafe_allow_html=True)


def slabel(text):
    st.markdown(f'<div class="sn-label">{text}</div>', unsafe_allow_html=True)


def plotly_layout(**kw):
    base = dict(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="JetBrains Mono, monospace", color=TEXT, size=11),
        xaxis=dict(gridcolor=BORDER, linecolor=BORDER, tickfont=dict(color=MUTED)),
        yaxis=dict(gridcolor=BORDER, linecolor=BORDER, tickfont=dict(color=MUTED)),
        margin=dict(l=10, r=10, t=24, b=10),
    )
    base.update(kw)
    return base


MODEL_DIR = Path("../models")

# ── Autoencoder (must match script 3) ────────────────────────────────────────
if TORCH_AVAILABLE:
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


@st.cache_resource
def load_models():
    required = ['scaler.pkl','random_forest.pkl','xgboost.pkl',
                'label_encoder.pkl','ae_threshold.pkl']
    missing  = [f for f in required if not (MODEL_DIR / f).exists()]
    if missing:
        return None, f"Missing model files: {missing}. Run scripts 1-4 first."
    m = {}
    for name, fname in [('scaler','scaler.pkl'),('rf','random_forest.pkl'),
                         ('xgb','xgboost.pkl'),('le','label_encoder.pkl'),
                         ('ae_thresh','ae_threshold.pkl')]:
        with open(MODEL_DIR / fname, 'rb') as f:
            m[name] = pickle.load(f)
    if TORCH_AVAILABLE and (MODEL_DIR / 'autoencoder.pth').exists():
        ae = Autoencoder(14)
        ae.load_state_dict(torch.load(MODEL_DIR/'autoencoder.pth', map_location='cpu'))
        ae.eval()
        m['ae'] = ae
    else:
        m['ae'] = None
    return m, None


# ── Transaction generation ────────────────────────────────────────────────────
TXN_TYPES    = ['PAYMENT','TRANSFER','CASH_OUT','DEBIT','CASH_IN']
TYPE_WEIGHTS = [0.35, 0.25, 0.20, 0.12, 0.08]

def _acct(p='C'):
    return p + ''.join(random.choices(string.digits, k=10))

def generate_transaction(step, force_suspicious=False):
    t = random.choices(TXN_TYPES, TYPE_WEIGHTS)[0]
    if force_suspicious:
        t     = random.choice(['TRANSFER','CASH_OUT'])
        amt   = round(random.uniform(50_000, 500_000), 2)
        ob    = round(amt * random.uniform(1.0, 1.3), 2)
        nb    = round(max(0, ob - amt * random.uniform(0.95, 1.05)), 2)
        tpu   = random.randint(30, 80)
        tsl   = random.uniform(0, 1)
        vel   = round(tpu / 24.0, 2)
        avga  = round(amt / random.uniform(8, 15), 2)
        bcr   = round((ob - nb) / max(amt, 1), 3)
        aar   = round(amt / max(avga, 1), 2)
        rc, sc = random.randint(20, 60), random.randint(1, 5)
        fnr   = round(random.uniform(0.5, 0.9), 3)
    else:
        amt   = round(min(random.lognormvariate(5, 1.8), 200_000), 2)
        ob    = round(amt * random.uniform(1.5, 8.0), 2)
        nb    = round(max(0, ob - amt), 2)
        tpu   = random.randint(1, 8)
        tsl   = random.uniform(2, 48)
        vel   = round(tpu / 24.0, 2)
        avga  = round(amt * random.uniform(0.7, 1.3), 2)
        bcr   = round((ob - nb) / max(amt, 1), 3)
        aar   = round(amt / max(avga, 1), 2)
        rc, sc = random.randint(1, 5), random.randint(1, 10)
        fnr   = round(random.uniform(0.0, 0.15), 3)

    return dict(
        timestamp=datetime.now().strftime('%H:%M:%S.%f')[:-3],
        step=step, type=t, amount=amt,
        nameOrig=_acct('C'), nameDest=_acct(random.choice(['C','M'])),
        oldbalanceOrg=ob, newbalanceOrig=nb,
        transactions_per_user=tpu, time_since_last_txn=tsl,
        transaction_velocity=vel, avg_transaction_amount=avga,
        balance_change_ratio=bcr, amount_vs_avg_ratio=aar,
        balance_error_flag=0, receiver_count=rc,
        sender_count=sc, fraud_neighbor_ratio=fnr,
    )


FEATURE_COLS = [
    'step','amount','type_encoded','oldbalanceOrg','newbalanceOrig',
    'transactions_per_user','time_since_last_txn','transaction_velocity',
    'avg_transaction_amount','balance_change_ratio','amount_vs_avg_ratio',
    'receiver_count','sender_count','fraud_neighbor_ratio'
]

def score_transaction(txn, models):
    try:   type_enc = int(models['le'].transform([txn['type']])[0])
    except ValueError: type_enc = 0
    row = {**txn, 'type_encoded': type_enc}
    X   = np.array([[row[c] for c in FEATURE_COLS]])
    Xs  = models['scaler'].transform(X)
    rf_p  = float(models['rf'].predict_proba(Xs)[0, 1])
    xgb_p = float(models['xgb'].predict_proba(Xs)[0, 1])
    if models['ae'] is not None and TORCH_AVAILABLE:
        with torch.no_grad():
            t_ = torch.FloatTensor(Xs)
            mse = float(torch.mean((t_ - models['ae'](t_)) ** 2).item())
            ae_s = float(np.clip(mse / models['ae_thresh'], 0, 1))
    else:
        ae_s = float(np.clip((rf_p + xgb_p) / 2, 0, 1))
    score = round(float(np.clip(0.30*rf_p + 0.35*xgb_p + 0.20*ae_s, 0, 1)), 4)
    if   score >= 0.75: risk = 'CRITICAL'
    elif score >= 0.55: risk = 'HIGH'
    elif score >= 0.40: risk = 'MEDIUM'
    else:               risk = 'LOW'
    reasons = []
    if rf_p > 0.6 and xgb_p > 0.6:
        reasons.append(f"RF {rf_p:.2f} · XGB {xgb_p:.2f}")
    if txn['transaction_velocity'] > 2:
        reasons.append(f"velocity {txn['transaction_velocity']:.1f}/hr")
    if txn['amount_vs_avg_ratio'] > 4:
        reasons.append(f"amount {txn['amount_vs_avg_ratio']:.1f}x avg")
    if txn['fraud_neighbor_ratio'] > 0.4:
        reasons.append(f"{txn['fraud_neighbor_ratio']*100:.0f}% flagged nbrs")
    if txn['receiver_count'] > 15:
        reasons.append(f"{txn['receiver_count']} distinct receivers")
    expl = " · ".join(reasons) if reasons else "Within normal parameters"
    return {**txn, 'rf_prob': round(rf_p,4), 'xgb_prob': round(xgb_p,4),
            'ae_score': round(ae_s,4), 'final_score': score,
            'risk_level': risk, 'explanation': expl}


# ── Session state ─────────────────────────────────────────────────────────────
for k, v in [('running',False),('txns',[]),('step',1),
             ('total',0),('n_alerts',0),('inject',False)]:
    if k not in st.session_state:
        st.session_state[k] = v

MAX_HIST = 120
models, load_err = load_models()

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.markdown(
    f'<div style="padding:4px 0 20px 0">'
    f'<div style="font-family:JetBrains Mono,monospace;font-size:1.05rem;'
    f'font-weight:500;color:{TEXT};letter-spacing:.05em">'
    f'SENTINEL<span style="color:{ACCENT}">-NODE</span></div>'
    f'<div style="font-size:.68rem;color:{MUTED};letter-spacing:.1em;'
    f'text-transform:uppercase;margin-top:2px">Live Transaction Monitor</div>'
    f'</div>',
    unsafe_allow_html=True
)

if load_err:
    st.sidebar.error(load_err)
else:
    ca, cb = st.sidebar.columns(2)
    with ca:
        if st.button("Pause" if st.session_state.running else "Start",
                     use_container_width=True, type="primary"):
            st.session_state.running = not st.session_state.running
    with cb:
        if st.button("Reset", use_container_width=True):
            for k, v in [('txns',[]),('step',1),('total',0),
                         ('n_alerts',0),('running',False),('inject',False)]:
                st.session_state[k] = v
            st.rerun()

    st.sidebar.markdown("---")
    slabel_s = '<div style="font-size:.67rem;letter-spacing:.12em;text-transform:uppercase;color:' + MUTED + ';font-family:JetBrains Mono,monospace;margin-bottom:.4rem">Simulation</div>'
    st.sidebar.markdown(slabel_s, unsafe_allow_html=True)
    txn_per_tick = st.sidebar.slider("Transactions / tick", 3, 10, 5)
    tick_speed   = st.sidebar.slider("Interval (seconds)",  1,  5, 2)

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        '<div style="font-size:.67rem;letter-spacing:.12em;text-transform:uppercase;color:'
        + MUTED + ';font-family:JetBrains Mono,monospace;margin-bottom:.4rem">Manual injection</div>',
        unsafe_allow_html=True
    )
    if st.sidebar.button("Inject suspicious transaction", use_container_width=True):
        st.session_state.inject = True

    st.sidebar.markdown(
        f'<div style="font-size:.7rem;color:{MUTED};line-height:1.8;margin-top:1rem">'
        f'Models from<br>'
        f'<code style="color:{ACCENT};font-size:.68rem">../models/</code></div>',
        unsafe_allow_html=True
    )

# ── Page header ───────────────────────────────────────────────────────────────
txns  = st.session_state.txns
is_on = st.session_state.running

dot_html = (
    f'<span style="display:inline-block;width:7px;height:7px;background:{CRITICAL};'
    f'border-radius:50%;vertical-align:middle;margin-right:6px"></span>'
    if is_on else
    f'<span style="display:inline-block;width:7px;height:7px;background:{MUTED};'
    f'border-radius:50%;vertical-align:middle;margin-right:6px"></span>'
)

st.markdown(
    f'<div style="display:flex;align-items:center;gap:14px;margin-bottom:1.2rem">'
    f'<span style="font-family:DM Sans,sans-serif;font-size:1.4rem;'
    f'font-weight:600;color:{TEXT}">Live Transaction Monitor</span>'
    f'<span style="font-family:JetBrains Mono,monospace;font-size:.7rem;color:{MUTED}">'
    f'{dot_html}{"LIVE" if is_on else "PAUSED"}</span></div>',
    unsafe_allow_html=True
)

if load_err:
    st.error(f"Cannot start: {load_err}")
    st.stop()

# ── KPIs ──────────────────────────────────────────────────────────────────────
k1, k2, k3, k4, k5 = st.columns(5)
avg_sc = float(np.mean([t['final_score'] for t in txns])) if txns else 0.0
crit   = sum(1 for t in txns if t['risk_level'] == 'CRITICAL')

k1.metric("Total Scored",     f"{st.session_state.total:,}")
k2.metric("Alerts (window)",  f"{st.session_state.n_alerts:,}",
          delta_color="inverse" if st.session_state.n_alerts > 0 else "off")
k3.metric("Critical (window)",f"{crit:,}", delta_color="inverse")
k4.metric("Avg Risk Score",   f"{avg_sc:.4f}")
k5.metric("Status", "Running" if is_on else "Paused")

st.markdown("---")

col_feed, col_chart = st.columns([1.1, 0.9])

with col_feed:
    slabel("Transaction feed · last 20")
    feed_ph = st.empty()

with col_chart:
    slabel("Fraud score timeline")
    chart_ph = st.empty()

st.markdown("---")
slabel("Active alerts")
alert_ph = st.empty()


def render(txns):
    if txns:
        rows = []
        for t in txns[-20:][::-1]:
            rows.append({
                'Time':   t['timestamp'],
                'Type':   t['type'],
                'Amount': f"${t['amount']:>12,.2f}",
                'Score':  f"{t['final_score']:.4f}",
                'Risk':   t['risk_level'],
                'Reason': t['explanation'][:58] + ('…' if len(t['explanation']) > 58 else '')
            })
        feed_ph.dataframe(pd.DataFrame(rows), use_container_width=True,
                          height=400, hide_index=True)
    else:
        feed_ph.info("Press Start to begin the simulation.")

    if len(txns) >= 2:
        recent = txns[-80:]
        scores = [t['final_score'] for t in recent]
        cols   = [RISK_HEX.get(t['risk_level'], '#888') for t in recent]
        fig = go.Figure()
        fig.add_hline(y=0.75, line_dash="dot", line_color=CRITICAL, line_width=1,
                      annotation_text="CRITICAL",
                      annotation_font=dict(color=CRITICAL, size=10),
                      annotation_position="right")
        fig.add_hline(y=0.55, line_dash="dot", line_color=HIGH, line_width=1,
                      annotation_text="HIGH",
                      annotation_font=dict(color=HIGH, size=10),
                      annotation_position="right")
        fig.add_trace(go.Scatter(
            x=list(range(len(recent))), y=scores, mode='lines+markers',
            line=dict(color=BLUE, width=1.5),
            marker=dict(color=cols, size=6, line=dict(width=1, color=BG)),
            hovertemplate='Score: %{y:.4f}<extra></extra>'
        ))
        fig.update_layout(**plotly_layout(height=400,
                          xaxis_title="Transactions",
                          yaxis_title="Fraud score",
                          yaxis_range=[0, 1.05]))
        chart_ph.plotly_chart(fig, use_container_width=True)
    else:
        chart_ph.info("Chart appears after first tick.")

    alert_txns = [t for t in txns if t['risk_level'] in ('HIGH','CRITICAL')][-5:][::-1]
    if alert_txns:
        html = ""
        for t in alert_txns:
            c = RISK_HEX.get(t['risk_level'], '#888')
            html += (
                f'<div style="border-left:3px solid {c};background:{SURFACE};'
                f'padding:10px 14px;margin-bottom:6px;border-radius:0 3px 3px 0">'
                f'<div style="font-family:JetBrains Mono,monospace;font-size:.78rem;'
                f'color:{c};font-weight:500;margin-bottom:3px">'
                f'{t["risk_level"]} &nbsp;·&nbsp; {t["timestamp"]} '
                f'&nbsp;·&nbsp; score {t["final_score"]:.4f}</div>'
                f'<div style="font-family:JetBrains Mono,monospace;font-size:.75rem;'
                f'color:{TEXT};margin-bottom:3px">'
                f'{t["nameOrig"]} → {t["nameDest"]} &nbsp;&nbsp; '
                f'${t["amount"]:,.0f} &nbsp;&nbsp; {t["type"]}</div>'
                f'<div style="font-size:.74rem;color:{MUTED}">{t["explanation"]}</div>'
                f'</div>'
            )
        alert_ph.markdown(html, unsafe_allow_html=True)
    else:
        alert_ph.markdown(
            f'<div style="font-family:JetBrains Mono,monospace;'
            f'font-size:.78rem;color:{LOW}">No alerts in current window.</div>',
            unsafe_allow_html=True
        )


render(txns)

if st.session_state.running:
    new_txns = []
    for i in range(txn_per_tick):
        force  = (i == 0 and st.session_state.inject) or (random.random() < 0.10)
        raw    = generate_transaction(st.session_state.step, force_suspicious=force)
        scored = score_transaction(raw, models)
        new_txns.append(scored)
        st.session_state.step += 1

    st.session_state.inject   = False
    st.session_state.txns     = (st.session_state.txns + new_txns)[-MAX_HIST:]
    st.session_state.total   += txn_per_tick
    st.session_state.n_alerts += sum(
        1 for t in new_txns if t['risk_level'] in ('HIGH','CRITICAL'))

    render(st.session_state.txns)
    time.sleep(tick_speed)
    st.rerun()