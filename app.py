"""
Smart Energy Consumption Prediction & Analytics System
Single-file Streamlit application — app.py
Run: streamlit run app.py
"""

# ── Standard library ──────────────────────────────────────────────────────────
import os
import io
import warnings
warnings.filterwarnings("ignore")

# ── Third-party ───────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from sklearn.linear_model  import LinearRegression
from sklearn.tree          import DecisionTreeRegressor
from sklearn.ensemble      import (RandomForestRegressor,
                                   GradientBoostingRegressor,
                                   HistGradientBoostingRegressor,
                                   IsolationForest)
from sklearn.preprocessing import StandardScaler
from sklearn.impute        import SimpleImputer
from sklearn.pipeline      import Pipeline
from sklearn.metrics       import (r2_score, mean_absolute_error,
                                   mean_squared_error)

# ══════════════════════════════════════════════════════════════════════════════
#  CONSTANTS
# ══════════════════════════════════════════════════════════════════════════════

DATASET_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "energy_consumption_ml_dataset.csv")

TARGET      = "energy_consumption_kwh"
FEATURES    = [
    "hour", "day", "day_of_week", "month", "weekend",
    "lag_1h_kwh", "lag_24h_kwh", "rolling_mean_24h_kwh",
    "avg_reactive_power", "avg_voltage", "avg_global_intensity",
    "sub_metering_1", "sub_metering_2", "sub_metering_3",
]
REQUIRED_COLS = FEATURES + ["timestamp", TARGET]

MODEL_DEFS = {
    "Linear Regression":  LinearRegression(),
    "Decision Tree":      DecisionTreeRegressor(random_state=42, max_depth=10),
    "Random Forest":      RandomForestRegressor(n_estimators=100, random_state=42,
                                                n_jobs=-1, max_depth=15),
    "Gradient Boosting":  GradientBoostingRegressor(n_estimators=100, random_state=42,
                                                     learning_rate=0.1, max_depth=5),
    "HistGradBoost":      HistGradientBoostingRegressor(max_iter=100, random_state=42),
}

MONTH_MAP = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun",
             7:"Jul",8:"Aug",9:"Sep",10:"Oct",11:"Nov",12:"Dec"}
DAY_MAP   = {0:"Mon",1:"Tue",2:"Wed",3:"Thu",4:"Fri",5:"Sat",6:"Sun"}

# ── Plotly theme colours ───────────────────────────────────────────────────────
BG      = "#0d1117"
SURFACE = "#161b22"
BORDER  = "#21262d"
TEXT    = "#e6edf3"
MUTED   = "#8b949e"
BLUE    = "#58a6ff"
CYAN    = "#39d353"
GREEN   = "#3fb950"
ORANGE  = "#f0883e"
RED     = "#f85149"
PURPLE  = "#bc8cff"

LAYOUT = dict(
    paper_bgcolor=BG, plot_bgcolor=SURFACE,
    font=dict(color=TEXT, family="Segoe UI, sans-serif", size=12),
    margin=dict(l=40, r=20, t=50, b=40),
    xaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER, color=MUTED),
    yaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER, color=MUTED),
    legend=dict(bgcolor=BG, bordercolor=BORDER, borderwidth=1),
)

# ══════════════════════════════════════════════════════════════════════════════
#  PAGE CONFIG  (must be first Streamlit call)
# ══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="Smart Energy Intelligence Platform",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Advanced Premium Inline CSS ────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

/* ── Reset & Base ── */
*{box-sizing:border-box;margin:0;padding:0}
html,body,[data-testid="stAppViewContainer"],[data-testid="stMain"]{
  background:#060d1a!important;color:#e2e8f0!important;
  font-family:'Inter',system-ui,-apple-system,sans-serif!important}
[data-testid="stHeader"]{background:transparent!important;border-bottom:none!important}
[data-testid="stDecoration"]{display:none!important}
[data-testid="stToolbar"]{display:none!important}
.block-container{padding:1.5rem 2rem 3rem!important;max-width:100%!important}

/* ── Sidebar ── */
[data-testid="stSidebar"]{
  background:linear-gradient(180deg,#0a1628 0%,#060d1a 100%)!important;
  border-right:1px solid rgba(56,139,253,0.15)!important;
  box-shadow:4px 0 24px rgba(0,0,0,0.5)!important}
[data-testid="stSidebar"] .stRadio label{
  display:flex!important;align-items:center!important;
  padding:.6rem .9rem!important;border-radius:8px!important;
  color:#94a3b8!important;font-size:.85rem!important;font-weight:500!important;
  transition:all .2s!important;cursor:pointer!important;
  border:1px solid transparent!important;margin-bottom:3px!important}
[data-testid="stSidebar"] .stRadio label:hover{
  background:rgba(56,139,253,0.1)!important;color:#e2e8f0!important;
  border-color:rgba(56,139,253,0.25)!important}
[data-testid="stSidebar"] .stRadio [data-checked="true"] + label,
[data-testid="stSidebar"] .stRadio label[data-selected]{
  background:linear-gradient(135deg,rgba(56,139,253,0.18),rgba(0,210,255,0.08))!important;
  color:#58a6ff!important;border-color:rgba(56,139,253,0.4)!important;
  font-weight:600!important}

/* ── Page hero header ── */
.hero{
  background:linear-gradient(135deg,#0a1628 0%,#0d1f3c 50%,#060d1a 100%);
  border:1px solid rgba(56,139,253,0.2);border-radius:16px;
  padding:2rem 2.5rem 1.6rem;margin-bottom:1.6rem;
  position:relative;overflow:hidden}
.hero::before{
  content:'';position:absolute;top:-60px;right:-60px;
  width:220px;height:220px;border-radius:50%;
  background:radial-gradient(circle,rgba(56,139,253,0.12) 0%,transparent 70%);
  pointer-events:none}
.hero::after{
  content:'';position:absolute;bottom:-40px;left:30%;
  width:160px;height:160px;border-radius:50%;
  background:radial-gradient(circle,rgba(0,210,255,0.07) 0%,transparent 70%);
  pointer-events:none}
.hero-title{
  font-size:2.4rem;font-weight:900;letter-spacing:-.02em;line-height:1.1;
  background:linear-gradient(135deg,#58a6ff 0%,#00d2ff 50%,#39d353 100%);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;
  background-clip:text}
.hero-badge{
  display:inline-block;background:rgba(56,139,253,0.15);
  border:1px solid rgba(56,139,253,0.3);border-radius:20px;
  padding:.25rem .8rem;font-size:.72rem;font-weight:600;
  letter-spacing:.08em;text-transform:uppercase;color:#58a6ff;
  margin-bottom:.7rem}
.hero-sub{color:#64748b;font-size:.9rem;letter-spacing:.05em;
  text-transform:uppercase;margin-top:.4rem;font-weight:500}
.hero-stats{display:flex;gap:1.5rem;margin-top:1.1rem;flex-wrap:wrap}
.hero-stat{font-size:.78rem;color:#94a3b8;display:flex;align-items:center;gap:.35rem}
.hero-stat span{color:#58a6ff;font-weight:700}

/* ── KPI Cards ── */
.kpi-row{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:1rem;margin-bottom:1.5rem}
.kpi{
  background:linear-gradient(145deg,#0d1f3c,#0a1628);
  border:1px solid rgba(56,139,253,0.2);border-radius:14px;
  padding:1.1rem 1.2rem;text-align:center;position:relative;overflow:hidden;
  transition:transform .2s,border-color .2s,box-shadow .2s}
.kpi:hover{
  transform:translateY(-2px);border-color:rgba(56,139,253,0.5);
  box-shadow:0 8px 32px rgba(56,139,253,0.15)}
.kpi::before{
  content:'';position:absolute;top:0;left:0;right:0;height:2px;
  background:linear-gradient(90deg,transparent,#58a6ff,transparent)}
.kpi .ico{font-size:1.5rem;margin-bottom:.4rem;line-height:1}
.kpi .lbl{font-size:.64rem;letter-spacing:.12em;text-transform:uppercase;
  color:#64748b;margin-bottom:.35rem;font-weight:600}
.kpi .val{font-size:1.55rem;font-weight:800;
  background:linear-gradient(135deg,#58a6ff,#00d2ff);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;
  background-clip:text;line-height:1}
.kpi .unit{font-size:.68rem;color:#475569;margin-top:.25rem;font-weight:500}

/* KPI accent variants */
.kpi.green::before{background:linear-gradient(90deg,transparent,#39d353,transparent)}
.kpi.green .val{background:linear-gradient(135deg,#39d353,#00ff87);-webkit-background-clip:text;background-clip:text}
.kpi.orange::before{background:linear-gradient(90deg,transparent,#f0883e,transparent)}
.kpi.orange .val{background:linear-gradient(135deg,#f0883e,#ffd700);-webkit-background-clip:text;background-clip:text}
.kpi.purple::before{background:linear-gradient(90deg,transparent,#bc8cff,transparent)}
.kpi.purple .val{background:linear-gradient(135deg,#bc8cff,#f0883e);-webkit-background-clip:text;background-clip:text}
.kpi.red::before{background:linear-gradient(90deg,transparent,#f85149,transparent)}
.kpi.red .val{background:linear-gradient(135deg,#f85149,#ff9f43);-webkit-background-clip:text;background-clip:text}
.kpi.cyan::before{background:linear-gradient(90deg,transparent,#00d2ff,transparent)}
.kpi.cyan .val{background:linear-gradient(135deg,#00d2ff,#58a6ff);-webkit-background-clip:text;background-clip:text}

/* ── Section headers ── */
.sec{
  display:flex;align-items:center;gap:.7rem;
  font-size:1.05rem;font-weight:700;color:#e2e8f0;
  margin:1.6rem 0 .9rem;padding-bottom:.5rem;
  border-bottom:1px solid rgba(56,139,253,0.2)}
.sec .dot{
  width:8px;height:8px;border-radius:50%;flex-shrink:0;
  background:linear-gradient(135deg,#58a6ff,#00d2ff);
  box-shadow:0 0 8px rgba(88,166,255,0.6)}

/* ── Prediction result box ── */
.pred-box{
  background:linear-gradient(145deg,#0a1628,#0d1f3c);
  border:1px solid rgba(56,139,253,0.3);border-radius:16px;
  padding:2.2rem;text-align:center;position:relative;overflow:hidden}
.pred-box::before{
  content:'';position:absolute;inset:0;
  background:radial-gradient(ellipse at center top,rgba(56,139,253,0.08) 0%,transparent 60%);
  pointer-events:none}
.pred-box .pbadge{
  display:inline-block;padding:.3rem 1rem;border-radius:20px;
  font-size:.7rem;font-weight:700;letter-spacing:.1em;text-transform:uppercase;
  margin-bottom:.8rem;border:1px solid currentColor}
.pred-box .pval{
  font-size:3.2rem;font-weight:900;line-height:1;
  background:linear-gradient(135deg,#58a6ff,#00d2ff);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;
  background-clip:text}
.pred-box .punit{font-size:1.1rem;color:#475569;margin-top:.3rem;font-weight:500}
.pred-box .pmodel{
  display:inline-block;margin-top:1rem;padding:.3rem 1rem;
  background:rgba(56,139,253,0.1);border:1px solid rgba(56,139,253,0.25);
  border-radius:20px;font-size:.75rem;color:#58a6ff;font-weight:600}

/* ── Insight cards ── */
.ins-card{
  background:linear-gradient(145deg,#0d1f3c,#0a1628);
  border:1px solid rgba(56,139,253,0.15);border-radius:12px;
  padding:1.1rem 1.3rem;margin-bottom:.9rem;
  border-left:3px solid #58a6ff;
  transition:border-color .2s,box-shadow .2s}
.ins-card:hover{box-shadow:0 4px 20px rgba(56,139,253,0.1)}
.ins-card.warn{border-left-color:#f0883e;border-color:rgba(240,136,62,0.15)}
.ins-card.ok{border-left-color:#39d353;border-color:rgba(57,211,83,0.15)}
.ins-card .cat{
  font-size:.62rem;letter-spacing:.12em;text-transform:uppercase;
  color:#475569;margin-bottom:.35rem;font-weight:600;
  display:flex;align-items:center;gap:.4rem}
.ins-card .ttl{font-size:.97rem;font-weight:700;color:#e2e8f0;margin-bottom:.4rem}
.ins-card .det{font-size:.83rem;color:#64748b;line-height:1.65}

/* ── Badge pills ── */
.badge{
  display:inline-block;padding:.2rem .65rem;border-radius:12px;
  font-size:.68rem;font-weight:700;letter-spacing:.06em;text-transform:uppercase}
.badge-blue{background:rgba(56,139,253,0.15);color:#58a6ff;border:1px solid rgba(56,139,253,0.3)}
.badge-green{background:rgba(57,211,83,0.12);color:#39d353;border:1px solid rgba(57,211,83,0.3)}
.badge-orange{background:rgba(240,136,62,0.12);color:#f0883e;border:1px solid rgba(240,136,62,0.3)}
.badge-red{background:rgba(248,81,73,0.12);color:#f85149;border:1px solid rgba(248,81,73,0.3)}

/* ── Divider ── */
.hdiv{height:1px;background:linear-gradient(90deg,transparent,rgba(56,139,253,0.3),transparent);margin:1.4rem 0}

/* ── Chart wrapper ── */
.chart-card{
  background:linear-gradient(145deg,#0a1628,#060d1a);
  border:1px solid rgba(56,139,253,0.12);border-radius:14px;
  padding:.2rem;overflow:hidden}

/* ── Buttons ── */
.stButton>button{
  background:linear-gradient(135deg,#0d1f3c,#0a1628)!important;
  border:1px solid rgba(56,139,253,0.4)!important;
  color:#58a6ff!important;border-radius:9px!important;
  font-weight:600!important;font-size:.85rem!important;
  letter-spacing:.03em!important;padding:.5rem 1.2rem!important;
  transition:all .25s!important;box-shadow:0 2px 8px rgba(0,0,0,0.3)!important}
.stButton>button:hover{
  background:linear-gradient(135deg,#58a6ff,#00d2ff)!important;
  color:#060d1a!important;border-color:transparent!important;
  box-shadow:0 4px 20px rgba(56,139,253,0.4)!important;transform:translateY(-1px)!important}
.stButton>button:active{transform:translateY(0)!important}

/* ── Form inputs ── */
.stTextInput input,.stNumberInput input,.stSelectbox>div>div{
  background:#0d1f3c!important;border:1px solid rgba(56,139,253,0.2)!important;
  color:#e2e8f0!important;border-radius:8px!important}
.stTextInput input:focus,.stNumberInput input:focus{
  border-color:rgba(56,139,253,0.5)!important;
  box-shadow:0 0 0 2px rgba(56,139,253,0.1)!important}
.stSelectbox>div>div{color:#e2e8f0!important}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"]{
  background:#0a1628!important;border-radius:10px!important;
  padding:.3rem!important;gap:.2rem!important;
  border:1px solid rgba(56,139,253,0.15)!important}
.stTabs [data-baseweb="tab"]{
  background:transparent!important;color:#64748b!important;
  border-radius:7px!important;padding:.4rem 1rem!important;
  font-size:.83rem!important;font-weight:600!important;
  transition:all .2s!important}
.stTabs [aria-selected="true"]{
  background:linear-gradient(135deg,rgba(56,139,253,0.2),rgba(0,210,255,0.1))!important;
  color:#58a6ff!important;border:1px solid rgba(56,139,253,0.3)!important}

/* ── Expander ── */
.streamlit-expanderHeader{
  background:#0d1f3c!important;border:1px solid rgba(56,139,253,0.15)!important;
  border-radius:9px!important;color:#94a3b8!important;font-weight:600!important}
.streamlit-expanderContent{
  background:#0a1628!important;border:1px solid rgba(56,139,253,0.1)!important;
  border-top:none!important;border-radius:0 0 9px 9px!important}

/* ── Dataframe ── */
.stDataFrame{border:1px solid rgba(56,139,253,0.15)!important;border-radius:10px!important;overflow:hidden!important}
.stDataFrame thead th{background:#0d1f3c!important;color:#64748b!important;font-size:.75rem!important;font-weight:700!important;letter-spacing:.06em!important;text-transform:uppercase!important}
.stDataFrame tbody td{color:#94a3b8!important;font-size:.82rem!important}
.stDataFrame tbody tr:hover td{background:#0d1f3c!important}

/* ── Progress bar ── */
.stProgress>div>div>div{
  background:linear-gradient(90deg,#58a6ff,#00d2ff)!important;border-radius:4px!important}

/* ── Alerts ── */
.stSuccess{background:#0a2218!important;border:1px solid rgba(57,211,83,0.3)!important;border-radius:10px!important;color:#39d353!important}
.stWarning{background:#1f1508!important;border:1px solid rgba(240,136,62,0.3)!important;border-radius:10px!important}
.stError{background:#1f0808!important;border:1px solid rgba(248,81,73,0.3)!important;border-radius:10px!important}
.stInfo{background:#08121f!important;border:1px solid rgba(56,139,253,0.3)!important;border-radius:10px!important}

/* ── Slider ── */
.stSlider [data-baseweb="slider"] [role="progressbar"]{
  background:linear-gradient(90deg,#58a6ff,#00d2ff)!important}

/* ── Scrollbar ── */
::-webkit-scrollbar{width:5px;height:5px}
::-webkit-scrollbar-track{background:#060d1a}
::-webkit-scrollbar-thumb{background:#1e3a5f;border-radius:3px}
::-webkit-scrollbar-thumb:hover{background:#58a6ff}

/* ── Sidebar brand block ── */
.sb-brand{
  text-align:center;padding:.5rem .5rem 1.2rem;
  border-bottom:1px solid rgba(56,139,253,0.1);margin-bottom:.8rem}
.sb-logo{font-size:2.2rem;line-height:1;margin-bottom:.3rem}
.sb-title{font-size:1.05rem;font-weight:800;
  background:linear-gradient(135deg,#58a6ff,#00d2ff);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text}
.sb-sub{font-size:.68rem;color:#475569;letter-spacing:.06em;text-transform:uppercase;margin-top:.15rem}
.sb-footer{margin-top:1.5rem;padding-top:1rem;border-top:1px solid rgba(56,139,253,0.1);
  font-size:.68rem;color:#334155;text-align:center;line-height:1.7}

/* ── Metric widget override ── */
div[data-testid="stMetric"]{
  background:linear-gradient(145deg,#0d1f3c,#0a1628)!important;
  border:1px solid rgba(56,139,253,0.2)!important;border-radius:12px!important;
  padding:.9rem 1rem!important}
div[data-testid="stMetricValue"]{
  background:linear-gradient(135deg,#58a6ff,#00d2ff);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;
  background-clip:text;font-weight:800!important}
div[data-testid="stMetricLabel"]{color:#64748b!important;font-size:.75rem!important;font-weight:600!important}
div[data-testid="stMetricDelta"]{font-size:.8rem!important}

/* ── Upload widget ── */
[data-testid="stFileUploader"]{
  background:#0d1f3c!important;border:1px dashed rgba(56,139,253,0.3)!important;
  border-radius:10px!important}

/* ── Multiselect ── */
.stMultiSelect [data-baseweb="tag"]{
  background:rgba(56,139,253,0.15)!important;color:#58a6ff!important;
  border:1px solid rgba(56,139,253,0.3)!important}

hr{border:none!important;height:1px!important;
  background:linear-gradient(90deg,transparent,rgba(56,139,253,0.25),transparent)!important;
  margin:1.2rem 0!important}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  UTILITY HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def apply_theme(fig):
    fig.update_layout(**LAYOUT)
    return fig

def kpi(label, value, unit="", icon="", accent=""):
    cls = f"kpi {accent}" if accent else "kpi"
    st.markdown(
        f'<div class="{cls}">'
        f'<div class="ico">{icon}</div>'
        f'<div class="lbl">{label}</div>'
        f'<div class="val">{value}</div>'
        f'<div class="unit">{unit}</div></div>',
        unsafe_allow_html=True,
    )

def sec(title, icon=""):
    dot = '<span class="dot"></span>'
    st.markdown(f'<div class="sec">{dot}{icon} {title}</div>', unsafe_allow_html=True)

def hdiv():
    st.markdown('<div class="hdiv"></div>', unsafe_allow_html=True)

def badge(text, color="blue"):
    st.markdown(f'<span class="badge badge-{color}">{text}</span>', unsafe_allow_html=True)

def app_header(page_name="", page_icon="⚡"):
    # Compute live stats for the hero bar
    try:
        _df = load_data()
        _total = f"{_df[TARGET].sum():,.0f}"
        _recs  = f"{len(_df):,}"
        _span  = f"{_df['timestamp'].min().year} – {_df['timestamp'].max().year}"
    except Exception:
        _total, _recs, _span = "—", "—", "—"
    st.markdown(
        f'<div class="hero">'
        f'<div class="hero-badge">⚡ Smart Energy Intelligence Platform</div>'
        f'<div class="hero-title">{page_icon} {page_name}</div>'
        f'<div class="hero-sub">AI-Powered Energy Prediction, Monitoring &amp; Analytics</div>'
        f'<div class="hero-stats">'
        f'<div class="hero-stat">📊 Records: <span>{_recs}</span></div>'
        f'<div class="hero-stat">⚡ Total kWh: <span>{_total}</span></div>'
        f'<div class="hero-stat">📅 Period: <span>{_span}</span></div>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
#  DATA LOADING  (cached)
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_data(show_spinner=False)
def load_data():
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")
    df = pd.read_csv(DATASET_PATH)
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    for col in FEATURES + [TARGET]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


# ══════════════════════════════════════════════════════════════════════════════
#  ML HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def chron_split(df, ratio=0.80):
    idx = int(len(df) * ratio)
    return df.iloc[:idx].copy(), df.iloc[idx:].copy()

def build_pipe():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
    ])

def eval_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {
        "R²":   round(float(r2_score(y_true, y_pred)), 6),
        "MAE":  round(float(mean_absolute_error(y_true, y_pred)), 6),
        "MSE":  round(float(mse), 6),
        "RMSE": round(float(np.sqrt(mse)), 6),
    }

def consumption_thresholds(train_df):
    return {
        "low":  float(train_df[TARGET].quantile(0.33)),
        "high": float(train_df[TARGET].quantile(0.66)),
    }

def classify(val, thr):
    if val <= thr["low"]:  return "Low",      "#3fb950"
    if val <= thr["high"]: return "Moderate",  "#f0883e"
    return "High", "#f85149"

def train_all(df, progress_cb=None):
    """Train all 5 models. Returns results dict stored in session_state."""
    train_df, test_df = chron_split(df)
    X_tr = train_df[FEATURES]; y_tr = train_df[TARGET]
    X_te = test_df[FEATURES];  y_te = test_df[TARGET]

    pipe = build_pipe()
    pipe.fit(X_tr)
    Xtr_t = pipe.transform(X_tr)
    Xte_t = pipe.transform(X_te)

    thr      = consumption_thresholds(train_df)
    results  = {}
    models   = {}
    total    = len(MODEL_DEFS)

    import copy
    for i, (name, est) in enumerate(MODEL_DEFS.items()):
        if progress_cb:
            progress_cb(i, total, f"Training {name}…")
        m = copy.deepcopy(est)
        m.fit(Xtr_t, y_tr)
        y_pred_tr = m.predict(Xtr_t)
        y_pred_te = m.predict(Xte_t)
        results[name] = {
            "train": eval_metrics(y_tr, y_pred_tr),
            "test":  eval_metrics(y_te, y_pred_te),
            "y_test":  y_te.values,
            "y_pred":  y_pred_te,
        }
        models[name] = m

    best = min(results, key=lambda n: results[n]["test"]["RMSE"])

    return {
        "results":    results,
        "models":     models,
        "pipe":       pipe,
        "best":       best,
        "thr":        thr,
        "train_size": len(train_df),
        "test_size":  len(test_df),
        "test_ts":    test_df["timestamp"].values,
    }

def train_one(df, name):
    """Train a single named model."""
    import copy
    train_df, test_df = chron_split(df)
    X_tr = train_df[FEATURES]; y_tr = train_df[TARGET]
    X_te = test_df[FEATURES];  y_te = test_df[TARGET]
    pipe = build_pipe(); pipe.fit(X_tr)
    Xtr_t = pipe.transform(X_tr); Xte_t = pipe.transform(X_te)
    m = copy.deepcopy(MODEL_DEFS[name])
    m.fit(Xtr_t, y_tr)
    return {
        "name":       name,
        "train":      eval_metrics(y_tr, m.predict(Xtr_t)),
        "test":       eval_metrics(y_te, m.predict(Xte_t)),
        "y_test":     y_te.values,
        "y_pred":     m.predict(Xte_t),
        "train_size": len(train_df),
        "test_size":  len(test_df),
    }


# ══════════════════════════════════════════════════════════════════════════════
#  CHART FACTORIES
# ══════════════════════════════════════════════════════════════════════════════

def ch_time(df):
    daily = df.set_index("timestamp")[TARGET].resample("D").mean().reset_index()
    fig = go.Figure(go.Scatter(x=daily["timestamp"], y=daily[TARGET],
        mode="lines", line=dict(color=BLUE, width=1.5),
        fill="tozeroy", fillcolor="rgba(88,166,255,0.08)"))
    fig.update_layout(title="Energy Consumption Over Time (Daily Avg)",
                      xaxis_title="Date", yaxis_title="kWh")
    return apply_theme(fig)

def ch_hourly(df):
    h = df.groupby("hour")[TARGET].mean().reset_index()
    fig = px.bar(h, x="hour", y=TARGET, color=TARGET,
                 color_continuous_scale=[[0,SURFACE],[1,BLUE]],
                 labels={TARGET:"Avg kWh","hour":"Hour"}, title="Avg Hourly Consumption")
    fig.update_coloraxes(showscale=False)
    return apply_theme(fig)

def ch_daily(df):
    d = df.groupby("day_of_week")[TARGET].mean().reset_index()
    d["Day"] = d["day_of_week"].map(DAY_MAP)
    fig = px.bar(d, x="Day", y=TARGET, color_discrete_sequence=[CYAN],
                 labels={TARGET:"Avg kWh"}, title="Avg Consumption by Day of Week",
                 category_orders={"Day":list(DAY_MAP.values())})
    return apply_theme(fig)

def ch_monthly(df):
    m = df.groupby("month")[TARGET].mean().reset_index()
    m["Month"] = m["month"].map(MONTH_MAP)
    fig = px.line(m, x="Month", y=TARGET, markers=True,
                  color_discrete_sequence=[GREEN],
                  labels={TARGET:"Avg kWh"}, title="Avg Monthly Consumption",
                  category_orders={"Month":list(MONTH_MAP.values())})
    return apply_theme(fig)

def ch_we_wd(df):
    g = df.groupby("weekend")[TARGET].mean().reset_index()
    g["Type"] = g["weekend"].map({0:"Weekday",1:"Weekend"})
    fig = px.bar(g, x="Type", y=TARGET,
                 color="Type", color_discrete_map={"Weekday":BLUE,"Weekend":ORANGE},
                 labels={TARGET:"Avg kWh"}, title="Weekday vs Weekend Avg Consumption")
    fig.update_layout(showlegend=False)
    return apply_theme(fig)

def ch_dist(df):
    fig = go.Figure(go.Histogram(x=df[TARGET], nbinsx=60,
                                  marker_color=BLUE, opacity=0.8))
    fig.update_layout(title="Energy Consumption Distribution",
                      xaxis_title="kWh", yaxis_title="Count")
    return apply_theme(fig)

def ch_sm(df):
    sm = {"Sub-Meter 1": df["sub_metering_1"].mean(),
          "Sub-Meter 2": df["sub_metering_2"].mean(),
          "Sub-Meter 3": df["sub_metering_3"].mean()}
    fig = go.Figure(go.Bar(x=list(sm.keys()), y=list(sm.values()),
                           marker_color=[BLUE, CYAN, GREEN]))
    fig.update_layout(title="Average Sub-Metering Consumption",
                      xaxis_title="Sub-Meter", yaxis_title="Avg Wh")
    return apply_theme(fig)

def ch_corr(df):
    num = df.select_dtypes(include=[np.number])
    corr = num.corr()
    fig = go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.index,
        colorscale="RdBu", zmid=0,
        text=np.round(corr.values, 2), texttemplate="%{text}",
        textfont=dict(size=8),
        hovertemplate="%{x} vs %{y}: %{z:.3f}<extra></extra>"))
    fig.update_layout(title="Feature Correlation Matrix", height=600,
                      xaxis=dict(tickfont=dict(size=9)),
                      yaxis=dict(tickfont=dict(size=9)))
    return apply_theme(fig)

def ch_hist_grid(df, cols):
    n = len(cols); c = min(3, n); r = (n + c - 1) // c
    fig = make_subplots(rows=r, cols=c, subplot_titles=cols)
    pal = [BLUE,CYAN,GREEN,ORANGE,RED,PURPLE,"#ffa726","#ef5350",
           "#66bb6a","#42a5f5","#ab47bc","#26c6da","#d4e157","#78909c","#8d6e63"]
    for i, col in enumerate(cols):
        rv, cv = divmod(i, c)
        fig.add_trace(go.Histogram(x=df[col], marker_color=pal[i%len(pal)],
                                    opacity=0.8, showlegend=False),
                      row=rv+1, col=cv+1)
    fig.update_layout(height=250*r, title="Feature Distributions",
                      paper_bgcolor=BG, plot_bgcolor=SURFACE,
                      font=dict(color=TEXT, size=11), margin=dict(l=30,r=10,t=50,b=30))
    fig.update_xaxes(gridcolor=BORDER, color=MUTED)
    fig.update_yaxes(gridcolor=BORDER, color=MUTED)
    return fig

def ch_box(df, cols):
    fig = go.Figure()
    pal = [BLUE,CYAN,GREEN,ORANGE,RED,PURPLE,"#ffa726"]
    for i, col in enumerate(cols):
        fig.add_trace(go.Box(y=df[col], name=col,
                             marker_color=pal[i%len(pal)],
                             line=dict(color=pal[i%len(pal)])))
    fig.update_layout(title="Box Plots — Feature Spread", height=430)
    return apply_theme(fig)

def ch_av_pred(y_true, y_pred, name):
    n = min(len(y_true), 2000)
    idx = np.linspace(0, len(y_true)-1, n, dtype=int)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=y_true[idx], y=y_pred[idx], mode="markers",
                             name="Predictions",
                             marker=dict(color=BLUE, size=4, opacity=0.6)))
    lim = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", name="Perfect Fit",
                             line=dict(color=RED, dash="dash", width=1.5)))
    fig.update_layout(title=f"Actual vs Predicted — {name}",
                      xaxis_title="Actual kWh", yaxis_title="Predicted kWh")
    return apply_theme(fig)

def ch_resid(y_true, y_pred, name):
    fig = go.Figure(go.Histogram(x=y_true - y_pred, nbinsx=60,
                                  marker_color=CYAN, opacity=0.8))
    fig.add_vline(x=0, line_color=RED, line_dash="dash")
    fig.update_layout(title=f"Residual Distribution — {name}",
                      xaxis_title="Residual (kWh)", yaxis_title="Count")
    return apply_theme(fig)

def ch_model_cmp(eval_df):
    fig = make_subplots(rows=1, cols=2,
                         subplot_titles=["Test RMSE (↓ better)", "Test R² (↑ better)"])
    pal = [BLUE, CYAN, GREEN, ORANGE, RED]
    for i, row in eval_df.iterrows():
        c = pal[i % len(pal)]
        fig.add_trace(go.Bar(x=[row["Model"]], y=[row["Test RMSE"]],
                             marker_color=c, showlegend=False), row=1, col=1)
        fig.add_trace(go.Bar(x=[row["Model"]], y=[row["Test R²"]],
                             marker_color=c, showlegend=False), row=1, col=2)
    fig.update_layout(height=400, title="Model Performance Comparison",
                      paper_bgcolor=BG, plot_bgcolor=SURFACE,
                      font=dict(color=TEXT, size=11))
    fig.update_xaxes(tickangle=-20, color=MUTED)
    fig.update_yaxes(gridcolor=BORDER, color=MUTED)
    return fig

def ch_ts_pred(ts, y_true, y_pred, name):
    n = min(len(y_true), 3000)
    idx = np.linspace(0, len(y_true)-1, n, dtype=int)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ts[idx], y=y_true[idx], mode="lines",
                             name="Actual", line=dict(color=BLUE, width=1.2)))
    fig.add_trace(go.Scatter(x=ts[idx], y=y_pred[idx], mode="lines",
                             name="Predicted", line=dict(color=RED, width=1.2, dash="dot")))
    fig.update_layout(title=f"Test Set Predictions — {name}",
                      xaxis_title="Timestamp", yaxis_title="kWh")
    return apply_theme(fig)

def ch_fi(model, name):
    if hasattr(model, "feature_importances_"):
        vals = model.feature_importances_
    elif hasattr(model, "coef_"):
        vals = np.abs(model.coef_)
    else:
        return None
    fi = pd.DataFrame({"Feature": FEATURES, "Importance": vals})
    fi = fi.sort_values("Importance", ascending=False).head(14)
    fig = go.Figure(go.Bar(x=fi["Importance"], y=fi["Feature"],
        orientation="h",
        marker=dict(color=fi["Importance"],
                    colorscale=[[0,SURFACE],[1,BLUE]], showscale=False)))
    fig.update_layout(title=f"Feature Importances — {name}",
                      xaxis_title="Importance",
                      yaxis=dict(autorange="reversed"), height=430)
    return apply_theme(fig)

def ch_anomaly(df_a):
    normal = df_a[df_a["anomaly"] == 1]
    anom   = df_a[df_a["anomaly"] == -1]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=normal["timestamp"], y=normal[TARGET],
        mode="markers", name="Normal",
        marker=dict(color=BLUE, size=3, opacity=0.5)))
    fig.add_trace(go.Scatter(x=anom["timestamp"], y=anom[TARGET],
        mode="markers", name="Anomaly",
        marker=dict(color=RED, size=6, opacity=0.9, symbol="x")))
    fig.update_layout(title="Energy Consumption — Anomaly Overlay",
                      xaxis_title="Timestamp", yaxis_title="kWh")
    return apply_theme(fig)


# ══════════════════════════════════════════════════════════════════════════════
#  INSIGHTS ENGINE
# ══════════════════════════════════════════════════════════════════════════════

def generate_insights(df):
    out = []
    h = df.groupby("hour")[TARGET].mean()
    ph, lh = int(h.idxmax()), int(h.idxmin())
    ratio = h.max() / h.mean()
    out.append(dict(cat="Peak Hours", sev="warn",
        ttl=f"Peak Consumption: {ph:02d}:00",
        det=(f"Avg at {ph:02d}:00 is {h.max():.3f} kWh — {ratio:.1f}× the daily mean. "
             f"Lowest at {lh:02d}:00 ({h.min():.3f} kWh). "
             "Shift non-essential loads to off-peak hours for savings.")))

    d = df.groupby("day_of_week")[TARGET].mean()
    pd_, ld = int(d.idxmax()), int(d.idxmin())
    out.append(dict(cat="Day Patterns", sev="warn",
        ttl=f"Highest Avg Day: {DAY_MAP[pd_]}",
        det=(f"{DAY_MAP[pd_]}s avg {d.max():.3f} kWh/hr vs "
             f"{DAY_MAP[ld]}s {d.min():.3f} kWh/hr. "
             "Review appliance schedules on high-consumption days.")))

    we = df[df["weekend"]==1][TARGET].mean()
    wd = df[df["weekend"]==0][TARGET].mean()
    higher = "Weekends" if we > wd else "Weekdays"
    diff = abs(we-wd)/wd*100
    out.append(dict(cat="Weekend vs Weekday", sev="info",
        ttl=f"{higher} Consume More on Average",
        det=(f"Weekend avg: {we:.3f} kWh | Weekday avg: {wd:.3f} kWh. "
             f"Difference: {diff:.1f}%.")))

    mn = df.groupby("month")[TARGET].mean()
    pmn, lmn = int(mn.idxmax()), int(mn.idxmin())
    out.append(dict(cat="Seasonal Patterns", sev="warn",
        ttl=f"Peak Month: {MONTH_MAP[pmn]}",
        det=(f"{MONTH_MAP[pmn]} has highest avg {mn.max():.3f} kWh/hr; "
             f"{MONTH_MAP[lmn]} lowest {mn.min():.3f} kWh/hr. "
             "Plan maintenance around peak seasonal months.")))

    sm = {"Sub-Meter 1": df["sub_metering_1"].mean(),
          "Sub-Meter 2": df["sub_metering_2"].mean(),
          "Sub-Meter 3": df["sub_metering_3"].mean()}
    dom = max(sm, key=sm.get)
    tot = sum(sm.values())
    pct = sm[dom]/tot*100 if tot > 0 else 0
    out.append(dict(cat="Sub-Metering", sev="warn" if pct>50 else "info",
        ttl=f"Dominant Circuit: {dom}",
        det=(f"{dom} accounts for {pct:.1f}% of sub-metered energy "
             f"({sm[dom]:.3f} Wh avg). Focus energy audits here.")))

    v_std = df["avg_voltage"].std(); v_mean = df["avg_voltage"].mean()
    cv = v_std/v_mean*100
    out.append(dict(cat="Voltage Quality", sev="ok" if cv<2 else "warn",
        ttl=f"Voltage Stability — CV: {cv:.2f}%",
        det=(f"Mean: {v_mean:.1f} V | Std Dev: {v_std:.2f} V | CV: {cv:.2f}%. "
             f"{'Stable supply.' if cv<2 else 'Consider power conditioning.'}")))

    c1 = df["lag_1h_kwh"].corr(df[TARGET])
    c24 = df["lag_24h_kwh"].corr(df[TARGET])
    out.append(dict(cat="Autocorrelation", sev="ok",
        ttl="Strong Autocorrelation in Consumption",
        det=(f"1-hr lag correlation: {c1:.3f} | 24-hr lag: {c24:.3f}. "
             "High autocorrelation validates the lag features used by the ML models.")))

    thr = h.mean() + h.std()
    peaks = sorted(h[h > thr].index.tolist())
    if peaks:
        hrs = ", ".join(f"{p:02d}:00" for p in peaks)
        out.append(dict(cat="Load Management", sev="warn",
            ttl="Hours Significantly Above Average",
            det=(f"Hours {hrs} consistently exceed mean+1σ ({thr:.3f} kWh). "
                 "Demand-response strategies during these hours can cut peak costs.")))
    return out


# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR NAVIGATION
# ══════════════════════════════════════════════════════════════════════════════

PAGES = {
    "🏠  Executive Dashboard":  "dashboard",
    "🔮  Energy Prediction":    "prediction",
    "🧪  ML Model Lab":         "ml_lab",
    "📊  Data Analytics":       "analytics",
    "🚨  Anomaly Detection":    "anomaly",
    "💡  Energy Insights":      "insights",
    "📂  Data Management":      "data_mgmt",
}

with st.sidebar:
    st.markdown(
        '<div class="sb-brand">'
        '<div class="sb-logo">⚡</div>'
        '<div class="sb-title">SMART ENERGY</div>'
        '<div class="sb-sub">Intelligence Platform</div>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        "<div style='font-size:.7rem;color:#475569;letter-spacing:.08em;"
        "text-transform:uppercase;margin-bottom:.4rem;padding-left:.2rem;font-weight:600'>"
        "Navigation</div>",
        unsafe_allow_html=True,
    )
    page_lbl = st.radio("", list(PAGES.keys()), label_visibility="collapsed")
    page = PAGES[page_lbl]

    # ── Sidebar status widget ──
    ml_status = st.session_state.get("ml")
    if ml_status:
        st.markdown(
            f'<div style="margin-top:1rem;background:rgba(57,211,83,0.08);border:1px solid '
            f'rgba(57,211,83,0.25);border-radius:9px;padding:.7rem .9rem">'
            f'<div style="font-size:.62rem;color:#475569;letter-spacing:.1em;text-transform:uppercase;font-weight:600">Best Model</div>'
            f'<div style="font-size:.85rem;color:#39d353;font-weight:700;margin-top:.2rem">✓ {ml_status["best"]}</div>'
            f'<div style="font-size:.7rem;color:#334155;margin-top:.15rem">'
            f'RMSE: {ml_status["results"][ml_status["best"]]["test"]["RMSE"]:.4f} kWh</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div style="margin-top:1rem;background:rgba(240,136,62,0.08);border:1px solid '
            'rgba(240,136,62,0.25);border-radius:9px;padding:.7rem .9rem">'
            '<div style="font-size:.7rem;color:#f0883e;font-weight:600">⚠ Models not trained</div>'
            '<div style="font-size:.68rem;color:#475569;margin-top:.15rem">Go to ML Model Lab to train</div>'
            '</div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="sb-footer">'
        'Smart Energy Intelligence<br>'
        'ML-powered · Real data<br>'
        'Zero fabricated metrics'
        '</div>',
        unsafe_allow_html=True,
    )

# ── Load dataset ───────────────────────────────────────────────────────────────
try:
    df = load_data()
except Exception as _exc:
    st.error(f"❌ Could not load dataset: {_exc}")
    st.stop()

# ── Session-state keys ─────────────────────────────────────────────────────────
if "ml"     not in st.session_state: st.session_state["ml"]     = None
if "df_anom" not in st.session_state: st.session_state["df_anom"] = None


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 1 — DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════

if page == "dashboard":
    app_header("Executive Dashboard", "🏠")

    # ── Filters ────────────────────────────────────────────────────────────────
    with st.expander("🔍 Filter Controls", expanded=False):
        c1, c2, c3 = st.columns(3)
        with c1:
            sd = st.date_input("Start Date", value=df["timestamp"].min().date())
        with c2:
            ed = st.date_input("End Date",   value=df["timestamp"].max().date())
        with c3:
            mf = st.multiselect("Month", options=sorted(df["month"].unique()),
                                 format_func=lambda m: MONTH_MAP[m])
        c4, c5 = st.columns(2)
        with c4: wd_only = st.checkbox("Weekdays only")
        with c5: we_only = st.checkbox("Weekends only")

    fdf = df[df["timestamp"] >= pd.Timestamp(sd)]
    fdf = fdf[fdf["timestamp"] <= pd.Timestamp(ed)]
    if mf:   fdf = fdf[fdf["month"].isin(mf)]
    if wd_only: fdf = fdf[fdf["weekend"] == 0]
    if we_only: fdf = fdf[fdf["weekend"] == 1]
    fdf = fdf.reset_index(drop=True)

    if fdf.empty:
        st.warning("No records match the selected filters.")
        st.stop()

    # ── KPIs ───────────────────────────────────────────────────────────────────
    sec("Key Performance Indicators", "📈")
    k1,k2,k3,k4,k5,k6 = st.columns(6)
    with k1: kpi("Total Consumption", f"{fdf[TARGET].sum():,.0f}", "kWh", "⚡", "")
    with k2: kpi("Avg Hourly",        f"{fdf[TARGET].mean():.3f}", "kWh", "📊", "cyan")
    with k3: kpi("Max Consumption",   f"{fdf[TARGET].max():.3f}",  "kWh", "🔺", "orange")
    with k4: kpi("Min Consumption",   f"{fdf[TARGET].min():.3f}",  "kWh", "🔻", "green")
    with k5: kpi("Total Records",     f"{len(fdf):,}",             "rows","📋", "purple")
    with k6: kpi("Avg Voltage",       f"{fdf['avg_voltage'].mean():.1f}", "V", "🔌", "red")

    hdiv()

    sec("Consumption Over Time", "⏱")
    st.plotly_chart(ch_time(fdf), use_container_width=True)

    c_a, c_b = st.columns(2)
    with c_a:
        sec("🕐 Hourly Pattern")
        st.plotly_chart(ch_hourly(fdf), use_container_width=True)
    with c_b:
        sec("📅 By Day of Week")
        st.plotly_chart(ch_daily(fdf), use_container_width=True)

    c_c, c_d = st.columns(2)
    with c_c:
        sec("📆 Monthly Average")
        st.plotly_chart(ch_monthly(fdf), use_container_width=True)
    with c_d:
        sec("🏖 Weekend vs Weekday")
        st.plotly_chart(ch_we_wd(fdf), use_container_width=True)

    c_e, c_f = st.columns(2)
    with c_e:
        sec("📊 Consumption Distribution")
        st.plotly_chart(ch_dist(fdf), use_container_width=True)
    with c_f:
        sec("⚡ Sub-Metering")
        st.plotly_chart(ch_sm(fdf), use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 2 — ENERGY PREDICTION
# ══════════════════════════════════════════════════════════════════════════════

elif page == "prediction":
    app_header("Energy Prediction", "🔮")
    sec("Energy Consumption Prediction", "🔮")

    ml = st.session_state["ml"]
    if ml is None:
        st.warning("⚠️ No trained model in memory. Go to **ML Model Lab** and click "
                   "**Train All Models** first.")
    else:
        st.info(
            f"✅ Active model: **{ml['best']}**  |  "
            f"Low ≤ {ml['thr']['low']:.3f} kWh | "
            f"High > {ml['thr']['high']:.3f} kWh  "
            f"*(33rd / 66th percentile of training data)*"
        )

    st.markdown(
        "<small>ℹ️ Predictions rely on user-provided lag and rolling-average features "
        "(historical context). Provide realistic values for best accuracy. "
        "This is a regression model — not a real-time forecasting system.</small>",
        unsafe_allow_html=True,
    )
    st.markdown("<br>", unsafe_allow_html=True)

    with st.form("pred_form"):
        st.markdown("#### 📝 Enter Feature Values")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            hour        = st.number_input("Hour (0–23)",              0,  23,  12, 1)
            day         = st.number_input("Day of Month (1–31)",      1,  31,  15, 1)
            dow         = st.number_input("Day of Week (0=Mon…6=Sun)",0,   6,   0, 1)
            month       = st.number_input("Month (1–12)",             1,  12,   6, 1)
        with c2:
            weekend     = st.selectbox("Day Type", [0, 1],
                              format_func=lambda x: "Weekday (0)" if x==0 else "Weekend (1)")
            lag1h       = st.number_input("Prev 1-Hour kWh",  0.0, value=1.5, step=0.01, format="%.4f")
            lag24h      = st.number_input("Prev 24-Hour kWh", 0.0, value=1.4, step=0.01, format="%.4f")
            roll24h     = st.number_input("Rolling 24h Mean", 0.0, value=1.3, step=0.01, format="%.4f")
        with c3:
            react       = st.number_input("Avg Reactive Power (kVAR)", 0.0, value=0.1,   step=0.001, format="%.4f")
            voltage     = st.number_input("Avg Voltage (V)",            0.0, value=240.0, step=0.1,   format="%.2f")
            intensity   = st.number_input("Avg Global Intensity (A)",   0.0, value=5.0,   step=0.1,   format="%.2f")
        with c4:
            sm1 = st.number_input("Sub-Metering 1 (Wh)", 0.0, value=0.0, step=0.1, format="%.2f")
            sm2 = st.number_input("Sub-Metering 2 (Wh)", 0.0, value=0.0, step=0.1, format="%.2f")
            sm3 = st.number_input("Sub-Metering 3 (Wh)", 0.0, value=0.0, step=0.1, format="%.2f")
        submitted = st.form_submit_button("⚡ Predict Energy Consumption",
                                           use_container_width=True)

    if submitted:
        errors = []
        if not (0 <= hour <= 23):  errors.append("Hour must be 0–23")
        if not (1 <= day  <= 31):  errors.append("Day must be 1–31")
        if not (0 <= dow  <=  6):  errors.append("Day of week must be 0–6")
        if not (1 <= month<= 12):  errors.append("Month must be 1–12")
        for v, name in [(lag1h,"Prev 1-hr kWh"),(lag24h,"Prev 24-hr kWh"),
                        (roll24h,"Rolling 24h"),(sm1,"SM1"),(sm2,"SM2"),(sm3,"SM3")]:
            if v < 0: errors.append(f"{name} cannot be negative")

        if errors:
            for e in errors: st.error(e)
        elif st.session_state["ml"] is None:
            st.error("No trained model. Train models in ML Model Lab first.")
        else:
            ml = st.session_state["ml"]
            row = pd.DataFrame([[hour, day, dow, month, weekend,
                                  lag1h, lag24h, roll24h,
                                  react, voltage, intensity,
                                  sm1, sm2, sm3]], columns=FEATURES)
            Xt   = ml["pipe"].transform(row)
            pred = float(ml["models"][ml["best"]].predict(Xt)[0])
            lbl, col = classify(pred, ml["thr"])

            hdiv()
            lbl_colors = {"Low": "green", "Moderate": "orange", "High": "red"}
            bc = lbl_colors.get(lbl, "blue")
            st.markdown(
                f'<div class="pred-box">'
                f'<div class="pbadge badge-{bc}" style="color:{col};border-color:{col}">🔮 Prediction Result</div>'
                f'<div class="pval">{pred:.4f}</div>'
                f'<div class="punit">kilowatt-hours (kWh)</div>'
                f'<br>'
                f'<div style="margin-top:.5rem">'
                f'  <span class="badge badge-{bc}">● {lbl} Consumption</span>'
                f'</div>'
                f'<div class="pmodel">🤖 Model: {ml["best"]}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            thr = ml["thr"]
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("#### 📖 Interpretation")
            st.markdown(
                f"- **Predicted value**: `{pred:.4f} kWh`\n"
                f"- **Classification**: **{lbl}**\n"
                f"  - Low ≤ {thr['low']:.3f} kWh (33rd percentile of training data)\n"
                f"  - Moderate: {thr['low']:.3f} – {thr['high']:.3f} kWh\n"
                f"  - High > {thr['high']:.3f} kWh (66th percentile)\n"
                f"- Thresholds are **data-driven**, not arbitrary.\n"
                f"- Provide realistic historical lag values for best accuracy."
            )

            # Gauge-style bar
            fig_g = go.Figure(go.Indicator(
                mode="gauge+number",
                value=pred,
                number=dict(suffix=" kWh", font=dict(color=col)),
                gauge=dict(
                    axis=dict(range=[0, df[TARGET].quantile(0.99)],
                              tickcolor=MUTED, tickfont=dict(color=MUTED)),
                    bar=dict(color=col),
                    bgcolor=SURFACE,
                    borderwidth=1, bordercolor=BORDER,
                    steps=[
                        dict(range=[0, thr["low"]], color="#0d2a0d"),
                        dict(range=[thr["low"], thr["high"]], color="#2a1a0d"),
                        dict(range=[thr["high"], df[TARGET].quantile(0.99)], color="#2a0d0d"),
                    ],
                ),
                title=dict(text="Predicted Consumption", font=dict(color=TEXT)),
            ))
            fig_g.update_layout(paper_bgcolor=BG, font=dict(color=TEXT), height=320)
            st.plotly_chart(fig_g, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 3 — ML MODEL LAB
# ══════════════════════════════════════════════════════════════════════════════

elif page == "ml_lab":
    app_header("ML Model Lab", "🧪")
    sec("Machine Learning Laboratory", "🧪")

    train_df, test_df = chron_split(df)
    st.markdown(
        f"**Train:** {len(train_df):,} records  |  "
        f"**Test:** {len(test_df):,} records  |  "
        f"**Split:** 80 / 20 chronological — no random shuffle"
    )
    st.markdown("<br>", unsafe_allow_html=True)

    cb1, cb2, cb3 = st.columns([2, 2, 4])
    with cb1:
        btn_all = st.button("🚀 Train All Models", use_container_width=True)
    with cb2:
        sel_m = st.selectbox("", list(MODEL_DEFS.keys()), label_visibility="collapsed")
    with cb3:
        btn_one = st.button(f"🔬 Train {sel_m}", use_container_width=True)

    if btn_all:
        pb  = st.progress(0)
        stxt = st.empty()
        def _cb(i, tot, msg):
            pb.progress(int(i/tot*100) if tot else 0)
            stxt.markdown(f"⏳ {msg}")
        with st.spinner("Training all models…"):
            st.session_state["ml"] = train_all(df, progress_cb=_cb)
        pb.progress(100)
        stxt.markdown(f"✅ Done! Best: **{st.session_state['ml']['best']}**")

    if btn_one:
        with st.spinner(f"Training {sel_m}…"):
            r = train_one(df, sel_m)
        st.success(
            f"✅ **{sel_m}** — "
            f"Test R²: {r['test']['R²']:.4f} | "
            f"RMSE: {r['test']['RMSE']:.4f} kWh | "
            f"MAE: {r['test']['MAE']:.4f} kWh"
        )

    ml = st.session_state["ml"]
    if ml is None:
        st.info("No models trained yet. Click **Train All Models** to begin.")
    else:
        st.markdown("<br>", unsafe_allow_html=True)
        st.success(f"🏆 Best Model (lowest test RMSE): **{ml['best']}**")

        # ── Comparison table ───────────────────────────────────────────────────
        sec("📊 Model Comparison Table")
        rows = []
        for name, m in ml["results"].items():
            rows.append({
                "Model":       name,
                "Test R²":     m["test"]["R²"],
                "Test MAE":    m["test"]["MAE"],
                "Test MSE":    m["test"]["MSE"],
                "Test RMSE":   m["test"]["RMSE"],
                "Train R²":    m["train"]["R²"],
                "Train RMSE":  m["train"]["RMSE"],
            })
        eval_df = pd.DataFrame(rows).sort_values("Test RMSE")
        st.dataframe(
            eval_df.style
                   .highlight_min(subset=["Test RMSE"], color="#0d2137")
                   .highlight_max(subset=["Test R²"],   color="#0d2137")
                   .format({c: "{:.6f}" for c in eval_df.columns if c != "Model"}),
            use_container_width=True,
        )

        sec("📉 Performance Comparison Charts")
        st.plotly_chart(ch_model_cmp(eval_df), use_container_width=True)

        # ── Best-model deep-dive ───────────────────────────────────────────────
        sec(f"🎯 Actual vs Predicted — {ml['best']}")
        bm = ml["results"][ml["best"]]
        cv1, cv2 = st.columns(2)
        with cv1:
            st.plotly_chart(
                ch_av_pred(bm["y_test"], bm["y_pred"], ml["best"]),
                use_container_width=True,
            )
        with cv2:
            st.plotly_chart(
                ch_resid(bm["y_test"], bm["y_pred"], ml["best"]),
                use_container_width=True,
            )

        sec("📈 Test-Set Time-Series Predictions")
        st.plotly_chart(
            ch_ts_pred(ml["test_ts"], bm["y_test"], bm["y_pred"], ml["best"]),
            use_container_width=True,
        )

        # ── Feature importances ────────────────────────────────────────────────
        fi_fig = ch_fi(ml["models"][ml["best"]], ml["best"])
        if fi_fig:
            sec("🔍 Feature Importances")
            st.plotly_chart(fi_fig, use_container_width=True)

        # ── Download CSV ───────────────────────────────────────────────────────
        buf = io.StringIO()
        eval_df.to_csv(buf, index=False)
        st.download_button("⬇️ Download Evaluation CSV", data=buf.getvalue(),
                           file_name="model_evaluation_results.csv", mime="text/csv")


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 4 — DATA ANALYTICS
# ══════════════════════════════════════════════════════════════════════════════

elif page == "analytics":
    app_header("Data Analytics", "📊")
    sec("Exploratory Data Analysis", "📊")

    n_dup  = int(df.duplicated().sum())
    n_miss = int(df.isnull().sum().sum())

    k1, k2, k3, k4 = st.columns(4)
    with k1: kpi("Rows",          f"{len(df):,}",          icon="📋")
    with k2: kpi("Columns",       str(len(df.columns)),    icon="🗂️", accent="cyan")
    with k3: kpi("Duplicates",    str(n_dup),               icon="🔁", accent="orange")
    with k4: kpi("Missing Values",str(n_miss),              icon="❓", accent="green" if n_miss==0 else "red")

    st.markdown("<br>", unsafe_allow_html=True)

    t1, t2, t3, t4, t5 = st.tabs([
        "📋 Preview & Info",
        "📐 Statistics",
        "🔗 Correlations",
        "📊 Distributions",
        "📈 Trends",
    ])

    with t1:
        st.markdown("#### First 50 Rows")
        st.dataframe(df.head(50), use_container_width=True)
        st.markdown("#### Column Types")
        dt_df = pd.DataFrame({
            "Column":  df.dtypes.index.tolist(),
            "Type":    df.dtypes.astype(str).tolist(),
            "Missing": [int(df[c].isnull().sum()) for c in df.columns],
        })
        st.dataframe(dt_df, use_container_width=True)
        if n_dup > 0:
            st.warning(f"⚠️ {n_dup} duplicate rows found.")
        else:
            st.success("✅ No duplicate rows.")
        if n_miss > 0:
            st.warning(f"⚠️ {n_miss} missing values.")
            mc = {c: int(v) for c, v in df.isnull().sum().items() if v > 0}
            st.json(mc)
        else:
            st.success("✅ No missing values.")

    with t2:
        st.markdown("#### Descriptive Statistics")
        st.dataframe(
            df.select_dtypes(include=[np.number]).describe().T
              .style.format("{:.4f}"),
            use_container_width=True,
        )

    with t3:
        sec("🔗 Correlation Matrix")
        st.plotly_chart(ch_corr(df), use_container_width=True)
        st.markdown("#### Correlations with Target")
        num = df.select_dtypes(include=[np.number])
        ct = (num.corr()[TARGET].drop(TARGET)
                  .sort_values(key=abs, ascending=False)
                  .reset_index())
        ct.columns = ["Feature", f"Corr with {TARGET}"]
        st.dataframe(ct.style.format({f"Corr with {TARGET}": "{:.4f}"}),
                     use_container_width=True)

    with t4:
        sec("📊 Feature Histograms")
        num_cols = [c for c in FEATURES]
        st.plotly_chart(ch_hist_grid(df, num_cols), use_container_width=True)
        sec("📦 Box Plots")
        bx_sel = st.multiselect("Select columns", num_cols, default=num_cols[:6])
        if bx_sel:
            st.plotly_chart(ch_box(df, bx_sel), use_container_width=True)
        sec(f"📊 {TARGET} Distribution")
        st.plotly_chart(ch_dist(df), use_container_width=True)

    with t5:
        ca, cb = st.columns(2)
        with ca:
            sec("🕐 Hourly Trend")
            st.plotly_chart(ch_hourly(df), use_container_width=True)
        with cb:
            sec("📆 Monthly Trend")
            st.plotly_chart(ch_monthly(df), use_container_width=True)
        st.plotly_chart(ch_we_wd(df), use_container_width=True)
        st.plotly_chart(ch_sm(df), use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 5 — ANOMALY DETECTION
# ══════════════════════════════════════════════════════════════════════════════

elif page == "anomaly":
    app_header("Anomaly Detection", "🚨")
    sec("Isolation Forest Anomaly Detection", "🚨")

    st.markdown(
        "Uses **Isolation Forest** (unsupervised) on the full feature + target set. "
        "Contamination controls the expected anomaly fraction. "
        "Statistical anomalies ≠ confirmed equipment faults."
    )
    contam = st.slider("Contamination (expected anomaly fraction)",
                       0.01, 0.15, 0.05, 0.01)

    if st.button("🔍 Run Anomaly Detection", use_container_width=False):
        with st.spinner("Running Isolation Forest on full dataset…"):
            feats = FEATURES + [TARGET]
            X = df[feats].copy()
            iso = IsolationForest(n_estimators=200, contamination=contam,
                                   random_state=42, n_jobs=-1)
            iso.fit(X)
            df_a = df.copy()
            df_a["anomaly"]       = iso.predict(X)
            df_a["anomaly_score"] = iso.decision_function(X)
        st.session_state["df_anom"] = df_a
        st.success("✅ Detection complete!")

    df_a = st.session_state["df_anom"]
    if df_a is None:
        st.info("Click **Run Anomaly Detection** to begin.")
    else:
        anom   = df_a[df_a["anomaly"] == -1]
        normal = df_a[df_a["anomaly"] ==  1]
        q95 = df_a[TARGET].quantile(0.95)
        q05 = df_a[TARGET].quantile(0.05)
        h_anom = anom[anom[TARGET] >= q95]
        l_anom = anom[anom[TARGET] <= q05]

        k1,k2,k3,k4,k5 = st.columns(5)
        with k1: kpi("Total Records",   f"{len(df_a):,}",                        icon="📋")
        with k2: kpi("Anomalies",       f"{len(anom):,}",    "records",           icon="🚨", accent="red")
        with k3: kpi("Normal",          f"{len(normal):,}",  "records",           icon="✅", accent="green")
        with k4: kpi("Anomaly %",       f"{len(anom)/len(df_a)*100:.2f}", "%",    icon="📊", accent="orange")
        with k5: kpi("Anomaly Avg kWh", f"{anom[TARGET].mean():.4f}", "kWh",      icon="⚡", accent="cyan")

        hdiv()
        x1, x2 = st.columns(2)
        with x1: kpi("High-kWh Anomalies (top 5%)",    f"{len(h_anom):,}", icon="🔺", accent="red")
        with x2: kpi("Low-kWh Anomalies (bottom 5%)",  f"{len(l_anom):,}", icon="🔻", accent="purple")

        hdiv()
        sec("Anomaly Scatter Plot", "📈")
        st.plotly_chart(ch_anomaly(df_a), use_container_width=True)

        sec("Top Anomalous Records", "🔎")
        top_anom = (anom.sort_values("anomaly_score")
                        [["timestamp", TARGET, "anomaly_score"]]
                        .head(300)
                        .reset_index(drop=True))
        st.dataframe(
            top_anom.style.format({TARGET: "{:.4f}", "anomaly_score": "{:.4f}"}),
            use_container_width=True,
        )
        buf = io.StringIO(); top_anom.to_csv(buf, index=False)
        st.download_button("⬇️ Download Anomaly CSV", data=buf.getvalue(),
                           file_name="anomaly_records.csv", mime="text/csv")


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 6 — ENERGY INSIGHTS
# ══════════════════════════════════════════════════════════════════════════════

elif page == "insights":
    app_header("Energy Insights", "💡")
    sec("Energy Insights & Recommendations", "💡")

    st.markdown(
        "All insights are **derived from actual calculated patterns** in your dataset. "
        "Appliance-specific conclusions are intentionally avoided — the data does not "
        "include appliance names."
    )
    st.markdown("<br>", unsafe_allow_html=True)

    with st.spinner("Analysing consumption patterns…"):
        insights = generate_insights(df)

    icon_map = {"info": "ℹ️", "warn": "⚠️", "ok": "✅"}
    for ins in insights:
        icon = icon_map.get(ins["sev"], "ℹ️")
        st.markdown(
            f'<div class="ins-card {ins["sev"]}">'
            f'<div class="cat">{icon}  {ins["cat"]}</div>'
            f'<div class="ttl">{ins["ttl"]}</div>'
            f'<div class="det">{ins["det"]}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)
    ci1, ci2 = st.columns(2)
    with ci1:
        sec("🏆 Top 5 Peak Hours")
        top_h = (df.groupby("hour")[TARGET].mean()
                   .sort_values(ascending=False)
                   .head(5).reset_index())
        top_h.columns = ["Hour", "Avg kWh"]
        st.dataframe(top_h.style.format({"Avg kWh": "{:.4f}"}),
                     use_container_width=True)
    with ci2:
        sec("📆 Monthly Summary")
        ms = (df.groupby("month")[TARGET]
                 .agg(["mean","max","min","sum"])
                 .reset_index())
        ms.columns = ["Month","Mean","Max","Min","Total"]
        ms["Month"] = ms["Month"].map(MONTH_MAP)
        st.dataframe(ms.style.format({c:"{:.3f}" for c in ["Mean","Max","Min","Total"]}),
                     use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)
    sec("📊 Supporting Charts")
    cv1, cv2 = st.columns(2)
    with cv1: st.plotly_chart(ch_hourly(df), use_container_width=True)
    with cv2: st.plotly_chart(ch_monthly(df), use_container_width=True)
    st.plotly_chart(ch_we_wd(df), use_container_width=True)
    st.plotly_chart(ch_sm(df), use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 7 — DATA MANAGEMENT
# ══════════════════════════════════════════════════════════════════════════════

elif page == "data_mgmt":
    app_header("Data Management", "📂")
    sec("Dataset Management", "📂")

    # ── Original dataset summary ───────────────────────────────────────────────
    with st.expander("📊 Original Dataset Statistics", expanded=True):
        k1,k2,k3,k4 = st.columns(4)
        with k1: kpi("Rows",    f"{len(df):,}",                       icon="📋")
        with k2: kpi("Columns", str(len(df.columns)),                  icon="🗂️", accent="cyan")
        with k3: kpi("From",    str(df["timestamp"].min().date()),     icon="📅", accent="orange")
        with k4: kpi("To",      str(df["timestamp"].max().date()),     icon="📅", accent="purple")
        st.dataframe(df.head(20), use_container_width=True)

    # ── Download original ──────────────────────────────────────────────────────
    sec("⬇️ Download Original Dataset")
    buf = io.StringIO(); df.to_csv(buf, index=False)
    st.download_button("⬇️ Download energy_consumption_ml_dataset.csv",
                       data=buf.getvalue(),
                       file_name="energy_consumption_ml_dataset.csv",
                       mime="text/csv")

    st.markdown("---")

    # ── Upload new dataset ─────────────────────────────────────────────────────
    sec("📤 Upload a Compatible Dataset")
    st.markdown(
        "Upload a CSV with the same column schema. "
        "The original dataset will **not** be overwritten."
    )
    uploaded = st.file_uploader("Choose CSV file", type=["csv"])

    if uploaded is not None:
        try:
            udf = pd.read_csv(uploaded)
        except Exception as exc:
            st.error(f"❌ Could not read file: {exc}")
            udf = None

        if udf is not None:
            missing_c = [c for c in REQUIRED_COLS if c not in udf.columns]
            if missing_c:
                st.warning(f"⚠️ Missing required columns: {missing_c}")
            else:
                st.success("✅ All required columns present.")

            if "timestamp" in udf.columns:
                udf["timestamp"] = pd.to_datetime(udf["timestamp"], errors="coerce")
                udf = udf.sort_values("timestamp").reset_index(drop=True)

            st.success(f"✅ Loaded **{uploaded.name}**: "
                       f"{len(udf):,} rows × {len(udf.columns)} columns")

            st.markdown("#### Preview")
            st.dataframe(udf.head(50), use_container_width=True)

            st.markdown("#### Statistics")
            st.dataframe(
                udf.select_dtypes(include=[np.number]).describe().T
                   .style.format("{:.4f}"),
                use_container_width=True,
            )

            # ── Filter & download ──────────────────────────────────────────────
            st.markdown("#### 🔍 Filter & Download")
            with st.form("upload_filter"):
                fc1, fc2 = st.columns(2)
                with fc1:
                    if "timestamp" in udf.columns and udf["timestamp"].notna().any():
                        u_sd = st.date_input("From", value=udf["timestamp"].min().date())
                    else:
                        u_sd = None
                with fc2:
                    if "timestamp" in udf.columns and udf["timestamp"].notna().any():
                        u_ed = st.date_input("To", value=udf["timestamp"].max().date())
                    else:
                        u_ed = None
                scol = st.selectbox("Search column",
                                     ["(none)"] + list(udf.columns))
                sval = st.text_input("Search value (substring)")
                fbtn = st.form_submit_button("Apply Filters")

            if fbtn:
                filt = udf.copy()
                if u_sd and "timestamp" in filt.columns:
                    filt = filt[filt["timestamp"] >= pd.Timestamp(u_sd)]
                if u_ed and "timestamp" in filt.columns:
                    filt = filt[filt["timestamp"] <= pd.Timestamp(u_ed)]
                if scol != "(none)" and sval.strip():
                    filt = filt[filt[scol].astype(str)
                                .str.contains(sval.strip(), case=False, na=False)]
                st.dataframe(filt, use_container_width=True)
                st.markdown(f"**Filtered rows:** {len(filt):,}")
                buf2 = io.StringIO(); filt.to_csv(buf2, index=False)
                st.download_button("⬇️ Download Filtered CSV",
                                   data=buf2.getvalue(),
                                   file_name=f"filtered_{uploaded.name}",
                                   mime="text/csv")
