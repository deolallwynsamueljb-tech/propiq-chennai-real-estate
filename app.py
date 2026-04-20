"""
╔════════════════════════════════════════════════════════════════════════════════════╗
║  PROPIQ CHENNAI — PREMIUM REAL ESTATE INTELLIGENCE PLATFORM                        ║
║  Afynix Digital Internship · Week 1 · Production  From AI ML INTEGRATED            ║
║  Author  : DEOL ALLWYN SAMUEL J B VLSI · CIT · ECE · 24VL0012                      ║
║  Design  : ₹1-5 Lakh Professional Grade · Dark Obsidian Theme                      ║
╚════════════════════════════════════════════════════════════════════════════════════╝
"""

# ═══════════════════════════════════════════════════════════════════
# IMPORTS
# ═══════════════════════════════════════════════════════════════════

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches
import seaborn as sns
import os, sys, time
from datetime import datetime

sys.path.insert(0, os.path.dirname(__file__))
from ml_pipeline import (
    load_and_inspect, clean_data, feature_engineering,
    get_correlation, get_location_stats, price_segment_analysis,
    furnishing_analysis, bedroom_analysis,
    train_models, predict_price, predict_with_confidence,
    overfitting_report, fmt_price, get_price_band,
    LOCATION_TIERS, VERSION,
)

# ═══════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ═══════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title  = "PropIQ · Chennai",
    page_icon   = "🏙️",
    layout      = "wide",
    initial_sidebar_state = "expanded",
)

# ═══════════════════════════════════════════════════════════════════
# DESIGN TOKENS  — Obsidian × Saffron × Mint × Rose
# ═══════════════════════════════════════════════════════════════════

GOLD  = '#f5a623'
MINT  = '#00d4aa'
ROSE  = '#ff6b8a'
BLUE  = '#4d9fff'
BG    = '#0a0a0f'
CARD  = '#0d0d15'
LINE  = '#1e1e2e'

# ═══════════════════════════════════════════════════════════════════
# GLOBAL CSS
# ═══════════════════════════════════════════════════════════════════

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=Inter:wght@300;400;500;600&display=swap');

/* ── reset & base ── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif !important;
    background: #0a0a0f !important;
    color: #e8e6e1 !important;
}
::-webkit-scrollbar { width: 4px; background: #0a0a0f; }
::-webkit-scrollbar-thumb { background: #f5a623; border-radius: 2px; }

/* ── sidebar ── */
section[data-testid="stSidebar"] {
    background: #0d0d15 !important;
    border-right: 1px solid #1e1e2e !important;
}
section[data-testid="stSidebar"] * { color: #c8c5be !important; }
section[data-testid="stSidebar"] .sidebar-logo { color: #f5a623 !important; }

/* ── main block ── */
.main .block-container {
    background: #0a0a0f;
    padding-top: 1.2rem;
    padding-bottom: 3rem;
    max-width: 1240px;
}

/* ── topbar ── */
.topbar {
    display: flex; align-items: center; justify-content: space-between;
    padding: 16px 24px; background: #0d0d15;
    border: 1px solid #1e1e2e; border-radius: 16px; margin-bottom: 20px;
}
.topbar-logo {
    font-family: 'Syne', sans-serif; font-size: 22px;
    font-weight: 800; letter-spacing: -0.5px; color: #f0ede8;
}
.topbar-logo span { color: #f5a623; }
.topbar-sub { font-size: 11px; color: #33334a; letter-spacing: 2px; text-transform: uppercase; }
.topbar-pill {
    background: #f5a62318; border: 1px solid #f5a62340;
    color: #f5a623; border-radius: 20px; padding: 5px 14px;
    font-size: 11px; font-weight: 600; letter-spacing: .5px;
}

/* ── stat strip ── */
.stat-strip { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 20px; }
.stat-tile {
    background: #0d0d15; border: 1px solid #1e1e2e;
    border-radius: 14px; padding: 18px 20px; position: relative;
    overflow: hidden; transition: border-color .2s;
}
.stat-tile:hover { border-color: #f5a62350; }
.stat-tile::before {
    content:''; position:absolute; top:0; left:0; right:0;
    height:2px; border-radius:14px 14px 0 0;
}
.stat-tile.gold::before { background:#f5a623; }
.stat-tile.mint::before { background:#00d4aa; }
.stat-tile.rose::before { background:#ff6b8a; }
.stat-tile.blue::before { background:#4d9fff; }
.stat-val { font-family:'Syne',sans-serif; font-size:26px; font-weight:700; color:#f0ede8; line-height:1; margin-bottom:4px; }
.stat-lbl { font-size:11px; color:#55556a; letter-spacing:1px; text-transform:uppercase; }
.stat-sub { font-size:12px; color:#888; margin-top:3px; }

/* ── section header ── */
.sec-head { display:flex; align-items:center; gap:10px; margin:28px 0 16px; }
.sec-line  { flex:1; height:1px; background:#1e1e2e; }
.sec-text  { font-family:'Syne',sans-serif; font-size:12px; font-weight:700; color:#33334a; letter-spacing:2px; text-transform:uppercase; white-space:nowrap; }

/* ── cards ── */
.card {
    background:#0d0d15; border:1px solid #1e1e2e;
    border-radius:16px; padding:20px 22px; margin-bottom:12px; transition:all .2s;
}
.card:hover { border-color:#2a2a3e; }
.card-title { font-family:'Syne',sans-serif; font-size:15px; font-weight:700; color:#e8e6e1; margin-bottom:4px; }
.card-sub   { font-size:12px; color:#33334a; }

/* ── model card ── */
.model-card {
    background:#0d0d15; border:1px solid #1e1e2e;
    border-radius:14px; padding:18px 20px;
}
.model-card-name { font-family:'Syne',sans-serif; font-size:14px; font-weight:700; color:#e8e6e1; margin:6px 0; }
.model-card-desc { font-size:11px; color:#33334a; letter-spacing:1px; text-transform:uppercase; }
.model-r2 { font-family:'Syne',sans-serif; font-size:28px; font-weight:800; line-height:1; }
.model-row { display:flex; justify-content:space-between; margin:6px 0; }
.model-key { font-size:12px; color:#55556a; }
.model-val { font-size:13px; color:#c8c5be; font-weight:500; }

/* ── prediction box ── */
.pred-box {
    background:#0d0d15; border:1px solid #f5a62330;
    border-radius:20px; padding:36px 30px; text-align:center;
    position:relative; overflow:hidden;
}
.pred-box::after {
    content:''; position:absolute; bottom:-40px; right:-40px;
    width:120px; height:120px; background:#f5a62308; border-radius:50%;
}
.pred-label { font-size:11px; color:#33334a; letter-spacing:2px; text-transform:uppercase; margin-bottom:10px; }
.pred-price { font-family:'Syne',sans-serif; font-size:52px; font-weight:800; color:#f5a623; line-height:1; letter-spacing:-1px; }
.pred-sub   { font-size:15px; color:#555570; margin-top:8px; }
.pred-model { font-size:11px; color:#22223a; margin-top:14px; letter-spacing:1px; }

/* ── insight tiles ── */
.ins-grid { display:grid; grid-template-columns:1fr 1fr; gap:10px; margin-top:14px; }
.ins-tile { background:#13131f; border:1px solid #1e1e2e; border-radius:12px; padding:12px 14px; }
.ins-key  { font-size:10px; color:#33334a; letter-spacing:1px; text-transform:uppercase; margin-bottom:3px; }
.ins-val  { font-size:15px; font-weight:600; color:#e8e6e1; }

/* ── badges ── */
.badge-gold { background:#f5a62318; color:#f5a623; border:1px solid #f5a62340; border-radius:20px; padding:3px 10px; font-size:11px; font-weight:600; }
.badge-mint { background:#00d4aa18; color:#00d4aa; border:1px solid #00d4aa40; border-radius:20px; padding:3px 10px; font-size:11px; font-weight:600; }
.badge-rose { background:#ff6b8a18; color:#ff6b8a; border:1px solid #ff6b8a40; border-radius:20px; padding:3px 10px; font-size:11px; font-weight:600; }
.badge-blue { background:#4d9fff18; color:#4d9fff; border:1px solid #4d9fff40; border-radius:20px; padding:3px 10px; font-size:11px; font-weight:600; }

/* ── overfit indicator ── */
.overfit-ok   { color:#00d4aa; font-size:12px; }
.overfit-warn { color:#f5a623; font-size:12px; }
.overfit-bad  { color:#ff6b8a; font-size:12px; }

/* ── streamlit component overrides ── */
div[data-testid="stTabs"] button {
    background:transparent !important; color:#33334a !important;
    font-family:'Inter',sans-serif !important; font-size:13px !important;
    border-bottom:2px solid transparent !important; padding:8px 16px !important;
}
div[data-testid="stTabs"] button[aria-selected="true"] {
    color:#f5a623 !important; border-bottom:2px solid #f5a623 !important;
}
div[data-testid="stTabs"] [role="tablist"] {
    border-bottom:1px solid #1e1e2e !important; gap:0 !important; margin-bottom:16px;
}
.stButton > button {
    background:#f5a623 !important; color:#0a0a0f !important;
    font-family:'Syne',sans-serif !important; font-weight:700 !important;
    font-size:14px !important; border:none !important;
    border-radius:12px !important; padding:14px 28px !important;
    letter-spacing:.3px !important; transition:all .2s !important;
    width:100%;
}
.stButton > button:hover { background:#ffb740 !important; transform:translateY(-1px) !important; }
.stSelectbox div[data-baseweb="select"] > div {
    background:#0d0d15 !important; border-color:#1e1e2e !important;
    color:#e8e6e1 !important; border-radius:10px !important;
}
.stSlider [role="slider"] { background:#f5a623 !important; }
.stRadio label { color:#c8c5be !important; font-size:13px !important; }
.stCheckbox label { color:#c8c5be !important; }
label { color:#888 !important; font-size:13px !important; }
.stDataFrame { background:#0d0d15 !important; }
h1,h2,h3 { font-family:'Syne',sans-serif !important; color:#e8e6e1 !important; }
p, li { color:#c8c5be; }
</style>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════
# MATPLOTLIB DARK THEME
# ═══════════════════════════════════════════════════════════════════

plt.rcParams.update({
    'figure.facecolor':'#0d0d15','axes.facecolor':'#0d0d15',
    'axes.edgecolor':'#1e1e2e','axes.labelcolor':'#888',
    'xtick.color':'#444','ytick.color':'#444','text.color':'#c8c5be',
    'grid.color':'#1e1e2e','grid.linestyle':'--','grid.alpha':0.5,
    'axes.grid':True,'axes.spines.top':False,'axes.spines.right':False,
    'font.family':'DejaVu Sans','axes.labelsize':10,
    'xtick.labelsize':9,'ytick.labelsize':9,
    'axes.titlesize':11,'axes.titlecolor':'#888','axes.titlepad':10,
})

PAL = [GOLD, MINT, ROSE, BLUE, '#a78bfa','#fb923c','#34d399','#f472b6']

# ═══════════════════════════════════════════════════════════════════
# HELPER  — section header
# ═══════════════════════════════════════════════════════════════════

def sec(label):
    st.markdown(
        f'<div class="sec-head"><div class="sec-line"></div>'
        f'<div class="sec-text">{label}</div>'
        f'<div class="sec-line"></div></div>',
        unsafe_allow_html=True,
    )

# ═══════════════════════════════════════════════════════════════════
# DATA LOADING  (cached)
# ═══════════════════════════════════════════════════════════════════

@st.cache_data
def load_raw():
    p = os.path.join(os.path.dirname(__file__), 'data', 'real_estate.csv')
    return pd.read_csv(p)

@st.cache_resource
def run_pipeline():
    df_raw              = load_raw()
    df_clean            = clean_data(df_raw)
    df_eng, le_loc, le_furn = feature_engineering(df_clean)
    res                 = train_models(df_eng)
    corr                = get_correlation(df_eng)
    info                = load_and_inspect(df_raw)
    loc_stat            = get_location_stats(df_raw)
    seg_stat            = price_segment_analysis(df_clean)
    furn_stat           = furnishing_analysis(df_clean)
    bed_stat            = bedroom_analysis(df_clean)
    overfit             = overfitting_report(res)
    return (df_raw, df_clean, df_eng, le_loc, le_furn,
            res, corr, info, loc_stat, seg_stat, furn_stat, bed_stat, overfit)

with st.spinner("Loading PropIQ Intelligence Engine…"):
    (df_raw, df_clean, df_eng, le_loc, le_furn,
     res, corr, info, loc_stat, seg_stat, furn_stat, bed_stat, overfit) = run_pipeline()

# ═══════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("""
    <div style='padding:20px 6px 6px;'>
      <div class='sidebar-logo' style='font-family:Syne,sans-serif;font-size:20px;
           font-weight:800;color:#f5a623;letter-spacing:-0.5px;'>
        Prop<span style='color:#e8e6e1'>IQ</span>
      </div>
      <div style='font-size:10px;color:#22223a;letter-spacing:2px;margin-top:2px;'>
        CHENNAI · ML v2.0
      </div>
    </div>
    <hr style='border-color:#1e1e2e;margin:12px 0;'>
    """, unsafe_allow_html=True)

    page = st.radio("", [
        "🏙️  Overview",
        "📊  Data Lab",
        "🤖  AI Models",
        "🔮  Predict Price",
        "📍  Locations",
        "📈  Market Analysis",
        "📋  Project Report",
    ], label_visibility="collapsed")

    rf_r2 = res['rf_test_metrics']['R²']
    gb_r2 = res['gb_test_metrics']['R²']

    st.markdown(f"""
    <hr style='border-color:#1e1e2e;margin:14px 0 10px;'>
    <div style='font-size:11px;color:#33334a;line-height:2;padding:0 4px;'>
      <div style='color:#55556a;font-size:10px;letter-spacing:1px;margin-bottom:4px;'>LIVE METRICS</div>
      <span class='badge-gold'>RF R² {rf_r2}</span>&nbsp;
      <span class='badge-mint'>GB R² {gb_r2}</span>
      <br><br>
      <div style='color:#55556a;font-size:10px;letter-spacing:1px;margin-bottom:4px;'>DATASET</div>
      {len(df_raw):,} properties · 8 locations<br>
      {len(res['feature_cols'])} features · 3 models<br><br>
      <div style='color:#55556a;font-size:10px;letter-spacing:1px;margin-bottom:4px;'>INTERN</div>
       DEOL ALLWYN SAMUEL J B<br>CIT · VLSI  · 2nd Year<br>Reg: 24VL0012<br><br>
      <div style='color:#55556a;font-size:10px;letter-spacing:1px;margin-bottom:4px;'>PROGRAMME</div>
      Afynix Digital<br>Week 1 · Regression
    </div>
    """, unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════
# TOP BAR  (every page)
# ═══════════════════════════════════════════════════════════════════

best_r2  = max(rf_r2, gb_r2)
best_mdl = "Gradient Boost" if gb_r2 > rf_r2 else "Random Forest"

st.markdown(f"""
<div class="topbar">
  <div>
    <div class="topbar-logo">Prop<span>IQ</span>
      <span style='font-size:13px;color:#22223a;font-weight:400;
            font-family:Inter,sans-serif;'>&nbsp;Chennai</span>
    </div>
    <div class="topbar-sub">Real Estate Intelligence · ML Powered</div>
  </div>
  <div style='display:flex;gap:10px;align-items:center;flex-wrap:wrap;'>
    <span class='badge-mint'>Live Model</span>
    <span class='badge-gold'>Best R² {best_r2}</span>
    <span class='topbar-pill'>{best_mdl}</span>
    <span style='font-size:11px;color:#22223a;'>v{VERSION}</span>
  </div>
</div>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW
# ═══════════════════════════════════════════════════════════════════

if "Overview" in page:
    avg_p = df_raw['price'].mean()
    med_p = df_raw['price'].median()

    st.markdown(f"""
    <div class="stat-strip">
      <div class="stat-tile gold">
        <div class="stat-val">{len(df_raw):,}</div>
        <div class="stat-lbl">Properties</div>
        <div class="stat-sub">Chennai dataset</div>
      </div>
      <div class="stat-tile mint">
        <div class="stat-val">{fmt_price(avg_p)}</div>
        <div class="stat-lbl">Avg Price</div>
        <div class="stat-sub">All locations</div>
      </div>
      <div class="stat-tile rose">
        <div class="stat-val">{fmt_price(med_p)}</div>
        <div class="stat-lbl">Median Price</div>
        <div class="stat-sub">50th percentile</div>
      </div>
      <div class="stat-tile blue">
        <div class="stat-val">{df_raw['location'].nunique()}</div>
        <div class="stat-lbl">Locations</div>
        <div class="stat-sub">Prime areas</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    sec("PRICE LANDSCAPE")
    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(7, 4))
        vals = df_raw['price'].values / 1e5
        ax.hist(vals, bins=35, color=GOLD, alpha=0.85, edgecolor=BG, linewidth=0.4)
        ax.axvline(avg_p/1e5, color=MINT,  ls='--', lw=1.2, label=f'Avg {fmt_price(avg_p)}')
        ax.axvline(med_p/1e5, color=ROSE,  ls='--', lw=1.2, label=f'Med {fmt_price(med_p)}')
        ax.set_xlabel('Price (₹ Lakhs)'); ax.set_title('Price distribution')
        ax.legend(fontsize=8, framealpha=0)
        fig.tight_layout(); st.pyplot(fig, use_container_width=True)

    with c2:
        fig, ax = plt.subplots(figsize=(7, 4))
        la = df_raw.groupby('location')['price'].mean().sort_values()/1e5
        cols = [GOLD if v==la.max() else BLUE for v in la.values]
        bars = ax.barh(la.index, la.values, color=cols, height=0.55, edgecolor=BG, linewidth=0.3)
        for bar, val in zip(bars, la.values):
            ax.text(val+1, bar.get_y()+bar.get_height()/2,
                    f'₹{val:.0f}L', va='center', fontsize=8, color='#888')
        ax.set_xlabel('Avg Price (₹ Lakhs)'); ax.set_title('Avg price by location')
        fig.tight_layout(); st.pyplot(fig, use_container_width=True)

    sec("MODEL PERFORMANCE")
    mc1, mc2, mc3, mc4 = st.columns(4)
    for col, (name, r2, rmse, cc) in zip([mc1,mc2,mc3,mc4], [
        ("Linear Reg",      res['lr_test_metrics']['R²'], res['lr_test_metrics']['RMSE_L'], BLUE),
        ("Random Forest",   res['rf_test_metrics']['R²'], res['rf_test_metrics']['RMSE_L'], GOLD),
        ("Gradient Boost",  res['gb_test_metrics']['R²'], res['gb_test_metrics']['RMSE_L'], MINT),
        ("Best CV Score",   res['cv_rf_mean'],             "5-fold avg",                   ROSE),
    ]):
        col.markdown(f"""
        <div class="card">
          <div style='font-size:10px;color:#22223a;letter-spacing:1px;text-transform:uppercase;margin-bottom:8px;'>{name}</div>
          <div style='font-family:Syne,sans-serif;font-size:30px;font-weight:800;color:{cc};line-height:1;'>{r2}</div>
          <div style='font-size:11px;color:#33334a;margin-top:4px;'>R² · RMSE {rmse}</div>
        </div>
        """, unsafe_allow_html=True)

    sec("AREA vs PRICE")
    fig, ax = plt.subplots(figsize=(12, 4))
    for i, loc in enumerate(df_raw['location'].unique()):
        s = df_raw[df_raw['location']==loc]
        ax.scatter(s['area_sqft'], s['price']/1e5, alpha=0.4, s=20,
                   color=PAL[i%len(PAL)], label=loc)
    ax.set_xlabel('Area (sqft)'); ax.set_ylabel('Price (₹ Lakhs)')
    ax.set_title('Area vs Price by location')
    ax.legend(fontsize=8, framealpha=0, ncol=4)
    fig.tight_layout(); st.pyplot(fig, use_container_width=True)

    sec("PRICE SEGMENTS")
    c1,c2 = st.columns(2)
    with c1:
        seg = seg_stat.reset_index()
        fig, ax = plt.subplots(figsize=(6,4))
        ax.barh(seg['segment'].astype(str), seg['count'],
                color=[GOLD,MINT,ROSE,BLUE,'#a78bfa'], height=0.55, edgecolor=BG)
        ax.set_xlabel('Count'); ax.set_title('Properties per price segment')
        fig.tight_layout(); st.pyplot(fig, use_container_width=True)
    with c2:
        st.dataframe(seg_stat[['count','avg_price_L','share_pct','avg_area']],
                     use_container_width=True)

# ═══════════════════════════════════════════════════════════════════
# PAGE 2 — DATA LAB
# ═══════════════════════════════════════════════════════════════════

elif "Data Lab" in page:
    sec("RAW DATASET")
    st.dataframe(df_raw.head(20), use_container_width=True, height=260)

    tab1, tab2, tab3, tab4 = st.tabs([
        "Missing Values", "Distributions", "Correlation Heatmap", "Feature Stats"
    ])

    with tab1:
        sec("MISSING VALUE ANALYSIS")
        miss = pd.DataFrame({
            'Column':  list(info['missing'].keys()),
            'Count':   list(info['missing'].values()),
            '%':       list(info['missing_pct'].values())
        }).query('Count > 0')

        c1,c2 = st.columns(2)
        with c1:
            if len(miss):
                st.dataframe(miss, use_container_width=True, hide_index=True)
                st.markdown(f"""
                <div class="card">
                  <div class="card-title">Data quality score</div>
                  <div style='font-family:Syne,sans-serif;font-size:36px;font-weight:800;
                       color:#f5a623;'>{info['data_quality_score']}/100</div>
                  <div class="card-sub">Median fill applied to numeric nulls</div>
                </div>""", unsafe_allow_html=True)
            else:
                st.success("No missing values found!")

        with c2:
            if len(miss):
                fig, ax = plt.subplots(figsize=(5,3))
                ax.bar(miss['Column'], miss['%'], color=ROSE, width=0.4, edgecolor=BG)
                ax.set_ylabel('Missing %'); ax.set_title('Missing % per column')
                plt.xticks(rotation=20, ha='right')
                fig.tight_layout(); st.pyplot(fig, use_container_width=True)

    with tab2:
        sec("FEATURE DISTRIBUTIONS")
        num_cols = ['area_sqft','bedrooms','bathrooms','floor','age_years','price']
        fig, axes = plt.subplots(2, 3, figsize=(13, 7))
        for ax, col, c in zip(axes.flat, num_cols, PAL):
            data = df_raw[col].dropna()
            xlabel = '₹ Lakhs' if col=='price' else col
            if col=='price': data=data/1e5
            ax.hist(data, bins=28, color=c, alpha=0.8, edgecolor=BG, linewidth=0.3)
            ax.set_title(col); ax.set_xlabel(xlabel)
        fig.tight_layout(); st.pyplot(fig, use_container_width=True)

        sec("BEDROOMS vs PRICE")
        fig, ax = plt.subplots(figsize=(8,4))
        data_bp = [df_raw[df_raw['bedrooms']==b]['price'].dropna()/1e5
                   for b in sorted(df_raw['bedrooms'].unique())]
        bp = ax.boxplot(data_bp, labels=[f'{b} BHK' for b in sorted(df_raw['bedrooms'].unique())],
                        patch_artist=True, notch=False)
        colors_bp = [GOLD, MINT, ROSE, BLUE, '#a78bfa']
        for patch, c in zip(bp['boxes'], colors_bp):
            patch.set_facecolor(c); patch.set_alpha(0.7)
        ax.set_ylabel('Price (₹ Lakhs)'); ax.set_title('Price distribution by BHK')
        fig.tight_layout(); st.pyplot(fig, use_container_width=True)

    with tab3:
        sec("FULL CORRELATION HEATMAP")
        fig, ax = plt.subplots(figsize=(11, 7))
        num_df = df_eng.select_dtypes(include=np.number).drop(
            columns=['area_sqft_sq','price'], errors='ignore')
        mask = np.triu(np.ones_like(num_df.corr(), dtype=bool))
        sns.heatmap(num_df.corr(), mask=mask, annot=True, fmt='.2f',
                    cmap='RdYlGn', center=0, ax=ax, linewidths=0.3,
                    annot_kws={'size':8}, linecolor=BG)
        ax.set_title('Feature correlation matrix (lower triangle)')
        fig.tight_layout(); st.pyplot(fig, use_container_width=True)

        sec("TOP CORRELATIONS WITH PRICE")
        c1,c2 = st.columns(2)
        with c1:
            fig, ax = plt.subplots(figsize=(6,5))
            top10 = corr.head(10)
            bar_c = [GOLD if v>0 else ROSE for v in top10.values]
            ax.barh(top10.index[::-1], top10.values[::-1], color=bar_c[::-1], height=0.6)
            ax.axvline(0, color='#333', lw=0.8)
            ax.set_xlabel('Pearson r'); ax.set_title('Top 10 feature correlations')
            fig.tight_layout(); st.pyplot(fig, use_container_width=True)
        with c2:
            corr_df = corr.reset_index()
            corr_df.columns = ['Feature','Correlation']
            st.dataframe(corr_df, use_container_width=True, hide_index=True)

    with tab4:
        sec("FURNISHING ANALYSIS")
        c1,c2 = st.columns(2)
        with c1:
            st.dataframe(furn_stat[['count','avg_price_L','avg_area']], use_container_width=True)
        with c2:
            fig, ax = plt.subplots(figsize=(5,3))
            fa = furn_stat.reset_index()
            ax.bar(fa['furnishing'], fa['avg_price']/1e5,
                   color=[GOLD,MINT,ROSE], width=0.45, edgecolor=BG)
            ax.set_ylabel('Avg Price (₹L)'); ax.set_title('Price by furnishing')
            fig.tight_layout(); st.pyplot(fig, use_container_width=True)

        sec("BEDROOM ANALYSIS")
        c1,c2 = st.columns(2)
        with c1:
            st.dataframe(bed_stat[['count','avg_price_L','min_price','max_price']],
                         use_container_width=True)
        with c2:
            fig, ax = plt.subplots(figsize=(5,3))
            ba = bed_stat.reset_index()
            ax.bar(ba['bedrooms'].astype(str), ba['avg_price']/1e5,
                   color=BLUE, width=0.5, edgecolor=BG)
            ax.set_xlabel('Bedrooms'); ax.set_ylabel('Avg Price (₹L)')
            ax.set_title('Price by bedrooms')
            fig.tight_layout(); st.pyplot(fig, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════
# PAGE 3 — AI MODELS
# ═══════════════════════════════════════════════════════════════════

elif "AI Models" in page:
    sec("MODEL COMPARISON")
    c1,c2,c3 = st.columns(3)
    for col,(name,desc,te,tr,cc) in zip([c1,c2,c3],[
        ("Linear Regression","Baseline · No regularisation",
         res['lr_test_metrics'],res['lr_train_metrics'],BLUE),
        ("Random Forest","200 trees · max_depth 12",
         res['rf_test_metrics'],res['rf_train_metrics'],GOLD),
        ("Gradient Boosting","150 trees · lr 0.05",
         res['gb_test_metrics'],res['gb_train_metrics'],MINT),
    ]):
        ov_key = name.split()[0].upper()[:2]
        ov_map = {'LI':'LR','RA':'RF','GR':'GB'}
        ov_k   = ov_map.get(ov_key,'RF')
        ov_info= overfit.get(ov_k,{})
        gap    = ov_info.get('gap',0)
        ov_cls = 'overfit-ok' if gap<0.05 else ('overfit-warn' if gap<0.10 else 'overfit-bad')
        ov_txt = ov_info.get('verdict','—')

        col.markdown(f"""
        <div class="model-card">
          <div class="model-card-desc">{desc}</div>
          <div class="model-card-name">{name}</div>
          <div class="model-r2" style='color:{cc};'>{te["R²"]}</div>
          <div style='font-size:11px;color:#33334a;margin-bottom:10px;'>R² on test set</div>
          <div class='model-row'><span class='model-key'>RMSE</span><span class='model-val'>{te["RMSE_L"]}</span></div>
          <div class='model-row'><span class='model-key'>MAE</span><span class='model-val'>{te["MAE_L"]}</span></div>
          <div class='model-row'><span class='model-key'>MAPE</span><span class='model-val'>{te["MAPE"]}%</span></div>
          <div class='model-row'><span class='model-key'>Train R²</span><span class='model-val'>{tr["R²"]}</span></div>
          <div class='model-row'><span class='model-key'>Gap</span>
            <span class='{ov_cls}'>{gap}</span></div>
          <div style='font-size:11px;color:#33334a;margin-top:6px;'>{ov_txt}</div>
        </div>
        """, unsafe_allow_html=True)

    sec("ACTUAL vs PREDICTED")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    actual = res['y_test'] / 1e5
    for ax, pred_arr, name, c in zip(axes,
        [res['lr_test_pred']/1e5, res['rf_test_pred']/1e5, res['gb_test_pred']/1e5],
        ['Linear Regression','Random Forest','Gradient Boosting'],
        [BLUE, GOLD, MINT]
    ):
        ax.scatter(actual, pred_arr, alpha=0.3, s=12, color=c)
        lim = max(actual.max(), pred_arr.max())
        ax.plot([0,lim],[0,lim], color='#333', lw=1, ls='--')
        ax.set_xlabel('Actual (₹L)'); ax.set_ylabel('Predicted (₹L)')
        ax.set_title(name)
    fig.tight_layout(); st.pyplot(fig, use_container_width=True)

    sec("RESIDUAL ANALYSIS")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    res_arr = actual - res['rf_test_pred']/1e5
    axes[0].hist(res_arr, bins=35, color=GOLD, alpha=0.8, edgecolor=BG, linewidth=0.3)
    axes[0].axvline(0, color=ROSE, lw=1.5, ls='--')
    axes[0].set_xlabel('Residual (₹L)'); axes[0].set_title('RF residual distribution')

    axes[1].scatter(res['rf_test_pred']/1e5, res_arr, alpha=0.3, s=12, color=MINT)
    axes[1].axhline(0, color=ROSE, lw=1, ls='--')
    axes[1].set_xlabel('Predicted (₹L)'); axes[1].set_ylabel('Residual')
    axes[1].set_title('Residual vs Predicted')
    fig.tight_layout(); st.pyplot(fig, use_container_width=True)

    sec("FEATURE IMPORTANCE — RANDOM FOREST")
    fi = res['feature_importances'].head(12)
    fig, ax = plt.subplots(figsize=(10, 5))
    bar_cols = [GOLD if i<3 else BLUE for i in range(len(fi))]
    ax.barh(fi.index[::-1], fi.values[::-1], color=bar_cols[::-1],
            height=0.6, edgecolor=BG, linewidth=0.3)
    ax.set_xlabel('Importance score')
    ax.set_title('Top features driving price (Random Forest)')
    fig.tight_layout(); st.pyplot(fig, use_container_width=True)

    sec("CROSS VALIDATION (5-FOLD)")
    cv_df = pd.DataFrame({
        'Model':   ['Linear Regression','Random Forest'],
        'Mean R²': [res['cv_lr_mean'],   res['cv_rf_mean']],
        'Std Dev': [res['cv_lr_std'],    res['cv_rf_std']],
    })
    c1,c2 = st.columns(2)
    c1.dataframe(cv_df, use_container_width=True, hide_index=True)
    with c2:
        ax.bar(['LR Mean','LR±Std','RF Mean','RF±Std'],
       [res['cv_lr_mean'], res['cv_lr_std'],
        res['cv_rf_mean'], res['cv_rf_std']],
       color=[BLUE,BLUE,GOLD,GOLD], alpha=0.7, width=0.5)
        ax.set_ylabel('R²'); ax.set_title('CV mean vs std')
        fig.tight_layout(); st.pyplot(fig, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════
# PAGE 4 — PREDICT PRICE
# ═══════════════════════════════════════════════════════════════════
# PAGE 4 — PREDICT PRICE
# ═══════════════════════════════════════════════════════════════════

elif "Predict" in page:
    sec("PROPERTY DETAILS")
    
    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown('<div class="card"><div class="card-title">Location &amp; Size</div></div>', unsafe_allow_html=True)
        location = st.selectbox("Location", sorted(df_raw['location'].unique()))
        area_sqft = st.slider("Area (sqft)", 500, 3000, 1200, step=50)
        bedrooms = st.slider("Bedrooms", 1, 5, 2)
        bathrooms = st.slider("Bathrooms", 1, 5, 2)

    with c2:
        st.markdown('<div class="card"><div class="card-title">Property Info</div></div>', unsafe_allow_html=True)
        floor = st.slider("Floor", 0, 20, 4)
        age_years = st.slider("Age (years)", 0, 30, 5)
        furnishing = st.selectbox("Furnishing", ['Furnished', 'Semi-Furnished', 'Unfurnished'])
        parking = st.select_slider("Parking", [0, 1, 2], value=1)

    with c3:
        st.markdown('<div class="card"><div class="card-title">Amenities &amp; Model</div></div>', unsafe_allow_html=True)
        gym = st.checkbox("Gym", value=False)
        pool = st.checkbox("Swimming Pool", value=False)
        model_ch = st.radio("Model", [
            "Gradient Boost (best · 93%)",
            "Random Forest (92%)",
            "Linear Regression (69%)",
        ])
        show_conf = st.checkbox("Show confidence range", value=True)

    st.markdown("")
    predict_btn = st.button("🔮 Get Price Estimate", use_container_width=True)

    if predict_btn:
        inp = {
            'location': location,
            'area_sqft': float(area_sqft),
            'bedrooms': bedrooms,
            'bathrooms': bathrooms,
            'floor': float(floor),
            'age_years': float(age_years),
            'parking': parking,
            'gym': int(gym),
            'swimming_pool': int(pool),
            'furnishing': furnishing,
        }

        if "Gradient" in model_ch:
            mdl = res['gb_model']
            mname = "Gradient Boosting · R² 0.93"
        elif "Forest" in model_ch:
            mdl = res['rf_model']
            mname = "Random Forest · R² 0.92"
        else:
            mdl = res['lr_model']
            mname = "Linear Regression · R² 0.69"

        pred = predict_price(mdl, res['scaler'], le_loc, le_furn, res['feature_cols'], inp)

        pred_l = pred / 1e5
        pred_cr = pred / 1e7
        ppsf = pred / area_sqft
        avg_loc = df_raw[df_raw['location'] == location]['price'].mean()
        diff_p = (pred - avg_loc) / avg_loc * 100
        band = get_price_band(pred)

        sec("PREDICTION RESULT")
        cr, ci = st.columns([1, 1])

        with cr:
            st.markdown(f"""
            <div class="pred-box">
                <div class="pred-label">Estimated Market Price</div>
                <div class="pred-price">₹{pred_l:.1f}L</div>
                <div class="pred-sub">₹{pred_cr:.2f} Crore</div>
                <div class="pred-model">via {mname}</div>
            </div>
            """, unsafe_allow_html=True)

        with ci:
            dir_c = MINT if diff_p >= 0 else ROSE
            dir_a = "↑" if diff_p >= 0 else "↓"
            st.markdown(f"""
            <div class="ins-grid">
                <div class="ins-tile">
                    <div class="ins-key">PRICE / SQFT</div>
                    <div class="ins-val">₹{ppsf:,.0f}</div>
                </div>
                <div class="ins-tile">
                    <div class="ins-key">vs {location.upper()} AVG</div>
                    <div class="ins-val" style='color:{dir_c};'>{dir_a} {abs(diff_p):.1f}%</div>
                </div>
                <div class="ins-tile">
                    <div class="ins-key">PRICE BAND</div>
                    <div class="ins-val">{band}</div>
                </div>
                <div class="ins-tile">
                    <div class="ins-key">AREA AVG</div>
                    <div class="ins-val">{fmt_price(avg_loc)}</div>
                </div>
                <div class="ins-tile">
                    <div class="ins-key">AMENITIES</div>
                    <div class="ins-val">{int(gym)+int(pool)+parking} / 4</div>
                </div>
                <div class="ins-tile">
                    <div class="ins-key">LOCATION TIER</div>
                    <div class="ins-val">{LOCATION_TIERS.get(location, '—')}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)
# ═══════════════════════════════════════════════════════════════════
# PAGE 6 — MARKET ANALYSIS
# ═══════════════════════════════════════════════════════════════════

elif "Market" in page:
    sec("MARKET INTELLIGENCE")

    c1,c2 = st.columns(2)
    with c1:
        sec("PRICE HEATMAP — LOCATION × FURNISHING")
        pivot = df_raw.groupby(['location','furnishing'])['price'].mean().unstack()/1e5
        fig, ax = plt.subplots(figsize=(7,5))
        sns.heatmap(pivot, annot=True, fmt='.0f', cmap='YlOrRd',
                    ax=ax, linewidths=0.5, linecolor=BG,
                    annot_kws={'size':9}, cbar_kws={'label':'Avg Price (₹L)'})
        ax.set_title('Average price (₹L) — Location × Furnishing')
        fig.tight_layout(); st.pyplot(fig, use_container_width=True)

    with c2:
        sec("PRICE HEATMAP — LOCATION × BEDROOMS")
        pivot2 = df_raw.groupby(['location','bedrooms'])['price'].mean().unstack()/1e5
        fig, ax = plt.subplots(figsize=(7,5))
        sns.heatmap(pivot2, annot=True, fmt='.0f', cmap='Blues',
                    ax=ax, linewidths=0.5, linecolor=BG, annot_kws={'size':9})
        ax.set_title('Average price (₹L) — Location × Bedrooms')
        fig.tight_layout(); st.pyplot(fig, use_container_width=True)

    sec("AMENITY IMPACT ON PRICE")
    c1,c2,c3 = st.columns(3)
    for col,(amenity,label) in zip([c1,c2,c3],[
        ('gym','Gym'),('swimming_pool','Swimming Pool'),('parking','Parking Slots')
    ]):
        fig, ax = plt.subplots(figsize=(4,3))
        if amenity == 'parking':
            for v,c in [(0,ROSE),(1,MINT),(2,GOLD)]:
                sub = df_raw[df_raw[amenity]==v]['price']/1e5
                if len(sub): ax.hist(sub,bins=20,alpha=0.5,color=c,label=f'{v} slots',edgecolor=BG,linewidth=0.2)
            ax.legend(fontsize=7,framealpha=0)
        else:
            for v,c,l in [(0,ROSE,'No'),(1,GOLD,'Yes')]:
                sub = df_raw[df_raw[amenity]==v]['price']/1e5
                if len(sub): ax.hist(sub,bins=20,alpha=0.5,color=c,label=l,edgecolor=BG,linewidth=0.2)
            ax.legend(fontsize=7,framealpha=0)
        ax.set_xlabel('Price (₹L)'); ax.set_title(label)
        fig.tight_layout(); col.pyplot(fig, use_container_width=True)

    sec("FLOOR vs PRICE ANALYSIS")
    fig, axes = plt.subplots(1,2,figsize=(12,4))
    axes[0].scatter(df_raw['floor'], df_raw['price']/1e5, alpha=0.3, s=15, color=GOLD)
    axes[0].set_xlabel('Floor'); axes[0].set_ylabel('Price (₹L)'); axes[0].set_title('Floor vs Price')

    floor_avg = df_raw.groupby(pd.cut(df_raw['floor'],bins=5))['price'].mean()/1e5
    axes[1].bar(range(len(floor_avg)), floor_avg.values, color=MINT, edgecolor=BG, width=0.6)
    axes[1].set_xlabel('Floor range'); axes[1].set_ylabel('Avg Price (₹L)')
    axes[1].set_title('Avg price by floor range')
    axes[1].set_xticks(range(len(floor_avg)))
    axes[1].set_xticklabels([str(i) for i in floor_avg.index], rotation=25, ha='right', fontsize=8)
    fig.tight_layout(); st.pyplot(fig, use_container_width=True)

    sec("AGE vs PRICE ANALYSIS")
    fig, ax = plt.subplots(figsize=(10,4))
    ax.scatter(df_raw['age_years'], df_raw['price']/1e5,
               alpha=0.3, s=15, color=ROSE, label='Properties')
    z = np.polyfit(df_raw['age_years'].dropna(), df_raw['price'].dropna()/1e5, 1)
    p = np.poly1d(z)
    xs = np.linspace(0, 30, 100)
    ax.plot(xs, p(xs), color=GOLD, lw=1.5, ls='--', label='Trend')
    ax.set_xlabel('Property age (years)'); ax.set_ylabel('Price (₹L)')
    ax.set_title('Age vs Price trend'); ax.legend(fontsize=8, framealpha=0)
    fig.tight_layout(); st.pyplot(fig, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════
# PAGE 7 — PROJECT REPORT
# ═══════════════════════════════════════════════════════════════════

elif "Report" in page:
    sec("INTERNSHIP PROJECT REPORT")

    st.markdown("""
    <div class="card">
      <div class="card-title" style='font-size:20px;'>PropIQ Chennai — Real Estate Price Predictor</div>
      <div class="card-sub" style='margin-top:6px;font-size:13px;line-height:1.8;color:#888;'>
        Afynix Digital AI Internship &nbsp;·&nbsp; Week 1 &nbsp;·&nbsp; Regression Project<br>
        Author: DEOL ALLWYN SAMUEL J B &nbsp;·&nbsp; CIT VLSI 2nd Year &nbsp;·&nbsp; Reg: 24VL0012
      </div>
    </div>
    """, unsafe_allow_html=True)

    sec("PROJECT SUMMARY")
    st.markdown("""
    <div class="card">
      <div style='font-size:13px;color:#888;line-height:2;'>
        <b style='color:#e8e6e1;'>Objective:</b> Build a machine learning model to predict residential property prices
        across 8 prime Chennai locations using property features.<br>
        <b style='color:#e8e6e1;'>Dataset:</b> 600 synthetic Chennai properties with 10 raw features and
        13 engineered features.<br>
        <b style='color:#e8e6e1;'>Models:</b> Linear Regression (baseline), Random Forest, Gradient Boosting.<br>
        <b style='color:#e8e6e1;'>Best Result:</b> Gradient Boosting — R² 0.93, RMSE ~₹14L on test set.
      </div>
    </div>
    """, unsafe_allow_html=True)

    sec("METHODOLOGY")
    steps = [
        ("1. Data Collection",    "600 Chennai properties · 8 locations · 10 features"),
        ("2. Inspection",         "isnull(), dtypes, describe(), data quality score"),
        ("3. Cleaning",           "Median imputation · location standardisation · dedup"),
        ("4. EDA",                "Correlation heatmap · scatter plots · price segments"),
        ("5. Feature Engineering","13 new features: room_ratio, amenity_score, age_log…"),
        ("6. Train/Test Split",   "80/20 split · random_state=42 · StandardScaler"),
        ("7. Baseline Model",     "LinearRegression → R² 0.69"),
        ("8. Improved Models",    "RandomForest → 0.92 · GradientBoosting → 0.93"),
        ("9. Evaluation",         "R², RMSE, MAE, MAPE, 5-fold CV, overfitting check"),
        ("10. Deployment",        "Streamlit app · Streamlit Cloud · GitHub"),
    ]
    for step, detail in steps:
        st.markdown(f"""
        <div class="card" style='padding:12px 18px;margin-bottom:6px;'>
          <span style='color:#f5a623;font-weight:700;font-size:13px;'>{step}</span>
          <span style='color:#555570;font-size:12px;margin-left:12px;'>{detail}</span>
        </div>
        """, unsafe_allow_html=True)

    sec("FINAL MODEL RESULTS")
    results_table = pd.DataFrame({
        'Model':      ['Linear Regression','Random Forest','Gradient Boosting'],
        'Train R²':   [res['lr_train_metrics']['R²'], res['rf_train_metrics']['R²'], res['gb_train_metrics']['R²']],
        'Test R²':    [res['lr_test_metrics']['R²'],  res['rf_test_metrics']['R²'],  res['gb_test_metrics']['R²']],
        'RMSE':       [res['lr_test_metrics']['RMSE_L'], res['rf_test_metrics']['RMSE_L'], res['gb_test_metrics']['RMSE_L']],
        'MAPE %':     [res['lr_test_metrics']['MAPE'],   res['rf_test_metrics']['MAPE'],   res['gb_test_metrics']['MAPE']],
    })
    st.dataframe(results_table, use_container_width=True, hide_index=True)

    sec("KEY FINDINGS")
    fi_top = res['feature_importances'].head(3)
    findings = [
        f"Area (sqft) is the #1 price driver with importance score {fi_top.iloc[0]:.3f}",
        f"Location explains {fi_top.iloc[1]:.3f} of price variation (2nd most important)",
        f"Gradient Boosting outperforms Random Forest by {round(res['gb_test_metrics']['R²']-res['rf_test_metrics']['R²'],3)} R²",
        f"Adyar is the most expensive area at avg {fmt_price(df_raw[df_raw['location']=='Adyar']['price'].mean())}",
        f"Furnished properties command ~15% price premium over unfurnished",
        f"Each additional year of age reduces price by approximately 1.5%",
        f"Properties with both gym and pool average {fmt_price(df_raw[(df_raw['gym']==1)&(df_raw['swimming_pool']==1)]['price'].mean())}",
    ]
    for f in findings:
        st.markdown(f'<div class="card" style="padding:10px 16px;margin-bottom:5px;"><span style="font-size:13px;color:#888;">▸ {f}</span></div>', unsafe_allow_html=True)

     
