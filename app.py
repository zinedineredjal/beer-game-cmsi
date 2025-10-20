# REDJAL Zinedine
# M1 CMSI
# simulation d'un jeu de biere 

from __future__ import annotations
import sys, subprocess, json, os, math
from pathlib import Path
from typing import Dict, Any, List
from dataclasses import dataclass

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# --- Streamlit (optionnel) ---
try:
    import streamlit as st  # type: ignore
    HAVE_STREAMLIT = True
except ModuleNotFoundError:
    st = None  # type: ignore
    HAVE_STREAMLIT = False

# --- Plotly (optionnel) ---
try:
    import plotly.express as px  # type: ignore
    import plotly.io as pio      # type: ignore
    HAVE_PLOTLY = True
except Exception:
    pio = None
    HAVE_PLOTLY = False

HERE = Path(__file__).parent
SIM_PATH = HERE / "beer_game_cmsi.py"
WEEKS_PER_MONTH = 4.33

# ============================
# Structures & fonctions pures
# ============================

@dataclass
class OpsParams:
    weekly_capacity: float = 500.0
    lead_time_weeks: int = 1
    downtime_pct: float = 0.0

@dataclass
class HRParams:
    n_sales: int = 2
    salary_monthly: float = 2200.0
    overhead_pct: float = 30.0

@dataclass
class FinParams:
    cust_terms_w: int = 2
    sup_terms_w: int = 2
    cash_init: float = 10_000.0
    wacc_annual: float = 0.10

def find_col(df: pd.DataFrame, names: List[str]) -> str:
    cols = {c.lower(): c for c in df.columns}
    for n in names:
        if n.lower() in cols: return cols[n.lower()]
    raise KeyError(f"Colonnes recherchées {names} non trouvées. Dispo: {list(df.columns)}")

def infer_served(df: pd.DataFrame) -> np.ndarray:
    cols = {c.lower(): c for c in df.columns}
    def pick(names: List[str]):
        for n in names:
            if n.lower() in cols: return cols[n.lower()]
        return None
    demand_col = pick(["demand","demande"])
    if demand_col is None:
        raise KeyError("Colonne demand/demande manquante")
    demand = df[demand_col].astype(float).values
    shipped_col = pick(["shipped","served","expedie","livre"])
    if shipped_col:
        return df[shipped_col].astype(float).values
    fr_col = pick(["fill_rate","service_level_week","service"])
    if fr_col:
        fr = df[fr_col].astype(float).values
        if fr.max() > 1: fr = fr/100.0
        return fr * demand
    backlog_col = pick(["backlog","retard"])
    if backlog_col:
        b = df[backlog_col].astype(float).values
        out, prev = np.zeros_like(demand), 0.0
        for t in range(len(demand)):
            out[t] = max(0.0, prev + demand[t] - b[t])
            prev = b[t]
        return out
    return demand

def compute_kpis(df: pd.DataFrame) -> Dict[str, Any]:
    demand = df[find_col(df, ["demand","demande"])].astype(float)
    order  = df[find_col(df, ["your_order","order","commande","ta_commande"])].astype(float)
    stock  = df[find_col(df, ["stock","on_hand","inventory"])].astype(float)
    backlog= df[find_col(df, ["backlog","retard","arrears"])].astype(float)
    try:
        fr_col = find_col(df, ["fill_rate","service_level_week","service"])
        fill_series = df[fr_col].astype(float)
        if fill_series.max() > 1: fill_series = fill_series/100
        fr = (fill_series * demand).sum() / max(1e-9, demand.sum())
    except Exception:
        fr = 1 - backlog.sum()/max(1e-9, demand.sum())
    vd = np.var(demand, ddof=1); vo = np.var(order, ddof=1)
    bw = (vo / vd) if vd > 0 else np.nan
    total_cost = 0.5*stock.sum() + backlog.sum()
    return {
        "Taux de service (%)": round(100*fr, 1),
        "Stock moyen": round(stock.mean(), 2),
        "Backlog moyen": round(backlog.mean(), 2),
        "Coût total (pondéré)": round(total_cost, 2),
        "Bullwhip ratio": round(bw, 2) if not np.isnan(bw) else float("nan"),
    }

# ============
# Visualisation
# ============

def _mpl_demand_vs_orders(df: pd.DataFrame):
    week = find_col(df, ["week","semaine","t","periode"])
    demand = find_col(df, ["demand","demande"])
    order  = find_col(df, ["your_order","order","commande","ta_commande"])
    fig = plt.figure()
    plt.plot(df[week], df[demand], label="Demande client", linewidth=2)
    plt.plot(df[week], df[order],  label="Commandes", linewidth=2)
    plt.title("Demande vs Commandes (effet bullwhip)")
    plt.xlabel("Semaine"); plt.ylabel("Quantité")
    plt.grid(True, linestyle="--", alpha=0.4); plt.legend()
    return fig

def _mpl_stock_backlog(df: pd.DataFrame):
    week = find_col(df, ["week","semaine","t","periode"])
    stock= find_col(df, ["stock","on_hand","inventory"])
    backlog=find_col(df, ["backlog","retard","arrears"])
    fig = plt.figure()
    plt.plot(df[week], df[stock],   label="Stock (on hand)", linewidth=2)
    plt.plot(df[week], df[backlog], label="Backlog (retard)", linewidth=2)
    plt.title("Stock et Backlog dans le temps")
    plt.xlabel("Semaine"); plt.ylabel("Unités")
    plt.grid(True, linestyle="--", alpha=0.4); plt.legend()
    return fig

def _mpl_fill_rate(df: pd.DataFrame):
    week = find_col(df, ["week","semaine","t","periode"])
    try:
        fr = df[find_col(df, ["fill_rate","service_level_week","service"])].astype(float)
    except Exception:
        fr = pd.Series([100.0]*len(df))
    if fr.max() <= 1: fr = fr*100
    fig = plt.figure()
    plt.plot(df[week], fr, label="Fill rate hebdo", linewidth=2)
    plt.title("Taux de service (fill rate) par semaine")
    plt.xlabel("Semaine"); plt.ylabel("Pourcentage")
    plt.grid(True, linestyle="--", alpha=0.4); plt.legend()
    return fig

def _px_demand_orders(df: pd.DataFrame):
    w = find_col(df, ["week","semaine","t","periode"])
    d = find_col(df, ["demand","demande"])
    o = find_col(df, ["your_order","order","commande","ta_commande"])
    dd = df.rename(columns={w:"Semaine", d:"Demande client", o:"Commandes"})
    fig = px.line(dd, x="Semaine", y=["Demande client","Commandes"], markers=True)
    fig.update_layout(margin=dict(l=0,r=0,t=10,b=0), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig

def _px_stock_backlog(df: pd.DataFrame):
    w = find_col(df, ["week","semaine","t","periode"])
    s = find_col(df, ["stock","on_hand","inventory"])
    b = find_col(df, ["backlog","retard","arrears"])
    dd = df.rename(columns={w:"Semaine", s:"Stock", b:"Backlog"})
    fig = px.line(dd, x="Semaine", y=["Stock","Backlog"], markers=True)
    fig.update_layout(margin=dict(l=0,r=0,t=10,b=0), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig

def _px_fill_rate(df: pd.DataFrame):
    w = find_col(df, ["week","semaine","t","periode"])
    try:
        fr = df[find_col(df, ["fill_rate","service_level_week","service"])].astype(float)
    except Exception:
        fr = pd.Series([100.0]*len(df))
    if fr.max() <= 1: fr = fr*100
    dd = pd.DataFrame({"Semaine": df[w], "Fill rate (%)": fr})
    fig = px.line(dd, x="Semaine", y="Fill rate (%)", markers=True)
    fig.update_layout(margin=dict(l=0,r=0,t=10,b=0), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig

# ---------- SAISONNALITÉ & MARKETING PARAMS ----------

def _build_seasonality(nweeks: int, model: str, amplitude_pct: float, phase: int) -> List[float]:
    amp = float(amplitude_pct)/100.0
    s = [1.0]*max(0, nweeks)
    if nweeks <= 0: return s
    if model == "Sinus" and amp > 0:
        for t in range(nweeks):
            s[t] = 1.0 + amp*math.sin(2*math.pi*(t+phase)/max(1, nweeks))
    elif model == "Paliers" and amp > 0:
        mid = nweeks//2
        for t in range(nweeks):
            s[t] = 1.0 + amp if abs(t-mid) <= nweeks//6 else 1.0 - amp
        if nweeks and phase % nweeks:
            k = phase % nweeks
            s = s[k:] + s[:k]
    return s

def write_marketing_params_ext(
    nweeks: int,
    apply_to_demand: bool,
    base_price: float,
    promo_pct: int,
    promo_start: int,
    promo_end: int,
    uplift_pub_pct: int,
    elasticity: float,
    season_model: str,
    season_amp_pct: int,
    season_phase: int,
) -> None:
    (HERE / "marketing_params.json").unlink(missing_ok=True)
    if not apply_to_demand or nweeks <= 0: return

    # Fenêtre promo inclusive [start, end] (indices humains)
    price_week = [float(base_price)] * nweeks
    s = max(0, int(promo_start) - 1)
    e = min(nweeks - 1, int(promo_end)   - 1)
    if e >= s:
        for t in range(s, e + 1):
            price_week[t] = float(base_price) * (1 - promo_pct/100.0)

    pub = [float(uplift_pub_pct/100.0)] * nweeks
    season = _build_seasonality(nweeks, season_model, season_amp_pct, season_phase)
    season_upl = [max(0.0, x - 1.0) for x in season]
    params = {
        "base_price": float(base_price),
        "elasticity": float(elasticity),
        "weekly_price": price_week,
        "weekly_uplift": pub,
        "weekly_seasonality": season,
        "weekly_season_uplift": season_upl,
    }
    (HERE / "marketing_params.json").write_text(json.dumps(params), encoding="utf-8")

# ---------- OPS / HR / FINANCE ----------

def _weekly_hr_cost(hr: HRParams) -> float:
    weekly = (hr.salary_monthly / WEEKS_PER_MONTH) * (1.0 + hr.overhead_pct/100.0)
    return weekly * hr.n_sales

def compute_ops_metrics(df: pd.DataFrame, ops: OpsParams) -> Dict[str, Any]:
    order_col = find_col(df, ["your_order","order","commande","ta_commande"])
    orders = df[order_col].astype(float).to_numpy()
    eff_cap = float(ops.weekly_capacity)*(1.0 - ops.downtime_pct/100.0)
    queue = 0.0; max_queue = 0.0; q_hist=[]; util_hist=[]
    for q in orders:
        queue += max(0.0, q - eff_cap)
        served_cap = min(eff_cap, q + max(0.0, queue))
        queue = max(0.0, queue - max(0.0, served_cap - q))
        max_queue = max(max_queue, queue)
        util_hist.append(min(1.0, (q/eff_cap) if eff_cap > 0 else 0.0))
        q_hist.append(queue)
    util_avg = float(np.mean(util_hist)) if util_hist else 0.0
    return {
        "Capacité effective": eff_cap,
        "Utilisation moyenne (%)": round(100*util_avg, 1),
        "File moyenne (u)": round(float(np.mean(q_hist)) if q_hist else 0.0, 2),
        "File max (u)": round(float(max_queue), 2),
        "Lead Time approx (sem)": round(((np.mean(q_hist)/eff_cap) if eff_cap > 0 else 0.0), 2),
        "_queue_series": q_hist,
        "_util_series": util_hist,
    }

def compute_finance(
    df: pd.DataFrame,
    base_price: float,
    promo_pct: int,
    promo_start: int,
    promo_end: int,
    unit_cost: float,
    ad_budget: float,
    hr: HRParams,
    fin: FinParams,
    served: np.ndarray,
) -> Dict[str, Any]:
    n = len(served)
    price = np.full(n, float(base_price))
    # Fenêtre promo inclusive [start, end] (indices humains)
    ps = max(0, int(promo_start) - 1)
    pe = min(n - 1, int(promo_end)   - 1)
    if pe >= ps:
        price[ps:pe+1] = float(base_price) * (1 - promo_pct/100.0)

    revenue = price * served
    order_col = find_col(df, ["your_order","order","commande","ta_commande"])
    purchases_u = df[order_col].astype(float).to_numpy()
    purchases = purchases_u * float(unit_cost)

    cash_in = np.zeros(n); cash_out_sup = np.zeros(n)
    for t in range(n):
        if t - fin.cust_terms_w >= 0: cash_in[t]     = revenue[t - fin.cust_terms_w]
        if t - fin.sup_terms_w  >= 0: cash_out_sup[t]= purchases[t - fin.sup_terms_w]

    hr_cost_w = _weekly_hr_cost(hr)
    mkt_cost_w = float(ad_budget)
    kpi = compute_kpis(df)
    op_cost_total = float(kpi.get("Coût total (pondéré)", 0.0))
    op_cost_w = op_cost_total / max(1, n)

    cash = [fin.cash_init]; cash_flow_hist=[]
    for t in range(n):
        out = cash_out_sup[t] + hr_cost_w + mkt_cost_w + op_cost_w
        cf = cash_in[t] - out
        cash.append(cash[-1] + cf)
        cash_flow_hist.append(cf)

    stock_col = find_col(df, ["stock","on_hand","inventory"])
    stock_val = df[stock_col].astype(float).to_numpy() * float(unit_cost)
    AR = np.zeros(n); AP = np.zeros(n)
    for t in range(n):
        AR[t] = sum(revenue[max(0, t - fin.cust_terms_w + 1): t + 1]) - cash_in[t]
        AP[t] = sum(purchases[max(0, t - fin.sup_terms_w  + 1): t + 1]) - cash_out_sup[t]
    BFR = AR + stock_val - AP

    sales_total = float(np.sum(revenue))
    gross_profit = float(np.sum((price - float(unit_cost)) * served))
    hr_total = hr_cost_w * n; mkt_total = mkt_cost_w * n; op_total = op_cost_w * n
    ebit = gross_profit - hr_total - mkt_total - op_total
    margin_rate = (gross_profit / sales_total) if sales_total > 0 else 0.0
    ros = (ebit / sales_total) if sales_total > 0 else 0.0
    return {
        "CA total (€)": round(sales_total, 2),
        "Marge brute (€)": round(gross_profit, 2),
        "EBIT (€)": round(ebit, 2),
        "Taux de marge brute (%)": round(100*margin_rate, 1),
        "ROS (%)": round(100*ros, 1),
        "Cash final (€)": round(float(cash[-1]), 2),
        "BFR moyen (€)": round(float(np.mean(BFR)), 2),
        "_cash_series": cash[1:],
        "_bfr_series": BFR.tolist(),
        "_cf_series": cash_flow_hist,
    }

# =====================
# Helpers mise en forme
# =====================

def _fmt(n, decimals: int = 0) -> str:
    try: n = float(n)
    except Exception: return str(n)
    s = f"{n:,.{decimals}f}"
    return s.replace(",", " ").replace(".", ",")

def _fmt_k(n: float, decimals: int = 0) -> str:
    try: n = float(n)
    except Exception: return str(n)
    if abs(n) >= 10_000: return _fmt(n/1000, 1) + " k"
    return _fmt(n, decimals)

def _dark_button_styles():
    st.markdown("""
    <style>
    html, body, .stApp { background-color:#0B0F19; color:#FFFFFF; }
    div.stButton > button {
        background:#1F2937; color:#FFFFFF; border:1px solid #374151;
        border-radius:10px; transition:background .15s, border-color .15s, transform .02s;
        box-shadow:0 1px 0 rgba(255,255,255,.05) inset;
    }
    div.stButton > button:hover { background:#374151; border-color:#4B5563; }
    div.stButton > button:active{ background:#111827; border-color:#6B7280; transform:translateY(1px); }
    button[kind="primary"]{ color:#FFFFFF !important; border:1px solid rgba(255,255,255,.08) !important; }
    button[kind="primary"]:hover{ filter:brightness(1.05); }
    button[kind="primary"]:active{ filter:brightness(.95); }
    div.stDownloadButton > button {
        background:#1F2937 !important; color:#FFFFFF !important; border:1px solid #374151 !important; border-radius:10px !important;
    }
    div.stDownloadButton > button:hover { background:#374151 !important; border-color:#4B5563 !important; }
    .kpi-bar{ position:sticky; top:0; z-index:5; background:#0B0F19; padding:10px 0 6px; border-bottom:1px solid #1F2937 }
    .kcard{ background:#111827; border-radius:16px; padding:14px 16px; box-shadow:0 1px 3px rgba(0,0,0,.5)}
    .kval{ font-size:26px;font-weight:700;margin:0;color:#FFFFFF }
    .klabel{ color:#9CA3AF;margin:0 }
    [data-testid="stMetricValue"] > div { overflow:visible !important; white-space:normal !important; }
    [data-testid="stMetricValue"]{ font-size:28px !important; font-weight:800; color:#FFFFFF }
    [data-testid="stMetricDelta"] svg{ display:none }
    .stDataFrame thead tr th { background:#111827 !important; color:#E5E7EB !important; }
    .stDataFrame tbody tr { color:#FFFFFF; }
    </style>
    """, unsafe_allow_html=True)

def _enable_dark_theme():
    if HAVE_PLOTLY and pio is not None:
        pio.templates.default = "plotly_dark"
    plt.rcParams.update({
        "figure.facecolor": "none","axes.facecolor": "none","savefig.facecolor":"none",
        "text.color":"#FFFFFF","axes.labelcolor":"#FFFFFF","axes.edgecolor":"#374151",
        "xtick.color":"#D1D5DB","ytick.color":"#D1D5DB","grid.color":"#374151",
    })

def card(title: str, body_fn):
    st.markdown(f"### {title}")
    try:
        with st.container(border=True): body_fn()
    except TypeError:
        with st.container(): body_fn()

from contextlib import contextmanager
@contextmanager
def busy(msg="Calcul en cours…"):
    with st.spinner(msg): yield
    st.toast("Terminé ✅")

# Cache de lecture CSV basé sur mtime (évite les vieux fichiers)
if HAVE_STREAMLIT:
    @st.cache_data(show_spinner=False)
    def _read_csv_cached(p: Path, mtime: float) -> pd.DataFrame:
        return pd.read_csv(p)

# ==================================
# Helpers état global & reset
# ==================================

WIDGET_KEYS = {
    "base_price","unit_cost","promo_pct","promo_range","ad_budget",
    "apply_to_demand","elasticity","uplift_pub_pct",
    "season_model","season_amp_pct","season_phase",
    "weekly_capacity","downtime_pct","lead_time_weeks",
    "n_sales","salary_monthly","overhead_pct",
    "cust_terms_w","sup_terms_w","cash_init","wacc_annual",
    "mode","weeks","decision",
}

DEFAULTS_ZERO = {
    "base_price":0.0,"unit_cost":0.0,"promo_pct":0,"promo_range":(1,1),"ad_budget":0.0,
    "apply_to_demand":False,"elasticity":-1.0,"uplift_pub_pct":0,
    "season_model":"Aucune","season_amp_pct":0,"season_phase":0,
    "weekly_capacity":0.0,"downtime_pct":0,"lead_time_weeks":0,
    "n_sales":0,"salary_monthly":0.0,"overhead_pct":0.0,
    "cust_terms_w":0,"sup_terms_w":0,"cash_init":0.0,"wacc_annual":0.0,
    "mode":"BASIC","weeks":20,"decision":"Automatique (recommandée)",
}
DEFAULTS_NORMAL = {
    "base_price":400.0,"unit_cost":200.0,"promo_pct":0,"promo_range":(1,1),"ad_budget":0.0,
    "apply_to_demand":False,"elasticity":-1.0,"uplift_pub_pct":0,
    "season_model":"Aucune","season_amp_pct":0,"season_phase":0,
    "weekly_capacity":500.0,"downtime_pct":0,"lead_time_weeks":1,
    "n_sales":2,"salary_monthly":2200.0,"overhead_pct":30.0,
    "cust_terms_w":2,"sup_terms_w":2,"cash_init":10_000.0,"wacc_annual":10.0,
    "mode":"BASIC","weeks":20,"decision":"Automatique (recommandée)",
}

def _init_defaults(force_zero: bool):
    if st.session_state.get("_initialized_defaults"): return
    base = DEFAULTS_ZERO if force_zero else DEFAULTS_NORMAL
    for k, v in base.items(): st.session_state[k] = v
    st.session_state.orders = []; st.session_state.week = 1
    st.session_state.last_df = None; st.session_state.last_validated_week = 0
    st.session_state._initialized_defaults = True

def _reset_all(to_zero: bool):
    base = DEFAULTS_ZERO if to_zero else DEFAULTS_NORMAL
    for k in WIDGET_KEYS:
        if k in base: st.session_state[k] = base[k]
    st.session_state.orders = []; st.session_state.week = 1
    st.session_state.last_df = None; st.session_state.last_validated_week = 0
    for which in ("basic","erp"):
        (HERE / f"results_beer_cmsi_{which}.csv").unlink(missing_ok=True)
    st.toast("Réinitialisation complète effectuée ✅")
    try: st.cache_data.clear()
    except Exception: pass

# =====================
# Streamlit UI (si dispo)
# =====================

def app_streamlit() -> None:
    st.set_page_config(page_title="Beer Game CMSI", layout="wide")
    _enable_dark_theme(); _dark_button_styles()

    with st.sidebar:
        st.markdown("### ⚙️ Démarrage")
        force_zero = st.toggle("Démarrer avec tous les paramètres à 0", value=False)
        if st.button("🧹 Reset (tout remettre à zéro)"):
            _reset_all(to_zero=True); st.rerun()
        if st.button("♻️ Reset (valeurs par défaut)"):
            _reset_all(to_zero=False); st.rerun()

    _init_defaults(force_zero)

    st.sidebar.header("Paramètres")
    mode = st.sidebar.radio("Mode d'information", ["BASIC","ERP"], key="mode")
    weeks = st.sidebar.slider("Horizon (semaines)", 10, 40, 20, 1, key="weeks")
    decision = st.sidebar.radio("Prise de décision",
        ["Automatique (recommandée)","Manuelle (saisie)","Manuelle (pas-à-pas)"], key="decision")

    # Marketing
    st.sidebar.header("Marketing (P&L rapide)")
    base_price = st.sidebar.number_input("Prix unitaire (€)", 0.0, 1000.0, st.session_state["base_price"], 0.5, key="base_price")
    unit_cost = st.sidebar.number_input("Coût unitaire (€)", 0.0, 1000.0, st.session_state["unit_cost"], 0.5, key="unit_cost")
    promo_pct = st.sidebar.slider("Promo %", 0, 80, st.session_state["promo_pct"], key="promo_pct")
    promo_start, promo_end = st.sidebar.slider("Semaines promo (début, fin)", 1, weeks, st.session_state.get("promo_range",(1,1)), key="promo_range")
    ad_budget = st.sidebar.number_input("Budget pub / semaine (€)", 0.0, 1_000_000.0, st.session_state["ad_budget"], 50.0, key="ad_budget")
    apply_to_demand = st.sidebar.checkbox("Appliquer l'uplift à la demande (patch simu)", value=st.session_state["apply_to_demand"], key="apply_to_demand")
    elasticity = st.sidebar.number_input("Elasticité prix (négative)", value=st.session_state["elasticity"], step=0.1, key="elasticity")
    uplift_pub_pct = st.sidebar.slider("Uplift pub %", 0, 50, st.session_state["uplift_pub_pct"], key="uplift_pub_pct")

    # Saisonnalité
    st.sidebar.header("Saisonnalité")
    season_model = st.sidebar.selectbox("Modèle", ["Aucune","Sinus","Paliers"], index=["Aucune","Sinus","Paliers"].index(st.session_state["season_model"]), key="season_model")
    season_amp_pct = st.sidebar.slider("Amplitude %", 0, 100, st.session_state["season_amp_pct"], key="season_amp_pct")
    season_phase = st.sidebar.number_input("Phase (semaines)", value=st.session_state["season_phase"], step=1, key="season_phase")

    # Capacités & Files
    st.sidebar.header("Capacités & Files")
    weekly_capacity = st.sidebar.number_input("Capacité hebdo (u)", 0.0, 1_000_000.0, st.session_state["weekly_capacity"], 10.0, key="weekly_capacity")
    downtime_pct = st.sidebar.slider("Maintenance (indispo %)", 0, 100, int(st.session_state["downtime_pct"]), key="downtime_pct")
    lead_time_weeks = st.sidebar.number_input("Lead time (sem)", 0, 52, int(st.session_state["lead_time_weeks"]), key="lead_time_weeks")

    # RH
    st.sidebar.header("RH / Commerciaux")
    n_sales = st.sidebar.number_input("Effectif commerciaux", 0, 500, int(st.session_state["n_sales"]), key="n_sales")
    salary_monthly = st.sidebar.number_input("Salaire brut/mois (€)", 0.0, 20_000.0, float(st.session_state["salary_monthly"]), 50.0, key="salary_monthly")
    overhead_pct = st.sidebar.slider("Charges patronales %", 0, 100, int(st.session_state["overhead_pct"]), key="overhead_pct")

    # Finance
    st.sidebar.header("Finance")
    cust_terms_w = st.sidebar.number_input("Encaissement clients (sem)", 0, 26, int(st.session_state["cust_terms_w"]), key="cust_terms_w")
    sup_terms_w  = st.sidebar.number_input("Paiement fournisseurs (sem)", 0, 26, int(st.session_state["sup_terms_w"]),  key="sup_terms_w")
    cash_init    = st.sidebar.number_input("Cash initial (€)", 0.0, 1_000_000.0, float(st.session_state["cash_init"]), 100.0, key="cash_init")
    wacc_annual  = st.sidebar.number_input("WACC annuel (%)", 0.0, 50.0, float(st.session_state["wacc_annual"]), 0.1, key="wacc_annual")

    ops = OpsParams(float(weekly_capacity), int(lead_time_weeks), float(downtime_pct))
    hrp = HRParams(int(n_sales), float(salary_monthly), float(overhead_pct))
    finp = FinParams(int(cust_terms_w), int(sup_terms_w), float(cash_init), float(wacc_annual)/100.0)

    def write_marketing_params(nweeks: int) -> None:
        write_marketing_params_ext(
            nweeks, bool(apply_to_demand), float(base_price),
            int(promo_pct), int(promo_start), int(promo_end),
            int(uplift_pub_pct), float(elasticity),
            season_model, int(season_amp_pct), int(season_phase),
        )

    def ui_load_results(which: str) -> pd.DataFrame:
        csv = HERE / f"results_beer_cmsi_{which}.csv"
        if not csv.exists():
            st.error(f"Fichier {csv.name} introuvable. Lance la simulation {which.upper()} d'abord.")
            st.stop()
        mtime = csv.stat().st_mtime
        return _read_csv_cached(csv, mtime)

    def ui_run_sim(total_weeks: int, mode: str, orders_so_far: List[str], stop_at: int | None = None):
        code = "1" if str(mode).upper().startswith("B") else "2"
        lines = (orders_so_far or []) + ([] if stop_at else [""] * max(0, total_weeks - len(orders_so_far)))
        user_in = code + "\n" + "\n".join(lines) + "\n"
        env = dict(os.environ)
        if stop_at: env["CMSI_WEEKS"] = str(stop_at)
        else: env.pop("CMSI_WEEKS", None)

        completed = subprocess.run(
            [sys.executable, str(SIM_PATH)],
            input=user_in.encode("utf-8"), cwd=HERE, capture_output=True, env=env,
        )
        which = "basic" if code == "1" else "erp"
        csv_path = HERE / f"results_beer_cmsi_{which}.csv"
        if completed.returncode != 0 or not csv_path.exists():
            stdout = completed.stdout.decode("utf-8","ignore"); stderr = completed.stderr.decode("utf-8","ignore")
            raise RuntimeError(f"Simulation {which.upper()} échouée (code={completed.returncode}).\n\n=== STDOUT ===\n{stdout}\n\n=== STDERR ===\n{stderr}")

        df = pd.read_csv(csv_path)
        if stop_at is not None and len(df) > stop_at: df = df.iloc[:stop_at].copy()
        try:
            wcol = find_col(df, ["week","semaine","t","periode"])
            df[wcol] = np.arange(1, len(df)+1)
        except Exception:
            pass
        try: st.cache_data.clear()
        except Exception: pass
        return df, completed

    colL, colR = st.columns([1,1])

    with colL:
        st.subheader("1) Lancer la simulation")
        if not SIM_PATH.exists():
            st.error(f"Script introuvable: {SIM_PATH}"); st.stop()

        if st.session_state["decision"] == "Manuelle (pas-à-pas)":
            st.markdown("**Mode pas-à-pas** : semaine N → calcul jusqu’à N, puis tu décides N+1.")
            w = int(st.session_state.get("week",1))
            q = st.text_input(f"Commande semaine {w} (vide = suggestion)", key=f"q_{w}")
            cA, cB, cC = st.columns(3)

            if cA.button("✅ Valider cette semaine", type="primary"):
                if st.session_state.get("last_validated_week",0) >= w:
                    st.info(f"La semaine {w} est déjà validée.")
                else:
                    write_marketing_params(w)
                    q_clean = q.strip()
                    if q_clean != "":
                        try:
                            qv = int(float(q_clean)); q_clean = str(max(0, qv))
                        except Exception:
                            q_clean = ""
                    orders = st.session_state.get("orders",[]) + [q_clean]
                    try:
                        with busy("Simulation…"):
                            df, _ = ui_run_sim(int(weeks), mode, orders, stop_at=w)
                    except Exception as e:
                        st.error(str(e))
                    else:
                        real_col = find_col(df, ["your_order","order","commande","ta_commande"])
                        real_order = str(int(float(df[real_col].iloc[-1])))
                        orders[-1] = real_order
                        st.session_state.orders = orders
                        st.session_state.last_df = df
                        st.session_state.last_validated_week = w
                        st.session_state.week = min(int(weeks), w+1)
                        st.success(f"Semaine {w} exécutée. Commande appliquée = **{real_order}**.")
                        st.dataframe(df.tail(1))

            if cB.button("➡️ Semaine suivante"):
                st.session_state.week = min(int(weeks), int(st.session_state.get("week",1))+1); st.rerun()

            if cC.button("🏁 Terminer jusqu'à la fin (auto)"):
                write_marketing_params(int(weeks))
                try:
                    with busy("Simulation complète…"):
                        df, _ = ui_run_sim(int(weeks), mode, st.session_state.get("orders",[]), stop_at=None)
                except Exception as e:
                    st.error(str(e))
                else:
                    st.session_state.last_df = df
                    st.session_state.orders = df[find_col(df, ["your_order","order","commande","ta_commande"])].astype(int).astype(str).tolist()
                    st.session_state.last_validated_week = int(weeks)
                    st.session_state.week = int(weeks)
                    st.success("Simulation complétée. Va à droite pour analyser.")

            st.caption("Décisions validées : " + (" | ".join((x if x != "" else "Enter") for x in st.session_state.get("orders",[])) or "aucune"))

        else:
            manual_orders = None
            if st.session_state["decision"] == "Manuelle (saisie)":
                st.markdown("**Saisies manuelles** — vide = suggestion (Enter).")
                init_df = pd.DataFrame({"Semaine": list(range(1, int(weeks)+1)), "Commande": [""]*int(weeks)})
                manual_df = st.data_editor(
                    init_df, use_container_width=True, num_rows="fixed",
                    column_config={"Commande": st.column_config.TextColumn(help="Entier ≥ 0 ou vide pour suggestion")},
                )
                manual_orders = [str(x).strip() for x in manual_df["Commande"].to_list()]

            if st.button(f"▶︎ Lancer {mode}", type="primary"):
                write_marketing_params(int(weeks))
                code = "1" if str(mode).upper().startswith("B") else "2"
                if str(decision).startswith("Auto"):
                    lines = [""] * int(weeks)
                else:
                    lines = []
                    for v in (manual_orders or []):
                        if v == "":
                            lines.append("")
                        else:
                            try:
                                qv = int(float(v)); lines.append(str(max(0, qv)))
                            except Exception:
                                lines.append("")
                    if len(lines) < int(weeks):
                        lines += [""]*(int(weeks)-len(lines))
                    elif len(lines) > int(weeks):
                        lines = lines[:int(weeks)]

                user_in = code + "\n" + "\n".join(lines) + "\n"
                with busy("Simulation…"):
                    completed = subprocess.run(
                        [sys.executable, str(SIM_PATH)],
                        input=user_in.encode("utf-8"), cwd=HERE, capture_output=True,
                    )
                try: st.cache_data.clear()
                except Exception: pass

                with st.expander("Console du simulateur (stdout/stderr)"):
                    st.code(completed.stdout.decode("utf-8", errors="ignore"))
                    err = completed.stderr.decode("utf-8", errors="ignore")
                    if err.strip():
                        st.error("stderr :"); st.code(err)

                which = "basic" if str(mode).upper().startswith("B") else "erp"
                csv = HERE / f"results_beer_cmsi_{which}.csv"
                if csv.exists():
                    from datetime import datetime
                    mtime = datetime.fromtimestamp(csv.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
                    st.success(f"✅ {csv.name} mis à jour • {mtime}")
                    st.dataframe(pd.read_csv(csv).head())
                else:
                    st.error(f"⛔ CSV attendu introuvable : {csv.name}")

    with colR:
        st.subheader("2) Charger & analyser")
        tab_kpi, tab_ops, tab_fin, tab_plots, tab_files = st.tabs(["📊 KPI","⚙️ Opérations","💶 Finance","📈 Courbes","⬇️ Fichiers"])

        if st.button("Charger les résultats", type="primary"):
            which = "basic" if st.session_state["mode"] == "BASIC" else "erp"
            df = ui_load_results(which)

            kpi = compute_kpis(df)
            served = infer_served(df)
            n = len(served)

            ps, pe = max(1, int(st.session_state["promo_range"][0])) - 1, min(n, int(st.session_state["promo_range"][1]))
            price = np.full(n, float(st.session_state["base_price"]), dtype=float)
            if pe-1 >= ps:  # inclusive
                price[ps:pe] = float(st.session_state["base_price"]) * (1 - int(st.session_state["promo_pct"])/100.0)

            revenue = float((price * served).sum())
            gross   = float(((price - float(st.session_state["unit_cost"])) * served).sum())
            mkt_cost= float(st.session_state["ad_budget"] * n)
            op_cost = float(kpi.get("Coût total (pondéré)", kpi.get("total_cost", 0.0)))
            profit_op = gross - mkt_cost - op_cost

            st.markdown('<div class="kpi-bar">', unsafe_allow_html=True)
            c1,c2,c3,c4 = st.columns(4)
            c1.markdown(f'<div class="kcard"><p class="klabel">CA (€)</p><p class="kval">{_fmt_k(revenue)}</p></div>', unsafe_allow_html=True)
            c2.markdown(f'<div class="kcard"><p class="klabel">Marge (€)</p><p class="kval">{_fmt_k(gross)}</p></div>', unsafe_allow_html=True)
            c3.markdown(f'<div class="kcard"><p class="klabel">Coûts mkt (€)</p><p class="kval">{_fmt_k(mkt_cost)}</p></div>', unsafe_allow_html=True)
            c4.markdown(f'<div class="kcard"><p class="klabel">Bullwhip</p><p class="kval">{kpi["Bullwhip ratio"]}</p></div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

            with st.expander("🔎 Chercher la meilleure fenêtre promo (2 semaines)"):
                best = None
                for s in range(1, n):
                    start = s - 1; end = start + 2
                    if end > n: continue
                    price_try = np.full(n, float(st.session_state["base_price"]))
                    price_try[start:end] = float(st.session_state["base_price"]) * (1 - int(st.session_state["promo_pct"])/100.0)
                    gross_try = float(((price_try - float(st.session_state["unit_cost"])) * served).sum())
                    mkt_cost_try = float(st.session_state["ad_budget"] * 2)
                    profit_try = gross_try - mkt_cost_try - op_cost
                    if (best is None) or (profit_try > best[0]): best = (profit_try, s, s+1)
                if best is not None:
                    st.write(f"💡 Profit max estimé : **{best[0]:,.0f} €** en promo **semaines {best[1]}–{best[2]}**.")
                else:
                    st.info("Pas assez de semaines pour une fenêtre de 2 semaines.")

            ops_metrics = compute_ops_metrics(df, ops)
            fin_metrics = compute_finance(
                df, float(st.session_state["base_price"]), int(st.session_state["promo_pct"]),
                int(st.session_state["promo_range"][0]), int(st.session_state["promo_range"][1]),
                float(st.session_state["unit_cost"]), float(st.session_state["ad_budget"]),
                hrp, finp, served
            )

            with tab_kpi:
                def _body():
                    df_k = pd.DataFrame(kpi, index=[0]).T.rename(columns={0: st.session_state["mode"]})
                    st.dataframe(df_k.style.format("{:.2f}"), use_container_width=True)
                    st.metric("Profit opérationnel simplifié (€) (hors RH)", _fmt_k(profit_op))
                card("KPI – " + st.session_state["mode"], _body)

            with tab_ops:
                def _body():
                    c1,c2,c3 = st.columns(3)
                    c1.metric("Utilisation cap. (%)", ops_metrics["Utilisation moyenne (%)"])
                    c2.metric("File max (u)", ops_metrics["File max (u)"])
                    c3.metric("Lead Time approx (sem)", ops_metrics["Lead Time approx (sem)"])
                    with st.expander("📈 Détails Files & Utilisation"):
                        if HAVE_PLOTLY:
                            st.plotly_chart(px.line(pd.DataFrame({"File (u)": ops_metrics["_queue_series"]})), use_container_width=True)
                            st.plotly_chart(px.line(pd.DataFrame({"Utilisation (%)":[u*100 for u in ops_metrics["_util_series"]]})), use_container_width=True)
                        else:
                            fig3 = plt.figure(); plt.plot(ops_metrics["_queue_series"]); plt.title("File d'attente (u)"); plt.grid(True, linestyle="--", alpha=0.4); st.pyplot(fig3, clear_figure=True)
                            fig4 = plt.figure(); plt.plot([u*100 for u in ops_metrics["_util_series"]]); plt.title("Utilisation capacité (%)"); plt.grid(True, linestyle="--", alpha=0.4); st.pyplot(fig4, clear_figure=True)
                card("⚙️ Opérations (estimations)", _body)

            with tab_fin:
                def _body():
                    c1,c2,c3,c4 = st.columns(4)
                    c1.metric("EBIT (avec RH & mkt)", _fmt_k(fin_metrics["EBIT (€)"]))
                    c2.metric("Cash final (€, est.)", _fmt_k(fin_metrics["Cash final (€)"]))
                    c3.metric("Taux de marge brute (%)", _fmt_k(fin_metrics["Taux de marge brute (%)"]))
                    c4.metric("ROS (%)", _fmt_k(fin_metrics["ROS (%)"]))
                    with st.expander("📈 Trésorerie & BFR (est.)"):
                        if HAVE_PLOTLY:
                            st.plotly_chart(px.line(pd.DataFrame({"Cash (€)": fin_metrics["_cash_series"]})), use_container_width=True)
                            st.plotly_chart(px.line(pd.DataFrame({"BFR (€)":  fin_metrics["_bfr_series"]})),  use_container_width=True)
                        else:
                            fig = plt.figure(); plt.plot(fin_metrics["_cash_series"]); plt.title("Trésorerie hebdomadaire (est.)"); plt.grid(True, linestyle="--", alpha=0.4); st.pyplot(fig, clear_figure=True)
                            fig2= plt.figure(); plt.plot(fin_metrics["_bfr_series"]);  plt.title("BFR (est.)"); plt.grid(True, linestyle="--", alpha=0.4); st.pyplot(fig2, clear_figure=True)
                card("💶 Finance (estimations)", _body)

            with tab_plots:
                def _body():
                    if HAVE_PLOTLY:
                        st.plotly_chart(_px_demand_orders(df), use_container_width=True)
                        st.plotly_chart(_px_stock_backlog(df), use_container_width=True)
                        st.plotly_chart(_px_fill_rate(df), use_container_width=True)
                    else:
                        st.pyplot(_mpl_demand_vs_orders(df), clear_figure=True)
                        st.pyplot(_mpl_stock_backlog(df), clear_figure=True)
                        st.pyplot(_mpl_fill_rate(df), clear_figure=True)
                card("📈 Courbes principales", _body)

            with tab_files:
                def _body():
                    csv_bytes = df.to_csv(index=False).encode("utf-8")
                    st.download_button("⬇️ Télécharger le CSV", csv_bytes, file_name=f"results_beer_cmsi_{which}.csv", mime="text/csv")
                card("Exports", _body)

    st.write("---")
    st.subheader("3) Comparatif BASIC vs ERP (KPI + Bullwhip)")
    if st.button("Charger BASIC & ERP", type="primary"):
        df_b = ui_load_results("basic"); df_e = ui_load_results("erp")
        k_b, k_e = compute_kpis(df_b), compute_kpis(df_e)
        comp_df = pd.DataFrame([k_b, k_e], index=["BASIC","ERP"]).T
        st.dataframe(comp_df.style.format("{:.2f}"), use_container_width=True)
        if HAVE_PLOTLY:
            st.plotly_chart(px.bar(pd.DataFrame({"Mode":["BASIC","ERP"],"Bullwhip":[k_b["Bullwhip ratio"],k_e["Bullwhip ratio"]]}), x="Mode", y="Bullwhip"), use_container_width=True)
        else:
            fig = plt.figure()
            plt.bar(["BASIC","ERP"], [k_b["Bullwhip ratio"], k_e["Bullwhip ratio"]])
            plt.title("Bullwhip ratio (Var(Commandes) / Var(Demande))")
            plt.ylabel("Ratio"); plt.grid(True, axis="y", linestyle="--", alpha=0.4)
            st.pyplot(fig, clear_figure=True)

    st.markdown('<p style="text-align:center;color:#9CA3AF">CMSI · Beer Game · 2025</p>', unsafe_allow_html=True)

# ===============
# CLI Self-Tests
# ===============

def run_self_tests() -> int:
    print("[Self-tests] Running minimal checks since Streamlit is not installed…\n")
    df = pd.DataFrame({
        "week":[1,2,3,4,5],
        "demand":[10,12,11,13,9],
        "your_order":[10,11,13,12,10],
        "stock":[20,18,17,16,15],
        "backlog":[0,1,0,2,0],
        "fill_rate":[100,90,100,85,100],
    })
    assert find_col(df, ["demand"]) == "demand"
    try:
        find_col(df, ["nope"]); raise AssertionError("find_col aurait dû lever KeyError")
    except KeyError:
        pass
    served = infer_served(df)
    expected = np.array([10,10.8,11,11.05,9])
    assert np.allclose(served, expected)
    kpi = compute_kpis(df)
    for k in ["Taux de service (%)","Stock moyen","Backlog moyen","Coût total (pondéré)","Bullwhip ratio"]:
        assert k in kpi
    ops = OpsParams(); hrp = HRParams(); finp = FinParams()
    _ = compute_ops_metrics(df, ops)
    _ = compute_finance(df, 12.0, 0, 1, 1, 6.0, 0.0, hrp, finp, served)
    print("All self-tests passed ✅\n"); return 0

if __name__ == "__main__":
    if HAVE_STREAMLIT:
        app_streamlit()
    else:
        print(
            "WARNING: Streamlit n'est pas installé. Exécution du mode self-tests CLI…\n"
            "Installez Streamlit/Plotly: python -m pip install streamlit plotly pandas numpy matplotlib\n"
            "Puis lancez dans le terminal: python -m streamlit run app.py\n"
        )
        raise SystemExit(run_self_tests())
