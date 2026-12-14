import os
from io import BytesIO
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import streamlit as st

from sarima_engine import (
    parse_dataset,
    adf_test,
    compute_acf_pacf,
    diff_poly,
    fit_sarima_css,
    build_eval_dataframe,
    grid_search_sarima,
    sensitivity_analysis,
    forecast_and_intervals,
    export_to_excel_bytes,
)

st.set_page_config(
    page_title="SARIMA Bandara A – Forecasting Dashboard",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

DEFAULT_DATASET_NAME = "dataset pengunjung bandara A. Pintu Udara (1).xlsx"
DEFAULT_DATASET = os.path.join(os.path.dirname(os.path.abspath(__file__)), DEFAULT_DATASET_NAME)

DARK = "#262936"
CORAL = "#F27D65"
GREEN = "#8EE07B"
GREEN_TEXT = "#48B53E"
MINT_BG = "#EBF6F5"
THOUSAND_FMT = FuncFormatter(lambda x, _: f"{x:,.0f}")

st.markdown(
    """
    <style>
    /* Global Canvas & Clearance below Streamlit Cloud Toolbar */
    [data-testid="stAppViewContainer"] {
        background-color: #EBF6F5;
    }
    .block-container {
        padding-top: 4.1rem !important;
        padding-bottom: 2.2rem !important;
        padding-left: 1.8rem !important;
        padding-right: 1.8rem !important;
    }

    /* Dark Charcoal Sidebar matching Mockup */
    section[data-testid="stSidebar"] {
        background-color: #262936 !important;
        color: #E8EEF2 !important;
    }
    section[data-testid="stSidebar"] * {
        color: #E8EEF2;
    }
    section[data-testid="stSidebar"] hr {
        border-color: rgba(255, 255, 255, 0.12) !important;
    }
    section[data-testid="stSidebar"] button[kind="primary"] {
        background-color: #F27D65 !important;
        border-color: #F27D65 !important;
        color: #FFFFFF !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        text-align: left !important;
        justify-content: flex-start !important;
    }
    section[data-testid="stSidebar"] button[kind="secondary"] {
        background-color: rgba(255, 255, 255, 0.05) !important;
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
        color: #CBD5E1 !important;
        border-radius: 8px !important;
        font-weight: 500 !important;
        justify-content: flex-start !important;
    }
    section[data-testid="stSidebar"] button[kind="secondary"]:hover {
        background-color: rgba(242, 125, 101, 0.18) !important;
        border-color: #F27D65 !important;
        color: #FFFFFF !important;
    }
    section[data-testid="stSidebar"] input {
        color: #262936 !important;
    }

    /* White Top Bar & Breadcrumb */
    .top-navbar {
        background: #FFFFFF;
        border-radius: 8px;
        padding: 0.7rem 1.25rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
        box-shadow: 0 2px 8px rgba(38, 41, 54, 0.06);
        margin-bottom: 0.85rem;
        flex-wrap: wrap;
        gap: 0.6rem;
    }
    .brand-wrap {
        display: flex;
        align-items: center;
        gap: 0.7rem;
    }
    .brand-circle {
        width: 34px;
        height: 34px;
        border-radius: 50%;
        background: #262936;
        color: #FFFFFF;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-weight: 800;
        font-size: 0.95rem;
        box-shadow: 4px 0 0 #F27D65;
    }
    .brand-title {
        font-size: 1.05rem;
        font-weight: 800;
        color: #262936;
        letter-spacing: 0.5px;
        text-transform: uppercase;
    }
    .top-meta {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        flex-wrap: wrap;
    }
    .meta-chip {
        background: #F1F6F6;
        color: #262936;
        padding: 0.3rem 0.75rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .avatar-chip {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        font-size: 0.8rem;
        font-weight: 700;
        color: #262936;
    }
    .avatar-dot {
        width: 30px;
        height: 30px;
        border-radius: 50%;
        background: #F27D65;
        color: #FFFFFF;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-weight: 700;
        font-size: 0.78rem;
    }
    .breadcrumb-row {
        display: flex;
        align-items: center;
        gap: 0.6rem;
        margin: 0.15rem 0 0.9rem 0;
        color: #262936;
    }
    .breadcrumb-title {
        font-size: 1.3rem;
        font-weight: 800;
        letter-spacing: 0.4px;
        text-transform: uppercase;
    }
    .breadcrumb-path {
        font-size: 0.8rem;
        color: #5C6B73;
        font-weight: 600;
        letter-spacing: 0.3px;
    }

    /* Mockup Cards */
    .dash-card {
        background: #FFFFFF;
        border-radius: 8px;
        overflow: hidden;
        box-shadow: 0 2px 10px rgba(38, 41, 54, 0.06);
        margin-bottom: 0.85rem;
    }
    .dash-card-hdr-coral {
        background: #F27D65;
        height: 28px;
    }
    .dash-card-hdr {
        background: #262936;
        color: #FFFFFF;
        padding: 0.5rem 0.95rem;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.6px;
        text-transform: uppercase;
    }
    .chart-hdr {
        background: #262936;
        color: #FFFFFF;
        padding: 0.5rem 0.95rem;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.6px;
        text-transform: uppercase;
        border-radius: 8px 8px 0 0;
        margin-bottom: 0;
    }
    .dash-card-body {
        padding: 0.9rem 1rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }
    .kpi-val {
        font-size: 1.55rem;
        font-weight: 800;
        color: #262936;
        line-height: 1.15;
    }
    .kpi-sub {
        margin-top: 0.35rem;
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.2px;
        text-transform: uppercase;
    }
    .kpi-sub-green { color: #48B53E; }
    .kpi-sub-coral { color: #F27D65; }
    .kpi-sub-muted { color: #6B7280; }
    .icon-circle {
        width: 44px;
        height: 44px;
        border-radius: 50%;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 1.15rem;
        color: #FFFFFF;
        flex-shrink: 0;
    }
    .bg-dark { background: #262936; }
    .bg-green { background: #8EE07B; color: #1E3A1B; }
    .bg-coral { background: #F27D65; }

    .mini-card {
        background: #FFFFFF;
        border-radius: 8px;
        padding: 0.95rem 1.05rem;
        box-shadow: 0 2px 10px rgba(38, 41, 54, 0.06);
        margin-bottom: 0.85rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }
    .mini-title {
        font-size: 0.78rem;
        font-weight: 800;
        color: #262936;
        text-transform: uppercase;
        letter-spacing: 0.4px;
    }
    .mini-val {
        font-size: 0.95rem;
        font-weight: 700;
        color: #48B53E;
        margin-top: 0.25rem;
    }
    .updates-body {
        padding: 1.1rem 1rem 0.6rem 1rem;
        text-align: center;
    }
    .updates-circle {
        width: 78px;
        height: 78px;
        border-radius: 50%;
        background: #262936;
        color: #FFFFFF;
        font-size: 2rem;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        margin: 0.3rem auto 0.65rem auto;
    }
    .updates-label {
        font-size: 0.95rem;
        font-weight: 800;
        color: #262936;
        letter-spacing: 0.6px;
        text-transform: uppercase;
        margin-bottom: 0.4rem;
    }

    /* Standard Metric Cards on Other Pages */
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border-top: 4px solid #262936;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        box-shadow: 0 2px 8px rgba(38, 41, 54, 0.06);
    }
    div[data-testid="stMetricLabel"] { font-size: 0.82rem; color: #5C6B73; font-weight: 700; text-transform: uppercase; }
    div[data-testid="stMetricValue"] { color: #262936; font-weight: 800; }

    .dl-card {
        background-color: #FFFFFF;
        border-top: 4px solid #262936;
        border-radius: 8px;
        padding: 1rem;
        margin-bottom: 0.6rem;
        min-height: 115px;
        box-shadow: 0 2px 8px rgba(38, 41, 54, 0.06);
    }
    .dl-card h4 { margin: 0 0 0.35rem 0; color: #262936; font-size: 1rem; font-weight: 800; }
    .dl-card p { margin: 0; font-size: 0.85rem; color: #5C6B73; }
    </style>
    """,
    unsafe_allow_html=True,
)


def style_axes(ax, ylabel=None, title=None, bg="#FFFFFF"):
    ax.set_facecolor(bg)
    if title:
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10, color=DARK, loc="left")
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9.5, color="#5C6B73")
    ax.yaxis.set_major_formatter(THOUSAND_FMT)
    ax.grid(True, axis="y", linestyle="-", alpha=0.25, color="#8EE07B" if bg == "#FFFFFF" else "#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#D1D5DB" if bg == "#FFFFFF" else DARK)
    ax.tick_params(colors="#4B5563" if bg == "#FFFFFF" else DARK, labelsize=8.5)


def mape_category(mape_val):
    if mape_val < 10:
        return "Sangat Baik (<10%)"
    if mape_val < 20:
        return "Baik (10–20%)"
    if mape_val < 50:
        return "Cukup (20–50%)"
    return "Kurang Akurat (>50%)"


@st.cache_data(show_spinner=False)
def cached_fit(y_tuple, n_train, order, seasonal):
    return fit_sarima_css(np.array(y_tuple, dtype=float), n_train, order, seasonal)


@st.cache_data(show_spinner="Sedang mencari model SARIMA terbaik...")
def cached_grid_search(y_tuple, n_train, s):
    return grid_search_sarima(np.array(y_tuple, dtype=float), n_train, s=s)


@st.cache_data(show_spinner=False)
def cached_sensitivity(y_tuple, order, seasonal):
    return sensitivity_analysis(np.array(y_tuple, dtype=float), order, seasonal)


@st.cache_data(show_spinner=False)
def cached_forecast(df_in, order, seasonal, h_steps):
    return forecast_and_intervals(df_in, order, seasonal, h_steps=h_steps)


def df_to_excel_bytes(df_map):
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for sheet_name, dframe in df_map.items():
            out = dframe.copy()
            for col in out.columns:
                if pd.api.types.is_datetime64_any_dtype(out[col]):
                    out[col] = out[col].dt.strftime("%Y-%m-%d")
            out.to_excel(writer, sheet_name=sheet_name[:31], index=False)
    buf.seek(0)
    return buf.getvalue()


# ------------------------------------------------------------------------------
# Session State & Dataset Default
# ------------------------------------------------------------------------------
if "raw_df" not in st.session_state:
    if os.path.exists(DEFAULT_DATASET):
        st.session_state["raw_df"] = pd.read_excel(DEFAULT_DATASET)
        st.session_state["dataset_name"] = DEFAULT_DATASET_NAME
    else:
        st.session_state["raw_df"] = None
        st.session_state["dataset_name"] = None

if "sarima_order" not in st.session_state:
    st.session_state["sarima_order"] = (1, 0, 2)
if "sarima_seasonal" not in st.session_state:
    st.session_state["sarima_seasonal"] = (1, 1, 0, 12)
if "active_menu" not in st.session_state:
    st.session_state["active_menu"] = "1. Dashboard"

# ------------------------------------------------------------------------------
# Dark Charcoal Sidebar Navigation (Mockup Style)
# ------------------------------------------------------------------------------
NAV_ITEMS = [
    ("1. Dashboard", "🏠", "Dashboard"),
    ("2. Upload Dataset", "📂", "Upload Dataset"),
    ("3. Analisis Data", "📊", "Analisis Data"),
    ("4. Identifikasi Model", "🔎", "Identifikasi Model"),
    ("5. Perhitungan SARIMA", "🧮", "Perhitungan SARIMA"),
    ("6. Evaluasi Model", "🎯", "Evaluasi Model"),
    ("7. Hasil Peramalan", "📈", "Hasil Peramalan"),
    ("8. Download Hasil", "📥", "Download Hasil"),
]

st.sidebar.markdown(
    """
    <div style="display:flex;align-items:center;gap:10px;padding:4px 0 12px 0;">
        <div style="width:32px;height:32px;border-radius:50%;background:#F27D65;color:#fff;display:flex;align-items:center;justify-content:center;font-weight:800;">✈</div>
        <div>
            <div style="font-weight:800;font-size:0.95rem;letter-spacing:0.5px;color:#FFFFFF;">SARIMA SYSTEM</div>
            <div style="font-size:0.72rem;color:#94A3B8;">Bandara A · Pintu Udara</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

for key, icon, label in NAV_ITEMS:
    is_active = st.session_state["active_menu"] == key
    if st.sidebar.button(
        f"{icon}  {label}",
        key=f"side_{key}",
        type="primary" if is_active else "secondary",
        width="stretch",
    ):
        st.session_state["active_menu"] = key
        st.rerun()

menu = st.session_state["active_menu"]

st.sidebar.markdown("---")
train_ratio = st.sidebar.slider("Proporsi Data Latih", 0.70, 0.95, 0.90, 0.05)
h_steps = st.sidebar.slider("Horizon Peramalan (bulan)", 1, 12, 6, 1)

with st.sidebar.expander("⚙️ Pengaturan Orde SARIMA", expanded=False):
    cur_ord = st.session_state["sarima_order"]
    cur_seas = st.session_state["sarima_seasonal"]
    c_p, c_d, c_q = st.columns(3)
    p_val = c_p.number_input("p", 0, 3, int(cur_ord[0]))
    d_val = c_d.number_input("d", 0, 2, int(cur_ord[1]))
    q_val = c_q.number_input("q", 0, 3, int(cur_ord[2]))

    c_P, c_D, c_Q, c_s = st.columns(4)
    P_val = c_P.number_input("P", 0, 2, int(cur_seas[0]))
    D_val = c_D.number_input("D", 0, 1, int(cur_seas[1]))
    Q_val = c_Q.number_input("Q", 0, 2, int(cur_seas[2]))
    s_val = c_s.number_input("s", 2, 24, int(cur_seas[3]))

    st.session_state["sarima_order"] = (int(p_val), int(d_val), int(q_val))
    st.session_state["sarima_seasonal"] = (int(P_val), int(D_val), int(Q_val), int(s_val))

if st.sidebar.button("🔄 Reset Model Terbaik", width="stretch"):
    st.session_state["sarima_order"] = (1, 0, 2)
    st.session_state["sarima_seasonal"] = (1, 1, 0, 12)
    st.rerun()

# ------------------------------------------------------------------------------
# Parsing Dataset Aktif
# ------------------------------------------------------------------------------
raw_df = st.session_state.get("raw_df")
if raw_df is not None:
    date_cfg = st.session_state.get("date_cfg", {"mode": "auto"})
    df_clean, quality = parse_dataset(
        raw_df,
        date_mode=date_cfg.get("mode", "auto"),
        date_col=date_cfg.get("date_col"),
        year_col=date_cfg.get("year_col"),
        month_col=date_cfg.get("month_col"),
        target_col=date_cfg.get("target_col"),
    )
    y_arr = df_clean["Yt"].to_numpy(dtype=float)
    y_tuple = tuple(float(v) for v in y_arr)
    n_total = len(df_clean)
    n_train = int(round(train_ratio * n_total))
    n_test = n_total - n_train
    order = st.session_state["sarima_order"]
    seasonal = st.session_state["sarima_seasonal"]
    model_name = f"SARIMA{order}{seasonal[:3]}[{seasonal[3]}]".replace(" ", "")
else:
    df_clean = None
    order = st.session_state["sarima_order"]
    seasonal = st.session_state["sarima_seasonal"]
    model_name = f"SARIMA{order}{seasonal[:3]}[{seasonal[3]}]".replace(" ", "")

# ------------------------------------------------------------------------------
# White Top Header & Breadcrumb (Mockup Style)
# ------------------------------------------------------------------------------
active_label = next((lbl for k, _, lbl in NAV_ITEMS if k == menu), "Dashboard")
ds_label = st.session_state.get("dataset_name") or "Belum ada dataset"

st.markdown(
    f"""
    <div class="top-navbar">
        <div class="brand-wrap">
            <div class="brand-circle">S</div>
            <div class="brand-title">SARIMA · BANDARA A PINTU UDARA</div>
        </div>
        <div class="top-meta">
            <span class="meta-chip">📄 {ds_label}</span>
            <span class="meta-chip">⚙️ {model_name}</span>
            <div class="avatar-chip">
                <div class="avatar-dot">BA</div>
                <span>BANDARA A</span>
            </div>
        </div>
    </div>
    <div class="breadcrumb-row">
        <span class="breadcrumb-title">{active_label}</span>
        <span class="breadcrumb-path">🏠 HOME &gt; {active_label.upper()}</span>
    </div>
    """,
    unsafe_allow_html=True,
)


def ensure_data_loaded():
    if df_clean is None or len(df_clean) < 20:
        st.warning("Silakan unggah dataset terlebih dahulu pada menu **Upload Dataset** (minimal 20 observasi).")
        st.stop()


# ==============================================================================
# 1. DASHBOARD (Gaya Mockup)
# ==============================================================================
if menu == "1. Dashboard":
    ensure_data_loaded()
    res90 = cached_fit(y_tuple, n_train, order, seasonal)
    res100, df_fc = cached_forecast(df_clean, order, seasonal, h_steps)

    # Row 1: 4 Dark-Header KPI Cards
    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        st.markdown(
            f"""
            <div class="dash-card">
                <div class="dash-card-hdr">TOTAL OBSERVASI</div>
                <div class="dash-card-body">
                    <div>
                        <div class="kpi-val">{n_total} Bulan</div>
                        <div class="kpi-sub kpi-sub-green">LATIH {n_train} · <span class="kpi-sub-muted">UJI {n_test}</span></div>
                    </div>
                    <div class="icon-circle bg-dark">↗</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        mape_v = f"{res90['mape_test']:.2f}%" if res90 else "-"
        mape_c = mape_category(res90["mape_test"]).upper() if res90 else "-"
        st.markdown(
            f"""
            <div class="dash-card">
                <div class="dash-card-hdr">AKURASI (MAPE UJI)</div>
                <div class="dash-card-body">
                    <div>
                        <div class="kpi-val">{mape_v}</div>
                        <div class="kpi-sub kpi-sub-green">{mape_c}</div>
                    </div>
                    <div class="icon-circle bg-green">✓</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        fc1 = df_fc["Ŷt (Ramalan)"].iloc[0]
        prev1 = df_fc["Aktual Tahun Lalu"].iloc[0]
        pct1 = ((fc1 / prev1) - 1.0) * 100.0 if pd.notna(prev1) and prev1 > 0 else 0.0
        pct_cls = "kpi-sub-green" if pct1 >= 0 else "kpi-sub-coral"
        st.markdown(
            f"""
            <div class="dash-card">
                <div class="dash-card-hdr">RAMALAN {df_fc['Periode'].iloc[0].upper()}</div>
                <div class="dash-card-body">
                    <div>
                        <div class="kpi-val">{fc1:,.0f}</div>
                        <div class="kpi-sub {pct_cls}">{pct1:+.2f}% <span class="kpi-sub-muted">VS TAHUN LALU</span></div>
                    </div>
                    <div class="icon-circle bg-coral">📊</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k4:
        fc_sum = df_fc["Ŷt (Ramalan)"].sum()
        fc_avg = df_fc["Ŷt (Ramalan)"].mean()
        st.markdown(
            f"""
            <div class="dash-card">
                <div class="dash-card-hdr">TOTAL RAMALAN {h_steps} BULAN</div>
                <div class="dash-card-body">
                    <div>
                        <div class="kpi-val">{fc_sum:,.0f}</div>
                        <div class="kpi-sub kpi-sub-green">RATA-RATA {fc_avg:,.0f} <span class="kpi-sub-muted">/ BLN</span></div>
                    </div>
                    <div class="icon-circle bg-dark">✈</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Row 2: Stacked Mini Cards (Left) + Clean Line Chart (Right)
    r2_l, r2_r = st.columns([1, 2.35], gap="medium")
    with r2_l:
        lb_text = f"White Noise (p = {res90['lb_p']:.3f})" if res90 and res90["white_noise"] else f"Tidak Acak (p = {res90['lb_p']:.3f})"
        lb_col = "#48B53E" if res90 and res90["white_noise"] else "#F27D65"
        st.markdown(
            f"""
            <div class="mini-card">
                <div>
                    <div class="mini-title">UJI LJUNG-BOX</div>
                    <div class="mini-val" style="color:{lb_col};">{lb_text}</div>
                </div>
                <div style="font-size:1.8rem;color:#F27D65;">♥</div>
            </div>
            <div class="mini-card">
                <div>
                    <div class="mini-title">PERIODE DATA</div>
                    <div class="mini-val">{df_clean['Bulan'].iloc[0][:3]} {int(df_clean['Tahun'].iloc[0])} – {df_clean['Bulan'].iloc[-1][:3]} {int(df_clean['Tahun'].iloc[-1])}</div>
                </div>
                <div style="font-size:1.8rem;color:#8EE07B;">☁</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with r2_r:
        with st.container():
            st.markdown('<div class="chart-hdr">TREN PENGUNJUNG HISTORIS &amp; RAMALAN SARIMA</div>', unsafe_allow_html=True)
            fig, ax = plt.subplots(figsize=(10, 3.0))
            fig.patch.set_facecolor("#FFFFFF")
            ax.plot(df_clean["Tanggal"], df_clean["Yt"], color=DARK, linewidth=1.8, label="Historis")
            ax.plot(df_fc["Tanggal"], df_fc["Ŷt (Ramalan)"], color=DARK, linewidth=2.0, marker="o", markersize=5.5, markerfacecolor=CORAL, markeredgecolor=CORAL, label=f"Ramalan {h_steps} Bln")
            ax.fill_between(df_fc["Tanggal"], df_fc["Batas Bawah 95%"], df_fc["Batas Atas 95%"], color=CORAL, alpha=0.18, label="Interval 95%")
            style_axes(ax, ylabel=quality["target_col"], bg="#FFFFFF")
            ax.legend(frameon=True, facecolor="#FFFFFF", fontsize=8.5, loc="upper left")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    # Row 3: Coral Updates/Download Card (Left) + Pastel Green Bar Chart (Right)
    r3_l, r3_r = st.columns([1, 2.35], gap="medium")
    with r3_l:
        st.markdown(
            """
            <div class="dash-card">
                <div class="dash-card-hdr-coral"></div>
                <div class="updates-body">
                    <div class="updates-circle">↓</div>
                    <div class="updates-label">UNDUH LAPORAN</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        df_eval_d = build_eval_dataframe(df_clean, res90, n_train)
        quick_xlsx = df_to_excel_bytes({
            "Hasil Peramalan": df_fc,
            "Evaluasi 90-10": df_eval_d,
        })
        st.download_button(
            "📥 Download Excel Cepat",
            data=quick_xlsx,
            file_name="Ringkasan_SARIMA_Bandara_A.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            width="stretch",
        )
        if st.button("📈 Lihat Detail Peramalan", width="stretch"):
            st.session_state["active_menu"] = "7. Hasil Peramalan"
            st.rerun()

    with r3_r:
        st.markdown(f'<div class="chart-hdr">RAMALAN PENGUNJUNG {h_steps} BULAN KE DEPAN ({model_name})</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(10, 3.1))
        fig.patch.set_facecolor(GREEN)
        x_labels = [p.replace(" 20", " '") for p in df_fc["Periode"]]
        ax.bar(x_labels, df_fc["Ŷt (Ramalan)"], width=0.18, color=DARK, zorder=3)
        for xi, yi in enumerate(df_fc["Ŷt (Ramalan)"]):
            ax.text(xi, yi + df_fc["Ŷt (Ramalan)"].max() * 0.025, f"{yi:,.0f}", ha="center", va="bottom", fontsize=8, fontweight="bold", color=DARK)
        style_axes(ax, ylabel=quality["target_col"], bg=GREEN)
        ax.set_ylim(0, df_fc["Ŷt (Ramalan)"].max() * 1.18)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


# ==============================================================================
# 2. UPLOAD DATASET
# ==============================================================================
elif menu == "2. Upload Dataset":
    st.caption("Unggah file Excel atau CSV Anda sendiri, atau gunakan dataset default Bandara A yang sudah tersedia.")

    col_u1, col_u2 = st.columns([2, 1])
    with col_u1:
        uploaded = st.file_uploader("Pilih file dataset (`.xlsx`, `.xls`, atau `.csv`)", type=["xlsx", "xls", "csv"])
    with col_u2:
        st.markdown("**Dataset Aktif Saat Ini:**")
        st.write(f"`{st.session_state.get('dataset_name') or 'Belum ada'}`")
        if os.path.exists(DEFAULT_DATASET) and st.button("🔁 Pakai Dataset Default Bandara A", width="stretch"):
            st.session_state["raw_df"] = pd.read_excel(DEFAULT_DATASET)
            st.session_state["dataset_name"] = DEFAULT_DATASET_NAME
            st.session_state.pop("date_cfg", None)
            st.rerun()

    if uploaded is not None:
        if uploaded.name.lower().endswith(".csv"):
            new_raw = pd.read_csv(uploaded)
        else:
            new_raw = pd.read_excel(uploaded)
        st.session_state["raw_df"] = new_raw
        st.session_state["dataset_name"] = uploaded.name
        st.session_state.pop("date_cfg", None)
        raw_df = new_raw
        st.success(f"Berhasil memuat file **{uploaded.name}** ({len(new_raw)} baris, {len(new_raw.columns)} kolom).")

    if raw_df is None:
        st.info("Belum ada dataset yang dimuat. Silakan unggah file di atas.")
        st.stop()

    st.markdown("---")
    cols = [str(c).strip() for c in raw_df.columns]
    st.markdown("**Pemetaan Kolom Tanggal & Variabel Target**")
    has_ym = ("Tahun" in cols and "Bulan" in cols)
    mode_choice = st.radio(
        "Format kolom waktu pada dataset:",
        ["Kolom Tahun & Bulan terpisah", "Satu kolom Tanggal"],
        index=0 if has_ym else 1,
        horizontal=True,
    )

    c1, c2, c3 = st.columns(3)
    if mode_choice == "Kolom Tahun & Bulan terpisah":
        yr_col = c1.selectbox("Kolom Tahun", cols, index=cols.index("Tahun") if "Tahun" in cols else 0)
        mo_col = c2.selectbox("Kolom Bulan", cols, index=cols.index("Bulan") if "Bulan" in cols else min(1, len(cols)-1))
        dt_col = None
        mode_key = "year_month"
    else:
        dt_col = c1.selectbox("Kolom Tanggal", cols, index=0)
        yr_col = mo_col = None
        mode_key = "single"

    tgt_col = c3.selectbox("Variabel yang Diramalkan (Yt)", cols, index=len(cols) - 1)

    if st.button("✅ Terapkan Pemetaan Kolom", type="primary"):
        st.session_state["date_cfg"] = {
            "mode": mode_key,
            "date_col": dt_col,
            "year_col": yr_col,
            "month_col": mo_col,
            "target_col": tgt_col,
        }
        st.rerun()

    df_preview, _ = parse_dataset(raw_df, mode_key, dt_col, yr_col, mo_col, tgt_col)
    st.markdown(f"**Preview Data Terurut ({len(df_preview)} baris bersih)**")
    show_prev = df_preview[["t", "Tahun", "Bulan", "Yt"]].copy()
    show_prev["Tanggal"] = df_preview["Tanggal"].dt.strftime("%Y-%m-%d")
    st.dataframe(
        show_prev[["t", "Tahun", "Bulan", "Tanggal", "Yt"]].head(20).style.format({"Yt": "{:,.0f}"}),
        width="stretch",
        hide_index=True,
    )


# ==============================================================================
# 3. ANALISIS DATA
# ==============================================================================
elif menu == "3. Analisis Data":
    ensure_data_loaded()
    st.caption("Memeriksa kelengkapan data historis, pola tren/musiman, serta kestasioneran data sebelum pemodelan.")

    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Baris Mentah", quality["n_raw"])
    q2.metric("Observasi Bersih", quality["n_clean"])
    q3.metric("Data Kosong", f"{quality['missing_target']} Target · {quality['missing_date']} Tgl")
    q4.metric("Duplikat Periode", quality["duplicates"])

    fig, ax = plt.subplots(figsize=(12, 4.2))
    fig.patch.set_facecolor("#FFFFFF")
    ax.plot(df_clean["Tanggal"], df_clean["Yt"], color=DARK, marker="o", markersize=4.5, markerfacecolor=CORAL, markeredgecolor=CORAL, linewidth=2.0, label="Data Aktual (Yt)")
    style_axes(ax, ylabel=quality["target_col"], title=f"Pergerakan Data Aktual – {quality['target_col']}")
    ax.legend(frameon=True, facecolor="white")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    col_a, col_b = st.columns([1, 1.55])
    with col_a:
        st.markdown("**Statistik Deskriptif ($Y_t$)**")
        desc = df_clean["Yt"].describe().rename(index={
            "count": "Jumlah Data", "mean": "Rata-rata", "std": "Simpangan Baku",
            "min": "Minimum", "25%": "Kuartil 1 (25%)", "50%": "Median (50%)",
            "75%": "Kuartil 3 (75%)", "max": "Maksimum",
        }).to_frame("Nilai")
        st.dataframe(desc.style.format("{:,.2f}"), width="stretch")

    with col_b:
        st.markdown("**Uji Stasioneritas Augmented Dickey-Fuller (ADF)**")
        st.caption("Data disebut **stasioner** bila Statistik ADF < Nilai Kritis 5% (tolak H₀).")
        s_val_cur = seasonal[3]
        y_D1 = y_arr[s_val_cur:] - y_arr[:-s_val_cur]
        y_d1 = np.diff(y_arr)
        y_d1_D1 = np.diff(y_D1)
        adf_rows = []
        for nm, arr_s in [
            ("Data Asli (Yt)", y_arr),
            ("Differencing Biasa (d=1)", y_d1),
            (f"Differencing Musiman (D=1, s={s_val_cur})", y_D1),
            ("Double Differencing (d=1, D=1)", y_d1_D1),
        ]:
            r_adf = adf_test(arr_s)
            adf_rows.append({
                "Deret Waktu": nm,
                "Statistik ADF": round(r_adf["adf_stat"], 4),
                "Kritis 5%": round(r_adf["crit_5"], 4),
                "Lag (AIC)": r_adf["lag"],
                "n_obs": r_adf["n_obs"],
                "Kesimpulan": "✅ Stasioner" if r_adf["stationary"] else "⚠️ Belum Stasioner",
            })
        st.dataframe(pd.DataFrame(adf_rows), width="stretch", hide_index=True)


# ==============================================================================
# 4. IDENTIFIKASI MODEL
# ==============================================================================
elif menu == "4. Identifikasi Model":
    ensure_data_loaded()
    st.caption("Membaca pola korelasi lag untuk menentukan kandidat orde AR (p, P) dan MA (q, Q).")

    delta = diff_poly(order[1], seasonal[1], seasonal[3])
    d_lag = len(delta) - 1
    w_train = np.array([
        np.dot(delta, y_arr[t - d_lag : t + 1][::-1])
        for t in range(d_lag, n_train)
    ])

    nlags = min(18, len(w_train) - 2)
    acf_v, pacf_v, bound = compute_acf_pacf(w_train, nlags=nlags)
    lags = np.arange(1, nlags + 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    fig.patch.set_facecolor("#FFFFFF")
    axes[0].bar(lags, acf_v[1:], color=DARK, width=0.55)
    axes[0].axhline(bound, color=CORAL, linestyle="--", linewidth=1.3, label=f"Batas 95% (±{bound:.3f})")
    axes[0].axhline(-bound, color=CORAL, linestyle="--", linewidth=1.3)
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_title(f"ACF (d={order[1]}, D={seasonal[1]}, s={seasonal[3]}, n={len(w_train)})", fontweight="bold", color=DARK)
    axes[0].set_xlabel("Lag (k)")
    axes[0].spines["top"].set_visible(False); axes[0].spines["right"].set_visible(False)
    axes[0].grid(True, linestyle="--", alpha=0.3)
    axes[0].legend()

    axes[1].bar(lags, pacf_v[1:], color=DARK, width=0.55)
    axes[1].axhline(bound, color=CORAL, linestyle="--", linewidth=1.3, label=f"Batas 95% (±{bound:.3f})")
    axes[1].axhline(-bound, color=CORAL, linestyle="--", linewidth=1.3)
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_title(f"PACF (d={order[1]}, D={seasonal[1]}, s={seasonal[3]}, n={len(w_train)})", fontweight="bold", color=DARK)
    axes[1].set_xlabel("Lag (k)")
    axes[1].spines["top"].set_visible(False); axes[1].spines["right"].set_visible(False)
    axes[1].grid(True, linestyle="--", alpha=0.3)
    axes[1].legend()
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    c1, c2 = st.columns([1.25, 1])
    with c1:
        st.markdown("**Tabel Nilai Numerik ACF & PACF**")
        acf_tbl = pd.DataFrame({
            "Lag (k)": lags,
            "ACF": np.round(acf_v[1:], 4),
            "PACF": np.round(pacf_v[1:], 4),
            "Signifikan ACF": np.where(np.abs(acf_v[1:]) > bound, "Ya", "Tidak"),
            "Signifikan PACF": np.where(np.abs(pacf_v[1:]) > bound, "Ya", "Tidak"),
        })
        st.dataframe(acf_tbl, width="stretch", hide_index=True, height=310)

    with c2:
        st.markdown("**Ringkasan Konfigurasi Model Aktif**")
        st.info(
            f"- **Model:** `{model_name}`\n"
            f"- **Orde Non-Musiman:** p={order[0]}, d={order[1]}, q={order[2]}\n"
            f"- **Orde Musiman:** P={seasonal[0]}, D={seasonal[1]}, Q={seasonal[2]}, s={seasonal[3]}\n"
            f"- **Mulai Differencing:** t = {d_lag + 1}"
        )
        st.markdown(
            "**Cara Membaca Grafik:**\n"
            "- Batang yang melewati garis putus-putus coral menandakan autokorelasi signifikan pada taraf 95%.\n"
            "- Pada $W_t = Y_t - Y_{t-12}$, **ACF meluruh perlahan** sementara **PACF terputus tajam setelah lag 1**, menandakan komponen **AR(1)**."
        )


# ==============================================================================
# 5. PERHITUNGAN SARIMA
# ==============================================================================
elif menu == "5. Perhitungan SARIMA":
    st.caption("Proses differencing, estimasi parameter CSS, pencarian model terbaik, dan tabel rekursi lengkap.")
    ensure_data_loaded()

    res90 = cached_fit(y_tuple, n_train, order, seasonal)
    if res90 is None:
        st.error("Kombinasi orde model tidak menghasilkan akar stasioner/invertibel yang valid. Silakan ubah orde di sidebar.")
        st.stop()

    tab_param, tab_grid, tab_table = st.tabs([
        "📐 Parameter & Koefisien",
        "🔍 Grid Search & Sensitivitas",
        "📋 Tabel Perhitungan Lengkap",
    ])

    with tab_param:
        col_p1, col_p2 = st.columns(2)
        with col_p1:
            st.markdown("**Proses Differencing & Parameter CSS (Data Latih)**")
            st.write(f"- Panjang differencing ($d + D \\cdot s$): `{res90['d_lag']}` periode")
            st.write(f"- Residual pertama dihitung pada: `t = {res90['t_first']}` (`n efektif = {res90['n_eff']}` dari `{n_train}` data latih)")
            param_rows = []
            for idx, val in enumerate(res90["phi"], 1):
                param_rows.append({"Parameter": f"φ{idx} (AR lag {idx})", "Nilai": round(float(val), 6)})
            for idx, val in enumerate(res90["theta"], 1):
                param_rows.append({"Parameter": f"θ{idx} (MA lag {idx})", "Nilai": round(float(val), 6)})
            for idx, val in enumerate(res90["Phi"], 1):
                param_rows.append({"Parameter": f"Φ{idx} (SAR lag {idx*seasonal[3]})", "Nilai": round(float(val), 6)})
            for idx, val in enumerate(res90["Theta"], 1):
                param_rows.append({"Parameter": f"Θ{idx} (SMA lag {idx*seasonal[3]})", "Nilai": round(float(val), 6)})
            st.dataframe(pd.DataFrame(param_rows), width="stretch", hide_index=True)

        with col_p2:
            st.markdown("**Koefisien Gabungan A(B) & M(B)**")
            st.caption("Digunakan langsung pada rumus rekursi Ŵt dan Ŷt di Excel.")
            comb_rows = []
            for lag_k, coef in enumerate(res90["A"]):
                if lag_k > 0 and abs(coef) > 1e-10:
                    comb_rows.append({"Koefisien": f"a{lag_k} (AR gabungan lag {lag_k})", "Nilai": round(float(coef), 6)})
            for lag_k, coef in enumerate(res90["M"]):
                if lag_k > 0 and abs(coef) > 1e-10:
                    comb_rows.append({"Koefisien": f"m{lag_k} (MA gabungan lag {lag_k})", "Nilai": round(float(coef), 6)})
            st.dataframe(pd.DataFrame(comb_rows), width="stretch", hide_index=True)

    with tab_grid:
        df_grid = cached_grid_search(y_tuple, n_train, seasonal[3])
        valid_best = df_grid[df_grid["Residual acak?"] == "Ya"]
        if len(valid_best) > 0:
            b = valid_best.iloc[0]
            col_b1, col_b2 = st.columns([2.2, 1])
            col_b1.success(
                f"🏆 Rekomendasi Terbaik (Lolos White Noise): **{b['Model']}** · "
                f"MAPE Uji = **{b['MAPE Uji (%)']}%** · Ljung-Box p = **{b['Ljung-Box p']}**"
            )
            if col_b2.button("✨ Gunakan Model Ini", type="primary", width="stretch"):
                st.session_state["sarima_order"] = b["order"]
                st.session_state["sarima_seasonal"] = b["seasonal"]
                st.rerun()

        st.markdown("**Top 12 Kandidat Model (Urut MAPE Uji Terkecil)**")
        st.dataframe(
            df_grid.head(12)[["Peringkat", "Model", "MAPE Uji (%)", "RMSE Uji", "MAE Uji", "R² Uji", "Ljung-Box p", "Residual acak?"]],
            width="stretch",
            hide_index=True,
        )

        df_sens = cached_sensitivity(y_tuple, order, seasonal)
        st.markdown(f"**Uji Sensitivitas Pembagian Data – {model_name}**")
        st.dataframe(df_sens, width="stretch", hide_index=True)

    with tab_table:
        df_eval = build_eval_dataframe(df_clean, res90, n_train)
        filter_opt = st.radio("Tampilkan baris:", ["Semua", "Data Latih saja", "Data Uji saja"], horizontal=True)
        if filter_opt == "Data Latih saja":
            df_show = df_eval[df_eval["Data"] == "Latih"]
        elif filter_opt == "Data Uji saja":
            df_show = df_eval[df_eval["Data"] == "Uji"]
        else:
            df_show = df_eval

        st.dataframe(
            df_show[["t", "Tahun", "Bulan", "Yt", "Data", "Wt", "Wt*", "Ŵt", "et", "Yt*", "Ŷt (Forecast)", "Error", "Error²", "|Error|", "APE (%)"]].style.format({
                "Yt": "{:,.0f}", "Wt": "{:,.0f}", "Wt*": "{:,.0f}", "Ŵt": "{:,.2f}",
                "et": "{:,.2f}", "Yt*": "{:,.0f}", "Ŷt (Forecast)": "{:,.2f}",
                "Error": "{:,.2f}", "Error²": "{:,.0f}", "|Error|": "{:,.2f}", "APE (%)": "{:.2f}"
            }, na_rep="-"),
            width="stretch",
            height=430,
            hide_index=True,
        )


# ==============================================================================
# 6. EVALUASI MODEL
# ==============================================================================
elif menu == "6. Evaluasi Model":
    ensure_data_loaded()
    st.caption(f"Mengukur akurasi prediksi model {model_name} pada data uji dan memeriksa keacakan residual.")

    res90 = cached_fit(y_tuple, n_train, order, seasonal)
    if res90 is None:
        st.error("Model tidak valid. Sesuaikan orde di sidebar.")
        st.stop()

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("MAE (Uji)", f"{res90['mae_test']:,.2f}")
    m2.metric("MSE (Uji)", f"{res90['mse_test']:,.0f}")
    m3.metric("RMSE (Uji)", f"{res90['rmse_test']:,.2f}")
    m4.metric("MAPE (Uji)", f"{res90['mape_test']:.2f}%", mape_category(res90["mape_test"]))
    m5.metric("R² (Uji)", f"{res90['r2_test']:.4f}")

    st.markdown("**Diagnostik Residual Data Latih & Uji Ljung-Box**")
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("SSE Latih", f"{res90['sse']:,.0f}")
    d2.metric("Std. Error Residual (σ)", f"{res90['sigma']:,.2f}")
    d3.metric("Ljung-Box Q (12 lag)", f"{res90['lb_stat']:.4f}")
    d4.metric("Ljung-Box p-value", f"{res90['lb_p']:.4f}", "✅ White Noise" if res90["white_noise"] else "⚠️ Tidak Acak")

    if res90["white_noise"]:
        st.success("✅ **Kesimpulan Diagnostik:** p-value Ljung-Box ≥ 0,05 (gagal menolak H₀). Residual bersifat acak (*white noise*) tanpa autokorelasi tersisa, sehingga model layak digunakan untuk peramalan.")
    else:
        st.warning("⚠️ **Kesimpulan Diagnostik:** p-value Ljung-Box < 0,05 (tolak H₀). Masih terdapat autokorelasi pada residual; pertimbangkan memilih kandidat lain pada menu **Perhitungan SARIMA → Grid Search**.")

    t_first = res90["t_first"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.4))
    fig.patch.set_facecolor("#FFFFFF")
    axes[0].plot(df_clean["Tanggal"], df_clean["Yt"], color=DARK, linewidth=2.1, label="Aktual (Yt)")
    axes[0].plot(df_clean.loc[df_clean["t"] >= t_first, "Tanggal"], res90["Y_hat"][t_first-1:], color=CORAL, linestyle="--", linewidth=2, label="Ramalan (Ŷt)")
    axes[0].axvline(df_clean["Tanggal"].iloc[n_train], color="gray", linestyle=":", label="Awal Data Uji")
    style_axes(axes[0], ylabel=quality["target_col"], title="Perbandingan Aktual vs Ramalan")
    axes[0].legend(frameon=True, facecolor="white")

    resid_tr = res90["e"][t_first-1:n_train]
    axes[1].plot(df_clean.loc[(df_clean["t"] >= t_first) & (df_clean["t"] <= n_train), "Tanggal"], resid_tr, color=DARK, marker="o", markerfacecolor=CORAL, markeredgecolor=CORAL, markersize=4.5)
    axes[1].axhline(0, color=CORAL, linestyle="--", linewidth=1.2)
    style_axes(axes[1], ylabel="Residual (et)", title="Plot Residual Data Latih")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


# ==============================================================================
# 7. HASIL PERAMALAN
# ==============================================================================
elif menu == "7. Hasil Peramalan":
    ensure_data_loaded()
    st.caption(f"Model {model_name} dilatih ulang memakai 100% data historis untuk memprediksi {h_steps} periode ke depan beserta interval kepercayaan 95%.")

    res100, df_fc = cached_forecast(df_clean, order, seasonal, h_steps)
    if res100 is None:
        st.error("Gagal mengestimasi model pada 100% data.")
        st.stop()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Data Latih Penuh", f"{n_total} Bulan")
    c2.metric("n Efektif Residual", f"{res100['n_eff']} Observasi")
    c3.metric("Std. Error Residual (σ)", f"{res100['sigma']:,.2f}")
    c4.metric("MAPE Latih (100%)", f"{res100['mape_train']:.2f}%")

    fig, ax = plt.subplots(figsize=(13, 4.8))
    fig.patch.set_facecolor("#FFFFFF")
    ax.plot(df_clean["Tanggal"], df_clean["Yt"], color=DARK, linewidth=2.0, label="Data Aktual Historis")
    ax.plot(df_fc["Tanggal"], df_fc["Ŷt (Ramalan)"], color=CORAL, linewidth=2.5, marker="o", label=f"Ramalan {h_steps} Bulan")
    ax.fill_between(df_fc["Tanggal"], df_fc["Batas Bawah 95%"], df_fc["Batas Atas 95%"], color=CORAL, alpha=0.18, label="Interval Prediksi 95%")
    ax.axvline(df_fc["Tanggal"].iloc[0], color="gray", linestyle="--", alpha=0.7)
    style_axes(ax, ylabel=quality["target_col"], title=f"Grafik Historis & Prediksi {h_steps} Bulan ke Depan – {model_name}")
    ax.legend(frameon=True, facecolor="white")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    df_fc_view = df_fc[["h", "Periode", "Aktual Tahun Lalu", "Ŷt (Ramalan)", "Batas Bawah 95%", "Batas Atas 95%"]].copy()
    df_fc_view["Perubahan vs Tahun Lalu (%)"] = (df_fc_view["Ŷt (Ramalan)"] / df_fc_view["Aktual Tahun Lalu"] - 1.0) * 100.0

    st.markdown("**Tabel Ringkasan Prediksi & Rentang Kepercayaan 95%**")
    st.dataframe(
        df_fc_view.style.format({
            "Aktual Tahun Lalu": "{:,.0f}",
            "Ŷt (Ramalan)": "{:,.0f}",
            "Batas Bawah 95%": "{:,.0f}",
            "Batas Atas 95%": "{:,.0f}",
            "Perubahan vs Tahun Lalu (%)": "{:+.2f}%",
        }, na_rep="-"),
        width="stretch",
        hide_index=True,
    )

    with st.expander("📐 Lihat Rincian Perhitungan Interval Prediksi (Bobot ψⱼ & SE)", expanded=False):
        st.dataframe(
            df_fc[["h", "Periode", "Ŷt (Ramalan)", "ψj", "ψj²", "Σ ψj²", "SE(h)", "z × SE(h)", "Batas Bawah 95%", "Batas Atas 95%"]].style.format({
                "Ŷt (Ramalan)": "{:,.0f}",
                "ψj": "{:.4f}", "ψj²": "{:.4f}", "Σ ψj²": "{:.4f}",
                "SE(h)": "{:,.0f}", "z × SE(h)": "{:,.0f}",
                "Batas Bawah 95%": "{:,.0f}", "Batas Atas 95%": "{:,.0f}",
            }),
            width="stretch",
            hide_index=True,
        )


# ==============================================================================
# 8. DOWNLOAD HASIL
# ==============================================================================
elif menu == "8. Download Hasil":
    ensure_data_loaded()
    st.caption("Pilih file Excel yang ingin diunduh sesuai kebutuhan pelaporan atau lampiran.")

    res90 = cached_fit(y_tuple, n_train, order, seasonal)
    res100, df_fc = cached_forecast(df_clean, order, seasonal, h_steps)
    df_eval = build_eval_dataframe(df_clean, res90, n_train)
    df_grid = cached_grid_search(y_tuple, n_train, seasonal[3])
    df_sens = cached_sensitivity(y_tuple, order, seasonal)

    y_D1 = y_arr[seasonal[3]:] - y_arr[:-seasonal[3]]
    adf_df = pd.DataFrame([
        {"Deret": "Data Asli Yt", **adf_test(y_arr)},
        {"Deret": f"Seasonal Diff D=1 (s={seasonal[3]})", **adf_test(y_D1)},
        {"Deret": "Double Diff d=1, D=1", **adf_test(np.diff(y_D1))},
    ])
    delta = diff_poly(order[1], seasonal[1], seasonal[3])
    d_lag = len(delta) - 1
    w_tr = np.array([np.dot(delta, y_arr[t - d_lag : t + 1][::-1]) for t in range(d_lag, n_train)])
    acf_v, pacf_v, bound = compute_acf_pacf(w_tr, nlags=12)
    acf_df = pd.DataFrame({
        "Lag": np.arange(1, len(acf_v)),
        "ACF": acf_v[1:],
        "PACF": pacf_v[1:],
        "Batas +95%": bound,
        "Batas -95%": -bound,
    })

    metrics_summary = [
        {"Metrik": "Model Aktif", "Nilai": model_name},
        {"Metrik": "Data Latih / Uji", "Nilai": f"{n_train} / {n_test}"},
        {"Metrik": "MAE Uji", "Nilai": round(res90["mae_test"], 2)},
        {"Metrik": "MSE Uji", "Nilai": round(res90["mse_test"], 2)},
        {"Metrik": "RMSE Uji", "Nilai": round(res90["rmse_test"], 2)},
        {"Metrik": "MAPE Uji (%)", "Nilai": round(res90["mape_test"], 2)},
        {"Metrik": "R² Uji", "Nilai": round(res90["r2_test"], 4)},
        {"Metrik": "Ljung-Box p-value", "Nilai": round(res90["lb_p"], 4)},
        {"Metrik": "σ Residual Model Akhir (100%)", "Nilai": round(res100["sigma"], 2)},
    ]

    full_excel_bytes = export_to_excel_bytes(df_eval, df_grid, df_sens, df_fc, metrics_summary, adf_df, acf_df)
    fc_only_excel = df_to_excel_bytes({"Hasil Peramalan": df_fc})
    eval_only_excel = df_to_excel_bytes({
        "Evaluasi Model": df_eval,
        "Ringkasan Metrik": pd.DataFrame(metrics_summary),
    })
    analisis_only_excel = df_to_excel_bytes({
        "Uji ADF": adf_df,
        "ACF & PACF": acf_df,
        "Seleksi Model": df_grid.drop(columns=["order", "seasonal"]),
        "Sensitivitas": df_sens,
    })

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            '<div class="dl-card"><h4>📈 Hasil Peramalan</h4><p>Berisi prediksi 6 periode (atau sesuai horizon), pembanding tahun lalu, dan batas bawah/atas interval 95%.</p></div>',
            unsafe_allow_html=True,
        )
        st.download_button(
            "Download Hasil Peramalan (.xlsx)",
            data=fc_only_excel,
            file_name="Hasil_Peramalan_SARIMA_Bandara_A.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            width="stretch",
        )
    with c2:
        st.markdown(
            '<div class="dl-card"><h4>🎯 Tabel Evaluasi</h4><p>Berisi tabel perhitungan lengkap (Wt, Ŵt, et, Ŷt, Error, APE) serta ringkasan MAE, RMSE, MAPE, R².</p></div>',
            unsafe_allow_html=True,
        )
        st.download_button(
            "Download Tabel Evaluasi (.xlsx)",
            data=eval_only_excel,
            file_name="Evaluasi_Model_SARIMA_Bandara_A.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            width="stretch",
        )
    with c3:
        st.markdown(
            '<div class="dl-card"><h4>📊 Hasil Analisis</h4><p>Berisi hasil uji stasioneritas ADF, nilai ACF/PACF, tabel Grid Search Top 12, dan sensitivitas.</p></div>',
            unsafe_allow_html=True,
        )
        st.download_button(
            "Download Hasil Analisis (.xlsx)",
            data=analisis_only_excel,
            file_name="Analisis_SARIMA_Bandara_A.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            width="stretch",
        )

    st.markdown("---")
    st.download_button(
        "📦 Download Laporan Lengkap Semua Sheet (.xlsx)",
        data=full_excel_bytes,
        file_name="Laporan_Lengkap_SARIMA_Bandara_A.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        type="primary",
        width="stretch",
    )
