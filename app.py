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
    page_title="Sistem Peramalan Data Bandara A Menggunakan Metode SARIMA",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

DEFAULT_DATASET_NAME = "dataset pengunjung bandara A. Pintu Udara (1).xlsx"
DEFAULT_DATASET = os.path.join(os.path.dirname(os.path.abspath(__file__)), DEFAULT_DATASET_NAME)
TEAL = "#136765"
CORAL = "#E4572E"
THOUSAND_FMT = FuncFormatter(lambda x, _: f"{x:,.0f}")

st.markdown(
    """
    <style>
    .block-container { padding-top: 4.2rem !important; padding-bottom: 2.2rem; }
    .main-header {
        background: linear-gradient(135deg, #136765 0%, #0d4b49 100%);
        color: white;
        padding: 1.05rem 1.5rem;
        border-radius: 14px;
        margin-top: 0.25rem;
        margin-bottom: 0.85rem;
        box-shadow: 0 3px 12px rgba(19, 103, 101, 0.18);
    }
    .main-header h2 { margin: 0; font-size: clamp(1.1rem, 2vw, 1.45rem); font-weight: 700; line-height: 1.3; letter-spacing: -0.2px; }
    .main-header p { margin: 0.3rem 0 0 0; opacity: 0.92; font-size: 0.9rem; }

    /* Pill Top Navigation */
    div[data-testid="stHorizontalBlock"] button[kind="primary"] {
        background-color: #136765 !important;
        border-color: #136765 !important;
        color: #ffffff !important;
        border-radius: 999px !important;
        font-weight: 600 !important;
        font-size: 0.85rem !important;
        white-space: nowrap !important;
        box-shadow: 0 2px 8px rgba(19, 103, 101, 0.25);
    }
    div[data-testid="stHorizontalBlock"] button[kind="secondary"] {
        border-radius: 999px !important;
        border: 1px solid #d5e3e2 !important;
        background-color: #f6fbfa !important;
        color: #136765 !important;
        font-weight: 500 !important;
        font-size: 0.85rem !important;
        white-space: nowrap !important;
        transition: all 0.15s ease;
    }
    div[data-testid="stHorizontalBlock"] button[kind="secondary"]:hover {
        background-color: #e4f3f1 !important;
        border-color: #136765 !important;
    }

    /* Metric Cards */
    div[data-testid="stMetric"] {
        background-color: #f8fcfb;
        border: 1px solid #d9eae8;
        border-radius: 12px;
        padding: 0.75rem 1rem;
        box-shadow: 0 1px 4px rgba(0, 0, 0, 0.03);
    }
    div[data-testid="stMetricLabel"] { font-size: 0.84rem; color: #3c5957; font-weight: 600; }

    /* Sidebar & Info Cards */
    .model-pill {
        background-color: #eafaf0;
        border-left: 4px solid #136765;
        padding: 0.7rem 0.85rem;
        border-radius: 8px;
        font-size: 0.88rem;
        margin-bottom: 0.8rem;
    }
    .dl-card {
        background-color: #f8fcfb;
        border: 1px solid #d9eae8;
        border-radius: 12px;
        padding: 1rem;
        margin-bottom: 0.6rem;
        min-height: 115px;
    }
    .dl-card h4 { margin: 0 0 0.35rem 0; color: #136765; font-size: 1rem; }
    .dl-card p { margin: 0; font-size: 0.86rem; color: #4a5d5c; }
    </style>
    <div class="main-header">
        <h2>✈️ Sistem Peramalan Data Bandara A Menggunakan Metode SARIMA</h2>
        <p>Analisis deret waktu, identifikasi model, evaluasi akurasi, dan peramalan pengunjung dengan tampilan interaktif yang mudah dipahami.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


def style_axes(ax, ylabel=None, title=None):
    if title:
        ax.set_title(title, fontsize=12, fontweight="bold", pad=10, color="#173836")
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=10, color="#355250")
    ax.yaxis.set_major_formatter(THOUSAND_FMT)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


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
# Inisialisasi Session State & Dataset Default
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
# Navigasi Top Bar Simple & Menarik
# ------------------------------------------------------------------------------
NAV_ITEMS = [
    ("1. Dashboard", "🏠", "Dashboard"),
    ("2. Upload Dataset", "📂", "Upload"),
    ("3. Analisis Data", "📊", "Analisis"),
    ("4. Identifikasi Model", "🔎", "Identifikasi"),
    ("5. Perhitungan SARIMA", "🧮", "SARIMA"),
    ("6. Evaluasi Model", "🎯", "Evaluasi"),
    ("7. Hasil Peramalan", "📈", "Peramalan"),
    ("8. Download Hasil", "📥", "Download"),
]

nav_cols = st.columns(len(NAV_ITEMS), gap="small")
for col, (key, icon, short_lbl) in zip(nav_cols, NAV_ITEMS):
    is_active = st.session_state["active_menu"] == key
    if col.button(
        f"{icon} {short_lbl}",
        key=f"nav_{key}",
        type="primary" if is_active else "secondary",
        width="stretch",
    ):
        st.session_state["active_menu"] = key
        st.rerun()

menu = st.session_state["active_menu"]
st.markdown("<div style='margin-bottom: 0.45rem;'></div>", unsafe_allow_html=True)

# ------------------------------------------------------------------------------
# Sidebar Ringkas & Ramah Pengguna
# ------------------------------------------------------------------------------
st.sidebar.markdown("### ⚙️ Pengaturan Cepat")
pill_slot = st.sidebar.empty()

train_ratio = st.sidebar.slider(
    "Proporsi Data Latih",
    0.70, 0.95, 0.90, 0.05,
    help="Menentukan persentase data historis untuk melatih model (standar: 90% latih, 10% uji).",
)
h_steps = st.sidebar.slider(
    "Horizon Peramalan (bulan)",
    1, 12, 6, 1,
    help="Jumlah bulan ke depan yang ingin diramalkan setelah data terakhir.",
)

with st.sidebar.expander("🔧 Ubah Orde SARIMA Manual", expanded=False):
    st.caption("Atur parameter non-musiman (p,d,q) dan musiman (P,D,Q)[s].")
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

cur_ord = st.session_state["sarima_order"]
cur_seas = st.session_state["sarima_seasonal"]
pill_slot.markdown(
    f"""
    <div class="model-pill">
        <strong>Model Aktif:</strong><br>
        <code>SARIMA{cur_ord}{cur_seas[:3]}[{cur_seas[3]}]</code>
    </div>
    """,
    unsafe_allow_html=True,
)

if st.sidebar.button("🔄 Reset ke Model Terbaik", width="stretch"):
    st.session_state["sarima_order"] = (1, 0, 2)
    st.session_state["sarima_seasonal"] = (1, 1, 0, 12)
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.caption("💡 **Alur Penggunaan:**\n1. Cek/upload data di **Upload**\n2. Lihat pola data di **Analisis & Identifikasi**\n3. Evaluasi akurasi di **SARIMA & Evaluasi**\n4. Lihat & unduh prediksi di **Peramalan & Download**")

# ------------------------------------------------------------------------------
# Parsing Dataset Aktif (jika sudah tersedia)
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


def ensure_data_loaded():
    if df_clean is None or len(df_clean) < 20:
        st.warning("Silakan unggah dataset terlebih dahulu pada menu **📂 Upload** (minimal 20 observasi).")
        st.stop()


# ==============================================================================
# 1. DASHBOARD
# ==============================================================================
if menu == "1. Dashboard":
    ensure_data_loaded()
    st.subheader("🏠 Ringkasan Sistem & Hasil Peramalan")
    st.caption("Gambaran umum dataset aktif, performa akurasi model SARIMA, dan ringkasan prediksi ke depan.")

    res90 = cached_fit(y_tuple, n_train, order, seasonal)
    res100, df_fc = cached_forecast(df_clean, order, seasonal, h_steps)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah Data", f"{n_total} Bulan", f"Latih {n_train} | Uji {n_test}")
    c2.metric("Periode Historis", f"{df_clean['Bulan'].iloc[0]} {int(df_clean['Tahun'].iloc[0])}", f"s.d. {df_clean['Bulan'].iloc[-1]} {int(df_clean['Tahun'].iloc[-1])}")
    mape_str = f"MAPE Uji: {res90['mape_test']:.2f}% ({mape_category(res90['mape_test'])})" if res90 else "-"
    c3.metric("Model Terpilih", model_name, mape_str)
    c4.metric(f"Prediksi {df_fc['Periode'].iloc[0]}", f"{df_fc['Ŷt (Ramalan)'].iloc[0]:,.0f}", f"Total {h_steps} bln: {df_fc['Ŷt (Ramalan)'].sum():,.0f}")

    wn_status = (
        f"✅ Residual Acak / White Noise (Ljung-Box p = {res90['lb_p']:.3f})"
        if res90 and res90["white_noise"]
        else f"⚠️ Ada Autokorelasi Residual (Ljung-Box p = {res90['lb_p']:.3f})"
    )
    st.info(f"**Dataset Aktif:** `{st.session_state['dataset_name']}` · **Variabel Target:** `{quality['target_col']}` · {wn_status}")

    col_left, col_right = st.columns([1.45, 1])
    with col_left:
        fig, ax = plt.subplots(figsize=(10, 4.4))
        ax.plot(df_clean["Tanggal"], df_clean["Yt"], color=TEAL, linewidth=2.1, label="Aktual Historis")
        ax.plot(df_fc["Tanggal"], df_fc["Ŷt (Ramalan)"], color=CORAL, linewidth=2.4, marker="o", label=f"Ramalan {h_steps} Periode")
        ax.fill_between(df_fc["Tanggal"], df_fc["Batas Bawah 95%"], df_fc["Batas Atas 95%"], color=CORAL, alpha=0.16, label="Interval Prediksi 95%")
        style_axes(ax, ylabel=quality["target_col"], title=f"Tren Historis & Ramalan – {model_name}")
        ax.legend(frameon=True, facecolor="white", framealpha=0.9)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_right:
        st.markdown(f"**Ringkasan Prediksi {h_steps} Bulan ke Depan**")
        disp_fc = df_fc[["Periode", "Ŷt (Ramalan)", "Batas Bawah 95%", "Batas Atas 95%"]].copy()
        st.dataframe(
            disp_fc.style.format({
                "Ŷt (Ramalan)": "{:,.0f}",
                "Batas Bawah 95%": "{:,.0f}",
                "Batas Atas 95%": "{:,.0f}",
            }),
            width="stretch",
            hide_index=True,
        )
        qa1, qa2 = st.columns(2)
        if qa1.button("📈 Detail Ramalan", width="stretch"):
            st.session_state["active_menu"] = "7. Hasil Peramalan"
            st.rerun()
        if qa2.button("📥 Unduh Excel", width="stretch"):
            st.session_state["active_menu"] = "8. Download Hasil"
            st.rerun()


# ==============================================================================
# 2. UPLOAD DATASET
# ==============================================================================
elif menu == "2. Upload Dataset":
    st.subheader("📂 Upload & Konfigurasi Dataset")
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

    df_preview, q_prev = parse_dataset(raw_df, mode_key, dt_col, yr_col, mo_col, tgt_col)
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
    st.subheader("📊 Analisis Data, Kualitas Data & Uji Stasioneritas ADF")
    st.caption("Memeriksa kelengkapan data historis, pola tren/musiman, serta kestasioneran data sebelum pemodelan.")

    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Baris Mentah", quality["n_raw"])
    q2.metric("Observasi Bersih", quality["n_clean"])
    q3.metric("Data Kosong", f"{quality['missing_target']} Target · {quality['missing_date']} Tanggal")
    q4.metric("Duplikat Periode", quality["duplicates"])

    fig, ax = plt.subplots(figsize=(12, 4.2))
    ax.plot(df_clean["Tanggal"], df_clean["Yt"], color=TEAL, marker="o", markersize=4, linewidth=2.1, label="Data Aktual (Yt)")
    style_axes(ax, ylabel=quality["target_col"], title=f"Pergerakan Data Aktual – {quality['target_col']}")
    ax.set_xlabel("Periode")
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
        st.caption("Data disebut **stasioner** bila nilai Statistik ADF lebih kecil dari Nilai Kritis 5% (tolak H₀).")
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
    st.subheader("🔎 Identifikasi Model SARIMA (ACF, PACF & Parameter)")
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
    axes[0].bar(lags, acf_v[1:], color=TEAL, width=0.55)
    axes[0].axhline(bound, color=CORAL, linestyle="--", linewidth=1.2, label=f"Batas 95% (±{bound:.3f})")
    axes[0].axhline(-bound, color=CORAL, linestyle="--", linewidth=1.2)
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_title(f"ACF (d={order[1]}, D={seasonal[1]}, s={seasonal[3]}, n={len(w_train)})", fontweight="bold")
    axes[0].set_xlabel("Lag (k)")
    axes[0].spines["top"].set_visible(False); axes[0].spines["right"].set_visible(False)
    axes[0].grid(True, linestyle="--", alpha=0.3)
    axes[0].legend()

    axes[1].bar(lags, pacf_v[1:], color=TEAL, width=0.55)
    axes[1].axhline(bound, color=CORAL, linestyle="--", linewidth=1.2, label=f"Batas 95% (±{bound:.3f})")
    axes[1].axhline(-bound, color=CORAL, linestyle="--", linewidth=1.2)
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_title(f"PACF (d={order[1]}, D={seasonal[1]}, s={seasonal[3]}, n={len(w_train)})", fontweight="bold")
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
            "- Batang yang melewati garis putus-putus merah menandakan autokorelasi signifikan pada taraf 95%.\n"
            "- Pada $W_t = Y_t - Y_{t-12}$, **ACF meluruh perlahan** sementara **PACF terputus tajam setelah lag 1**, yang merupakan ciri khas komponen **AR(1)**."
        )


# ==============================================================================
# 5. PERHITUNGAN SARIMA
# ==============================================================================
elif menu == "5. Perhitungan SARIMA":
    ensure_data_loaded()
    st.subheader(f"🧮 Perhitungan Manual SARIMA – {model_name}")
    st.caption("Menampilkan proses differencing, estimasi parameter CSS, pencarian model terbaik, dan tabel rekursi lengkap.")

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
    st.subheader(f"🎯 Evaluasi Akurasi & Diagnostik Residual – {model_name}")
    st.caption("Mengukur seberapa akurat prediksi model pada data uji dan memeriksa keacakan residual.")

    res90 = cached_fit(y_tuple, n_train, order, seasonal)
    if res90 is None:
        st.error("Model tidak valid. Sesuaikan orde di sidebar.")
        st.stop()

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("MAE (Uji)", f"{res90['mae_test']:,.2f}", "Rata-rata selisih absolut")
    m2.metric("MSE (Uji)", f"{res90['mse_test']:,.0f}")
    m3.metric("RMSE (Uji)", f"{res90['rmse_test']:,.2f}")
    m4.metric("MAPE (Uji)", f"{res90['mape_test']:.2f}%", mape_category(res90["mape_test"]))
    m5.metric("R² (Uji)", f"{res90['r2_test']:.4f}", "Kecocokan variasi uji")

    st.markdown("**Diagnostik Residual Data Latih & Uji Ljung-Box**")
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("SSE Latih", f"{res90['sse']:,.0f}")
    d2.metric("Std. Error Residual (σ)", f"{res90['sigma']:,.2f}")
    d3.metric("Ljung-Box Q (12 lag)", f"{res90['lb_stat']:.4f}")
    d4.metric("Ljung-Box p-value", f"{res90['lb_p']:.4f}", "✅ White Noise" if res90["white_noise"] else "⚠️ Tidak Acak")

    if res90["white_noise"]:
        st.success("✅ **Kesimpulan Diagnostik:** p-value Ljung-Box ≥ 0,05 (gagal menolak H₀). Residual bersifat acak (*white noise*) tanpa autokorelasi tersisa, sehingga model layak digunakan untuk peramalan.")
    else:
        st.warning("⚠️ **Kesimpulan Diagnostik:** p-value Ljung-Box < 0,05 (tolak H₀). Masih terdapat autokorelasi pada residual; pertimbangkan memilih kandidat lain pada menu **🧮 SARIMA → Grid Search**.")

    t_first = res90["t_first"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.4))
    axes[0].plot(df_clean["Tanggal"], df_clean["Yt"], color=TEAL, linewidth=2.1, label="Aktual (Yt)")
    axes[0].plot(df_clean.loc[df_clean["t"] >= t_first, "Tanggal"], res90["Y_hat"][t_first-1:], color=CORAL, linestyle="--", linewidth=2, label="Ramalan (Ŷt)")
    axes[0].axvline(df_clean["Tanggal"].iloc[n_train], color="gray", linestyle=":", label="Awal Data Uji")
    style_axes(axes[0], ylabel=quality["target_col"], title="Perbandingan Aktual vs Ramalan")
    axes[0].legend(frameon=True, facecolor="white")

    resid_tr = res90["e"][t_first-1:n_train]
    axes[1].plot(df_clean.loc[(df_clean["t"] >= t_first) & (df_clean["t"] <= n_train), "Tanggal"], resid_tr, color=TEAL, marker="o", markersize=4)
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
    st.subheader(f"📈 Hasil Peramalan {h_steps} Periode ke Depan – {model_name}")
    st.caption("Model dilatih ulang memakai 100% data historis untuk memprediksi periode berikutnya beserta interval kepercayaan 95%.")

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
    ax.plot(df_clean["Tanggal"], df_clean["Yt"], color=TEAL, linewidth=2.1, label="Data Aktual Historis")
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
    st.subheader("📥 Unduh Laporan & Hasil Peramalan (Excel)")
    st.caption("Pilih file yang ingin diunduh sesuai kebutuhan pelaporan atau lampiran.")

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
