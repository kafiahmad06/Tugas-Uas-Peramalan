# Implementasi Peramalan Data Bandara A (Pintu Udara) Menggunakan Metode SARIMA

Notebook ini mengimplementasikan seluruh alur **Tahap 1 – Perhitungan Manual SARIMA** (`Perhitungan_Manual_SARIMA_Bandara_A.xlsx`) ke dalam Python di Google Colab secara berurutan, mulai dari unggah dataset, pra-pemrosesan, pembagian 90:10, uji stasioneritas ADF, differencing, identifikasi ACF/PACF, grid search dengan metode CSS (*Conditional Sum of Squares*), evaluasi metrik, uji residual Ljung-Box, hingga pelatihan ulang 100% data dan peramalan 6 bulan ke depan beserta interval prediksi 95%.

---

## 🔹 CELL 1 — Tahap 1: Import Library dan Konfigurasi

**Fungsi kode:** Mengimpor seluruh library Python yang dibutuhkan (`pandas`, `numpy`, `matplotlib`, `scipy`, `scikit-learn`, dan `statsmodels`) serta mengatur tampilan tabel dan grafik.

**Output yang diharapkan:** Pesan konfirmasi seluruh library berhasil dimuat tanpa error.

```python
# ==============================================================================
# CELL 1: Import Library dan Konfigurasi
# ==============================================================================
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.optimize import minimize
from scipy.stats import chi2, norm
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from statsmodels.tsa.stattools import adfuller, acf, pacf
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.statespace.sarimax import SARIMAX
try:
    from IPython.display import display as show_df
except Exception:
    show_df = print

plt.rcParams["figure.figsize"] = (12, 5)
plt.rcParams["axes.grid"] = True
pd.set_option("display.max_columns", 20)
pd.set_option("display.width", 140)

print("Semua library berhasil dimuat!")
```

---

## 🔹 CELL 2 — Tahap 2: Upload dan Muat Dataset Bandara A

**Fungsi kode:** Menyediakan antarmuka unggah file pada Google Colab (`google.colab.files.upload()`), dengan fallback otomatis membaca file lokal jika sudah berada di direktori kerja, lalu membaca file Excel/CSV.

**Output yang diharapkan:** Nama file yang berhasil dimuat, jumlah baris dan kolom, serta 5 baris awal dataset.

```python
# ==============================================================================
# CELL 2: Upload dan Muat Dataset Bandara A
# ==============================================================================
import os
try:
    from IPython.display import display as show_df
except Exception:
    show_df = print

DEFAULT_FILENAME = "dataset pengunjung bandara A. Pintu Udara (1).xlsx"

try:
    from google.colab import files
    if not os.path.exists(DEFAULT_FILENAME):
        print("Silakan pilih file dataset Bandara A (Excel/CSV):")
        uploaded = files.upload()
        filename = list(uploaded.keys())[0]
    else:
        filename = DEFAULT_FILENAME
except ImportError:
    filename = DEFAULT_FILENAME

if filename.lower().endswith(".csv"):
    df_raw = pd.read_csv(filename)
else:
    df_raw = pd.read_excel(filename)

print(f"File dimuat : {filename}")
print(f"Ukuran data : {df_raw.shape[0]} baris x {df_raw.shape[1]} kolom")
show_df(df_raw.head(10))
```

---

## 🔹 CELL 3 — Tahap 3: Preprocessing, Pemeriksaan Kualitas Data & Visualisasi Awal

**Fungsi kode:**
1. Memetakan nama bulan Indonesia (`Januari`–`Desember`) menjadi indeks numerik `1–12` untuk membentuk kolom `Tanggal` bertipe `datetime` bulanan.
2. Mengurutkan data secara kronologis, memastikan kolom target bertipe numerik, serta memeriksa nilai kosong (*missing value*), duplikat, dan statistik deskriptif.
3. Menampilkan grafik deret waktu data aktual `Yt`.

**Output yang diharapkan:** Ringkasan 60 observasi (0 missing, 0 duplikat), statistik deskriptif (min = 1.609, max = 1.108.133, mean = 534.262,67), dan grafik deret waktu historis.

```python
# ==============================================================================
# CELL 3: Preprocessing, Kualitas Data & Visualisasi Awal
# ==============================================================================
bulan_map = {
    "Januari": 1, "Februari": 2, "Maret": 3, "April": 4,
    "Mei": 5, "Juni": 6, "Juli": 7, "Agustus": 8,
    "September": 9, "Oktober": 10, "November": 11, "Desember": 12
}

df = df_raw.copy()
df.columns = [c.strip() for c in df.columns]
df["Bulan"] = df["Bulan"].astype(str).str.strip()
df["Bulan_Num"] = df["Bulan"].map(bulan_map)
df["Tahun"] = df["Tahun"].astype(int)
df["Yt"] = pd.to_numeric(df["Jumlah Pengunjung"], errors="coerce")
df["Tanggal"] = pd.to_datetime(dict(year=df["Tahun"], month=df["Bulan_Num"], day=1))
df = df.sort_values("Tanggal").reset_index(drop=True)
df["t"] = np.arange(1, len(df) + 1)

print("=== Pemeriksaan Kualitas Data ===")
print(f"Jumlah observasi : {len(df)}")
print(f"Periode          : {df['Bulan'].iloc[0]} {df['Tahun'].iloc[0]} s.d. {df['Bulan'].iloc[-1]} {df['Tahun'].iloc[-1]}")
print(f"Missing values   : {df[['Tahun', 'Bulan', 'Yt']].isna().sum().to_dict()}")
print(f"Duplikat periode : {df.duplicated(subset=['Tahun', 'Bulan_Num']).sum()}")
print("\n=== Statistik Deskriptif Yt ===")
print(df["Yt"].describe().apply(lambda x: f"{x:,.2f}"))

fig, ax = plt.subplots(figsize=(12, 4.5))
ax.plot(df["Tanggal"], df["Yt"], marker="o", markersize=4, color="#136765", linewidth=2, label="Aktual (Yt)")
ax.set_title("Jumlah Pengunjung Bandara A (Pintu Udara) – Jan 2021 s.d. Des 2025", fontsize=13, fontweight="bold")
ax.set_xlabel("Periode")
ax.set_ylabel("Jumlah Pengunjung")
ax.legend()
plt.tight_layout()
plt.show()
```

---

## 🔹 CELL 4 — Tahap 4: Pembagian Data Latih dan Data Uji (90 : 10)

**Fungsi kode:** Membagi 60 observasi menjadi 90% data latih (`ROUND(0.9 * 60) = 54` bulan: Jan 2021–Jun 2025) dan 10% data uji (`6` bulan: Jul 2025–Des 2025) sesuai formula pada sheet `Evaluasi 90-10`, lalu memvisualisasikan batas pembagiannya.

**Output yang diharapkan:** Informasi jumlah dan rentang data latih (54 bulan) serta data uji (6 bulan), disertai grafik pemisahan data.

```python
# ==============================================================================
# CELL 4: Pembagian Data Latih & Uji (90 : 10)
# ==============================================================================
prop_latih = 0.90
n_total = len(df)
n_train = int(round(prop_latih * n_total))
n_test = n_total - n_train

df["Data"] = np.where(df["t"] <= n_train, "Latih", "Uji")
train_df = df.iloc[:n_train].copy()
test_df = df.iloc[n_train:].copy()

y = df["Yt"].to_numpy(dtype=float)
y_train = train_df["Yt"].to_numpy(dtype=float)
y_test = test_df["Yt"].to_numpy(dtype=float)

print(f"Total data  : {n_total} bulan")
print(f"Data Latih  : {n_train} bulan (t=1..{n_train}, {train_df['Bulan'].iloc[0]} {train_df['Tahun'].iloc[0]} - {train_df['Bulan'].iloc[-1]} {train_df['Tahun'].iloc[-1]})")
print(f"Data Uji    : {n_test} bulan (t={n_train+1}..{n_total}, {test_df['Bulan'].iloc[0]} {test_df['Tahun'].iloc[0]} - {test_df['Bulan'].iloc[-1]} {test_df['Tahun'].iloc[-1]})")

fig, ax = plt.subplots(figsize=(12, 4.5))
ax.plot(train_df["Tanggal"], train_df["Yt"], color="#136765", linewidth=2, marker="o", markersize=4, label="Data Latih (90%)")
ax.plot(test_df["Tanggal"], test_df["Yt"], color="#E4572E", linewidth=2, marker="s", markersize=5, label="Data Uji (10%)")
ax.axvline(test_df["Tanggal"].iloc[0], color="gray", linestyle="--", alpha=0.7, label="Batas Split 90:10")
ax.set_title("Pembagian Data Latih (54 Bulan) & Data Uji (6 Bulan)", fontsize=13, fontweight="bold")
ax.set_xlabel("Periode")
ax.set_ylabel("Jumlah Pengunjung")
ax.legend()
plt.tight_layout()
plt.show()
```

---

## 🔹 CELL 5 — Tahap 5: Pengujian Stasioneritas Augmented Dickey-Fuller (ADF)

**Fungsi kode:** Menjalankan uji ADF (`adfuller` dengan konstanta dan pemilihan lag otomatis AIC) pada data asli $Y_t$, hasil seasonal differencing $D=1$ ($W_t = Y_t - Y_{t-12}$), serta double differencing $d=1, D=1$ ($(1-B)(1-B^{12})Y_t$).

**Output yang diharapkan:** Tabel statistik ADF, p-value, lag AIC, nilai kritis 5%, dan kesimpulan status stasioneritas masing-masing deret.

```python
# ==============================================================================
# CELL 5: Uji Stasioneritas Augmented Dickey-Fuller (ADF)
# ==============================================================================
def ringkasan_adf(series, nama):
    res = adfuller(series, regression="c", autolag="AIC")
    stat, pval, usedlag, nobs, crit, _ = res
    status = "Stasioner (Tolak H0)" if pval < 0.05 else "Tidak Stasioner (Gagal Tolak H0)"
    return {
        "Deret Waktu": nama,
        "Statistik ADF": round(stat, 4),
        "p-value": pval,
        "Lag (AIC)": usedlag,
        "n_obs": nobs,
        "Kritis 5%": round(crit["5%"], 4),
        "Status (alpha=5%)": status
    }

y_D1 = y[12:] - y[:-12]
y_d1_D1 = np.diff(y_D1)

adf_table = pd.DataFrame([
    ringkasan_adf(y, "Data Asli Yt (n=60)"),
    ringkasan_adf(y_D1, "Seasonal Diff D=1: (1 - B^12)Yt (n=48)"),
    ringkasan_adf(y_d1_D1, "Double Diff d=1, D=1: (1-B)(1-B^12)Yt (n=47)")
])

show_df(adf_table)
```

---

## 🔹 CELL 6 — Tahap 6: Perhitungan Differencing & Grafik ACF / PACF

**Fungsi kode:**
1. Menghitung seasonal differencing $W_t = Y_t - Y_{t-12}$ ($D=1, s=12$) pada data latih ($t=13..54, n=42$) dan menampilkan contoh beberapa baris perhitungannya.
2. Menghitung nilai numerik ACF dan PACF serta menampilkan grafik ACF & PACF dengan batas signifikansi 95% ($\pm 1{,}96/\sqrt{42} = \pm 0{,}3024$).

**Output yang diharapkan:** Tabel contoh hasil differencing $W_t$, grafik deret $W_t$, serta plot dan tabel ACF/PACF yang menunjukkan ACF meluruh dan PACF terputus pada lag 1 (sinyal kuat AR(1)).

```python
# ==============================================================================
# CELL 6: Perhitungan Differencing & Grafik ACF / PACF
# ==============================================================================
df["Wt_D1"] = df["Yt"] - df["Yt"].shift(12)
w_train = df.loc[(df["t"] >= 13) & (df["t"] <= n_train), "Wt_D1"].to_numpy()

print("Contoh perhitungan manual Seasonal Differencing Wt = Yt - Y(t-12):")
show_df(df.loc[df["t"].isin([13, 14, 15, 25, 26, 53, 54]), ["t", "Tahun", "Bulan", "Yt", "Wt_D1"]])

# Hitung ACF & PACF numerik (lag 1..12) pada data latih Wt
acf_vals = acf(w_train, nlags=12, fft=False)
pacf_vals = pacf(w_train, nlags=12, method="ywm")
batas_95 = 1.96 / np.sqrt(len(w_train))

acf_df = pd.DataFrame({
    "Lag (k)": np.arange(1, 13),
    "ACF": np.round(acf_vals[1:], 4),
    "PACF": np.round(pacf_vals[1:], 4),
    "Batas +95%": round(batas_95, 4),
    "Batas -95%": round(-batas_95, 4),
    "ACF Signifikan?": np.where(np.abs(acf_vals[1:]) > batas_95, "Signifikan", "Tidak")
})
show_df(acf_df)

fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
axes[0].plot(df.loc[df["t"] >= 13, "Tanggal"], df.loc[df["t"] >= 13, "Wt_D1"], color="#136765", marker="o", markersize=3)
axes[0].axhline(0, color="black", linewidth=0.8, linestyle="--")
axes[0].set_title("Deret Wt = (1 - B^12)Yt", fontweight="bold")
axes[0].set_xlabel("Periode")

plot_acf(w_train, lags=12, ax=axes[1], zero=False)
axes[1].set_title("ACF dari Wt (Data Latih, n=42)", fontweight="bold")

plot_pacf(w_train, lags=12, ax=axes[2], zero=False, method="ywm")
axes[2].set_title("PACF dari Wt (Data Latih, n=42)", fontweight="bold")

plt.tight_layout()
plt.show()
```

---

## 🔹 CELL 7 — Tahap 7: Definisi Fungsi Estimasi SARIMA Metode CSS (Konsisten dengan Excel)

**Fungsi kode:** Mengimplementasikan algoritma rekursif SARIMA $(p,d,q)(P,D,Q)[s]$ menggunakan metode **Conditional Sum of Squares (CSS)** yang meminimumkan $\text{SSE} = \sum e_t^2$ sejak periode residual pertama $t_{\text{pertama}}$, lengkap dengan polinomial differencing $\Delta(B)$, polinomial gabungan AR $A(B) = \phi(B)\Phi(B^s)$, polinomial gabungan MA $M(B) = \theta(B)\Theta(B^s)$, serta pengecekan syarat stasioneritas & invertibilitas ketat ($|z| > 1{,}02$).

**Output yang diharapkan:** Definisi fungsi `fit_sarima_css` siap digunakan untuk pencarian model dan estimasi parameter.

```python
# ==============================================================================
# CELL 7: Definisi Fungsi Estimasi SARIMA (CSS)
# ==============================================================================
def poly_mul(a, b):
    return np.convolve(a, b)

def diff_poly(d, D, s=12):
    p = np.array([1.0])
    for _ in range(d):
        p = poly_mul(p, np.array([1.0, -1.0]))
    if D > 0:
        sp = np.zeros(s + 1)
        sp[0] = 1.0
        sp[s] = -1.0
        for _ in range(D):
            p = poly_mul(p, sp)
    return p

def combined_polys(phi, Phi, theta, Theta, s=12):
    p_ar = np.array([1.0] + [-x for x in phi])
    p_sar = np.zeros(len(Phi) * s + 1)
    p_sar[0] = 1.0
    for j, val in enumerate(Phi, 1):
        p_sar[j * s] = -val
    A = poly_mul(p_ar, p_sar)

    p_ma = np.array([1.0] + [x for x in theta])
    p_sma = np.zeros(len(Theta) * s + 1)
    p_sma[0] = 1.0
    for j, val in enumerate(Theta, 1):
        p_sma[j * s] = val
    M = poly_mul(p_ma, p_sma)
    return A, M

def is_valid_roots(phi, Phi, theta, Theta, min_mod=1.02):
    for coefs in [phi, Phi]:
        if len(coefs) > 0:
            roots = np.roots(np.array([1.0] + [-x for x in coefs])[::-1])
            if np.any(np.abs(roots) <= min_mod):
                return False
    for coefs in [theta, Theta]:
        if len(coefs) > 0:
            roots = np.roots(np.array([1.0] + [x for x in coefs])[::-1])
            if np.any(np.abs(roots) <= min_mod):
                return False
    return True

def fit_sarima_css(y_series, n_train, order, seasonal_order, min_mod=1.02, n_starts=4, maxiter_init=600, maxiter_polish=1200):
    p, d, q = order
    P, D, Q, s = seasonal_order
    y_arr = np.asarray(y_series, dtype=float)
    n = len(y_arr)
    delta = diff_poly(d, D, s)
    d_lag = len(delta) - 1

    W = np.zeros(n)
    for t in range(d_lag, n):
        W[t] = np.dot(delta, y_arr[t - d_lag : t + 1][::-1])

    t_first = d_lag + max(p + P * s, q + Q * s)
    n_params = p + q + P + Q
    if t_first >= n_train - 3:
        return None

    def eval_series(params, full=False):
        idx = 0
        phi = params[idx:idx+p]; idx += p
        theta = params[idx:idx+q]; idx += q
        Phi = params[idx:idx+P]; idx += P
        Theta = params[idx:idx+Q]; idx += Q
        A, M = combined_polys(phi, Phi, theta, Theta, s)
        ar_terms = [(k, A[k]) for k in range(1, len(A)) if abs(A[k]) > 0]
        ma_terms = [(k, M[k]) for k in range(1, len(M)) if abs(M[k]) > 0]

        limit = n if full else n_train
        W_star = W.copy()
        W_hat = np.zeros(limit)
        e = np.zeros(limit)
        Y_star = y_arr.copy()
        Y_hat = np.zeros(limit)

        sse = 0.0
        for t in range(t_first, limit):
            wh = 0.0
            for k, ak in ar_terms:
                if t - k >= 0:
                    wh -= ak * W_star[t - k]
            for k, mk in ma_terms:
                if t - k >= 0:
                    wh += mk * e[t - k]
            W_hat[t] = wh
            if t < n_train:
                e[t] = W[t] - wh
                sse += e[t] ** 2
                W_star[t] = W[t]
                Y_star[t] = y_arr[t]
            else:
                e[t] = 0.0
                W_star[t] = wh

            yh = wh - sum(delta[k] * Y_star[t - k] for k in range(1, len(delta)))
            Y_hat[t] = yh
            if t >= n_train:
                Y_star[t] = yh
        return sse, e, W, W_star, W_hat, Y_star, Y_hat, A, M, delta

    if n_params == 0:
        best_x = np.array([])
    else:
        def obj(params):
            idx = 0
            phi = params[idx:idx+p]; idx += p
            theta = params[idx:idx+q]; idx += q
            Phi = params[idx:idx+P]; idx += P
            Theta = params[idx:idx+Q]; idx += Q
            if not is_valid_roots(phi, Phi, theta, Theta, min_mod=min_mod):
                return 1e25 + np.sum(params ** 2) * 1e20
            sse, *_ = eval_series(params, full=False)
            return sse

        rng = np.random.default_rng(123)
        starts = [np.zeros(n_params)] + [rng.uniform(-0.35, 0.35, n_params) for _ in range(max(0, n_starts - 1))]
        best_res = None
        for st in starts:
            res = minimize(obj, st, method="Nelder-Mead", options={"maxiter": maxiter_init, "xatol": 1e-6, "fatol": 1e-3})
            if best_res is None or res.fun < best_res.fun:
                best_res = res
        best_res = minimize(obj, best_res.x, method="Nelder-Mead", options={"maxiter": maxiter_polish, "xatol": 1e-9, "fatol": 1e-6})
        best_x = best_res.x

        idx = 0
        phi = best_x[idx:idx+p]; idx += p
        theta = best_x[idx:idx+q]; idx += q
        Phi = best_x[idx:idx+P]; idx += P
        Theta = best_x[idx:idx+Q]; idx += Q
        if not is_valid_roots(phi, Phi, theta, Theta, min_mod=min_mod):
            return None

    sse, e, W_arr, W_star, W_hat, Y_star, Y_hat, A, M, delta = eval_series(best_x, full=True)
    resid = e[t_first:n_train]
    n_eff = len(resid)
    sigma2 = sse / max(1, n_eff - n_params)
    sigma = np.sqrt(sigma2)

    # Uji Ljung-Box pada 12 lag menggunakan statsmodels
    lags_lb = min(12, n_eff - 1)
    lb_df = acorr_ljungbox(resid, lags=[lags_lb], model_df=min(n_params, lags_lb - 1), return_df=True)
    lb_stat = float(lb_df["lb_stat"].iloc[0])
    lb_p = float(lb_df["lb_pvalue"].iloc[0])

    res_dict = {
        "order": order, "seasonal": seasonal_order, "params": best_x,
        "t_first": t_first + 1, "n_eff": n_eff, "k": n_params,
        "sse": sse, "sigma2": sigma2, "sigma": sigma,
        "lb_stat": lb_stat, "lb_p": lb_p, "white_noise": lb_p >= 0.05,
        "W": W_arr, "W_star": W_star, "W_hat": W_hat, "e": e,
        "Y_star": Y_star, "Y_hat": Y_hat, "A": A, "M": M, "delta": delta
    }

    if n_train < n:
        err = y_arr[n_train:] - Y_hat[n_train:]
        res_dict["mae_test"] = float(np.mean(np.abs(err)))
        res_dict["mse_test"] = float(np.mean(err ** 2))
        res_dict["rmse_test"] = float(np.sqrt(res_dict["mse_test"]))
        res_dict["mape_test"] = float(np.mean(np.abs(err / y_arr[n_train:])) * 100.0)
        res_dict["r2_test"] = float(r2_score(y_arr[n_train:], Y_hat[n_train:]))
    return res_dict

print("Fungsi fit_sarima_css siap digunakan.")
```

---

## 🔹 CELL 8 — Tahap 8: Pencarian Kandidat Model (Grid Search) & Uji Sensitivitas

**Fungsi kode:** Menjalankan pencarian grid pada kandidat kombinasi $(p, d, q)(P, D, Q)[12]$ pada skenario 90:10, mengurutkan berdasarkan MAPE data uji, memeriksa Ljung-Box *p-value*, memilih model terbaik yang memenuhi syarat *white noise* ($p \ge 0{,}05$), serta mengevaluasi sensitivitas MAPE uji pada rasio 90:10, 85:15, 80:20, 75:25, dan 70:30.

**Output yang diharapkan:** Tabel peringkat 12 model teratas (menunjukkan `SARIMA(1,0,2)(1,1,0)[12]` sebagai model terbaik yang lolos Ljung-Box dengan MAPE Uji ≈ 2,30% dan $p = 0{,}123$) serta tabel sensitivitas.

```python
# ==============================================================================
# CELL 8: Pencarian Kandidat Model (Grid Search) & Sensitivitas
# ==============================================================================
hasil_grid = []
for d_val, D_val in [(0, 1), (1, 1), (1, 0)]:
    for p_val in [0, 1, 2]:
        for q_val in [0, 1, 2]:
            for P_val in [0, 1]:
                for Q_val in [0, 1]:
                    res = fit_sarima_css(y, n_train, (p_val, d_val, q_val), (P_val, D_val, Q_val, 12), n_starts=2, maxiter_init=300, maxiter_polish=400)
                    if res is not None:
                        nama = f"SARIMA({p_val},{d_val},{q_val})({P_val},{D_val},{Q_val})[12]"
                        hasil_grid.append({
                            "Model": nama,
                            "order": (p_val, d_val, q_val),
                            "seasonal": (P_val, D_val, Q_val, 12),
                            "MAPE Uji (%)": round(res["mape_test"], 2),
                            "RMSE Uji": round(res["rmse_test"]),
                            "MAE Uji": round(res["mae_test"]),
                            "R2 Uji": round(res["r2_test"], 4),
                            "Ljung-Box p": round(res["lb_p"], 3),
                            "Residual acak?": "Ya" if res["white_noise"] else "Tidak"
                        })

df_grid = pd.DataFrame(hasil_grid).sort_values("MAPE Uji (%)").reset_index(drop=True)
df_grid.insert(0, "Peringkat", np.arange(1, len(df_grid) + 1))

print("=== TOP 12 HASIL PENCARIAN MODEL (SKENARIO 90 : 10) ===")
show_df(df_grid.head(12)[["Peringkat", "Model", "MAPE Uji (%)", "RMSE Uji", "MAE Uji", "Ljung-Box p", "Residual acak?"]])

# Pilih model terbaik peringkat teratas yang lolos uji Ljung-Box (Residual acak? == Ya)
best_row = df_grid[df_grid["Residual acak?"] == "Ya"].iloc[0]
best_order = best_row["order"]
best_seasonal = best_row["seasonal"]
print(f"\n>>> Model Terpilih: {best_row['Model']} (Peringkat {best_row['Peringkat']}, MAPE Uji = {best_row['MAPE Uji (%)']}%, Ljung-Box p = {best_row['Ljung-Box p']})")

# Uji Sensitivitas Rasio Latih : Uji
sens_list = []
for label, prop in [("90 : 10", 0.90), ("85 : 15", 0.85), ("80 : 20", 0.80), ("75 : 25", 0.75), ("70 : 30", 0.70)]:
    ntr = int(round(prop * n_total))
    nte = n_total - ntr
    rs = fit_sarima_css(y, ntr, best_order, best_seasonal)
    sens_list.append({
        "Latih : Uji": label,
        "n latih": ntr,
        "n uji": nte,
        "MAPE Uji (%)": round(rs["mape_test"], 2)
    })

print(f"\n=== Sensitivitas MAPE Uji – {best_row['Model']} ===")
show_df(pd.DataFrame(sens_list))
```

---

## 🔹 CELL 9 — Tahap 9: Estimasi Parameter Model Terpilih & Tabel Perhitungan Lengkap (90:10)

**Fungsi kode:** Menampilkan estimasi parameter CSS (`φ1, θ1, θ2, Φ1`), koefisien gabungan (`a1, a12, a13, m1, m2`), serta menyusun tabel perhitungan lengkap (`t, Yt, Data, Wt, Wt*, Ŵt, et, Yt*, Ŷt, Error, Error², |Error|, APE`) yang identik dengan sheet `Evaluasi 90-10` pada file Excel.

**Output yang diharapkan:** Nilai parameter estimasi, koefisien gabungan, serta tabel 60 baris perhitungan SARIMA (menampilkan baris awal `t=24..28` dan baris uji `t=55..60`).

```python
# ==============================================================================
# CELL 9: Parameter Model Terpilih & Tabel Perhitungan Lengkap
# ==============================================================================
res90 = fit_sarima_css(y, n_train, best_order, best_seasonal)
phi1_90, th1_90, th2_90, Phi1_90 = res90["params"]

print("=== Parameter Estimasi CSS (Skenario 90:10) ===")
print(f"φ1 (AR lag 1)   = {phi1_90:.6f}")
print(f"θ1 (MA lag 1)   = {th1_90:.6f}")
print(f"θ2 (MA lag 2)   = {th2_90:.6f}")
print(f"Φ1 (SAR lag 12) = {Phi1_90:.6f}")

print("\n=== Koefisien Gabungan ===")
print(f"a1  = -φ1      = {-phi1_90:.6f}")
print(f"a12 = -Φ1      = {-Phi1_90:.6f}")
print(f"a13 = φ1 * Φ1  = {phi1_90 * Phi1_90:.6f}")
print(f"m1  = θ1       = {th1_90:.6f}")
print(f"m2  = θ2       = {th2_90:.6f}")

tabel_90 = df[["t", "Tahun", "Bulan", "Yt", "Data"]].copy()
t_first = res90["t_first"]
tabel_90["Wt"] = np.where(tabel_90["t"] >= 13, res90["W"], np.nan)
tabel_90["Wt*"] = np.where(tabel_90["t"] >= 13, res90["W_star"], np.nan)
tabel_90["W_hat"] = np.where(tabel_90["t"] >= t_first, res90["W_hat"], np.nan)
tabel_90["et"] = res90["e"]
tabel_90["Yt*"] = res90["Y_star"]
tabel_90["Y_hat"] = np.where(tabel_90["t"] >= t_first, res90["Y_hat"], np.nan)
tabel_90["Error"] = tabel_90["Yt"] - tabel_90["Y_hat"]
tabel_90["Error2"] = tabel_90["Error"] ** 2
tabel_90["Abs_Error"] = tabel_90["Error"].abs()
tabel_90["APE (%)"] = (tabel_90["Abs_Error"] / tabel_90["Yt"]) * 100.0

print("\n=== Sampel Awal Perhitungan Model (t = 24..28) ===")
show_df(tabel_90.iloc[23:28].round(2))

print("\n=== Tabel Data Uji (t = 55..60) ===")
show_df(tabel_90.iloc[n_train:].round(2))
```

---

## 🔹 CELL 10 — Tahap 10: Evaluasi Model (MAE, MSE, RMSE, MAPE, R²), Ljung-Box & Perbandingan MLE

**Fungsi kode:**
1. Menghitung metrik evaluasi data latih (`SSE`, `n_efektif`, `σ`, `MAPE latih`) dan data uji (`MAE`, `MSE`, `RMSE`, `MAPE`, `R²`) menggunakan `scikit-learn` dan rumus manual.
2. Menampilkan detail uji residual Ljung-Box dan plot diagnostik residual.
3. Membandingkan hasil CSS dengan `SARIMAX` (Exact MLE) dari `statsmodels` untuk menunjukkan konsistensi model dan menjelaskan perbedaan numeriknya.

**Output yang diharapkan:** Metrik uji (MAE ≈ 21.663, RMSE ≈ 24.485, MAPE ≈ 2,30%, $R^2$ ≈ 0,949), Ljung-Box $p \approx 0{,}123$, grafik Aktual vs Ramalan (90:10), dan plot residual.

```python
# ==============================================================================
# CELL 10: Evaluasi Model (MAE, MSE, RMSE, MAPE, R2) & Ljung-Box
# ==============================================================================
mae_u = mean_absolute_error(y_test, res90["Y_hat"][n_train:])
mse_u = mean_squared_error(y_test, res90["Y_hat"][n_train:])
rmse_u = np.sqrt(mse_u)
mape_u = np.mean(np.abs((y_test - res90["Y_hat"][n_train:]) / y_test)) * 100.0
r2_u = r2_score(y_test, res90["Y_hat"][n_train:])
mape_tr = tabel_90.loc[(tabel_90["Data"] == "Latih") & (tabel_90["t"] >= t_first), "APE (%)"].mean()

print("=== Kualitas Model (Data Latih, 1-langkah) ===")
print(f"SSE         : {res90['sse']:,.2f}")
print(f"n efektif   : {res90['n_eff']}  (t = {t_first}..{n_train})")
print(f"Std. Error σ: {res90['sigma']:,.2f}")
print(f"MAPE Latih  : {mape_tr:.2f}%")

print("\n=== Evaluasi Data Uji (Multi-langkah, Jul–Des 2025) ===")
print(f"MAE         : {mae_u:,.2f}")
print(f"MSE         : {mse_u:,.2f}")
print(f"RMSE        : {rmse_u:,.2f}")
print(f"MAPE        : {mape_u:.2f}%  ({'Sangat baik (<10%)' if mape_u < 10 else 'Baik'})")
print(f"R²          : {r2_u:.4f}")
print(f"Ljung-Box   : Q = {res90['lb_stat']:.4f}, p-value = {res90['lb_p']:.4f} ({'Residual Acak / White Noise' if res90['white_noise'] else 'Tidak Acak'})")

# Perbandingan singkat dengan SARIMAX Exact MLE (statsmodels)
mle_fit = SARIMAX(y_train, order=best_order, seasonal_order=best_seasonal,
                  enforce_stationarity=True, enforce_invertibility=True).fit(disp=False)
mle_fc = mle_fit.forecast(steps=n_test)
mle_mape = np.mean(np.abs((y_test - mle_fc) / y_test)) * 100.0
print(f"\n[Pembanding statsmodels SARIMAX Exact MLE] MAPE Uji = {mle_mape:.2f}%")
print("Catatan: Perbedaan kecil antara CSS (Excel/manual) dan SARIMAX (MLE) terjadi karena")
print("CSS mengkondisikan residual awal = 0 sejak t_pertama, sedangkan SARIMAX mengoptimasi Exact Likelihood via Kalman Filter.")

fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))
axes[0].plot(df["Tanggal"], df["Yt"], color="#136765", linewidth=2, label="Aktual (Yt)")
axes[0].plot(df.loc[df["t"] >= t_first, "Tanggal"], res90["Y_hat"][t_first-1:], color="#E4572E", linewidth=2, linestyle="--", label="Ramalan (Ŷt)")
axes[0].axvline(test_df["Tanggal"].iloc[0], color="gray", linestyle=":", label="Awal Data Uji")
axes[0].set_title("Aktual vs Ramalan – Evaluasi 90:10", fontweight="bold")
axes[0].legend()

resid_train = res90["e"][t_first-1:n_train]
axes[1].plot(df.loc[(df["t"] >= t_first) & (df["t"] <= n_train), "Tanggal"], resid_train, marker="o", markersize=4, color="#136765")
axes[1].axhline(0, color="#E4572E", linestyle="--")
axes[1].set_title("Plot Residual Data Latih (et)", fontweight="bold")
plt.tight_layout()
plt.show()
```

---

## 🔹 CELL 11 — Tahap 11: Pelatihan Ulang (100% Data) & Peramalan 6 Periode ke Depan

**Fungsi kode:** Melatih ulang model terpilih `SARIMA(1,0,2)(1,1,0)[12]` menggunakan seluruh 60 observasi (`Proporsi data latih = 1`), lalu meramalkan secara rekursif 6 periode ke depan (`Januari 2026 – Juni 2026`).

**Output yang diharapkan:** Parameter CSS 100% data, nilai $\sigma$ residual model akhir ($\approx 55.845,34$), dan ramalan 6 bulan ke depan (`Jan–Jun 2026`).

```python
# ==============================================================================
# CELL 11: Latih Ulang 100% Data & Peramalan 6 Bulan ke Depan
# ==============================================================================
res100 = fit_sarima_css(y, n_total, best_order, best_seasonal)
phi1_f, th1_f, th2_f, Phi1_f = res100["params"]

print("=== Parameter Estimasi CSS (100% Data, n=60) ===")
print(f"φ1 = {phi1_f:.6f}, θ1 = {th1_f:.6f}, θ2 = {th2_f:.6f}, Φ1 = {Phi1_f:.6f}")
print(f"SSE (t=26..60, n_efektif={res100['n_eff']}) = {res100['sse']:,.2f}")
print(f"σ (Std. error residual) = {res100['sigma']:,.2f}")

# Rekursi 6 bulan ke depan (t = 61..66)
h_steps = 6
y_ext = np.concatenate([y, np.zeros(h_steps)])
W_ext = np.concatenate([res100["W"], np.zeros(h_steps)])
e_ext = np.concatenate([res100["e"], np.zeros(h_steps)])

A = res100["A"]
M = res100["M"]
delta = res100["delta"]
ar_terms = [(k, A[k]) for k in range(1, len(A)) if abs(A[k]) > 0]
ma_terms = [(k, M[k]) for k in range(1, len(M)) if abs(M[k]) > 0]

for t in range(n_total, n_total + h_steps):
    wh = -sum(ak * W_ext[t - k] for k, ak in ar_terms) + sum(mk * e_ext[t - k] for k, mk in ma_terms)
    W_ext[t] = wh
    y_ext[t] = wh - sum(delta[k] * y_ext[t - k] for k in range(1, len(delta)))

y_fc_6 = y_ext[n_total:]
fc_dates = pd.date_range(df["Tanggal"].iloc[-1] + pd.offsets.MonthBegin(1), periods=h_steps, freq="MS")
bulan_id = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli", "Agustus", "September", "Oktober", "November", "Desember"]
fc_labels = [f"{bulan_id[d.month - 1]} {d.year}" for d in fc_dates]

for i, (lbl, val) in enumerate(zip(fc_labels, y_fc_6), 1):
    print(f"h={i} ({lbl:14s}) : Ŷt = {val:,.0f}")
```

---

## 🔹 CELL 12 — Tahap 12: Perhitungan Interval Prediksi 95%, Visualisasi Akhir & Ekspor Excel

**Fungsi kode:**
1. Menghitung bobot $\psi_j$ dari representasi $MA(\infty)$ secara rekursif ($\psi_0 = 1$, $\psi_j = m_j - f_1 \psi_{j-1}$ untuk $j = 1..5$ dengan $f_1 = -\phi_1$).
2. Menghitung standard error $\text{SE}(h) = \sigma \sqrt{\sum_{j=0}^{h-1} \psi_j^2}$ serta Batas Bawah dan Batas Atas interval prediksi 95% ($z = 1{,}96$).
3. Menampilkan tabel perbandingan terhadap aktual tahun sebelumnya (Jan–Jun 2025), plot grafik historis + ramalan + pita interval 95%, serta mengekspor hasil ke Excel.

**Output yang diharapkan:** Tabel lengkap `Interval Ramalan`, grafik gabungan historis & peramalan 6 bulan beserta area interval 95%, serta file `Hasil_Peramalan_SARIMA_Bandara_A_Colab.xlsx`.

```python
# ==============================================================================
# CELL 12: Interval Prediksi 95%, Grafik Akhir & Ekspor Excel
# ==============================================================================
sigma_final = res100["sigma"]
z_val = 1.96
m1_f, m2_f = th1_f, th2_f
f1_f = -phi1_f  # Koefisien lag-1 dari polinomial AR penuh F(B) = (1 - phi1*B)(1 - Phi1*B^12)(1 - B^12)

psi = [1.0]
for j in range(1, h_steps):
    mj = m1_f if j == 1 else (m2_f if j == 2 else 0.0)
    psi.append(mj - f1_f * psi[j - 1])

psi = np.array(psi)
psi2 = psi ** 2
cum_psi2 = np.cumsum(psi2)
se_h = sigma_final * np.sqrt(cum_psi2)
z_se = z_val * se_h
batas_bawah = np.maximum(0.0, y_fc_6 - z_se)
batas_atas = y_fc_6 + z_se

df_interval = pd.DataFrame({
    "h": np.arange(1, h_steps + 1),
    "Periode": fc_labels,
    "Aktual 2025 (Pembanding)": y[48:54],
    "Ŷt (Ramalan 2026)": np.round(y_fc_6, 0),
    "ψj": np.round(psi, 4),
    "Σ ψj²": np.round(cum_psi2, 4),
    "SE(h)": np.round(se_h, 0),
    "Batas Bawah 95%": np.round(batas_bawah, 0),
    "Batas Atas 95%": np.round(batas_atas, 0),
})
show_df(df_interval)

# Visualisasi historis + ramalan 6 bulan + interval 95%
fig, ax = plt.subplots(figsize=(13, 5))
ax.plot(df["Tanggal"], df["Yt"], color="#136765", linewidth=2, label="Data Aktual (2021–2025)")
ax.plot(fc_dates, y_fc_6, color="#E4572E", linewidth=2.5, marker="o", label="Ramalan 6 Bulan (Jan–Jun 2026)")
ax.fill_between(fc_dates, batas_bawah, batas_atas, color="#E4572E", alpha=0.18, label="Interval Prediksi 95%")
ax.axvline(fc_dates[0], color="gray", linestyle="--", alpha=0.7)
ax.set_title("Peramalan Pengunjung Bandara A (Pintu Udara) – 6 Bulan ke Depan (SARIMA(1,0,2)(1,1,0)[12])", fontsize=13, fontweight="bold")
ax.set_xlabel("Periode")
ax.set_ylabel("Jumlah Pengunjung")
ax.legend()
plt.tight_layout()
plt.show()

# Simpan hasil ke Excel
out_excel = "Hasil_Peramalan_SARIMA_Bandara_A_Colab.xlsx"
with pd.ExcelWriter(out_excel, engine="openpyxl") as writer:
    tabel_90.to_excel(writer, sheet_name="Evaluasi 90-10", index=False)
    df_grid.head(12).to_excel(writer, sheet_name="Seleksi Model", index=False)
    df_interval.to_excel(writer, sheet_name="Interval Ramalan", index=False)
print(f"Hasil berhasil diekspor ke: {out_excel}")
```
