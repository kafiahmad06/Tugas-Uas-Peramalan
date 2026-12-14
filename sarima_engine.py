"""
Modul perhitungan SARIMA mandiri (metode Conditional Sum of Squares / CSS)
untuk Sistem Peramalan Data Bandara A Menggunakan Metode SARIMA.
"""

from io import BytesIO
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import chi2, norm

BULAN_ID_MAP = {
    "januari": 1, "jan": 1, "january": 1,
    "februari": 2, "feb": 2, "february": 2,
    "maret": 3, "mar": 3, "march": 3,
    "april": 4, "apr": 4,
    "mei": 5, "may": 5,
    "juni": 6, "jun": 6, "june": 6,
    "juli": 7, "jul": 7, "july": 7,
    "agustus": 8, "agu": 8, "ags": 8, "aug": 8, "august": 8,
    "september": 9, "sep": 9, "sept": 9,
    "oktober": 10, "okt": 10, "oct": 10, "october": 10,
    "november": 11, "nov": 11,
    "desember": 12, "des": 12, "dec": 12, "december": 12,
}

BULAN_ID_NAMES = [
    "Januari", "Februari", "Maret", "April", "Mei", "Juni",
    "Juli", "Agustus", "September", "Oktober", "November", "Desember"
]


def parse_dataset(df_raw, date_mode="auto", date_col=None, year_col=None, month_col=None, target_col=None):
    """Membersihkan dataset dan membentuk deret waktu kronologis."""
    df = df_raw.copy()
    df.columns = [str(c).strip() for c in df.columns]

    if target_col is None:
        num_cols = [c for c in df.columns if c not in ("Tahun", "Year") and pd.api.types.is_numeric_dtype(df[c])]
        target_col = num_cols[-1] if num_cols else df.columns[-1]

    if date_mode == "auto":
        if "Tahun" in df.columns and "Bulan" in df.columns:
            date_mode = "year_month"
            year_col = "Tahun"
            month_col = "Bulan"
        else:
            date_mode = "single"
            date_col = date_col or df.columns[0]

    raw_missing_target = int(pd.to_numeric(df[target_col], errors="coerce").isna().sum())

    if date_mode == "year_month":
        years = pd.to_numeric(df[year_col], errors="coerce")
        if pd.api.types.is_numeric_dtype(df[month_col]):
            months = pd.to_numeric(df[month_col], errors="coerce")
        else:
            months = df[month_col].astype(str).str.strip().str.lower().map(BULAN_ID_MAP)
        raw_missing_date = int(years.isna().sum() + months.isna().sum())
        df["Tahun"] = years
        df["Bulan_Num"] = months
        df["Bulan"] = df["Bulan_Num"].apply(
            lambda m: BULAN_ID_NAMES[int(m) - 1] if pd.notna(m) and 1 <= int(m) <= 12 else str(m)
        )
        df["Tanggal"] = pd.to_datetime(
            dict(year=df["Tahun"], month=df["Bulan_Num"], day=1), errors="coerce"
        )
    else:
        parsed_dt = pd.to_datetime(df[date_col], errors="coerce")
        raw_missing_date = int(parsed_dt.isna().sum())
        df["Tanggal"] = parsed_dt
        df["Tahun"] = df["Tanggal"].dt.year
        df["Bulan_Num"] = df["Tanggal"].dt.month
        df["Bulan"] = df["Bulan_Num"].apply(
            lambda m: BULAN_ID_NAMES[int(m) - 1] if pd.notna(m) and 1 <= int(m) <= 12 else "-"
        )

    df["Yt"] = pd.to_numeric(df[target_col], errors="coerce")
    n_raw = len(df)
    n_dups = int(df["Tanggal"].duplicated().sum())

    df_clean = df.dropna(subset=["Tanggal", "Yt"]).sort_values("Tanggal").drop_duplicates(subset=["Tanggal"]).reset_index(drop=True)
    df_clean["t"] = np.arange(1, len(df_clean) + 1)

    quality = {
        "n_raw": n_raw,
        "n_clean": len(df_clean),
        "missing_date": raw_missing_date,
        "missing_target": raw_missing_target,
        "duplicates": n_dups,
        "target_col": target_col,
    }
    return df_clean, quality


def adf_test(x):
    """Uji stasioneritas Augmented Dickey-Fuller (konstanta, lag AIC)."""
    arr = np.asarray(x, dtype=float)
    n = len(arr)
    maxlag = min(int(np.ceil(12.0 * (n / 100.0) ** 0.25)), max(0, n // 2 - 2))
    dx = np.diff(arr)

    best_aic = np.inf
    used_lag = 0
    for lag in range(0, maxlag + 1):
        Y = dx[maxlag:]
        m = len(Y)
        X_cols = [np.ones(m), arr[maxlag : n - 1]]
        for i in range(1, lag + 1):
            X_cols.append(dx[maxlag - i : len(dx) - i])
        X = np.column_stack(X_cols)
        beta, _, _, _ = np.linalg.lstsq(X, Y, rcond=None)
        resid = Y - X @ beta
        ssr = float(np.sum(resid ** 2))
        k = X.shape[1]
        llf = -m / 2.0 * (np.log(2 * np.pi) + np.log(max(ssr, 1e-12) / m) + 1.0)
        aic = -2.0 * llf + 2.0 * k
        if aic < best_aic:
            best_aic = aic
            used_lag = lag

    # Evaluasi regresi akhir pada seluruh observasi yang tersedia untuk lag terpilih (setara statsmodels.adfuller)
    Y = dx[used_lag:]
    n_obs = len(Y)
    X_cols = [np.ones(n_obs), arr[used_lag : n - 1]]
    for i in range(1, used_lag + 1):
        X_cols.append(dx[used_lag - i : len(dx) - i])
    X = np.column_stack(X_cols)
    beta, _, _, _ = np.linalg.lstsq(X, Y, rcond=None)
    resid = Y - X @ beta
    ssr = float(np.sum(resid ** 2))
    k = X.shape[1]
    s2 = ssr / max(1, n_obs - k)
    cov = s2 * np.linalg.pinv(X.T @ X)
    se_g = float(np.sqrt(max(cov[1, 1], 1e-18)))
    t_stat = float(beta[1] / se_g)
    # Nilai kritis MacKinnon (konstanta, tanpa tren) aproksimasi ukuran sampel
    c1 = -3.43035 - 6.5393 / n_obs - 16.786 / (n_obs ** 2)
    c5 = -2.86154 - 2.8903 / n_obs - 4.234 / (n_obs ** 2)
    c10 = -2.56677 - 1.5384 / n_obs - 2.809 / (n_obs ** 2)

    # Interpolasi aproksimasi p-value berbasis distribusi empiris MacKinnon
    pts_t = np.array([c1 - 2.5, c1, c5, c10, -1.60, -0.50, 1.00])
    pts_p = np.array([1e-6, 0.01, 0.05, 0.10, 0.48, 0.89, 0.999])
    pval = float(np.clip(np.interp(t_stat, pts_t, pts_p), 1e-10, 0.999))

    return {
        "adf_stat": t_stat,
        "p_value": pval,
        "lag": used_lag,
        "n_obs": n_obs,
        "crit_1": float(c1),
        "crit_5": float(c5),
        "crit_10": float(c10),
        "stationary": t_stat < c5,
    }


def compute_acf_pacf(x, nlags=12):
    """Menghitung ACF sampel dan PACF (Durbin-Levinson) beserta batas 95%."""
    arr = np.asarray(x, dtype=float)
    n = len(arr)
    nlags = min(nlags, max(1, n - 2))
    xm = arr - np.mean(arr)
    denom = float(np.sum(xm ** 2))
    if denom == 0:
        acf_vals = np.zeros(nlags + 1)
        acf_vals[0] = 1.0
        return acf_vals, acf_vals.copy(), 1.96 / np.sqrt(n)

    acf_vals = [1.0]
    for k in range(1, nlags + 1):
        acf_vals.append(float(np.sum(xm[k:] * xm[:-k]) / denom))

    pacf_vals = [1.0]
    phi = np.zeros((nlags + 1, nlags + 1))
    for k in range(1, nlags + 1):
        if k == 1:
            phi[1, 1] = acf_vals[1]
        else:
            num = acf_vals[k] - sum(phi[k - 1, j] * acf_vals[k - j] for j in range(1, k))
            den = 1.0 - sum(phi[k - 1, j] * acf_vals[j] for j in range(1, k))
            phi[k, k] = num / den if abs(den) > 1e-12 else 0.0
            for j in range(1, k):
                phi[k, j] = phi[k - 1, j] - phi[k, k] * phi[k - 1, k - j]
        pacf_vals.append(float(phi[k, k]))

    bound = float(1.96 / np.sqrt(n))
    return np.array(acf_vals), np.array(pacf_vals), bound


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


def ljung_box_test(resid, n_params=0, max_lag=12):
    r = np.asarray(resid, dtype=float)
    m = len(r)
    lags_lb = min(max_lag, max(1, m - 1))
    rm = np.mean(r)
    den = float(np.sum((r - rm) ** 2))
    if den <= 0:
        return 0.0, 1.0
    Q = sum(
        (np.sum((r[k:] - rm) * (r[:-k] - rm)) / den) ** 2 / (m - k)
        for k in range(1, lags_lb + 1)
    ) * m * (m + 2)
    df = max(1, lags_lb - n_params)
    pval = float(1.0 - chi2.cdf(Q, df))
    return float(Q), pval


def fit_sarima_css(y_series, n_train, order, seasonal_order, min_mod=1.02, n_starts=3, maxiter_init=500, maxiter_polish=1000):
    """Estimasi SARIMA menggunakan Conditional Sum of Squares (konsisten dengan Excel)."""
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
                return 1e25 + float(np.sum(params ** 2)) * 1e20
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
    sigma2 = float(sse / max(1, n_eff - n_params))
    sigma = float(np.sqrt(sigma2))
    lb_stat, lb_p = ljung_box_test(resid, n_params=n_params, max_lag=12)

    idx = 0
    phi = best_x[idx:idx+p]; idx += p
    theta = best_x[idx:idx+q]; idx += q
    Phi = best_x[idx:idx+P]; idx += P
    Theta = best_x[idx:idx+Q]; idx += Q

    mape_train = float(np.mean(np.abs((y_arr[t_first:n_train] - Y_hat[t_first:n_train]) / y_arr[t_first:n_train])) * 100.0)

    out = {
        "order": order,
        "seasonal": seasonal_order,
        "params": best_x,
        "phi": phi, "theta": theta, "Phi": Phi, "Theta": Theta,
        "d_lag": d_lag,
        "t_first": t_first + 1,
        "n_eff": n_eff,
        "k": n_params,
        "sse": float(sse),
        "sigma2": sigma2,
        "sigma": sigma,
        "mape_train": mape_train,
        "lb_stat": lb_stat,
        "lb_p": lb_p,
        "white_noise": lb_p >= 0.05,
        "W": W_arr, "W_star": W_star, "W_hat": W_hat,
        "e": e, "Y_star": Y_star, "Y_hat": Y_hat,
        "A": A, "M": M, "delta": delta,
    }

    if n_train < n:
        yt = y_arr[n_train:]
        yp = Y_hat[n_train:]
        err = yt - yp
        mae = float(np.mean(np.abs(err)))
        mse = float(np.mean(err ** 2))
        rmse = float(np.sqrt(mse))
        mape = float(np.mean(np.abs(err / yt)) * 100.0)
        ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
        r2 = float(1.0 - np.sum(err ** 2) / ss_tot) if ss_tot > 0 else 0.0
        out.update({
            "mae_test": mae, "mse_test": mse, "rmse_test": rmse,
            "mape_test": mape, "r2_test": r2,
        })
    return out


def build_eval_dataframe(df, res, n_train):
    """Membentuk tabel lengkap Evaluasi 90-10 setara sheet Excel."""
    t_first = res["t_first"]
    d_lag = res["d_lag"]
    tbl = df[["t", "Tahun", "Bulan", "Tanggal", "Yt"]].copy()
    tbl["Data"] = np.where(tbl["t"] <= n_train, "Latih", "Uji")
    tbl["Wt"] = np.where(tbl["t"] > d_lag, res["W"], np.nan)
    tbl["Wt*"] = np.where(tbl["t"] > d_lag, res["W_star"], np.nan)
    tbl["Ŵt"] = np.where(tbl["t"] >= t_first, res["W_hat"], np.nan)
    tbl["et"] = res["e"]
    tbl["Yt*"] = res["Y_star"]
    tbl["Ŷt (Forecast)"] = np.where(tbl["t"] >= t_first, res["Y_hat"], np.nan)
    tbl["Error"] = tbl["Yt"] - tbl["Ŷt (Forecast)"]
    tbl["Error²"] = tbl["Error"] ** 2
    tbl["|Error|"] = tbl["Error"].abs()
    tbl["APE (%)"] = (tbl["|Error|"] / tbl["Yt"]) * 100.0
    return tbl


def grid_search_sarima(y_series, n_train, s=12):
    """Pencarian grid model SARIMA pada skenario evaluasi."""
    rows = []
    for d_val, D_val in [(0, 1), (1, 1), (1, 0)]:
        for p_val in [0, 1, 2]:
            for q_val in [0, 1, 2]:
                for P_val in [0, 1]:
                    for Q_val in [0, 1]:
                        res = fit_sarima_css(
                            y_series, n_train,
                            (p_val, d_val, q_val), (P_val, D_val, Q_val, s),
                            n_starts=2, maxiter_init=250, maxiter_polish=350
                        )
                        if res is not None:
                            rows.append({
                                "Model": f"SARIMA({p_val},{d_val},{q_val})({P_val},{D_val},{Q_val})[{s}]",
                                "order": (p_val, d_val, q_val),
                                "seasonal": (P_val, D_val, Q_val, s),
                                "MAPE Uji (%)": round(res["mape_test"], 2),
                                "RMSE Uji": round(res["rmse_test"]),
                                "MAE Uji": round(res["mae_test"]),
                                "R² Uji": round(res["r2_test"], 4),
                                "Ljung-Box p": round(res["lb_p"], 3),
                                "Residual acak?": "Ya" if res["white_noise"] else "Tidak",
                            })
    df_grid = pd.DataFrame(rows).sort_values("MAPE Uji (%)").reset_index(drop=True)
    df_grid.insert(0, "Peringkat", np.arange(1, len(df_grid) + 1))
    return df_grid


def sensitivity_analysis(y_series, order, seasonal_order):
    n = len(y_series)
    rows = []
    for label, prop in [("90 : 10", 0.90), ("85 : 15", 0.85), ("80 : 20", 0.80), ("75 : 25", 0.75), ("70 : 30", 0.70)]:
        n_tr = int(round(prop * n))
        n_te = n - n_tr
        rs = fit_sarima_css(y_series, n_tr, order, seasonal_order)
        rows.append({
            "Latih : Uji": label,
            "n latih": n_tr,
            "n uji": n_te,
            "MAPE Uji (%)": round(rs["mape_test"], 2) if rs else np.nan,
        })
    return pd.DataFrame(rows)


def forecast_and_intervals(df, order, seasonal_order, h_steps=6, conf=0.95):
    """Latih ulang pada 100% data, hitung ramalan h periode & interval prediksi."""
    y_arr = df["Yt"].to_numpy(dtype=float)
    n = len(y_arr)
    res100 = fit_sarima_css(y_arr, n, order, seasonal_order)

    A = res100["A"]
    M = res100["M"]
    delta = res100["delta"]
    ar_terms = [(k, A[k]) for k in range(1, len(A)) if abs(A[k]) > 0]
    ma_terms = [(k, M[k]) for k in range(1, len(M)) if abs(M[k]) > 0]

    y_ext = np.concatenate([y_arr, np.zeros(h_steps)])
    W_ext = np.concatenate([res100["W"], np.zeros(h_steps)])
    e_ext = np.concatenate([res100["e"], np.zeros(h_steps)])

    for t in range(n, n + h_steps):
        wh = -sum(ak * W_ext[t - k] for k, ak in ar_terms) + sum(mk * e_ext[t - k] for k, mk in ma_terms)
        W_ext[t] = wh
        y_ext[t] = wh - sum(delta[k] * y_ext[t - k] for k in range(1, len(delta)))

    y_fc = y_ext[n:]

    # Polinomial AR penuh F(B) = A(B) * delta(B) untuk koefisien MA(infinity) psi_j
    F = poly_mul(A, delta)
    psi = [1.0]
    for j in range(1, h_steps):
        mj = M[j] if j < len(M) else 0.0
        ar_sum = sum(F[i] * psi[j - i] for i in range(1, min(j + 1, len(F))))
        psi.append(float(mj - ar_sum))

    psi = np.array(psi)
    psi2 = psi ** 2
    cum_psi2 = np.cumsum(psi2)
    se_h = res100["sigma"] * np.sqrt(cum_psi2)
    z = float(norm.ppf(0.5 + conf / 2.0))
    margin = z * se_h
    lower = np.maximum(0.0, y_fc - margin)
    upper = y_fc + margin

    last_date = df["Tanggal"].iloc[-1]
    fc_dates = pd.date_range(last_date + pd.offsets.MonthBegin(1), periods=h_steps, freq="MS")
    fc_labels = [f"{BULAN_ID_NAMES[d.month - 1]} {d.year}" for d in fc_dates]

    # Ambil nilai pembanding 12 bulan sebelumnya jika tersedia
    prev_year_vals = []
    for d in fc_dates:
        match = df.loc[df["Tanggal"] == (d - pd.DateOffset(years=1)), "Yt"]
        prev_year_vals.append(float(match.iloc[0]) if len(match) > 0 else np.nan)

    df_fc = pd.DataFrame({
        "h": np.arange(1, h_steps + 1),
        "Tanggal": fc_dates,
        "Periode": fc_labels,
        "Aktual Tahun Lalu": prev_year_vals,
        "Ŷt (Ramalan)": y_fc,
        "ψj": psi,
        "ψj²": psi2,
        "Σ ψj²": cum_psi2,
        "SE(h)": se_h,
        "z × SE(h)": margin,
        "Batas Bawah 95%": lower,
        "Batas Atas 95%": upper,
    })
    return res100, df_fc


def export_to_excel_bytes(df_eval, df_grid, df_sens, df_fc, metrics_summary, adf_df, acf_df):
    """Mengekspor seluruh hasil peramalan, evaluasi, dan analisis ke file Excel (.xlsx)."""
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df_fc_out = df_fc.copy()
        df_fc_out["Tanggal"] = df_fc_out["Tanggal"].dt.strftime("%Y-%m-%d")
        df_fc_out.to_excel(writer, sheet_name="Hasil Peramalan", index=False)

        df_eval_out = df_eval.copy()
        df_eval_out["Tanggal"] = df_eval_out["Tanggal"].dt.strftime("%Y-%m-%d")
        df_eval_out.to_excel(writer, sheet_name="Evaluasi Model", index=False)

        pd.DataFrame(metrics_summary).to_excel(writer, sheet_name="Ringkasan Metrik", index=False)
        df_grid.drop(columns=[c for c in ("order", "seasonal") if c in df_grid.columns]).to_excel(
            writer, sheet_name="Seleksi Model", index=False
        )
        df_sens.to_excel(writer, sheet_name="Sensitivitas", index=False)
        adf_df.to_excel(writer, sheet_name="Uji ADF", index=False)
        acf_df.to_excel(writer, sheet_name="ACF & PACF", index=False)
    buf.seek(0)
    return buf.getvalue()
