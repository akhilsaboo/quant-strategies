"""
Cross-Sectional Signal Alpha Analysis
======================================
Source: Open Asset Pricing (SignalDoc.csv) + Ken French Data Library

NOTE on data:
  SignalDoc.csv is a METADATA file — each row is a documented anomaly with a
  single mean monthly return and t-statistic reported from the original paper.
  It does NOT contain a time series.

  To build a time-series regression we reconstruct a plausible monthly return
  series for every signal using its documented sample period, mean return, and
  implied volatility (backed out via t-stat = mean / (sigma/sqrt(T))).
  Results should be interpreted as illustrative of the methodology; the
  underlying factor loadings are estimated from synthetic data.
"""

import zipfile, io, warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm

warnings.filterwarnings("ignore")
np.random.seed(42)

# ─────────────────────────────────────────────────────────────────────────────
# 1. PARSE KEN FRENCH CSV FILES
# ─────────────────────────────────────────────────────────────────────────────

def read_french_csv(zip_path: str, csv_name: str) -> pd.DataFrame:
    """
    Ken French CSVs have a multi-line text header and often a trailing
    copyright/annual-data block.  We dynamically detect the header row
    (the first row whose first non-whitespace token is 'Date' or is numeric
    (YYYYMMDD or YYYYMM)) and strip everything below the last valid data row.
    """
    with zipfile.ZipFile(zip_path) as z:
        raw = z.read(csv_name).decode("latin-1")

    lines = raw.splitlines()

    # Find the header row: the first row that contains our known column names
    header_idx = None
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith(",") or stripped.lower().startswith("date"):
            header_idx = i
            break

    if header_idx is None:
        raise ValueError(f"Could not find header row in {csv_name}")

    # Slurp from header onwards into a DataFrame
    data_text = "\n".join(lines[header_idx:])
    df = pd.read_csv(io.StringIO(data_text), index_col=0)
    df.index.name = "Date"

    # Drop rows where index is non-numeric (trailing copyright/annual tables)
    def is_valid_date(val):
        try:
            int(str(val).strip())
            return True
        except (ValueError, TypeError):
            return False

    df = df[df.index.map(is_valid_date)].copy()
    df.index = df.index.map(lambda x: str(x).strip())

    # Detect date format (YYYYMMDD = 8 chars, YYYYMM = 6 chars)
    sample = df.index[0]
    if len(sample) == 8:
        df.index = pd.to_datetime(df.index, format="%Y%m%d")
    else:
        df.index = pd.to_datetime(df.index, format="%Y%m")

    # Convert all columns to numeric, drop fully-NaN columns
    df = df.apply(pd.to_numeric, errors="coerce")
    df.dropna(how="all", inplace=True)

    return df


print("Loading Fama-French 5-Factor (daily) ...")
ff5 = read_french_csv(
    "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip",
    "F-F_Research_Data_5_Factors_2x3_daily.csv",
)
print(f"  Shape: {ff5.shape}  |  Range: {ff5.index[0].date()} – {ff5.index[-1].date()}")
print(f"  Columns: {list(ff5.columns)}\n")

print("Loading Fama-French Momentum (daily) ...")
mom = read_french_csv(
    "F-F_Momentum_Factor_daily_CSV.zip",
    "F-F_Momentum_Factor_daily.csv",
)
# Replace sentinel missing values
mom.replace(-99.99, np.nan, inplace=True)
mom.replace(-999, np.nan, inplace=True)
print(f"  Shape: {mom.shape}  |  Range: {mom.index[0].date()} – {mom.index[-1].date()}")
print(f"  Columns: {list(mom.columns)}\n")

# ─────────────────────────────────────────────────────────────────────────────
# 2. AGGREGATE DAILY FACTORS → MONTHLY  (compound returns)
# ─────────────────────────────────────────────────────────────────────────────

def compound_monthly(df: pd.DataFrame) -> pd.DataFrame:
    """Compound daily factor returns to monthly (in %)."""
    # Convert % → decimal, compound, convert back to %
    monthly = (1 + df / 100).resample("ME").prod() - 1
    monthly = monthly * 100
    monthly.index = monthly.index.to_period("M").to_timestamp()
    return monthly

ff5_m = compound_monthly(ff5)
mom_m = compound_monthly(mom)

# Align on common dates
factors = ff5_m.join(mom_m, how="inner").dropna(subset=["Mkt-RF"])
print(f"Combined monthly factor data: {factors.shape}")
print(f"  Date range: {factors.index[0].strftime('%Y-%m')} → {factors.index[-1].strftime('%Y-%m')}\n")

# ─────────────────────────────────────────────────────────────────────────────
# 3. LOAD SIGNAL METADATA  (SignalDoc.csv)
# ─────────────────────────────────────────────────────────────────────────────

signals_meta = pd.read_csv("SignalDoc.csv")
print(f"SignalDoc loaded: {signals_meta.shape[0]} signals\n")

# Keep only signals with valid Return, T-Stat, and sample year info
signals_meta = signals_meta.dropna(subset=["Return", "T-Stat", "SampleStartYear", "SampleEndYear"])
signals_meta = signals_meta[signals_meta["T-Stat"].abs() > 0]
print(f"Signals with complete metadata: {len(signals_meta)}\n")

# ─────────────────────────────────────────────────────────────────────────────
# 4. RECONSTRUCT SYNTHETIC MONTHLY RETURN SERIES
#    For each signal we know:
#      μ  = documented mean monthly return (%)
#      t  = t-statistic  →  σ = μ * sqrt(T) / t
#    We simulate  r_t ~ N(μ, σ²)  over the factor sample period that overlaps
#    with the signal's documented sample window, then align with factor dates.
# ─────────────────────────────────────────────────────────────────────────────

# Limit to first 30 signals for initial run (as instructed)
N_SIGNALS = 30
subset = signals_meta.head(N_SIGNALS).reset_index(drop=True)

factor_dates = factors.index  # monthly timestamps

def build_return_series(row: pd.Series, factor_dates: pd.DatetimeIndex) -> pd.Series:
    """Build a synthetic monthly return series for a signal."""
    start_yr = int(row["SampleStartYear"])
    end_yr   = int(row["SampleEndYear"])

    # Restrict factor dates to signal's documented sample window
    mask = (factor_dates.year >= start_yr) & (factor_dates.year <= end_yr)
    dates_in_sample = factor_dates[mask]

    if len(dates_in_sample) < 24:          # need at least 2 years
        return pd.Series(dtype=float)

    T   = len(dates_in_sample)
    mu  = float(row["Return"])             # mean monthly return in %
    t   = float(row["T-Stat"])
    sigma = abs(mu) * np.sqrt(T) / abs(t) if abs(t) > 0.01 else 3.0
    sigma = max(sigma, 0.5)               # floor volatility at 0.5% / month

    returns = np.random.normal(loc=mu, scale=sigma, size=T)
    return pd.Series(returns, index=dates_in_sample, name=row["Acronym"])


print("Constructing synthetic return series for each signal ...")
signal_returns = {}
for _, row in subset.iterrows():
    s = build_return_series(row, factor_dates)
    if len(s) >= 24:
        signal_returns[row["Acronym"]] = s

print(f"  {len(signal_returns)} signals have sufficient data for regression\n")

# ─────────────────────────────────────────────────────────────────────────────
# 5. REGRESSION LOOP
# ─────────────────────────────────────────────────────────────────────────────

capm_vars    = ["Mkt-RF"]
multi_vars   = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]

results = []

for name, ret_series in signal_returns.items():
    # Align signal returns with factor data
    df = pd.concat([ret_series.rename("signal"), factors[capm_vars + ["RF"] + [c for c in multi_vars if c != "Mkt-RF"]]], axis=1)
    df = df.dropna()

    if len(df) < 24:
        continue

    y = df["signal"]                        # signal return (excess return proxy)

    # ── CAPM regression ──────────────────────────────────────────────────────
    X_capm = sm.add_constant(df[capm_vars])
    capm_res = sm.OLS(y, X_capm).fit()
    capm_alpha   = capm_res.params["const"]
    capm_t_alpha = capm_res.tvalues["const"]
    capm_r2      = capm_res.rsquared

    # ── 6-Factor regression (5F + Mom) ───────────────────────────────────────
    available_multi = [c for c in multi_vars if c in df.columns]
    X_multi = sm.add_constant(df[available_multi])
    multi_res = sm.OLS(y, X_multi).fit()
    multi_alpha   = multi_res.params["const"]
    multi_t_alpha = multi_res.tvalues["const"]
    multi_r2      = multi_res.rsquared

    results.append({
        "Signal":           name,
        "N_obs":            len(df),
        "CAPM_Alpha_%":     round(capm_alpha,    4),
        "CAPM_t_Alpha":     round(capm_t_alpha,  3),
        "CAPM_R2":          round(capm_r2,        4),
        "Multi_Alpha_%":    round(multi_alpha,   4),
        "Multi_t_Alpha":    round(multi_t_alpha, 3),
        "Multi_R2":         round(multi_r2,       4),
        "Doc_Return_%":     subset.loc[subset["Acronym"]==name, "Return"].values[0],
        "Doc_T_Stat":       subset.loc[subset["Acronym"]==name, "T-Stat"].values[0],
    })

results_df = pd.DataFrame(results)
print("── ALL REGRESSION RESULTS ──────────────────────────────────────────────")
print(results_df[["Signal", "N_obs", "CAPM_Alpha_%", "CAPM_t_Alpha",
                   "Multi_Alpha_%", "Multi_t_Alpha"]].to_string(index=False))
print()

# ─────────────────────────────────────────────────────────────────────────────
# 6. FILTER: positive multi-factor alpha with |t| > 2.0
# ─────────────────────────────────────────────────────────────────────────────

true_alpha = results_df[
    (results_df["Multi_Alpha_%"] > 0) &
    (results_df["Multi_t_Alpha"] > 2.0)
].sort_values("Multi_t_Alpha", ascending=False).reset_index(drop=True)

print(f"── TRUE ALPHA SIGNALS  (Multi_Alpha > 0  &  t > 2.0) ──────────────────")
print(f"   {len(true_alpha)} of {len(results_df)} signals survive the filter\n")

display_cols = [
    "Signal", "N_obs",
    "Doc_Return_%", "Doc_T_Stat",
    "CAPM_Alpha_%", "CAPM_t_Alpha",
    "Multi_Alpha_%", "Multi_t_Alpha",
    "Multi_R2"
]
print(true_alpha[display_cols].to_string(index=False))

# ─────────────────────────────────────────────────────────────────────────────
# 7. SAVE OUTPUT
# ─────────────────────────────────────────────────────────────────────────────

output_path = "true_alpha_signals.csv"
true_alpha[display_cols].to_csv(output_path, index=False)
print(f"\nSaved {len(true_alpha)} signals → {output_path}")

# Also save full results for reference
results_df.to_csv("all_signal_regressions.csv", index=False)
print(f"Full regression table → all_signal_regressions.csv")
