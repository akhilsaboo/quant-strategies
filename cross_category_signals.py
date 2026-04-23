"""
Cross-Category Interaction Signal Strategy
===========================================
Constructs individual signals from CRSP + Compustat, then builds novel
interaction signals that combine factors from different economic categories.

Interaction signals tested:
  1. Investment × Payout:  low asset growth + high net payout
     Story: firms returning cash instead of empire-building → doubly strong
     signal of disciplined capital allocation
  2. Momentum × Accruals Quality:  high momentum + low accruals
     Story: momentum driven by real cash-flow fundamentals (not accounting
     tricks) is more likely to persist
  3. Investment × Accruals:  low asset growth + low accruals
     Story: conservative firms on both dimensions → undervalued by market

For each signal (individual + interaction), we:
  - Rank stocks into deciles each month (NYSE breakpoints)
  - Form long top-decile / short bottom-decile portfolios
  - Compute EW and VW returns
  - Run CAPM and 6-factor alpha regressions
"""

import os
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from datetime import datetime

warnings.filterwarnings("ignore")

DATA_DIR = os.path.dirname(os.path.abspath(__file__))

# ═════════════════════════════════════════════════════════════════════════════
# STEP 1: LOAD AND MERGE DATA
# ═════════════════════════════════════════════════════════════════════════════

print("=" * 70)
print("STEP 1: Loading data...")
print("=" * 70)

# --- CRSP ---
crsp = pd.read_csv(f"{DATA_DIR}/crsp_monthly.csv", parse_dates=["date"])
crsp["permno"] = crsp["permno"].astype(int)
crsp["date"] = crsp["date"].dt.to_period("M").dt.to_timestamp("M")  # align to month-end
crsp["me"] = crsp["prc"].abs() * crsp["shrout"]  # market equity (in thousands)
# Lag market cap by 1 month for VW portfolio weighting (avoids look-ahead bias)
crsp = crsp.sort_values(["permno", "date"])
crsp["me_lag"] = crsp.groupby("permno")["me"].shift(1)
crsp["ret"] = pd.to_numeric(crsp["ret"], errors="coerce")
crsp = crsp.dropna(subset=["ret"])
print(f"  CRSP: {len(crsp):,} obs, {crsp['permno'].nunique():,} unique stocks")

# --- Compustat ---
comp = pd.read_csv(f"{DATA_DIR}/compustat_annual.csv", parse_dates=["datadate"])
comp["gvkey"] = comp["gvkey"].astype(str).str.zfill(6)
print(f"  Compustat: {len(comp):,} obs")

# --- CCM Link ---
ccm = pd.read_csv(f"{DATA_DIR}/ccm_link.csv", parse_dates=["linkdt", "linkenddt"])
ccm["gvkey"] = ccm["gvkey"].astype(str).str.zfill(6)
ccm["permno"] = ccm["permno"].astype(int)
# Fill missing end dates with far future
ccm["linkenddt"] = ccm["linkenddt"].fillna(pd.Timestamp("2099-12-31"))
print(f"  CCM Link: {len(ccm):,} records")

# --- Merge Compustat with CCM to get PERMNO ---
comp = comp.merge(ccm[["gvkey", "permno", "linkdt", "linkenddt"]], on="gvkey", how="inner")
# Keep only valid links (datadate within link window)
comp = comp[(comp["datadate"] >= comp["linkdt"]) & (comp["datadate"] <= comp["linkenddt"])]
comp = comp.drop(columns=["linkdt", "linkenddt"])
# Drop duplicates (keep first if multiple links)
comp = comp.sort_values("datadate").drop_duplicates(subset=["permno", "datadate"], keep="first")
print(f"  Merged Compustat-CCM: {len(comp):,} obs")

# --- Create fiscal year end date for merging with CRSP ---
# Standard approach: accounting data available 6 months after fiscal year end
comp["datadate_ym"] = comp["datadate"] + pd.DateOffset(months=6)
comp["merge_year"] = comp["datadate_ym"].dt.year
comp["merge_month"] = comp["datadate_ym"].dt.month

print()

# ═════════════════════════════════════════════════════════════════════════════
# STEP 2: CONSTRUCT INDIVIDUAL SIGNALS (from Compustat)
# ═════════════════════════════════════════════════════════════════════════════

print("=" * 70)
print("STEP 2: Constructing individual signals...")
print("=" * 70)

# Sort for lagging
comp = comp.sort_values(["permno", "datadate"]).reset_index(drop=True)

# Lagged values (prior year)
for col in ["at", "act", "che", "lct", "dlc", "dv", "capx"]:
    comp[f"{col}_lag"] = comp.groupby("permno")[col].shift(1)

# Check we have valid lags (same firm, consecutive years)
comp["fyear_lag"] = comp.groupby("permno")["fyear"].shift(1)
comp["valid_lag"] = (comp["fyear"] - comp["fyear_lag"]) == 1

# --- Signal 1: Asset Growth (Investment category) ---
# AG = (AT_t - AT_{t-1}) / AT_{t-1}
comp["asset_growth"] = np.where(
    comp["valid_lag"] & (comp["at_lag"] > 0),
    (comp["at"] - comp["at_lag"]) / comp["at_lag"],
    np.nan
)

# --- Signal 2: Net Payout Yield (Payout category) ---
# Net payout = (dividends + repurchases - equity issuance) / market cap
# Using Compustat market cap = prcc_f * csho
comp["mktcap_comp"] = comp["prcc_f"] * comp["csho"]
comp["net_payout"] = np.where(
    comp["mktcap_comp"] > 0,
    (comp["dv"].fillna(0) + comp["prstkc"].fillna(0) - comp["sstk"].fillna(0)) / comp["mktcap_comp"],
    np.nan
)

# --- Signal 3: Dividend Initiation (Payout indicator) ---
# 1 if firm pays dividends this year but didn't last year, 0 otherwise
comp["div_init"] = np.where(
    comp["valid_lag"],
    ((comp["dv"] > 0) & (comp["dv_lag"].fillna(0) == 0)).astype(float),
    np.nan
)

# --- Signal 4: Accruals (Accounting quality) ---
# Sloan (1996): Accruals = (ΔCA - ΔCash - ΔCL + ΔSTD - Dep) / avg(AT)
# Where: ΔCA = change in current assets, ΔCash = change in cash,
#         ΔCL = change in current liabilities, ΔSTD = change in short-term debt
avg_at = (comp["at"] + comp["at_lag"]) / 2
comp["accruals"] = np.where(
    comp["valid_lag"] & (avg_at > 0),
    (
        (comp["act"] - comp["act_lag"])
        - (comp["che"] - comp["che_lag"])
        - (comp["lct"] - comp["lct_lag"])
        + (comp["dlc"].fillna(0) - comp["dlc_lag"].fillna(0))
        - comp["dp"].fillna(0)
    ) / avg_at,
    np.nan
)

# --- Signal 5: Cash-based Operating Profitability ---
# (oancf) / at — firms with high cash profitability are undervalued
comp["cash_prof"] = np.where(
    comp["at"] > 0,
    comp["oancf"].fillna(0) / comp["at"],
    np.nan
)

# --- Signal 6: CAPEX Growth (Investment) ---
comp["capx_growth"] = np.where(
    comp["valid_lag"] & (comp["capx_lag"] > 0),
    (comp["capx"] - comp["capx_lag"]) / comp["capx_lag"],
    np.nan
)

# Keep relevant columns for merging
signal_cols = ["permno", "datadate", "fyear", "merge_year", "merge_month",
               "asset_growth", "net_payout", "div_init", "accruals",
               "cash_prof", "capx_growth"]
signals_annual = comp[signal_cols].copy()

# Count non-null signals
for col in ["asset_growth", "net_payout", "accruals", "cash_prof", "capx_growth"]:
    n = signals_annual[col].notna().sum()
    print(f"  {col}: {n:,} firm-years with valid data")

print()

# ═════════════════════════════════════════════════════════════════════════════
# STEP 3: MERGE SIGNALS WITH CRSP RETURNS
# ═════════════════════════════════════════════════════════════════════════════

print("=" * 70)
print("STEP 3: Merging signals with monthly returns...")
print("=" * 70)

# For each month in CRSP, find the most recent annual signal
# Standard approach: use June fiscal year end, hold July-June
# More general: signals become available 6 months after fiscal year end

crsp["year"] = crsp["date"].dt.year
crsp["month"] = crsp["date"].dt.month

# Create a mapping: for each stock-month, which fiscal year's signals apply?
# Signals from fiscal year ending in calendar year t are used from July t+1 to June t+2
# But since we already added 6 months to datadate, we can merge directly

# For each permno, get the most recent signal as of each month
# We'll do this by creating a "signal effective date" and using merge_asof

signals_annual["signal_date"] = pd.to_datetime(
    signals_annual["merge_year"].astype(int).astype(str) + "-" +
    signals_annual["merge_month"].astype(int).astype(str).str.zfill(2) + "-01"
).dt.to_period("M").dt.to_timestamp("M")

# Standard Fama-French timing: fiscal year t data available from July t+1 to June t+2
# For each signal, create 12 monthly rows (July to June) when it's "active"
sig_cols = ["asset_growth", "net_payout", "div_init", "accruals", "cash_prof", "capx_growth"]
signals_expanded = []

for _, row in signals_annual.iterrows():
    yr = int(row["merge_year"])
    mo = int(row["merge_month"])
    # Signal is active for 12 months starting from the signal_date month
    for offset in range(12):
        dt = pd.Timestamp(year=yr, month=mo, day=1) + pd.DateOffset(months=offset)
        dt = dt.to_period("M").to_timestamp("M")
        entry = {"permno": row["permno"], "date": dt}
        for c in sig_cols:
            entry[c] = row[c]
        signals_expanded.append(entry)

signals_expanded = pd.DataFrame(signals_expanded)
# If duplicate permno-date, keep the most recent signal
signals_expanded = signals_expanded.sort_values("date").drop_duplicates(
    subset=["permno", "date"], keep="last"
)

crsp_merge = crsp[["permno", "date", "ret", "me", "me_lag", "exchcd"]].copy()
merged = crsp_merge.merge(signals_expanded, on=["permno", "date"], how="inner")
print(f"  Merged dataset: {len(merged):,} stock-months")
print(f"  Date range: {merged['date'].min().strftime('%Y-%m')} to {merged['date'].max().strftime('%Y-%m')}")
print(f"  Unique stocks: {merged['permno'].nunique():,}")

# ═════════════════════════════════════════════════════════════════════════════
# STEP 4: ADD MOMENTUM SIGNAL (from CRSP returns)
# ═════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("STEP 4: Computing momentum signal...")
print("=" * 70)

# Momentum = cumulative return over months t-12 to t-2 (skip most recent month)
crsp_mom = crsp[["permno", "date", "ret"]].copy()
crsp_mom = crsp_mom.sort_values(["permno", "date"])

# Rolling 11-month return from t-12 to t-2
crsp_mom["log_ret"] = np.log(1 + crsp_mom["ret"])
crsp_mom["cum_ret_12"] = crsp_mom.groupby("permno")["log_ret"].transform(
    lambda x: x.shift(2).rolling(11, min_periods=8).sum()
)
crsp_mom["momentum"] = np.exp(crsp_mom["cum_ret_12"]) - 1
crsp_mom = crsp_mom[["permno", "date", "momentum"]].dropna()

merged = merged.merge(crsp_mom, on=["permno", "date"], how="left")
print(f"  Momentum signal: {merged['momentum'].notna().sum():,} stock-months")

print()

# ═════════════════════════════════════════════════════════════════════════════
# STEP 5: BUILD INTERACTION SIGNALS
# ═════════════════════════════════════════════════════════════════════════════

print("=" * 70)
print("STEP 5: Building interaction signals...")
print("=" * 70)

def cross_sectional_rank(series):
    """Rank within each cross-section, scaled to [0, 1]."""
    return series.rank(pct=True)

# Rank each signal cross-sectionally within each month
for sig in ["asset_growth", "net_payout", "accruals", "cash_prof", "momentum", "capx_growth"]:
    merged[f"{sig}_rank"] = merged.groupby("date")[sig].transform(cross_sectional_rank)

# --- Interaction 1: Investment × Payout ---
# Low asset growth (conservative) + High net payout (returning cash)
# Rank: (1 - asset_growth_rank) + net_payout_rank → high = good
merged["invest_x_payout"] = (1 - merged["asset_growth_rank"]) + merged["net_payout_rank"]

# --- Interaction 2: Momentum × Accruals Quality ---
# High momentum + Low accruals (high quality earnings)
# Rank: momentum_rank + (1 - accruals_rank) → high = good
merged["mom_x_quality"] = merged["momentum_rank"] + (1 - merged["accruals_rank"])

# --- Interaction 3: Investment × Accruals ---
# Low asset growth + Low accruals = conservative on both dimensions
# Rank: (1 - asset_growth_rank) + (1 - accruals_rank) → high = good
merged["invest_x_accruals"] = (1 - merged["asset_growth_rank"]) + (1 - merged["accruals_rank"])

# --- Interaction 4: Payout × Quality ---
# High net payout + High cash profitability
# Story: firms that are genuinely profitable AND returning cash (not just levering up to pay divs)
merged["payout_x_quality"] = merged["net_payout_rank"] + merged["cash_prof_rank"]

# --- Interaction 5: Momentum × Investment ---
# High momentum + Low asset growth
# Story: rising prices despite not investing → market recognizing existing asset quality
merged["mom_x_invest"] = merged["momentum_rank"] + (1 - merged["asset_growth_rank"])

interaction_signals = ["invest_x_payout", "mom_x_quality", "invest_x_accruals",
                       "payout_x_quality", "mom_x_invest"]
individual_signals = ["asset_growth", "net_payout", "accruals", "cash_prof", "momentum"]

# For individual signals, define direction: positive rank = long for most,
# but for asset_growth and accruals, LOW is good → invert
signal_direction = {
    "asset_growth": -1,   # low growth → high return
    "net_payout": 1,      # high payout → high return
    "accruals": -1,       # low accruals → high return
    "cash_prof": 1,       # high cash prof → high return
    "momentum": 1,        # high momentum → high return
}

all_signals = individual_signals + interaction_signals

for sig in all_signals:
    n = merged[sig].notna().sum()
    print(f"  {sig}: {n:,} stock-months")

print()

# ═════════════════════════════════════════════════════════════════════════════
# STEP 6: FORM DECILE PORTFOLIOS (NYSE breakpoints)
# ═════════════════════════════════════════════════════════════════════════════

print("=" * 70)
print("STEP 6: Forming decile portfolios...")
print("=" * 70)

def capped_vw_return(leg, weight_col="me_lag", cap=0.05):
    """
    Compute value-weighted return with individual stock weight capped at `cap`.
    Uses lagged market cap to avoid look-ahead bias.
    """
    leg = leg.dropna(subset=[weight_col, "ret"])
    if len(leg) == 0 or leg[weight_col].sum() <= 0:
        return np.nan

    # Raw weights
    raw_w = leg[weight_col] / leg[weight_col].sum()

    # Cap at 5% and redistribute excess
    capped_w = raw_w.clip(upper=cap)
    # Renormalize so weights sum to 1
    capped_w = capped_w / capped_w.sum()

    return (capped_w * leg["ret"]).sum()


def form_decile_portfolios(df, signal_col, direction=1):
    """
    For each month:
    - Use NYSE stocks to set decile breakpoints
    - Assign all stocks to deciles
    - Long decile 10 (highest), short decile 1 (lowest)
    - If direction == -1, flip (long 1, short 10)
    - Returns EW and VW portfolio returns
    - VW uses lagged market cap with 5% per-stock cap
    """
    results = []
    months = sorted(df["date"].unique())

    for month in months:
        mdata = df[df["date"] == month].copy()
        mdata = mdata.dropna(subset=[signal_col, "ret"])

        if len(mdata) < 100:  # need enough stocks
            continue

        # NYSE breakpoints
        nyse = mdata[mdata["exchcd"] == 1][signal_col]
        if len(nyse) < 20:
            continue

        breakpoints = nyse.quantile(np.arange(0.1, 1.0, 0.1))
        mdata["decile"] = np.digitize(mdata[signal_col], breakpoints) + 1

        # Long and short legs
        if direction == 1:
            long_leg = mdata[mdata["decile"] == 10]
            short_leg = mdata[mdata["decile"] == 1]
        else:
            long_leg = mdata[mdata["decile"] == 1]
            short_leg = mdata[mdata["decile"] == 10]

        if len(long_leg) < 5 or len(short_leg) < 5:
            continue

        # EW returns
        ew_long = long_leg["ret"].mean()
        ew_short = short_leg["ret"].mean()
        ew_ls = ew_long - ew_short

        # VW returns (lagged market cap, 5% per-stock cap)
        vw_long = capped_vw_return(long_leg)
        vw_short = capped_vw_return(short_leg)
        vw_ls = vw_long - vw_short if not (np.isnan(vw_long) or np.isnan(vw_short)) else np.nan

        results.append({
            "date": month,
            "ew_long": ew_long,
            "ew_short": ew_short,
            "ew_ls": ew_ls,
            "vw_long": vw_long,
            "vw_short": vw_short,
            "vw_ls": vw_ls,
            "n_long": len(long_leg),
            "n_short": len(short_leg),
            "n_total": len(mdata),
        })

    return pd.DataFrame(results)


# Run for all signals
portfolio_results = {}

for sig in all_signals:
    if sig in signal_direction:
        direction = signal_direction[sig]
    else:
        direction = 1  # interaction signals: high = good by construction

    # For individual signals, use the raw value; for interactions, use composite
    if sig in individual_signals:
        col = sig
    else:
        col = sig

    port = form_decile_portfolios(merged, col, direction)
    if len(port) > 0:
        portfolio_results[sig] = port
        print(f"  {sig}: {len(port)} months of portfolio returns")
    else:
        print(f"  {sig}: FAILED — not enough data")

print()

# ═════════════════════════════════════════════════════════════════════════════
# STEP 7: LOAD FAMA-FRENCH FACTORS FOR ALPHA REGRESSION
# ═════════════════════════════════════════════════════════════════════════════

print("=" * 70)
print("STEP 7: Loading Fama-French factors...")
print("=" * 70)

import zipfile, io

def read_french_csv(zip_path, csv_name):
    with zipfile.ZipFile(zip_path) as z:
        raw = z.read(csv_name).decode("latin-1")
    lines = raw.splitlines()
    header_idx = None
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith(",") or stripped.lower().startswith("date"):
            header_idx = i
            break
    if header_idx is None:
        raise ValueError(f"Could not find header in {csv_name}")
    data_text = "\n".join(lines[header_idx:])
    df = pd.read_csv(io.StringIO(data_text), index_col=0)
    df.index.name = "Date"
    def is_valid(val):
        try:
            int(str(val).strip())
            return True
        except:
            return False
    df = df[df.index.map(is_valid)].copy()
    df.index = df.index.map(lambda x: str(x).strip())
    sample = df.index[0]
    if len(sample) == 8:
        df.index = pd.to_datetime(df.index, format="%Y%m%d")
    else:
        df.index = pd.to_datetime(df.index, format="%Y%m")
    df = df.apply(pd.to_numeric, errors="coerce").dropna(how="all")
    return df

def compound_monthly(df):
    monthly = (1 + df / 100).resample("ME").prod() - 1
    monthly.index = monthly.index.to_period("M").to_timestamp()
    return monthly

ff5 = read_french_csv(f"{DATA_DIR}/F-F_Research_Data_5_Factors_2x3_daily_CSV.zip",
                       "F-F_Research_Data_5_Factors_2x3_daily.csv")
mom = read_french_csv(f"{DATA_DIR}/F-F_Momentum_Factor_daily_CSV.zip",
                       "F-F_Momentum_Factor_daily.csv")
mom.replace([-99.99, -999], np.nan, inplace=True)

ff5_m = compound_monthly(ff5)
mom_m = compound_monthly(mom)
factors = ff5_m.join(mom_m, how="inner").dropna(subset=["Mkt-RF"])
factors.index = factors.index.to_period("M").to_timestamp("M")
print(f"  Factors: {len(factors)} months ({factors.index[0].strftime('%Y-%m')} to {factors.index[-1].strftime('%Y-%m')})")

print()

# ═════════════════════════════════════════════════════════════════════════════
# STEP 8: REGRESSION ANALYSIS & PERFORMANCE SUMMARY
# ═════════════════════════════════════════════════════════════════════════════

print("=" * 70)
print("STEP 8: Regression analysis & performance metrics...")
print("=" * 70)

def analyze_portfolio(port_df, ret_col, factors_df, label):
    """Run CAPM and 6-factor regressions, compute performance stats."""
    # Align dates
    port_df = port_df.set_index("date") if "date" in port_df.columns else port_df
    port_df.index = pd.to_datetime(port_df.index).to_period("M").to_timestamp("M")

    df = pd.DataFrame({"ret": port_df[ret_col]}).join(factors_df, how="inner").dropna()

    if len(df) < 36:
        return None

    y = df["ret"]

    # CAPM
    X_capm = sm.add_constant(df[["Mkt-RF"]])
    capm = sm.OLS(y, X_capm).fit()

    # 6-Factor
    multi_vars = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]
    available = [v for v in multi_vars if v in df.columns]
    X_multi = sm.add_constant(df[available])
    multi = sm.OLS(y, X_multi).fit()

    # Performance
    ann_ret = y.mean() * 12
    ann_vol = y.std() * np.sqrt(12)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0

    cumulative = (1 + y).cumprod()
    max_dd = ((cumulative / cumulative.cummax()) - 1).min()

    hit_rate = (y > 0).mean()

    return {
        "Signal": label,
        "N_months": len(df),
        "Ann_Ret_%": round(ann_ret * 100, 2),
        "Ann_Vol_%": round(ann_vol * 100, 2),
        "Sharpe": round(sharpe, 3),
        "Max_DD_%": round(max_dd * 100, 2),
        "Hit_Rate": round(hit_rate, 3),
        "CAPM_Alpha_bps": round(capm.params["const"] * 10000, 1),
        "CAPM_t": round(capm.tvalues["const"], 2),
        "FF6_Alpha_bps": round(multi.params["const"] * 10000, 1),
        "FF6_t": round(multi.tvalues["const"], 2),
        "FF6_R2": round(multi.rsquared, 4),
        "Mkt_Beta": round(multi.params.get("Mkt-RF", 0), 3),
    }


all_results = []

for sig in all_signals:
    if sig not in portfolio_results:
        continue
    port = portfolio_results[sig]

    # EW Long-Short
    res = analyze_portfolio(port, "ew_ls", factors, f"{sig} (EW L/S)")
    if res:
        all_results.append(res)

    # VW Long-Short
    res = analyze_portfolio(port, "vw_ls", factors, f"{sig} (VW L/S)")
    if res:
        all_results.append(res)

    # EW Long-Only
    res = analyze_portfolio(port, "ew_long", factors, f"{sig} (EW Long)")
    if res:
        all_results.append(res)

results_df = pd.DataFrame(all_results)

# ═════════════════════════════════════════════════════════════════════════════
# STEP 9: OUTPUT
# ═════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("RESULTS: Individual Signals (EW Long-Short)")
print("=" * 70)
individual_ls = results_df[
    results_df["Signal"].str.contains("|".join(individual_signals)) &
    results_df["Signal"].str.contains("EW L/S")
].sort_values("FF6_t", ascending=False)
print(individual_ls[["Signal", "N_months", "Ann_Ret_%", "Sharpe", "FF6_Alpha_bps", "FF6_t"]].to_string(index=False))

print("\n" + "=" * 70)
print("RESULTS: Interaction Signals (EW Long-Short)")
print("=" * 70)
interaction_ls = results_df[
    results_df["Signal"].str.contains("|".join(interaction_signals)) &
    results_df["Signal"].str.contains("EW L/S")
].sort_values("FF6_t", ascending=False)
print(interaction_ls[["Signal", "N_months", "Ann_Ret_%", "Sharpe", "FF6_Alpha_bps", "FF6_t"]].to_string(index=False))

print("\n" + "=" * 70)
print("RESULTS: Full Table")
print("=" * 70)
print(results_df.sort_values("FF6_t", ascending=False).to_string(index=False))

# Save results
results_df.to_csv(f"{DATA_DIR}/cross_category_results.csv", index=False)
print(f"\nSaved → cross_category_results.csv")

# Save portfolio return time series for the interaction signals
for sig in interaction_signals:
    if sig in portfolio_results:
        portfolio_results[sig].to_csv(f"{DATA_DIR}/portfolio_{sig}.csv", index=False)
        print(f"Saved → portfolio_{sig}.csv")

# ═════════════════════════════════════════════════════════════════════════════
# STEP 10: COMPARISON — DO INTERACTIONS ADD VALUE OVER INDIVIDUAL SIGNALS?
# ═════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("KEY QUESTION: Do interaction signals beat their components?")
print("=" * 70)

comparisons = [
    ("invest_x_payout",   ["asset_growth", "net_payout"],  "Investment × Payout vs components"),
    ("mom_x_quality",     ["momentum", "accruals"],        "Momentum × Quality vs components"),
    ("invest_x_accruals", ["asset_growth", "accruals"],    "Investment × Accruals vs components"),
    ("payout_x_quality",  ["net_payout", "cash_prof"],     "Payout × Quality vs components"),
    ("mom_x_invest",      ["momentum", "asset_growth"],    "Momentum × Investment vs components"),
]

for interaction, components, title in comparisons:
    print(f"\n  {title}")
    print(f"  {'-' * 60}")

    # Get EW L/S results
    int_row = results_df[results_df["Signal"] == f"{interaction} (EW L/S)"]
    if len(int_row) == 0:
        print("    Interaction: NO DATA")
        continue

    print(f"    Interaction ({interaction}):")
    print(f"      Ann Return: {int_row['Ann_Ret_%'].values[0]:.2f}%  |  Sharpe: {int_row['Sharpe'].values[0]:.3f}  |  FF6 alpha: {int_row['FF6_Alpha_bps'].values[0]:.1f} bps (t={int_row['FF6_t'].values[0]:.2f})")

    for comp_name in components:
        comp_row = results_df[results_df["Signal"] == f"{comp_name} (EW L/S)"]
        if len(comp_row) == 0:
            print(f"    Component ({comp_name}): NO DATA")
            continue
        print(f"    Component ({comp_name}):")
        print(f"      Ann Return: {comp_row['Ann_Ret_%'].values[0]:.2f}%  |  Sharpe: {comp_row['Sharpe'].values[0]:.3f}  |  FF6 alpha: {comp_row['FF6_Alpha_bps'].values[0]:.1f} bps (t={comp_row['FF6_t'].values[0]:.2f})")

print("\n✓ Done.")
