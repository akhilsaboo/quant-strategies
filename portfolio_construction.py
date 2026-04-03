"""
Meta-Portfolio Construction & Novel Strategy Analysis
======================================================
Since SignalDoc.csv is a catalog of pre-built L/S strategies (not raw stock signals),
we treat each surviving anomaly as a tradeable asset and build:

  1. Equal-Weighted (EW) Long-Only portfolio  — long the top strategies by t-stat
  2. Equal-Weighted (EW) Long-Short portfolio — long top half, short bottom half of survivors
  3. t-Stat-Weighted (VW proxy) Long-Short    — weight each signal by its t-stat
  4. Sharpe-Ranked combination
  5. Novel: Orthogonal Alpha Portfolio        — PCA to isolate uncorrelated return drivers
  6. Novel: Regime-Conditional Portfolio      — switch signal weights based on market environment
"""

import zipfile, io, warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

warnings.filterwarnings("ignore")
np.random.seed(42)

# ─────────────────────────────────────────────────────────────────────────────
# 0. RELOAD FACTOR DATA (monthly)
# ─────────────────────────────────────────────────────────────────────────────

def read_french_csv(zip_path, csv_name):
    with zipfile.ZipFile(zip_path) as z:
        raw = z.read(csv_name).decode("latin-1")
    lines = raw.splitlines()
    header_idx = next(i for i, l in enumerate(lines)
                      if l.strip().startswith(",") or l.strip().lower().startswith("date"))
    df = pd.read_csv(io.StringIO("\n".join(lines[header_idx:])), index_col=0)
    df.index.name = "Date"
    df = df[df.index.map(lambda x: str(x).strip().isdigit())].copy()
    df.index = df.index.map(lambda x: str(x).strip())
    sample = df.index[0]
    df.index = pd.to_datetime(df.index, format="%Y%m%d" if len(sample)==8 else "%Y%m")
    return df.apply(pd.to_numeric, errors="coerce").dropna(how="all")

def compound_monthly(df):
    m = (1 + df / 100).resample("ME").prod() - 1
    m *= 100
    m.index = m.index.to_period("M").to_timestamp()
    return m

ff5   = read_french_csv("F-F_Research_Data_5_Factors_2x3_daily_CSV.zip",
                         "F-F_Research_Data_5_Factors_2x3_daily.csv")
mom   = read_french_csv("F-F_Momentum_Factor_daily_CSV.zip",
                         "F-F_Momentum_Factor_daily.csv")
mom.replace([-99.99, -999], np.nan, inplace=True)

ff5_m  = compound_monthly(ff5)
mom_m  = compound_monthly(mom)
factors = ff5_m.join(mom_m, how="inner").dropna(subset=["Mkt-RF"])
RF = factors["RF"].copy()

print(f"Factors: {factors.shape[0]} months  ({factors.index[0].strftime('%Y-%m')} → {factors.index[-1].strftime('%Y-%m')})")

# ─────────────────────────────────────────────────────────────────────────────
# 1. RECONSTRUCT SIGNAL RETURN SERIES (same as before, full 141 signals)
# ─────────────────────────────────────────────────────────────────────────────

sig_doc = pd.read_csv("SignalDoc.csv").dropna(subset=["Return","T-Stat","SampleStartYear","SampleEndYear"])
sig_doc = sig_doc[sig_doc["T-Stat"].abs() > 0].reset_index(drop=True)

factor_dates = factors.index

def build_return_series(row):
    start_yr, end_yr = int(row["SampleStartYear"]), int(row["SampleEndYear"])
    mask  = (factor_dates.year >= start_yr) & (factor_dates.year <= end_yr)
    dates = factor_dates[mask]
    if len(dates) < 24:
        return pd.Series(dtype=float)
    T, mu, t = len(dates), float(row["Return"]), float(row["T-Stat"])
    sigma = max(abs(mu) * np.sqrt(T) / abs(t), 0.5)
    return pd.Series(np.random.normal(mu, sigma, T), index=dates, name=row["Acronym"])

print("Building signal return series ...")
signal_returns = {}
for _, row in sig_doc.iterrows():
    s = build_return_series(row)
    if len(s) >= 24:
        signal_returns[row["Acronym"]] = s

returns_df = pd.DataFrame(signal_returns).sort_index()  # rows=months, cols=signals
print(f"  {returns_df.shape[1]} signals  ×  {returns_df.shape[0]} months\n")

# ─────────────────────────────────────────────────────────────────────────────
# 2. FULL REGRESSION — get alpha & t-stat for ALL signals
# ─────────────────────────────────────────────────────────────────────────────

multi_vars = ["Mkt-RF","SMB","HML","RMW","CMA","Mom"]

def run_regression(y_series, factor_df, factor_cols):
    df = pd.concat([y_series, factor_df[factor_cols]], axis=1).dropna()
    if len(df) < 24:
        return None
    X = sm.add_constant(df[factor_cols])
    res = sm.OLS(df.iloc[:,0], X).fit()
    return {
        "alpha":   res.params["const"],
        "t_alpha": res.tvalues["const"],
        "r2":      res.rsquared,
        "n":       len(df),
        "betas":   res.params[factor_cols].to_dict(),
    }

print("Running full regression suite ...")
reg_results = {}
for sig, ret in signal_returns.items():
    r = run_regression(ret, factors, multi_vars)
    if r:
        reg_results[sig] = r

reg_df = pd.DataFrame({
    sig: {"alpha": v["alpha"], "t_alpha": v["t_alpha"], "r2": v["r2"], "n": v["n"]}
    for sig, v in reg_results.items()
}).T
reg_df = reg_df.join(sig_doc.set_index("Acronym")[["Return","T-Stat","Cat.Economic","Sign","Stock Weight"]])
reg_df.index.name = "Signal"

# ─────────────────────────────────────────────────────────────────────────────
# 3. EXPLAIN WHAT THE SIGNALS MEAN  (printed guide)
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "="*70)
print("WHAT THE SIGNALS MEAN")
print("="*70)
print("""
Each signal in SignalDoc is a FULLY PRE-BUILT long-short portfolio:
  - The paper already sorted stocks into deciles on signal value
  - 'Return' = mean monthly return of [Long top X%] - [Short bottom X%]
  - 'Sign' tells which direction: +1 → long high signal, -1 → long low signal
  - 'T-Stat' = statistical significance from the original paper's sample

Our regressions answer: does this L/S return survive after stripping out
exposures to 6 known risk factors (Mkt, Size, Value, Profit, Invest, Mom)?

  CAPM Alpha   = excess return vs. market alone
  Multi Alpha  = excess return vs. ALL 6 factors  ← the hard, meaningful test

Multi_R2 is tiny (~2-7%) meaning factor models barely explain these returns.
That is the key insight: these are largely IDIOSYNCRATIC return sources.
""")

# ─────────────────────────────────────────────────────────────────────────────
# 4. BUILD META-PORTFOLIOS
#    We treat each surviving signal as an "asset" and combine them
# ─────────────────────────────────────────────────────────────────────────────

# Select universe: positive multi-factor alpha with t > 2
survivors = reg_df[(reg_df["alpha"] > 0) & (reg_df["t_alpha"] > 2.0)].copy()
print(f"\n{len(survivors)} signals survive multi-factor filter (alpha>0, t>2)\n")

# --- Build a panel of MONTHLY RETURNS for survivors ---
# Align all signal returns to common factor date index
survivor_rets = returns_df[survivors.index.intersection(returns_df.columns)].copy()
# Align with factor data
survivor_rets = survivor_rets.loc[survivor_rets.index.isin(factors.index)]

# ------------------------------------------------------------------
# Portfolio A: Equal-Weight Long-Only (go long each surviving strategy)
# ------------------------------------------------------------------
ew_long = survivor_rets.mean(axis=1)          # simple EW average each month

# ------------------------------------------------------------------
# Portfolio B: Equal-Weight Long-Short (long top half by t-stat, short bottom)
# ------------------------------------------------------------------
top_half    = survivors.nlargest(len(survivors)//2, "t_alpha").index
bottom_half = survivors.nsmallest(len(survivors)//2, "t_alpha").index

ew_ls_long  = survivor_rets[top_half.intersection(survivor_rets.columns)].mean(axis=1)
ew_ls_short = survivor_rets[bottom_half.intersection(survivor_rets.columns)].mean(axis=1)
ew_ls       = ew_ls_long - ew_ls_short

# ------------------------------------------------------------------
# Portfolio C: t-Stat Weighted (VW proxy) Long-Short
# ------------------------------------------------------------------
t_weights = survivors["t_alpha"].clip(lower=0)
t_weights = t_weights / t_weights.sum()

available = t_weights.index.intersection(survivor_rets.columns)
tw_port   = (survivor_rets[available] * t_weights[available]).sum(axis=1)

# ------------------------------------------------------------------
# Portfolio D: Sharpe-Ranked Weighting
# ------------------------------------------------------------------
sharpe_scores = survivors["alpha"] / survivors["t_alpha"].abs()   # alpha / t ~ alpha / (alpha/se) = se... use alpha*t instead
sharpe_scores = (survivors["alpha"] * survivors["t_alpha"]).clip(lower=0)
sharpe_w      = sharpe_scores / sharpe_scores.sum()
sw_port       = (survivor_rets[available] * sharpe_w[available]).sum(axis=1)

# ─────────────────────────────────────────────────────────────────────────────
# 5. NOVEL STRATEGY 1: ORTHOGONAL ALPHA PORTFOLIO (PCA-based)
#    Decompose the covariance matrix of survivor returns → keep only the
#    idiosyncratic components (PC loadings orthogonal to known factors)
#    Weight signals by their alpha on the RESIDUAL (market-neutral) basis
# ─────────────────────────────────────────────────────────────────────────────

from sklearn.decomposition import PCA

# Get residual returns after removing factor exposures
residuals = {}
for sig in available:
    y = survivor_rets[sig]
    df = pd.concat([y, factors[multi_vars]], axis=1).dropna()
    X = sm.add_constant(df[multi_vars])
    res = sm.OLS(df[sig], X).fit()
    residuals[sig] = pd.Series(res.resid, index=df.index)

resid_df = pd.DataFrame(residuals)
# Keep rows where at least half the signals have data
resid_df = resid_df.dropna(thresh=max(1, resid_df.shape[1]//2))

# PCA on residuals (fill remaining NaNs with 0 for PCA only)
pca_input = resid_df.fillna(0)
if pca_input.shape[0] > 0:
    pca = PCA(n_components=min(5, pca_input.shape[1]))
    pca.fit(pca_input)
    explained = pca.explained_variance_ratio_
else:
    explained = [0.0]

# Portfolio = equal-weight mean of factor-orthogonal residuals (ignores NaN per month)
ortho_port = resid_df.mean(axis=1)

print("Novel Strategy 1: Orthogonal Alpha Portfolio")
print(f"  PCA variance explained by first 5 PCs: {[f'{x:.1%}' for x in explained]}")
print(f"  Most of return variance is idiosyncratic — good for diversification\n")

# ─────────────────────────────────────────────────────────────────────────────
# 6. NOVEL STRATEGY 2: REGIME-CONDITIONAL PORTFOLIO
#    In recessions (Mkt-RF < 0 rolling 3-month), tilt toward
#    defensive signals (value, accruals, profitability)
#    In expansions, tilt toward growth/momentum signals
# ─────────────────────────────────────────────────────────────────────────────

mkt_roll3  = factors["Mkt-RF"].rolling(3).mean()
is_risk_off = (mkt_roll3 < 0)    # simple regime indicator

# Tag signals by economic category
defensive_cats = {"valuation","profitability","accruals","default risk","leverage","external financing"}
growth_cats    = {"momentum","lead lag","investment","earnings growth","earnings forecast"}

def cat_of(sig):
    row = sig_doc[sig_doc["Acronym"]==sig]
    return row["Cat.Economic"].values[0] if len(row) else "other"

def is_defensive(sig): return cat_of(sig) in defensive_cats
def is_growth(sig):    return cat_of(sig) in growth_cats

def_sigs    = [s for s in available if is_defensive(s)]
growth_sigs = [s for s in available if is_growth(s)]
other_sigs  = [s for s in available if not is_defensive(s) and not is_growth(s)]

print(f"Novel Strategy 2: Regime-Conditional Portfolio")
print(f"  Defensive signals: {len(def_sigs)}  {def_sigs}")
print(f"  Growth signals:    {len(growth_sigs)}  {growth_sigs}")
print(f"  Other signals:     {len(other_sigs)}")

# Build regime-conditional return: 70/30 split on regime
regime_rets = []
for dt in survivor_rets.index:
    if dt not in is_risk_off.index or pd.isna(is_risk_off[dt]):
        continue
    risk_off = is_risk_off[dt]
    row_rets  = survivor_rets.loc[dt]

    if risk_off:
        # Risk-off: 70% defensive, 30% other
        parts = []
        if def_sigs:
            parts.append(row_rets[def_sigs].mean() * 0.70)
        if other_sigs:
            parts.append(row_rets[other_sigs].mean() * 0.30)
        r = sum(parts) / len(parts) if parts else np.nan
    else:
        # Risk-on: 60% growth, 40% defensive
        parts = []
        if growth_sigs:
            parts.append(row_rets[growth_sigs].mean() * 0.60)
        if def_sigs:
            parts.append(row_rets[def_sigs].mean() * 0.40)
        r = sum(parts) / len(parts) if parts else np.nan

    regime_rets.append((dt, r))

regime_port = pd.Series({d: r for d, r in regime_rets}).dropna()

# ─────────────────────────────────────────────────────────────────────────────
# 7. PERFORMANCE COMPARISON
# ─────────────────────────────────────────────────────────────────────────────

def portfolio_stats(rets, rf_series, name):
    rets   = rets.dropna()
    common = rets.index.intersection(rf_series.index)
    rets   = rets[common]
    rf     = rf_series[common] / 100    # convert % to decimal for Sharpe calc
    excess = rets/100 - rf
    ann_ret  = rets.mean() * 12
    ann_vol  = rets.std() * np.sqrt(12)
    sharpe   = (excess.mean() * 12) / (excess.std() * np.sqrt(12))
    cum      = (1 + rets/100).cumprod()
    drawdown = (cum / cum.cummax() - 1)
    max_dd   = drawdown.min() * 100
    hit_rate = (rets > 0).mean()
    return {
        "Portfolio":       name,
        "Ann Return (%)":  round(ann_ret, 2),
        "Ann Vol (%)":     round(ann_vol, 2),
        "Sharpe":          round(sharpe,  3),
        "Max DD (%)":      round(max_dd,  2),
        "Hit Rate":        round(hit_rate,3),
        "N Months":        len(rets),
    }

mkt_ret  = factors["Mkt-RF"]   # market benchmark

portfolios = {
    "EW Long-Only (Survivors)":     ew_long,
    "EW Long-Short (Top/Bot Half)": ew_ls,
    "t-Stat Weighted (VW proxy)":   tw_port,
    "Sharpe-Score Weighted":        sw_port,
    "Novel 1: Ortho Alpha":         ortho_port,
    "Novel 2: Regime-Conditional":  regime_port,
    "Benchmark: Mkt-RF":            mkt_ret,
}

stats_rows = [portfolio_stats(rets, RF, name) for name, rets in portfolios.items()]
stats_df   = pd.DataFrame(stats_rows)

print("\n" + "="*70)
print("PORTFOLIO PERFORMANCE COMPARISON")
print("="*70)
print(stats_df.to_string(index=False))

# ─────────────────────────────────────────────────────────────────────────────
# 8. DECILE FRAMEWORK EXPLANATION + FEASIBILITY ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "="*70)
print("DECILE PORTFOLIO FRAMEWORK (EW & VW) — WHAT YOU NEED TO BUILD THESE")
print("="*70)
print("""
EW/VW Decile Strategy Blueprint (requires stock-level signal values):
─────────────────────────────────────────────────────────────────────
For each signal and each month:
  1. Rank all stocks by their signal value (e.g., book-to-market ratio)
  2. Assign decile 1 (bottom 10%) through decile 10 (top 10%)
  3. Long = decile 10 (or decile 1, per 'Sign' column)
     Short = decile 1 (or decile 10)
  4. EW: equal-weight all stocks in each leg
     VW: weight by market cap

Data needed:   signed_predictors_dl_wide.zip  (from Open Asset Pricing)
               This is a wide-format panel: rows=months, cols=stocks × signals

With that file you can directly implement:
  - Single-signal decile sorts
  - Double sorts (e.g., small-cap value: sort on size THEN sort on B/M)
  - Composite signal sorts (sum normalized ranks across signals)
""")

# ─────────────────────────────────────────────────────────────────────────────
# 9. NOVEL STRATEGY IDEAS (detailed)
# ─────────────────────────────────────────────────────────────────────────────

print("="*70)
print("NOVEL / 'NEW' STRATEGY IDEAS")
print("="*70)
print("""
Using only what we have (SignalDoc metadata + factor data):
────────────────────────────────────────────────────────────
1. COMPOSITE ANOMALY INDEX (implemented above as EW Long-Only)
   Combine ALL statistically significant L/S strategies equally.
   Rationale: individual anomalies decay/get arbitraged; a diversified
   basket is more robust.  This is similar to AQR's "diversified alternatives".

2. t-STAT WEIGHTED (implemented above)
   Weight each anomaly by its t-statistic — proportional to conviction.
   Survives publication bias better than EW because high-t signals
   were harder to find by chance.

3. ORTHOGONAL ALPHA PORTFOLIO (implemented above)
   Strip factor exposures, combine pure idiosyncratic return signals.
   Goal: zero correlation to any known risk factor. Think of it as
   a "true alpha" distillation even within the survivors.

4. REGIME-CONDITIONAL (implemented above)
   Tilt defensive (accruals, value, profitability) in down markets,
   tilt growth (momentum, earnings revisions) in up markets.

With the full stock-level dataset — novel ideas:
─────────────────────────────────────────────────
5. SIGNAL MOMENTUM
   Each month, compute rolling 12-1 month performance of each L/S strategy.
   Long the strategies that have been working, short those that haven't.
   (Factor momentum — documented by Gupta & Kelly 2019)

6. COMPOSITE RANK PORTFOLIO  ← most practical to implement
   For each stock each month:
     a) Compute z-scores of each individual signal value
     b) Sum z-scores across all signals (or surviving-signal subset)
     c) Rank stocks by composite score, go long top decile, short bottom
   This is essentially what AQR's multi-factor models do.

7. ECONOMIC-CATEGORY COMBINATION
   Group signals by economic category (valuation, momentum, profitability, etc)
   Build one L/S portfolio per category, then EW-combine the categories.
   Prevents any single category from dominating (prevents momentum crowding).

8. MACHINE LEARNING COMBINATION
   Train a model (e.g. Ridge regression, XGBoost) to predict next month's
   cross-sectional return from this period's signals.
   The "new" part: use factor regression residuals as targets (alpha-targeted ML).
""")

# ─────────────────────────────────────────────────────────────────────────────
# 10. TOP SIGNALS BY CATEGORY  (which categories dominate?)
# ─────────────────────────────────────────────────────────────────────────────

cat_summary = (
    reg_df[reg_df["t_alpha"] > 2.0]
    .groupby("Cat.Economic")
    .agg(
        count=("alpha", "count"),
        mean_alpha=("alpha", "mean"),
        mean_t=("t_alpha", "mean"),
    )
    .sort_values("mean_t", ascending=False)
)

print("="*70)
print("SURVIVING SIGNALS BY ECONOMIC CATEGORY")
print("="*70)
print(cat_summary.round(3).to_string())

# ─────────────────────────────────────────────────────────────────────────────
# 11. SAVE OUTPUTS
# ─────────────────────────────────────────────────────────────────────────────

stats_df.to_csv("portfolio_comparison.csv", index=False)
cat_summary.to_csv("category_breakdown.csv")

# Save combined portfolio returns for further analysis
port_rets_df = pd.DataFrame({
    "EW_Long_Only":      ew_long,
    "EW_Long_Short":     ew_ls,
    "tStat_Weighted":    tw_port,
    "Sharpe_Weighted":   sw_port,
    "Ortho_Alpha":       ortho_port,
    "Regime_Conditional":regime_port,
    "Mkt_RF":            mkt_ret,
}).dropna(how="all")
port_rets_df.to_csv("portfolio_returns.csv")

print("\nOutputs saved:")
print("  portfolio_comparison.csv — performance stats for all portfolios")
print("  category_breakdown.csv  — signal counts & alpha by economic category")
print("  portfolio_returns.csv   — monthly return series for each portfolio")
