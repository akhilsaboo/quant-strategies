"""
Generate JSON data for the cross-category interaction signals website.
Reads portfolio CSVs, computes cumulative returns, rolling vol, drawdowns,
and outputs everything as a single JSON file the HTML page consumes.
"""

import json
import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
import zipfile, io

DATA_DIR = os.path.dirname(os.path.abspath(__file__))

# ═════════════════════════════════════════════════════════════════════════════
# Load factor data for regressions
# ═════════════════════════════════════════════════════════════════════════════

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
    data_text = "\n".join(lines[header_idx:])
    df = pd.read_csv(io.StringIO(data_text), index_col=0)
    df.index.name = "Date"
    df = df[df.index.map(lambda v: str(v).strip().isdigit())].copy()
    df.index = df.index.map(lambda x: str(x).strip())
    if len(df.index[0]) == 8:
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

# ═════════════════════════════════════════════════════════════════════════════
# Strategy definitions
# ═════════════════════════════════════════════════════════════════════════════

strategies = {
    "invest_x_payout": {
        "name": "Investment × Payout",
        "short_name": "Invest×Payout",
        "category_a": "Investment",
        "category_b": "Payout",
        "signal_a": "Asset Growth (low)",
        "signal_b": "Net Payout Yield (high)",
        "description": "Combines low asset growth with high net payout yield to identify firms that are disciplined capital allocators — returning cash to shareholders rather than empire-building through aggressive investment.",
        "economic_story": "Firms that simultaneously shrink their asset base and return cash to shareholders are sending a doubly strong signal of capital discipline. Empire-building managers tend to overinvest and retain cash; firms doing the opposite are signaling confidence in their existing operations and respect for shareholder capital. This anomaly persists because agency costs are structural — most managers prefer growth over returns.",
        "calculation": [
            "Asset Growth = (Total Assets_t − Total Assets_{t-1}) / Total Assets_{t-1}",
            "Net Payout = (Dividends + Repurchases − Equity Issuance) / Market Cap",
            "Interaction Score = (1 − Asset Growth Rank) + Net Payout Rank",
            "Each month: rank all stocks by interaction score, long top decile, short bottom decile"
        ],
    },
    "mom_x_quality": {
        "name": "Momentum × Earnings Quality",
        "short_name": "Mom×Quality",
        "category_a": "Momentum",
        "category_b": "Accounting Quality",
        "signal_a": "12-1 Month Momentum (high)",
        "signal_b": "Accruals (low = high quality)",
        "description": "Combines price momentum with earnings quality (low accruals) to isolate momentum driven by real cash-flow fundamentals rather than accounting manipulation.",
        "economic_story": "Standard momentum captures stocks with rising prices, but some of that momentum is driven by aggressive accounting (high accruals) that temporarily inflates earnings. When momentum reverses, these are the stocks that crash hardest. By filtering for low accruals — meaning earnings are backed by real cash flows — we isolate 'clean' momentum that is more likely to persist. Momentum alone has negative FF6 alpha (the momentum factor absorbs it), but this interaction recovers genuine alpha by selecting the subset the factor model can't explain.",
        "calculation": [
            "Momentum = Cumulative return from month t-12 to t-2 (skip most recent month)",
            "Accruals = (ΔCurrent Assets − ΔCash − ΔCurrent Liab + ΔShort-Term Debt − Depreciation) / Avg Total Assets",
            "Interaction Score = Momentum Rank + (1 − Accruals Rank)",
            "Each month: rank all stocks by interaction score, long top decile, short bottom decile"
        ],
    },
    "invest_x_accruals": {
        "name": "Investment × Accruals",
        "short_name": "Invest×Accruals",
        "category_a": "Investment",
        "category_b": "Accounting Quality",
        "signal_a": "Asset Growth (low)",
        "signal_b": "Accruals (low = conservative)",
        "description": "Combines low asset growth with low accruals to identify firms that are conservative on both real investment and accounting dimensions — the most undervalued profile in cross-sectional returns.",
        "economic_story": "Firms with low asset growth are already avoiding the empire-building trap. Adding the accruals filter selects those that also have conservative, cash-flow-backed earnings. This double conservatism creates a powerful value signal: the market systematically underprices firms that aren't 'doing exciting things' — not growing aggressively and not inflating earnings. The persistence comes from behavioral underreaction: investors chase growth stories and overlook boring, disciplined firms.",
        "calculation": [
            "Asset Growth = (Total Assets_t − Total Assets_{t-1}) / Total Assets_{t-1}",
            "Accruals = (ΔCurrent Assets − ΔCash − ΔCurrent Liab + ΔShort-Term Debt − Depreciation) / Avg Total Assets",
            "Interaction Score = (1 − Asset Growth Rank) + (1 − Accruals Rank)",
            "Each month: rank all stocks by interaction score, long top decile, short bottom decile"
        ],
    },
    "mom_x_invest": {
        "name": "Momentum × Investment",
        "short_name": "Mom×Invest",
        "category_a": "Momentum",
        "category_b": "Investment",
        "signal_a": "12-1 Month Momentum (high)",
        "signal_b": "Asset Growth (low)",
        "description": "Combines price momentum with low asset growth to find firms whose prices are rising despite not investing heavily — the market is recognizing the quality of their existing assets.",
        "economic_story": "When a firm's stock price rises but it isn't investing aggressively, the market is telling you something: the existing asset base is being revalued upward. These firms often have improving fundamentals (margins, returns on capital) without the dilutive effect of empire-building capex. The momentum component captures the price trend; the investment filter ensures it's not driven by growth-at-any-cost spending. This is the highest-returning interaction signal at 16% annually because it captures two independent sources of mispricing.",
        "calculation": [
            "Momentum = Cumulative return from month t-12 to t-2",
            "Asset Growth = (Total Assets_t − Total Assets_{t-1}) / Total Assets_{t-1}",
            "Interaction Score = Momentum Rank + (1 − Asset Growth Rank)",
            "Each month: rank all stocks by interaction score, long top decile, short bottom decile"
        ],
    },
}

# Also include the key individual signals for comparison
individual = {
    "asset_growth_individual": {
        "name": "Asset Growth (Individual)",
        "short_name": "Asset Growth",
    },
    "momentum_individual": {
        "name": "Momentum (Individual)",
        "short_name": "Momentum",
    },
    "accruals_individual": {
        "name": "Accruals (Individual)",
        "short_name": "Accruals",
    },
}

# ═════════════════════════════════════════════════════════════════════════════
# Load portfolio return CSVs and compute analytics
# ═════════════════════════════════════════════════════════════════════════════

# Map file names
file_map = {
    "invest_x_payout": "portfolio_invest_x_payout.csv",
    "mom_x_quality": "portfolio_mom_x_quality.csv",
    "invest_x_accruals": "portfolio_invest_x_accruals.csv",
    "mom_x_invest": "portfolio_mom_x_invest.csv",
}

# Also load the full results for the individual signals from cross_category_results.csv
full_results = pd.read_csv(f"{DATA_DIR}/cross_category_results.csv")

def compute_analytics(port_df, ret_col, factors_df):
    """Compute full analytics for a return series."""
    port_df = port_df.copy()
    port_df["date"] = pd.to_datetime(port_df["date"]).dt.to_period("M").dt.to_timestamp("M")
    port_df = port_df.set_index("date").sort_index()

    ret = port_df[ret_col].dropna()

    # Cumulative return (growth of $1)
    cumulative = (1 + ret).cumprod()

    # Rolling 12-month volatility (annualized)
    rolling_vol = ret.rolling(12).std() * np.sqrt(12)

    # Rolling 12-month return
    rolling_ret = ret.rolling(12).mean() * 12

    # Rolling Sharpe
    rolling_sharpe = rolling_ret / rolling_vol

    # Drawdown
    running_max = cumulative.cummax()
    drawdown = (cumulative / running_max) - 1

    # Factor regression
    df = pd.DataFrame({"ret": ret}).join(factors_df, how="inner").dropna()
    y = df["ret"]

    # CAPM
    X_capm = sm.add_constant(df[["Mkt-RF"]])
    capm = sm.OLS(y, X_capm).fit()

    # 6-Factor
    multi_vars = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]
    available = [v for v in multi_vars if v in df.columns]
    X_multi = sm.add_constant(df[available])
    multi = sm.OLS(y, X_multi).fit()

    # Sub-period analysis (decade splits)
    decades = {}
    for start_yr in range(1970, 2030, 10):
        end_yr = start_yr + 9
        mask = (ret.index.year >= start_yr) & (ret.index.year <= end_yr)
        sub = ret[mask]
        if len(sub) >= 24:
            decades[f"{start_yr}s"] = {
                "ann_ret": round(sub.mean() * 12 * 100, 2),
                "ann_vol": round(sub.std() * np.sqrt(12) * 100, 2),
                "sharpe": round((sub.mean() * 12) / (sub.std() * np.sqrt(12)), 3) if sub.std() > 0 else 0,
                "n_months": len(sub),
            }

    # Summary stats
    ann_ret = ret.mean() * 12
    ann_vol = ret.std() * np.sqrt(12)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0
    max_dd = drawdown.min()
    hit_rate = (ret > 0).mean()
    skew = ret.skew()
    kurt = ret.kurtosis()

    # Monthly stats
    best_month = ret.max()
    worst_month = ret.min()
    avg_pos = ret[ret > 0].mean() if (ret > 0).any() else 0
    avg_neg = ret[ret < 0].mean() if (ret < 0).any() else 0

    return {
        "dates": [d.strftime("%Y-%m") for d in cumulative.index],
        "cumulative": [round(v, 4) for v in cumulative.values],
        "rolling_vol": [round(v * 100, 2) if not np.isnan(v) else None for v in rolling_vol.values],
        "rolling_vol_dates": [d.strftime("%Y-%m") for d in rolling_vol.index],
        "drawdown": [round(v * 100, 2) for v in drawdown.values],
        "monthly_returns": [round(v * 100, 3) for v in ret.values],
        "monthly_dates": [d.strftime("%Y-%m") for d in ret.index],
        "stats": {
            "ann_ret": round(ann_ret * 100, 2),
            "ann_vol": round(ann_vol * 100, 2),
            "sharpe": round(sharpe, 3),
            "max_dd": round(max_dd * 100, 2),
            "hit_rate": round(hit_rate * 100, 1),
            "skewness": round(skew, 3),
            "kurtosis": round(kurt, 3),
            "best_month": round(best_month * 100, 2),
            "worst_month": round(worst_month * 100, 2),
            "avg_pos_month": round(avg_pos * 100, 2),
            "avg_neg_month": round(avg_neg * 100, 2),
            "n_months": len(ret),
            "capm_alpha_bps": round(capm.params["const"] * 10000, 1),
            "capm_t": round(capm.tvalues["const"], 2),
            "ff6_alpha_bps": round(multi.params["const"] * 10000, 1),
            "ff6_t": round(multi.tvalues["const"], 2),
            "ff6_r2": round(multi.rsquared, 4),
            "mkt_beta": round(multi.params.get("Mkt-RF", 0), 3),
            "smb_beta": round(multi.params.get("SMB", 0), 3),
            "hml_beta": round(multi.params.get("HML", 0), 3),
            "rmw_beta": round(multi.params.get("RMW", 0), 3),
            "cma_beta": round(multi.params.get("CMA", 0), 3),
            "mom_beta": round(multi.params.get("Mom", 0), 3),
        },
        "decades": decades,
    }

# Process each strategy
output = {"strategies": {}, "individual": {}}

for key, info in strategies.items():
    print(f"Processing {info['name']}...")
    port = pd.read_csv(f"{DATA_DIR}/{file_map[key]}")

    analytics_ew_ls = compute_analytics(port, "ew_ls", factors)
    analytics_vw_ls = compute_analytics(port, "vw_ls", factors)
    analytics_ew_long = compute_analytics(port, "ew_long", factors)

    output["strategies"][key] = {
        **info,
        "ew_ls": analytics_ew_ls,
        "vw_ls": analytics_vw_ls,
        "ew_long": analytics_ew_long,
    }

# Compute S&P 500 proxy benchmark (total market return = Mkt-RF + RF)
# This is the total return of the market portfolio, matching what SPY tracks
mkt = factors[["Mkt-RF", "RF"]].copy()
mkt["sp500"] = mkt["Mkt-RF"] + mkt["RF"]  # total market return
mkt_total = mkt[["sp500"]].rename(columns={"sp500": "ew_ls"})
mkt_total["date"] = mkt_total.index
mkt_total = mkt_total.reset_index(drop=True)
mkt_analytics = compute_analytics(mkt_total, "ew_ls", factors)
output["benchmark"] = mkt_analytics

# Also compute benchmark stats for the comparison table
mkt_ret = mkt["sp500"]
bm_ann_ret = mkt_ret.mean() * 12
bm_ann_vol = mkt_ret.std() * np.sqrt(12)
bm_cumulative = (1 + mkt_ret).cumprod()
bm_dd = ((bm_cumulative / bm_cumulative.cummax()) - 1).min()
output["benchmark"]["stats"]["label"] = "S&P 500 (Market)"
print(f"  Benchmark (S&P 500 proxy): {len(mkt_ret)} months, Ann Ret={bm_ann_ret*100:.1f}%, Vol={bm_ann_vol*100:.1f}%")

# ═════════════════════════════════════════════════════════════════════════════
# Save JSON
# ═════════════════════════════════════════════════════════════════════════════

output["factors"] = {
    "dates": [d.strftime("%Y-%m") for d in factors.index],
    "Mkt_RF": [round(v, 6) for v in factors["Mkt-RF"].tolist()],
    "RF":     [round(v, 6) for v in factors["RF"].tolist()],
    "SMB":    [round(v, 6) for v in factors["SMB"].tolist()],
    "HML":    [round(v, 6) for v in factors["HML"].tolist()],
    "RMW":    [round(v, 6) for v in factors["RMW"].tolist()],
    "CMA":    [round(v, 6) for v in factors["CMA"].tolist()],
    "Mom":    [round(v, 6) for v in factors["Mom"].tolist()],
}

with open(f"{DATA_DIR}/website/data.json", "w") as f:
    json.dump(output, f)

print(f"\nSaved → website/data.json")
