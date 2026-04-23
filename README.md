# Cross-Category Interaction Signals

A research project that builds long/short equity strategies from **interactions of factors across different economic categories** (e.g. low asset growth × high net payout). Each strategy is backtested with NYSE-breakpoint decile sorts, equal- and value-weighted portfolios, and CAPM / Fama-French 6-factor alpha regressions.

Live site: **https://akhilsaboo.github.io/quant-strategies/**

## Strategies

| # | Strategy | Economic story |
|---|---|---|
| 1 | Investment × Payout | Low asset growth + high net payout = disciplined capital allocation |
| 2 | Momentum × Earnings Quality | High momentum + low accruals = momentum backed by real cash flows |
| 3 | Investment × Accruals | Low asset growth + low accruals = double conservatism |
| 4 | Momentum × Investment | High momentum + low asset growth = asset-quality recognition |

## Repo layout

```
.
├── cross_category_signals.py   # Backtest engine (CRSP + Compustat → portfolio CSVs)
├── generate_website_data.py    # Portfolio CSVs → website/data.json
├── download_wrds.py            # One-shot WRDS downloader
├── alpha_analysis.py           # Earlier exploratory work on SignalDoc.csv
├── portfolio_construction.py   # Earlier meta-portfolio analysis
├── website/                    # Static site (deployed to GitHub Pages)
│   ├── index.html
│   └── data.json
├── portfolio_*.csv             # Pre-computed portfolio returns (committed)
├── cross_category_results.csv  # Pre-computed alpha summary
├── SignalDoc.csv               # Open Asset Pricing signal metadata (331 anomalies)
├── F-F_*.zip                   # Fama-French factor data (committed)
└── requirements.txt
```

## Running it

### 1. Install
```bash
pip install -r requirements.txt
```

### 2. Get the raw data (requires a WRDS account)
```bash
python3 download_wrds.py
```
This downloads the three large files that are **not** in the repo (`crsp_monthly.csv`, `compustat_annual.csv`, `ccm_link.csv`). The Fama-French factor zips are already committed.

If you don't have WRDS access, you can still inspect the pre-computed `portfolio_*.csv` files and re-run `generate_website_data.py` to rebuild the site data.

### 3. Re-run the backtest
```bash
python3 cross_category_signals.py
```
Outputs: `portfolio_*.csv`, `cross_category_results.csv`.

### 4. Rebuild the website data
```bash
python3 generate_website_data.py
```
Outputs: `website/data.json`.

### 5. Preview the site locally
```bash
cd website && python3 -m http.server 8080
# open http://localhost:8080
```

## Adding a new strategy

1. Add the signal construction in `cross_category_signals.py` (STEP 5 section).
2. Append it to `all_signals` and `signal_direction`.
3. Re-run `python3 cross_category_signals.py`.
4. Add strategy metadata in `generate_website_data.py` (the `strategies` dict).
5. Re-run `python3 generate_website_data.py`. The website picks it up automatically.

## Design notes

- **VW portfolios** use lagged (beginning-of-month) market cap with a 5%-per-stock weight cap to avoid look-ahead bias and mega-cap domination.
- **NYSE breakpoints** for decile sorts (standard in empirical asset pricing).
- **Interaction signals** are the sum of cross-sectional percentile ranks from two different economic categories.
- Every strategy is required to have an **economic story** for why the pattern should persist — past returns alone are not sufficient.

## Data sources

- **CRSP** — monthly stock returns and market cap (via WRDS)
- **Compustat** — annual fundamentals (via WRDS)
- **CCM link table** — CRSP ↔ Compustat permno/gvkey mapping (via WRDS)
- **Fama-French 5 + Momentum** — factor returns from [Ken French's data library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) (committed in repo)
- **Open Asset Pricing** — `SignalDoc.csv` from [openassetpricing.com](https://www.openassetpricing.com/)

## Disclaimer

This is research code. Backtested results are not a guarantee of future returns. Not investment advice.
