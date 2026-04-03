"""
Download required datasets from WRDS for cross-category interaction signals.
Run: python3 download_wrds.py
You'll be prompted for your WRDS username and password.
"""

import wrds
import os

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

print("Connecting to WRDS (enter credentials when prompted)...")
db = wrds.Connection()

# ─────────────────────────────────────────────────────────────────────────────
# 1. CRSP Monthly Stock Returns
# ─────────────────────────────────────────────────────────────────────────────
# CRSP already downloaded (3,482,837 rows) — skipping
print("\n[1/3] CRSP monthly stock data already downloaded — skipping.")

# ─────────────────────────────────────────────────────────────────────────────
# 2. Compustat Annual Fundamentals
# ─────────────────────────────────────────────────────────────────────────────
print("\n[2/3] Downloading Compustat annual fundamentals...\n")

comp = db.raw_sql("""
    SELECT gvkey, datadate, fyear,
           at, lt, seq, ceq, csho, prcc_f,
           ni, oibdp, revt, cogs, xsga, dp,
           capx, ppegt, ppent, invt, rect, act, lct, che,
           dltt, dlc,
           dv, dvp, prstkc, sstk,
           oancf, txdi, ib, sich
    FROM comp.funda
    WHERE datadate BETWEEN '1962-01-01' AND '2024-12-31'
      AND indfmt = 'INDL'
      AND datafmt = 'STD'
      AND popsrc = 'D'
      AND consol = 'C'
""", date_cols=['datadate'])

path = os.path.join(OUTPUT_DIR, "compustat_annual.csv")
comp.to_csv(path, index=False)
print(f"   Saved {len(comp):,} rows → compustat_annual.csv")

# ─────────────────────────────────────────────────────────────────────────────
# 3. CRSP-Compustat Linking Table
# ─────────────────────────────────────────────────────────────────────────────
print("\n[3/3] Downloading CRSP-Compustat link table...\n")

ccm = db.raw_sql("""
    SELECT gvkey, lpermno AS permno, linkdt, linkenddt, linktype, linkprim
    FROM crsp.ccmxpf_lnkhist
    WHERE linktype IN ('LU', 'LC')
      AND linkprim IN ('P', 'C')
""", date_cols=['linkdt', 'linkenddt'])

path = os.path.join(OUTPUT_DIR, "ccm_link.csv")
ccm.to_csv(path, index=False)
print(f"   Saved {len(ccm):,} rows → ccm_link.csv")

db.close()
print("\n✓ All downloads complete. Files saved to:", OUTPUT_DIR)
