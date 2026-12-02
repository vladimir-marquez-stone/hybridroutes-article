"""
trade_model_pipeline.py
========================
Consolidated analysis pipeline for "Competition and Dependence: Mexico,
China, and New Export Routes to the United States" (Marquez Stone &
Sandoval). Supersedes trade_model_final.py / ext2025.py / event25.py /
formal_interaction.py by folding all four into one script, organized to
match the paper's section numbering, and adds one check that was missing
from all four: a robustness test of the capacity-split threshold itself.

Two-equation DiD (baseline, 2016-2024):
  Eq 1: log(1+MEX_US)  = a_s + a_t + b * TreatShare_s * Post_t + e  [nearshoring]
  Eq 2: log(1+CHN_MEX) = a_s + a_t + g * TreatShare_s * Post_t + e  [deflection]

FE:  HS6 product (a_s) + year-month (a_t), two-way within estimator via
     iterative Gauss-Seidel demeaning.
SE:  cluster-robust (HC1), clustered at HS2 section level.

Sections:
  1.  Load data (auto-detects old "shifted" 2016-2024 bulk-export layout
      vs. the standard UN Comtrade Plus layout used for 2025+ mirror files)
  2.  Build master panel, 2016-2024 (+ 2025 if present, for Section 9)
  3.  Treatment variables: continuous TreatShare_s, alt. realized
      delta_share, binary OnList301_hard
  4.  Capacity split (median pre-tariff MEX->US) + NEW: robustness of the
      split itself to tercile/quartile cutoffs (flagged as an open item
      in the paper's Methods section -- "we have not re-estimated the
      split at alternative cutoffs")
  5.  Two-way FE demeaning + main regressions (Table: main)
  6.  Heterogeneity by capacity, median split (Table: heterogeneity)
  7.  Formal interaction test, TreatShare x Post x HighCap (Table: interaction)
  8.  Robustness checks: drop December, alt. treatment, drop HS87,
      binary Section 301 treatment (Table: robustness)
  9.  Event study / pre-trends, both outcomes (Table: event_study)
  10. 2025 extension: Post2025 dummy estimated jointly with Post2018,
      continuous and binary treatment, year-by-year event study on
      CHN->MEX (only runs if 2025 data files are present)
  11. Save all outputs to --output (default: tables/)

Data file naming convention (set --data; default "data"):
  mex_usa_exports_{2016..2025}.csv   -- Mexico  -> US
  chn_mex_exports_{2016..2025}.csv   -- China   -> Mexico
  chn_usa_exports_{2016..2025}.csv   -- China   -> US
  section301_hs6_indicator.csv       -- HS6, OnList301_hard (0/1)

2025 files are expected in UN Comtrade's standard "Plus" layout (partner-
country mirror statistics, since China had not directly reported 2025
monthly data at the time of writing); 2016-2024 files are expected in the
older shifted bulk-export layout. load_comtrade_any() auto-detects which
layout a given file uses, so both can live in the same --data folder.
"""

import argparse
import os

import numpy as np
import pandas as pd

# ── CONFIGURATION ────────────────────────────────────────────────────────────

_parser = argparse.ArgumentParser(description="Full pipeline: build panel, run all regressions.")
_parser.add_argument("--data",   default="data",   help="input data folder")
_parser.add_argument("--output", default="tables", help="output folder for CSVs")
_parser.add_argument("--no-2025", action="store_true",
                      help="skip the 2025 extension (Section 10) even if 2025 files are present")
_args = _parser.parse_args()

DATA_DIR    = _args.data
OUT_DIR     = _args.output
RUN_2025    = not _args.no_2025

POST_DATE   = pd.Timestamp('2018-07-01')   # Section 301 List 1
POST25_DATE = pd.Timestamp('2025-01-01')   # separate post-indicator for the extension
PRE_START   = pd.Timestamp('2016-01-01')
PRE_END     = pd.Timestamp('2017-12-31')
DEMEAN_ITER = 15                           # Gauss-Seidel iterations for two-way FE convergence

MANUF_HS2 = {
    '28','29','30','32','33','34','38','39','40',
    '54','55','56','57','58','59','60','61','62','63','64',
    '72','73','74','75','76','78','79','80',
    '84','85','86','87','88','89','90','91','92','93','94','95','96'
}


# ── HELPERS ──────────────────────────────────────────────────────────────────

def load_comtrade_any(path):
    """
    Load a UN Comtrade CSV, auto-detecting which of two column layouts it
    uses, and return clean HS6 manufacturing rows.

    Old "shifted" bulk-export layout (2016-2024 files downloaded in bulk):
      isOriginalClassification -> hs_code   (dtype: string)
      cmdDesc                  -> HS aggregation level (2, 4, or 6)
      cifvalue                 -> trade value (USD)
      refMonth                 -> year-month integer (YYYYMM)

    Standard UN Comtrade "Plus" layout (used for 2025+ mirror-statistics
    downloads, since China had not yet reported its own 2025 data):
      cmdCode      -> hs_code
      aggrLevel    -> HS aggregation level
      primaryValue -> trade value (CIF for a USA-as-reporter import flow,
                      FOB for a Mexico-as-reporter import flow)
      period       -> year-month integer (YYYYMM)
      isOriginalClassification is boolean in this layout, which is what
      we use to tell the two apart.
    """
    df = pd.read_csv(path, encoding='latin1', low_memory=False)
    is_shifted = df['isOriginalClassification'].dtype != bool

    if is_shifted:
        out = pd.DataFrame({
            'hs_code':    df['isOriginalClassification'].astype(str).str.strip().str.zfill(6),
            'hs_level':   df['cmdDesc'].astype(int),
            'value':      df['cifvalue'],
            'year_month': df['refMonth'].astype(str).str.zfill(6),
        })
    else:
        out = pd.DataFrame({
            'hs_code':    df['cmdCode'].astype(str).str.strip().str.zfill(6),
            'hs_level':   df['aggrLevel'].astype(int),
            'value':      df['primaryValue'],
            'year_month': df['period'].astype(str).str.zfill(6),
        })

    out['hs2'] = out['hs_code'].str[:2].str.zfill(2)
    out = out[(out['hs_level'] == 6) & (out['hs2'].isin(MANUF_HS2))].copy()
    out['date'] = pd.to_datetime(out['year_month'], format='%Y%m')
    return out[['hs_code', 'hs2', 'date', 'value']]


def agg_to_hs6_month(df, value_col):
    """Aggregate raw rows to HS6 x month totals."""
    return (df.groupby(['hs_code', 'hs2', 'date'])['value']
              .sum().reset_index()
              .rename(columns={'value': value_col}))


def demean_2way(df, col, unit='hs_code', time='ym_fe', n_iter=DEMEAN_ITER):
    """Iterative two-way within demeaning (Gauss-Seidel); absorbs unit + time FE."""
    s = df[col].astype(float).copy()
    for _ in range(n_iter):
        s -= s.groupby(df[unit]).transform('mean')
        s -= s.groupby(df[time]).transform('mean')
    return s


def cluster_ols(y, X, clusters):
    """
    OLS with cluster-robust (HC1 small-sample-corrected) standard errors.
    X must be 2-D (n x k); pass a single column reshaped to (n, 1) for a
    single-regressor model. Returns a list of per-regressor result dicts.
    """
    X = np.atleast_2d(X)
    if X.shape[0] == len(y) and X.ndim == 2 and X.shape[1] != 1 and X.shape[0] == 1:
        X = X.T  # guard against accidental (1, n) input
    mask = ~(np.isnan(y) | np.isnan(X).any(axis=1))
    y, X, cl = y[mask], X[mask], clusters[mask]
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta
    G_list = np.unique(cl)
    G, n, k = len(G_list), len(y), X.shape[1]
    meat = np.zeros((k, k))
    for g in G_list:
        Xg, rg = X[cl == g], resid[cl == g]
        score = Xg.T @ rg
        meat += np.outer(score, score)
    scale = (G / (G - 1)) * ((n - 1) / (n - k - 1))
    V = scale * XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.diag(V))
    t = beta / se
    out = []
    for i in range(k):
        stars = '***' if abs(t[i]) > 2.58 else '**' if abs(t[i]) > 1.96 else '*' if abs(t[i]) > 1.64 else ''
        out.append({'coef': round(float(beta[i]), 5), 'se': round(float(se[i]), 5),
                    't': round(float(t[i]), 3), 'n': int(n), 'G': int(G), 'sig': stars})
    return out


def cluster_ols_1(y, x, clusters):
    """Convenience wrapper: single-regressor cluster_ols returning one dict."""
    return cluster_ols(y, x.reshape(-1, 1), clusters)[0]


def pr(label, r):
    print(f"  {label}: b={r['coef']:>9.5f}  SE={r['se']:.5f}  t={r['t']:>6.3f} {r['sig']}  "
          f"(n={r['n']:,}, G={r['G']})")


INCOMPLETE_MONTH_THRESHOLD = 0.70  # flag a year-month whose row count is below this
                                    # fraction of that file's own median month
EXCLUDED_YM = set()  # populated by drop_incomplete_months; consumed by build_panel so
                      # the whole calendar month (not just the contaminated flow) is
                      # dropped from the panel's date spine rather than zero-filled

def drop_incomplete_months(df, label):
    """
    Drop rows belonging to a trailing partial-reporting month within a single
    Comtrade bulk file. Mexico's own export declarations (mex_usa_exports_*)
    are submitted to Comtrade with a lag, so whichever month was most recent
    at the time a given year's file was pulled is systematically under-
    populated (as low as ~5-28% of a normal month's row count) rather than
    genuinely low-trade -- left unfiltered, build_panel's fillna(0) turns
    this into spurious near-zero exports for most HS6 codes in that month.
    Detected empirically across 2016-2024: 201612, 201712, 201912, 202012,
    202211, 202311, 202411 (China-reported mirror-statistics flows, chn_usa_
    exports and chn_mex_exports, show no such pattern in any year).
    """
    ym = df['date'].dt.strftime('%Y%m')
    counts = ym.groupby(ym).size()
    if len(counts) < 2:
        return df
    med = counts.median()
    bad = counts[counts < INCOMPLETE_MONTH_THRESHOLD * med].index.tolist()
    if bad:
        print(f"    {label}: dropping incomplete month(s) {bad} "
              f"(row count {[int(counts[b]) for b in bad]} vs. median {med:.0f})")
        df = df[~ym.isin(bad)]
        EXCLUDED_YM.update(int(b) for b in bad)
    return df


def load_flows(data_dir, years):
    """Load and aggregate all three bilateral flows for the given year range."""
    mex_dfs, cm_dfs, cu_dfs = [], [], []
    for year in years:
        for dfs, prefix in [(mex_dfs, 'mex_usa_exports'),
                            (cm_dfs,  'chn_mex_exports'),
                            (cu_dfs,  'chn_usa_exports')]:
            path = f"{data_dir}/{prefix}_{year}.csv"
            if os.path.exists(path):
                raw = load_comtrade_any(path)
                raw = drop_incomplete_months(raw, f"{prefix}_{year}")
                dfs.append(raw)
            else:
                print(f"  WARNING: not found -- {path}")
    mex_agg     = agg_to_hs6_month(pd.concat(mex_dfs, ignore_index=True), 'fob_mex_us')
    chn_mex_agg = agg_to_hs6_month(pd.concat(cm_dfs,  ignore_index=True), 'fob_chn_mex')
    chn_us_agg  = agg_to_hs6_month(pd.concat(cu_dfs,  ignore_index=True), 'fob_chn_us')
    return mex_agg, chn_mex_agg, chn_us_agg


def build_panel(mex_agg, chn_mex_agg, chn_us_agg, date_start, date_end):
    """Build a balanced HS6 x month spine over codes common to all three flows."""
    common_codes = (set(mex_agg['hs_code'].unique()) &
                    set(chn_mex_agg['hs_code'].unique()) &
                    set(chn_us_agg['hs_code'].unique()))
    all_dates = pd.date_range(date_start, date_end, freq='MS')
    if EXCLUDED_YM:
        all_dates = all_dates[~all_dates.strftime('%Y%m').astype(int).isin(EXCLUDED_YM)]
    spine = pd.MultiIndex.from_product(
        [sorted(common_codes), all_dates], names=['hs_code', 'date']
    ).to_frame(index=False)
    spine['hs2'] = spine['hs_code'].str[:2]

    panel = (spine
        .merge(mex_agg[['hs_code','date','fob_mex_us']],     on=['hs_code','date'], how='left')
        .merge(chn_mex_agg[['hs_code','date','fob_chn_mex']], on=['hs_code','date'], how='left')
        .merge(chn_us_agg[['hs_code','date','fob_chn_us']],   on=['hs_code','date'], how='left'))

    for col in ['fob_mex_us', 'fob_chn_mex', 'fob_chn_us']:
        panel[col] = panel[col].fillna(0)

    panel['log_mex_us']  = np.log1p(panel['fob_mex_us'])
    panel['log_chn_mex'] = np.log1p(panel['fob_chn_mex'])
    panel['ym_fe']       = panel['date'].dt.strftime('%Y%m').astype(int)
    return panel, len(common_codes)


os.makedirs(OUT_DIR, exist_ok=True)


# ── 1-2. LOAD DATA & BUILD BASELINE PANEL (2016-2024) ───────────────────────

print("=" * 70)
print("SECTION 1-2: LOAD DATA, BUILD BASELINE PANEL (2016-2024)")
print("=" * 70)

mex_agg, chn_mex_agg, chn_us_agg = load_flows(DATA_DIR, range(2016, 2025))
for label, df in [('MEX->US', mex_agg), ('CHN->MEX', chn_mex_agg), ('CHN->US', chn_us_agg)]:
    print(f"{label}: {len(df):,} obs | {df['hs_code'].nunique()} HS6 | "
          f"{df['date'].min():%Y-%m} to {df['date'].max():%Y-%m}")

panel, n_common = build_panel(mex_agg, chn_mex_agg, chn_us_agg, '2016-01-01', '2024-11-01')
print(f"\nHS6 codes in all three flows: {n_common:,}")
print(f"Master panel: {len(panel):,} rows | {panel['hs_code'].nunique():,} HS6 | "
      f"{panel['date'].nunique()} months")
print(f"Zero MEX->US:  {(panel['fob_mex_us']==0).mean():.1%}")
print(f"Zero CHN->MEX: {(panel['fob_chn_mex']==0).mean():.1%}")


# ── 3. TREATMENT VARIABLES ───────────────────────────────────────────────────

print("\n" + "=" * 70)
print("SECTION 3: TREATMENT VARIABLES")
print("=" * 70)

pre_panel = panel[(panel['date'] >= PRE_START) & (panel['date'] <= PRE_END)]
pre_avg = pre_panel.groupby('hs_code').agg(
    chn_us_pre  = ('fob_chn_us',  'mean'),
    mex_us_pre  = ('fob_mex_us',  'mean'),
    chn_mex_pre = ('fob_chn_mex', 'mean'),
).reset_index()
pre_avg['total_proxy'] = pre_avg['chn_us_pre'] + pre_avg['mex_us_pre']
pre_avg['treat_share'] = np.where(
    pre_avg['total_proxy'] > 0,
    (pre_avg['chn_us_pre'] / pre_avg['total_proxy']).clip(0, 1), np.nan)
print("TreatShare (pre-tariff China share of US imports):")
print(pre_avg['treat_share'].describe().round(3))

# Alternative treatment: realized delta_share 2017 -> 2019
y2017 = (panel[panel['date'].dt.year == 2017].groupby('hs_code')
         .agg(chn_17=('fob_chn_us','mean'), mex_17=('fob_mex_us','mean')).reset_index())
y2019 = (panel[panel['date'].dt.year == 2019].groupby('hs_code')
         .agg(chn_19=('fob_chn_us','mean'), mex_19=('fob_mex_us','mean')).reset_index())
alt = y2017.merge(y2019, on='hs_code', how='inner')
alt['share_17'] = np.where(alt['chn_17']+alt['mex_17'] > 0, alt['chn_17']/(alt['chn_17']+alt['mex_17']), np.nan)
alt['share_19'] = np.where(alt['chn_19']+alt['mex_19'] > 0, alt['chn_19']/(alt['chn_19']+alt['mex_19']), np.nan)
alt['delta_share'] = alt['share_17'] - alt['share_19']  # positive = China lost share

panel = panel.merge(pre_avg[['hs_code','treat_share','chn_us_pre','mex_us_pre','chn_mex_pre']],
                     on='hs_code', how='left')
panel = panel.merge(alt[['hs_code','delta_share']], on='hs_code', how='left')
panel['post']             = (panel['date'] >= POST_DATE).astype(int)
panel['treat_x_post']     = panel['treat_share']  * panel['post']
panel['alt_treat_x_post'] = panel['delta_share']  * panel['post']

# Binary treatment: Section 301 list membership (genuine untreated control group)
sec301_path = f"{DATA_DIR}/section301_hs6_indicator.csv"
if os.path.exists(sec301_path):
    sec301 = pd.read_csv(sec301_path, dtype={'hs6': str})
    sec301['hs_code'] = sec301['hs6'].str.zfill(6)
    panel = panel.merge(sec301[['hs_code', 'OnList301_hard']], on='hs_code', how='left')
    panel['on_list301']     = panel['OnList301_hard'].fillna(0).astype(int)
    panel['list301_x_post'] = panel['on_list301'] * panel['post']
    panel = panel.drop(columns=['OnList301_hard'])
    n_treated = panel.loc[panel['on_list301'] == 1, 'hs_code'].nunique()
    n_control = panel.loc[panel['on_list301'] == 0, 'hs_code'].nunique()
    print(f"\nSection 301 binary treatment: {n_treated} treated / {n_control} control HS6 codes")
else:
    print(f"\nWARNING: {sec301_path} not found -- skipping binary Section 301 treatment.")
    panel['on_list301']     = np.nan
    panel['list301_x_post'] = np.nan

panel = panel.dropna(subset=['treat_share']).copy()
print(f"\nClean panel: {len(panel):,} rows | {panel['hs_code'].nunique():,} HS6 codes")


# ── 4. CAPACITY SPLIT + THRESHOLD ROBUSTNESS (NEW) ──────────────────────────

print("\n" + "=" * 70)
print("SECTION 4: CAPACITY SPLIT (median) + THRESHOLD ROBUSTNESS")
print("=" * 70)

# HighCap_s is computed ENTIRELY from pre-tariff (2016-2017) MEX->US export
# levels -- the same window used for TreatShare_s -- so it is a fixed, time-
# invariant, predetermined sector characteristic that cannot be an artifact
# of the post-treatment outcomes the split is used to explain.
pos_pre = panel.loc[panel['mex_us_pre'] > 0, ['hs_code', 'mex_us_pre']].drop_duplicates()
med_cap = pos_pre['mex_us_pre'].median()
panel['high_cap'] = (panel['mex_us_pre'] >= med_cap).astype(int)
print(f"Median split at ${med_cap/1e6:.2f}M/month (pre-tariff MEX->US, 2016-2017 only)")
print(f"  High capacity: {panel[panel['high_cap']==1]['hs_code'].nunique()} HS6 codes")
print(f"  Low  capacity: {panel[panel['high_cap']==0]['hs_code'].nunique()} HS6 codes")

# NEW: is the capacity-split result sensitive to the median cutoff itself?
# We re-run the interaction test (Section 7) at the tercile and quartile
# cutoffs of the same predetermined pre-tariff MEX->US distribution, so the
# "open robustness check" flagged in the paper's Methods section is closed.
cap_cutoffs = {
    'median (50th pct.)': pos_pre['mex_us_pre'].quantile(0.50),
    'tercile (33rd pct.)': pos_pre['mex_us_pre'].quantile(1/3),
    'tercile (67th pct.)': pos_pre['mex_us_pre'].quantile(2/3),
    'quartile (25th pct.)': pos_pre['mex_us_pre'].quantile(0.25),
    'quartile (75th pct.)': pos_pre['mex_us_pre'].quantile(0.75),
}
print("\nAlternative capacity-split cutpoints on the same pre-tariff distribution:")
for label, val in cap_cutoffs.items():
    print(f"  {label}: ${val/1e6:.2f}M/month")


# ── 5. TWO-WAY FE DEMEANING + MAIN REGRESSIONS ──────────────────────────────

print("\n" + "=" * 70)
print("SECTION 5: MAIN RESULTS (two-way FE OLS, SE clustered at HS2)")
print("=" * 70)

panel['y1_dm']  = demean_2way(panel, 'log_mex_us')
panel['y2_dm']  = demean_2way(panel, 'log_chn_mex')
panel['txp_dm'] = demean_2way(panel, 'treat_x_post')

cl = panel['hs2'].values
r1 = cluster_ols_1(panel['y1_dm'].values, panel['txp_dm'].values, cl)
r2 = cluster_ols_1(panel['y2_dm'].values, panel['txp_dm'].values, cl)
print("Eq 1 -- MEX->US (nearshoring test):"); pr("TreatShare x Post", r1)
print("Eq 2 -- CHN->MEX (deflection test):"); pr("TreatShare x Post", r2)


# ── 6. HETEROGENEITY BY CAPACITY (median split) ─────────────────────────────

print("\n" + "=" * 70)
print("SECTION 6: HETEROGENEITY BY PRODUCTIVE CAPACITY (median split)")
print("=" * 70)

het_results = {}
for label, val in [('High capacity', 1), ('Low capacity', 0)]:
    sub = panel[panel['high_cap'] == val].copy()
    sub['y1_s']  = demean_2way(sub, 'log_mex_us')
    sub['y2_s']  = demean_2way(sub, 'log_chn_mex')
    sub['txp_s'] = demean_2way(sub, 'treat_x_post')
    rm = cluster_ols_1(sub['y1_s'].values, sub['txp_s'].values, sub['hs2'].values)
    rc = cluster_ols_1(sub['y2_s'].values, sub['txp_s'].values, sub['hs2'].values)
    het_results[label] = {'mex_us': rm, 'chn_mex': rc}
    print(f"\n{label} ({sub['hs_code'].nunique()} HS6, n={len(sub):,}):")
    pr("MEX->US ", rm); pr("CHN->MEX", rc)


# ── 7. FORMAL INTERACTION TEST (+ threshold robustness) ─────────────────────

print("\n" + "=" * 70)
print("SECTION 7: FORMAL INTERACTION TEST, TreatShare x Post x HighCap")
print("=" * 70)
print("b1 = low-capacity slope (reference); b2 = how much the high-capacity")
print("slope differs from the low-capacity slope\n")

interaction_rows = []
for cutoff_label, cutoff_val in cap_cutoffs.items():
    p = panel.copy()
    p['hc_alt']        = (p['mex_us_pre'] >= cutoff_val).astype(int)
    p['txp_x_hc_alt']  = p['treat_x_post'] * p['hc_alt']
    p['y1_i']  = demean_2way(p, 'log_mex_us')
    p['y2_i']  = demean_2way(p, 'log_chn_mex')
    p['txp_i'] = demean_2way(p, 'treat_x_post')
    p['txph_i'] = demean_2way(p, 'txp_x_hc_alt')
    X = p[['txp_i', 'txph_i']].values
    n_hi = p.loc[p['hc_alt']==1, 'hs_code'].nunique()
    n_lo = p.loc[p['hc_alt']==0, 'hs_code'].nunique()

    r1i = cluster_ols(p['y1_i'].values, X, p['hs2'].values)
    r2i = cluster_ols(p['y2_i'].values, X, p['hs2'].values)

    print(f"\nCutoff = {cutoff_label} (${cutoff_val/1e6:.2f}M/month, {n_hi} high / {n_lo} low HS6):")
    print(f"  MEX->US : low-cap b={r1i[0]['coef']:.4f} {r1i[0]['sig']}  "
          f"xHighCap b={r1i[1]['coef']:.4f} {r1i[1]['sig']}  "
          f"implied high-cap={r1i[0]['coef']+r1i[1]['coef']:.4f}")
    print(f"  CHN->MEX: low-cap b={r2i[0]['coef']:.4f} {r2i[0]['sig']}  "
          f"xHighCap b={r2i[1]['coef']:.4f} {r2i[1]['sig']}  "
          f"implied high-cap={r2i[0]['coef']+r2i[1]['coef']:.4f}")

    for outcome, r in [('MEX_US', r1i), ('CHN_MEX', r2i)]:
        interaction_rows.append({
            'cutoff': cutoff_label, 'cutoff_usd_per_month': round(cutoff_val, 2),
            'n_high_cap_hs6': n_hi, 'n_low_cap_hs6': n_lo, 'outcome': outcome,
            'low_cap_slope': r[0]['coef'], 'low_cap_se': r[0]['se'], 'low_cap_t': r[0]['t'], 'low_cap_sig': r[0]['sig'],
            'high_cap_diff': r[1]['coef'], 'high_cap_diff_se': r[1]['se'], 'high_cap_diff_t': r[1]['t'], 'high_cap_diff_sig': r[1]['sig'],
            'implied_high_cap_slope': round(r[0]['coef'] + r[1]['coef'], 5),
            'n': r[0]['n'], 'G': r[0]['G'],
        })

interaction_df = pd.DataFrame(interaction_rows)
print(f"\n{'='*70}\nThreshold-robustness summary (does the capacity-split finding survive")
print("cutoffs other than the sample median?):")
print(interaction_df[['cutoff','outcome','low_cap_slope','high_cap_diff','high_cap_diff_sig']]
      .to_string(index=False))


# ── 8. ROBUSTNESS CHECKS ─────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("SECTION 8: ROBUSTNESS CHECKS")
print("=" * 70)

rob_results = []

# (1) Drop December months
panel_nd = panel[panel['date'].dt.month != 12].copy()
panel_nd['y1_nd']  = demean_2way(panel_nd, 'log_mex_us')
panel_nd['y2_nd']  = demean_2way(panel_nd, 'log_chn_mex')
panel_nd['txp_nd'] = demean_2way(panel_nd, 'treat_x_post')
r_nd1 = cluster_ols_1(panel_nd['y1_nd'].values, panel_nd['txp_nd'].values, panel_nd['hs2'].values)
r_nd2 = cluster_ols_1(panel_nd['y2_nd'].values, panel_nd['txp_nd'].values, panel_nd['hs2'].values)
print(f"\n(1) Drop December (n={len(panel_nd):,}):"); pr("MEX->US ", r_nd1); pr("CHN->MEX", r_nd2)
rob_results += [{'spec':'(1)_Baseline_NoDec', 'eq':'MEX_US', **r_nd1},
                {'spec':'(1)_Baseline_NoDec', 'eq':'CHN_MEX', **r_nd2}]

# (2) Alternative treatment: realized delta_share 2017->2019
panel_alt = panel.dropna(subset=['delta_share']).copy()
panel_alt['y1_a']  = demean_2way(panel_alt, 'log_mex_us')
panel_alt['y2_a']  = demean_2way(panel_alt, 'log_chn_mex')
panel_alt['atp_a'] = demean_2way(panel_alt, 'alt_treat_x_post')
r_alt1 = cluster_ols_1(panel_alt['y1_a'].values, panel_alt['atp_a'].values, panel_alt['hs2'].values)
r_alt2 = cluster_ols_1(panel_alt['y2_a'].values, panel_alt['atp_a'].values, panel_alt['hs2'].values)
print(f"\n(2) Alt. treatment -- realized delta_share 2017->2019 (n={len(panel_alt):,}):")
pr("MEX->US ", r_alt1); pr("CHN->MEX", r_alt2)
rob_results += [{'spec':'(2)_AltTreat_DeltaShare', 'eq':'MEX_US', **r_alt1},
                {'spec':'(2)_AltTreat_DeltaShare', 'eq':'CHN_MEX', **r_alt2}]

# (3) Drop HS87 automotive
panel_no87 = panel[panel['hs2'].astype(int) != 87].copy()
panel_no87['y1_87']  = demean_2way(panel_no87, 'log_mex_us')
panel_no87['y2_87']  = demean_2way(panel_no87, 'log_chn_mex')
panel_no87['txp_87'] = demean_2way(panel_no87, 'treat_x_post')
r_871 = cluster_ols_1(panel_no87['y1_87'].values, panel_no87['txp_87'].values, panel_no87['hs2'].values)
r_872 = cluster_ols_1(panel_no87['y2_87'].values, panel_no87['txp_87'].values, panel_no87['hs2'].values)
print(f"\n(3) Drop HS87 automotive (n={len(panel_no87):,}):"); pr("MEX->US ", r_871); pr("CHN->MEX", r_872)
rob_results += [{'spec':'(3)_Drop_HS87', 'eq':'MEX_US', **r_871},
                {'spec':'(3)_Drop_HS87', 'eq':'CHN_MEX', **r_872}]

# (4) Binary Section 301 treatment (genuine untreated control group)
if panel['on_list301'].notna().any():
    panel_301 = panel.dropna(subset=['on_list301']).copy()
    panel_301['y1_301']  = demean_2way(panel_301, 'log_mex_us')
    panel_301['y2_301']  = demean_2way(panel_301, 'log_chn_mex')
    panel_301['lxp_301'] = demean_2way(panel_301, 'list301_x_post')
    r_3011 = cluster_ols_1(panel_301['y1_301'].values, panel_301['lxp_301'].values, panel_301['hs2'].values)
    r_3012 = cluster_ols_1(panel_301['y2_301'].values, panel_301['lxp_301'].values, panel_301['hs2'].values)
    print(f"\n(4) Binary Section 301 treatment (n={len(panel_301):,}):")
    pr("MEX->US ", r_3011); pr("CHN->MEX", r_3012)
    rob_results += [{'spec':'(4)_Binary_Section301', 'eq':'MEX_US', **r_3011},
                    {'spec':'(4)_Binary_Section301', 'eq':'CHN_MEX', **r_3012}]

    # Common-support restriction: HS2 sections with at least one control code
    sections_with_control = (panel_301[panel_301['on_list301']==0]
                              .groupby('hs2')['hs_code'].nunique())
    cs_sections = sections_with_control[sections_with_control > 0].index
    panel_cs = panel_301[panel_301['hs2'].isin(cs_sections)].copy()
    panel_cs['y2_cs']  = demean_2way(panel_cs, 'log_chn_mex')
    panel_cs['lxp_cs'] = demean_2way(panel_cs, 'list301_x_post')
    r_cs2 = cluster_ols_1(panel_cs['y2_cs'].values, panel_cs['lxp_cs'].values, panel_cs['hs2'].values)
    print(f"\n(4b) Binary 301, common-support restricted ({len(cs_sections)} HS2 sections, n={len(panel_cs):,}):")
    pr("CHN->MEX", r_cs2)
    rob_results.append({'spec':'(4b)_Binary_Section301_CommonSupport', 'eq':'CHN_MEX', **r_cs2})
else:
    print("\n(4) Binary Section 301 treatment: SKIPPED (indicator file not found)")


# ── 9. EVENT STUDY (PRE-TRENDS) ──────────────────────────────────────────────

print("\n" + "=" * 70)
print("SECTION 9: EVENT STUDY -- pre-trends (December excluded, both outcomes)")
print("=" * 70)

ref_date = pd.Timestamp('2018-07-01')
panel_es = panel[panel['date'].dt.month != 12].copy()
panel_es['y1_es'] = demean_2way(panel_es, 'log_mex_us')
panel_es['y2_es'] = demean_2way(panel_es, 'log_chn_mex')
panel_es['rel_month'] = ((panel_es['date'].dt.year - ref_date.year) * 12 +
                          (panel_es['date'].dt.month - ref_date.month))

es_res = []
for outcome, col in [('MEX_US', 'y1_es'), ('CHN_MEX', 'y2_es')]:
    for rm in sorted(panel_es['rel_month'].unique()):
        if not (-24 <= rm <= 30):
            continue
        sub = panel_es[panel_es['rel_month'] == rm]
        y, x = sub[col].values, sub['treat_share'].values
        valid = ~(np.isnan(y) | np.isnan(x))
        y, x = y[valid], x[valid]
        if len(y) < 50 or x.std() < 1e-8:
            continue
        x_c = x - x.mean()
        b = np.dot(x_c, y) / np.dot(x_c, x_c)
        se = (np.sqrt(np.sum((y - b*x_c)**2) / (len(y)-2)) / (x_c.std() * np.sqrt(len(y))))
        es_res.append({'outcome': outcome, 'rel_month': int(rm), 'coef': round(b, 4), 'se': round(se, 4)})

es_df = pd.DataFrame(es_res)
for outcome in ['MEX_US', 'CHN_MEX']:
    mask = es_df['outcome'] == outcome
    pre_mean = es_df[mask & (es_df['rel_month'] < 0)]['coef'].mean()
    es_df.loc[mask, 'coef_norm'] = (es_df.loc[mask, 'coef'] - pre_mean).round(4)
    es_df.loc[mask, 'ci_lo'] = (es_df.loc[mask, 'coef_norm'] - 1.96*es_df.loc[mask, 'se']).round(4)
    es_df.loc[mask, 'ci_hi'] = (es_df.loc[mask, 'coef_norm'] + 1.96*es_df.loc[mask, 'se']).round(4)
    sub = es_df[mask]
    pre, post = sub[sub['rel_month']<0]['coef_norm'].dropna(), sub[sub['rel_month']>=0]['coef_norm'].dropna()
    flag = 'flat (pre-trends OK)' if pre.std() < 0.8 else 'noisy -- check'
    print(f"\n{outcome}: pre mean={pre.mean():.4f} std={pre.std():.4f} {flag} | "
          f"post mean={post.mean():.4f} std={post.std():.4f}")


# ── 10. 2025 EXTENSION ───────────────────────────────────────────────────────

ext_rows, ey_rows = [], []
has_2025 = all(os.path.exists(f"{DATA_DIR}/{p}_2025.csv")
               for p in ('mex_usa_exports', 'chn_mex_exports', 'chn_usa_exports'))

if RUN_2025 and has_2025:
    print("\n" + "=" * 70)
    print("SECTION 10: 2025 EXTENSION (mirror-sourced 2025 data)")
    print("=" * 70)

    mex25, cm25, cu25 = load_flows(DATA_DIR, range(2016, 2026))
    panel25, n_common25 = build_panel(mex25, cm25, cu25, '2016-01-01', '2025-12-01')
    print(f"Panel: {len(panel25):,} rows | {panel25['hs_code'].nunique():,} HS6 | "
          f"{panel25['date'].min():%Y-%m} to {panel25['date'].max():%Y-%m}")

    pre25 = panel25[(panel25['date']>=PRE_START)&(panel25['date']<=PRE_END)]
    pre_avg25 = pre25.groupby('hs_code').agg(
        chn_us_pre=('fob_chn_us','mean'), mex_us_pre=('fob_mex_us','mean')).reset_index()
    pre_avg25['total_proxy'] = pre_avg25['chn_us_pre'] + pre_avg25['mex_us_pre']
    pre_avg25['treat_share'] = np.where(pre_avg25['total_proxy']>0,
        (pre_avg25['chn_us_pre']/pre_avg25['total_proxy']).clip(0,1), np.nan)
    panel25 = panel25.merge(pre_avg25[['hs_code','treat_share','mex_us_pre']], on='hs_code', how='left')
    panel25['post']   = (panel25['date'] >= POST_DATE).astype(int)
    panel25['post25'] = (panel25['date'] >= POST25_DATE).astype(int)
    panel25['treat_x_post']   = panel25['treat_share'] * panel25['post']
    panel25['treat_x_post25'] = panel25['treat_share'] * panel25['post25']

    if os.path.exists(sec301_path):
        panel25 = panel25.merge(sec301[['hs_code','OnList301_hard']], on='hs_code', how='left')
        panel25['on_list301'] = panel25['OnList301_hard'].fillna(0).astype(int)
        panel25['list301_x_post']   = panel25['on_list301'] * panel25['post']
        panel25['list301_x_post25'] = panel25['on_list301'] * panel25['post25']

    panel25 = panel25.dropna(subset=['treat_share']).copy()
    print(f"Clean panel: {len(panel25):,} rows | {panel25['hs_code'].nunique():,} HS6 codes")

    panel25['y1_dm']    = demean_2way(panel25, 'log_mex_us')
    panel25['y2_dm']    = demean_2way(panel25, 'log_chn_mex')
    panel25['txp_dm']   = demean_2way(panel25, 'treat_x_post')
    panel25['txp25_dm'] = demean_2way(panel25, 'treat_x_post25')
    cl25 = panel25['hs2'].values

    print("\nContinuous treatment, Post2018 and separate Post2025 term:")
    X25 = panel25[['txp_dm', 'txp25_dm']].values
    r1_sep = cluster_ols(panel25['y1_dm'].values, X25, cl25)
    r2_sep = cluster_ols(panel25['y2_dm'].values, X25, cl25)
    pr("MEX->US  (Post2018)", r1_sep[0]); pr("MEX->US  (Post2025)", r1_sep[1])
    pr("CHN->MEX (Post2018)", r2_sep[0]); pr("CHN->MEX (Post2025)", r2_sep[1])
    ext_rows += [
        {'spec':'2016-2025_sep_post2018', 'treat':'continuous', 'eq':'MEX_US',  **r1_sep[0]},
        {'spec':'2016-2025_sep_post2025', 'treat':'continuous', 'eq':'MEX_US',  **r1_sep[1]},
        {'spec':'2016-2025_sep_post2018', 'treat':'continuous', 'eq':'CHN_MEX', **r2_sep[0]},
        {'spec':'2016-2025_sep_post2025', 'treat':'continuous', 'eq':'CHN_MEX', **r2_sep[1]},
    ]

    if 'on_list301' in panel25.columns and panel25['on_list301'].notna().any():
        panel25['lxp_dm']   = demean_2way(panel25, 'list301_x_post')
        panel25['lxp25_dm'] = demean_2way(panel25, 'list301_x_post25')
        Xb25 = panel25[['lxp_dm', 'lxp25_dm']].values
        rb1 = cluster_ols(panel25['y1_dm'].values, Xb25, cl25)
        rb2 = cluster_ols(panel25['y2_dm'].values, Xb25, cl25)
        print("\nBinary Section 301 treatment, Post2018 and separate Post2025 term:")
        pr("MEX->US  (Post2018)", rb1[0]); pr("MEX->US  (Post2025)", rb1[1])
        pr("CHN->MEX (Post2018)", rb2[0]); pr("CHN->MEX (Post2025)", rb2[1])
        ext_rows += [
            {'spec':'2016-2025_sep_post2018', 'treat':'binary301', 'eq':'MEX_US',  **rb1[0]},
            {'spec':'2016-2025_sep_post2025', 'treat':'binary301', 'eq':'MEX_US',  **rb1[1]},
            {'spec':'2016-2025_sep_post2018', 'treat':'binary301', 'eq':'CHN_MEX', **rb2[0]},
            {'spec':'2016-2025_sep_post2025', 'treat':'binary301', 'eq':'CHN_MEX', **rb2[1]},
        ]

    # Year-by-year event study on CHN->MEX (reference year 2017). We reuse
    # log_chn_mex demeaned by HS6 + year-month FE over the FULL 2016-2025
    # panel (not re-demeaned per year): treat_share is time-invariant, so
    # demeaning it within a single-year slice would remove all of its
    # cross-sectional variation and wash out the regression. Instead we
    # slice the already-demeaned outcome by year and regress it on
    # treat_share centered within that year's cross-section, exactly as
    # the main pre-trends event study (Section 9) does by relative month.
    print("\nYear-by-year TreatShare x Year(t) on CHN->MEX (reference = 2017):")
    panel25['y2_full_dm'] = demean_2way(panel25, 'log_chn_mex')
    panel25['year'] = panel25['date'].dt.year
    for yr in sorted(panel25['year'].unique()):
        if yr == 2017:
            continue
        sub = panel25[panel25['year'] == yr]
        y, x = sub['y2_full_dm'].values, sub['treat_share'].values
        valid = ~(np.isnan(y) | np.isnan(x))
        y, x, cl_yr = y[valid], x[valid], sub['hs2'].values[valid]
        x_c = x - x.mean()
        r = cluster_ols_1(y, x_c, cl_yr)
        print(f"  {yr}: b={r['coef']:.3f} {r['sig']} (t={r['t']:.2f})")
        ey_rows.append({'year': yr, **r})

    # Extended MONTHLY event study through Dec 2025 (same logic as Section 9,
    # but on the full 2016-2025 panel instead of stopping at Nov 2024). This
    # is what Figures 3/4 should read from once the paper covers 2016-2025,
    # rather than the hardcoded 2016-2024 coefficient arrays they used before.
    print("\nExtended monthly event study (pre-trends + post, through Dec 2025):")
    panel25_es = panel25[panel25['date'].dt.month != 12].copy()
    panel25_es['y1_es'] = demean_2way(panel25_es, 'log_mex_us')
    panel25_es['y2_es'] = demean_2way(panel25_es, 'log_chn_mex')
    panel25_es['rel_month'] = ((panel25_es['date'].dt.year - ref_date.year) * 12 +
                                (panel25_es['date'].dt.month - ref_date.month))

    es25_res = []
    for outcome, col in [('MEX_US', 'y1_es'), ('CHN_MEX', 'y2_es')]:
        for rm in sorted(panel25_es['rel_month'].unique()):
            if rm < -24:
                continue
            sub = panel25_es[panel25_es['rel_month'] == rm]
            y, x = sub[col].values, sub['treat_share'].values
            valid = ~(np.isnan(y) | np.isnan(x))
            y, x = y[valid], x[valid]
            if len(y) < 50 or x.std() < 1e-8:
                continue
            x_c = x - x.mean()
            b = np.dot(x_c, y) / np.dot(x_c, x_c)
            se = (np.sqrt(np.sum((y - b*x_c)**2) / (len(y)-2)) / (x_c.std() * np.sqrt(len(y))))
            es25_res.append({'outcome': outcome, 'rel_month': int(rm), 'coef': round(b, 4), 'se': round(se, 4)})

    es25_df = pd.DataFrame(es25_res)
    for outcome in ['MEX_US', 'CHN_MEX']:
        mask = es25_df['outcome'] == outcome
        pre_mean = es25_df[mask & (es25_df['rel_month'] < 0)]['coef'].mean()
        es25_df.loc[mask, 'coef_norm'] = (es25_df.loc[mask, 'coef'] - pre_mean).round(4)
        es25_df.loc[mask, 'ci_lo'] = (es25_df.loc[mask, 'coef_norm'] - 1.96*es25_df.loc[mask, 'se']).round(4)
        es25_df.loc[mask, 'ci_hi'] = (es25_df.loc[mask, 'coef_norm'] + 1.96*es25_df.loc[mask, 'se']).round(4)
        sub = es25_df[mask]
        print(f"  {outcome}: {sub['rel_month'].min()} to {sub['rel_month'].max()} months "
              f"relative to Jul 2018 ({sub['rel_month'].notna().sum()} periods)")

else:
    print("\n" + "=" * 70)
    print("SECTION 10: 2025 EXTENSION -- SKIPPED (2025 data files not found, or --no-2025 passed)")
    print("=" * 70)


# ── 11. SAVE OUTPUTS ──────────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("SECTION 11: SAVING OUTPUTS")
print("=" * 70)

pd.DataFrame([
    {'spec':'OLS_full',    'equation':'MEX_US',  **r1},
    {'spec':'OLS_full',    'equation':'CHN_MEX', **r2},
    {'spec':'OLS_highcap', 'equation':'MEX_US',  **het_results['High capacity']['mex_us']},
    {'spec':'OLS_highcap', 'equation':'CHN_MEX', **het_results['High capacity']['chn_mex']},
    {'spec':'OLS_lowcap',  'equation':'MEX_US',  **het_results['Low capacity']['mex_us']},
    {'spec':'OLS_lowcap',  'equation':'CHN_MEX', **het_results['Low capacity']['chn_mex']},
]).to_csv(f"{OUT_DIR}/results_main.csv", index=False)

interaction_df.to_csv(f"{OUT_DIR}/results_interaction_threshold_robustness.csv", index=False)
pd.DataFrame(rob_results).to_csv(f"{OUT_DIR}/results_robustness_full.csv", index=False)
es_df.to_csv(f"{OUT_DIR}/event_study.csv", index=False)

if ext_rows:
    pd.DataFrame(ext_rows).to_csv(f"{OUT_DIR}/results_2025ext.csv", index=False)
if ey_rows:
    pd.DataFrame(ey_rows).to_csv(f"{OUT_DIR}/event_study_2025_yearly.csv", index=False)
if 'es25_df' in dir() and len(es25_df):
    es25_df.to_csv(f"{OUT_DIR}/event_study_2025_full.csv", index=False)

panel[[
    'hs_code','hs2','date','ym_fe','post',
    'treat_share','treat_x_post','delta_share','alt_treat_x_post',
    'on_list301','list301_x_post',
    'fob_mex_us','fob_chn_mex','fob_chn_us','log_mex_us','log_chn_mex',
    'mex_us_pre','chn_us_pre','chn_mex_pre','high_cap'
]].to_csv(f"{DATA_DIR}/panel_final.csv", index=False)

print(f"  results_main.csv                            -- main + heterogeneity (median split)")
print(f"  results_interaction_threshold_robustness.csv -- interaction test at median/tercile/quartile cutoffs (NEW)")
print(f"  results_robustness_full.csv                 -- robustness checks (1)-(4b)")
print(f"  event_study.csv                             -- pre-trends, both outcomes, normalized")
if ext_rows:
    print(f"  results_2025ext.csv                         -- 2016-2025 extension, Post2018 vs Post2025")
if ey_rows:
    print(f"  event_study_2025_yearly.csv                 -- year-by-year CHN->MEX coefficients")
if 'es25_df' in dir() and len(es25_df):
    print(f"  event_study_2025_full.csv                   -- monthly event study, -24 to +88 months (2016-2025, both outcomes)")
print(f"  panel_final.csv                              -- analysis-ready panel (written to {DATA_DIR}/, not {OUT_DIR}/)")

print("\nDone.")
