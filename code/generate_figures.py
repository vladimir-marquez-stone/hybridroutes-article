"""
generate_figures.py
===================
Generates all four figures for:
  "Competition and Dependence: Mexico, China, and the New Export Routes
   to the United States"

Figure 1 — Scatter plot: pre/post log change by HS6 trade route
Figure 2 — Indexed aggregate trade flows (2016-2025)
Figure 3 — Event study: MEX->US (nearshoring test)
Figure 4 — Event study: CHN->MEX (deflection test)

Covers the full 2016-2025 period. Figures 3 and 4 read their coefficients
dynamically from event_study_2025_full.csv (produced by
trade_model_pipeline.py, Section 10) instead of a hardcoded, manually
pasted coefficient list -- so re-running the pipeline and this script in
sequence is enough to refresh every figure.

Usage:
  python generate_figures.py --data path/to/data --output path/to/figures \
      --tables path/to/tables

Data file naming convention:
  mex_usa_exports_{2016..2025}.csv
  chn_mex_exports_{2016..2025}.csv
  chn_usa_exports_{2016..2025}.csv

Comtrade schema: files may use either the old "shifted" bulk-export layout
(isOriginalClassification/cmdDesc/cifvalue/refMonth, used through 2024) or
the standard "Plus" mirror-statistics layout (cmdCode/aggrLevel/
primaryValue/period, used for 2025+ files). load_comtrade_any() below
auto-detects which one a given file uses, mirroring the loader in
trade_model_pipeline.py.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
import matplotlib.patches as mpatches

# -- CONFIGURATION ------------------------------------------------------------

import argparse as _ap
_parser = _ap.ArgumentParser(description="Generate paper figures.")
_parser.add_argument("--data",   default="data",    help="input data folder")
_parser.add_argument("--output", default="figures", help="output folder for figures")
_parser.add_argument("--tables", default="tables",  help="folder holding event_study_2025_full.csv "
                                                          "(output of trade_model_pipeline.py)")
_parser.add_argument("--no-2025", action="store_true",
                      help="generate the 2016-2024 baseline figures (matching the paper's main "
                           "specification) instead of the 2016-2025 extended versions")
_args = _parser.parse_args()

DATA_DIR   = _args.data
OUT_DIR    = _args.output
TABLES_DIR = _args.tables
USE_2025   = not getattr(_args, "no_2025", False)

if USE_2025:
    YEARS    = range(2016, 2026)     # 2016-2025 inclusive
    POST_END = '2025-12-01'          # extended from 2024-11-01 to cover the full 2016-2025 period
    ES_CSV_NAME = 'event_study_2025_full.csv'
else:
    YEARS    = range(2016, 2025)     # 2016-2024 inclusive -- matches the paper's main specification
    POST_END = '2024-10-01'          # Nov 2024 is an excluded incomplete-reporting month; Oct 2024
                                      # is the last complete month in the baseline window
    ES_CSV_NAME = 'event_study.csv'

# Baseline run (--no-2025) writes figure_1.pdf..figure_4.pdf -- the paper's main Figures 1-4.
# Default (2025-extended) run writes figure_N_ext2025.pdf -- supplementary figures for the
# Section 4.3 extension, so the two runs never clobber each other's output.
SUFFIX = '' if not USE_2025 else '_ext2025'
_yr_range = '2016--2025' if USE_2025 else '2016--2024'

PRE_START  = '2016-01-01'
PRE_END    = '2017-12-31'
POST_START = '2018-07-01'

ACTIVE_THRESHOLD = 1_000   # USD/month to count a flow as "active" (Figure 1)

MANUF_HS2 = {
    '28','29','30','32','33','34','38','39','40',
    '54','55','56','57','58','59','60','61','62','63','64',
    '72','73','74','75','76','78','79','80',
    '84','85','86','87','88','89','90','91','92','93','94','95','96'
}

# -- SHARED STYLE ---------------------------------------------------------------

# Matplotlib's default PDF font embedding (Type 3 / bitmap) renders fuzzy and
# visibly lighter than true vector text, especially at the small sizes used
# for notes/annotations. Type 42 (TrueType) embeds real scalable outlines.
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42

plt.rcParams.update({
    'font.family':       'serif',
    'font.size':         10,
    'axes.linewidth':    0.6,
    'axes.spines.top':   False,
    'axes.spines.right': False,
    'xtick.direction':   'out',
    'ytick.direction':   'out',
    'xtick.major.width': 0.6,
    'ytick.major.width': 0.6,
    'figure.dpi':        150,
    'savefig.dpi':       300,
    'savefig.bbox':      'tight',
    'savefig.facecolor': 'white',
})


# -- DATA LOADER (schema-auto-detecting, matches trade_model_pipeline.py) -------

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
      primaryValue -> trade value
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

    out['hs2']  = out['hs_code'].str[:2].str.zfill(2)
    out['date'] = pd.to_datetime(out['year_month'], format='%Y%m')
    out = out[(out['hs_level'] == 6) & (out['hs2'].isin(MANUF_HS2))]
    return out[['hs_code', 'date', 'value']]


INCOMPLETE_MONTH_THRESHOLD = 0.70  # flag a month whose row count is below this
                                    # fraction of its own file's median month

def drop_incomplete_months(df, label):
    """
    Drop a trailing partial-reporting month within a single Comtrade file.
    Mexico's own export declarations (mex_usa_exports_*) reach Comtrade with
    a lag, so whichever month was most recent when a given year's file was
    pulled is systematically under-populated (as low as ~5-28% of a normal
    month's row count), which would otherwise show up as a spurious near-
    zero trade value for that month rather than a real decline. China-
    reported mirror statistics (chn_usa_exports, chn_mex_exports) show no
    such pattern in any year.
    """
    counts = df.groupby(df['date'].dt.strftime('%Y%m')).size()
    if len(counts) < 2:
        return df
    med = counts.median()
    bad = counts[counts < INCOMPLETE_MONTH_THRESHOLD * med].index.tolist()
    if bad:
        print(f"  {label}: dropping incomplete month(s) {bad} "
              f"(row count {[int(counts[b]) for b in bad]} vs. median {med:.0f})")
        df = df[~df['date'].dt.strftime('%Y%m').isin(bad)]
    return df


def load_and_aggregate(paths, value_col):
    """Load Comtrade CSVs (any schema), aggregate to HS6 x month."""
    dfs = []
    for path in paths:
        if not os.path.exists(path):
            print(f"  WARNING: not found - {path}")
            continue
        dfs.append(drop_incomplete_months(load_comtrade_any(path), os.path.basename(path)))
    combined = pd.concat(dfs, ignore_index=True)
    return (combined
            .groupby(['hs_code', 'date'])['value']
            .sum().reset_index()
            .rename(columns={'value': value_col}))


def period_average(df, value_col, start, end, suffix):
    """Average monthly value within a date window."""
    mask = (df['date'] >= start) & (df['date'] <= end)
    return df[mask].groupby('hs_code')[value_col].mean().rename(f"{value_col}_{suffix}")


def aggregate_monthly(paths, value_col):
    """Aggregate to total monthly value across all HS6 codes."""
    dfs = []
    for path in paths:
        if not os.path.exists(path):
            continue
        dfs.append(drop_incomplete_months(load_comtrade_any(path), os.path.basename(path))[['date', 'value']])
    combined = pd.concat(dfs, ignore_index=True)
    return combined.groupby('date')['value'].sum().reset_index().rename(columns={'value': value_col})


# -- LOAD DATA ------------------------------------------------------------------

print("Loading data (2016-2025)...")

mex_paths = [f"{DATA_DIR}/mex_usa_exports_{y}.csv" for y in YEARS]
cm_paths  = [f"{DATA_DIR}/chn_mex_exports_{y}.csv" for y in YEARS]
cu_paths  = [f"{DATA_DIR}/chn_usa_exports_{y}.csv" for y in YEARS]

# HS6-level data for Figure 1 (scatter)
mex_hs6 = load_and_aggregate(mex_paths, 'mex_us')
cm_hs6  = load_and_aggregate(cm_paths,  'chn_mex')
cu_hs6  = load_and_aggregate(cu_paths,  'chn_us')

# Aggregate monthly totals for Figure 2 (indexed trends)
mex_tot = aggregate_monthly(mex_paths, 'mex')
cu_tot  = aggregate_monthly(cu_paths,  'cu')
cm_tot  = aggregate_monthly(cm_paths,  'cm')

print("Data loaded.")
os.makedirs(OUT_DIR, exist_ok=True)


# ================================================================================
# FIGURE 1 -- Scatter: pre/post log change by trade route
# ================================================================================

print("\nGenerating Figure 1...")

# Pre/post averages per HS6
mex_pre  = period_average(mex_hs6, 'mex_us',  PRE_START,  PRE_END,  'pre')
mex_post = period_average(mex_hs6, 'mex_us',  POST_START, POST_END, 'post')
cu_pre   = period_average(cu_hs6,  'chn_us',  PRE_START,  PRE_END,  'pre')
cu_post  = period_average(cu_hs6,  'chn_us',  POST_START, POST_END, 'post')
cm_pre   = period_average(cm_hs6,  'chn_mex', PRE_START,  PRE_END,  'pre')

all_codes = sorted(set(mex_hs6['hs_code']) | set(cm_hs6['hs_code']) | set(cu_hs6['hs_code']))
sc = pd.DataFrame({'hs_code': all_codes})
for s in [mex_pre, mex_post, cu_pre, cu_post, cm_pre]:
    sc = sc.join(s, on='hs_code', how='left')
sc = sc.fillna(0)
sc.columns = ['hs_code', 'mex_us_pre', 'mex_us_post',
              'chn_us_pre', 'chn_us_post', 'chn_mex_pre']

sc['d_log_mex_us'] = np.log1p(sc['mex_us_post']) - np.log1p(sc['mex_us_pre'])
sc['d_log_chn_us'] = np.log1p(sc['chn_us_post']) - np.log1p(sc['chn_us_pre'])

sc['has_mex'] = sc['mex_us_pre']  > ACTIVE_THRESHOLD
sc['has_cu']  = sc['chn_us_pre']  > ACTIVE_THRESHOLD
sc['has_cm']  = sc['chn_mex_pre'] > ACTIVE_THRESHOLD

def classify_route(row):
    m, c, k = row['has_mex'], row['has_cu'], row['has_cm']
    if   m and c and k: return 'Hybrid route'
    elif m and c:       return 'Mixed route'
    elif m and not c:   return 'Mexico direct'
    elif c and not m:   return 'China direct'
    else:               return 'No trade'

sc['route'] = sc.apply(classify_route, axis=1)

ORDER  = ['Hybrid route', 'Mixed route', 'Mexico direct', 'China direct', 'No trade']
COLORS = {
    'Hybrid route':  '#C0392B',
    'Mixed route':   '#E67E22',
    'Mexico direct': '#2980B9',
    'China direct':  '#27AE60',
    'No trade':      '#7F8C8D',
}

# OLS slopes
slopes = {}
for route in ORDER:
    sub = sc[sc['route'] == route].dropna(subset=['d_log_chn_us', 'd_log_mex_us'])
    if len(sub) > 10:
        m, b = np.polyfit(sub['d_log_chn_us'], sub['d_log_mex_us'], 1)
        slopes[route] = (m, b)

X_LIM, Y_LIM = (-8, 4), (-7, 8)
subsets = [sc] + [sc[sc['route'] == r] for r in ORDER]
titles  = [f"All sectors (n={len(sc):,})"] + \
          [f"{r} (n={len(sc[sc['route']==r]):,})" for r in ORDER]

fig1, axes = plt.subplots(2, 3, figsize=(13, 9))
axes = axes.flatten()

for i, (sub, title) in enumerate(zip(subsets, titles)):
    ax = axes[i]
    if i == 0:
        for route in ORDER:
            s = sub[sub['route'] == route]
            ax.scatter(s['d_log_chn_us'], s['d_log_mex_us'],
                       c=COLORS[route], s=10, alpha=0.45, linewidths=0,
                       label=route, zorder=3)
        ax.legend(fontsize=6.5, frameon=False, loc='upper right',
                  markerscale=1.8, handletextpad=0.4)
    else:
        route = ORDER[i - 1]
        ax.scatter(sub['d_log_chn_us'], sub['d_log_mex_us'],
                   c=COLORS[route], s=14, alpha=0.55, linewidths=0, zorder=3)
        if route in slopes:
            m, b = slopes[route]
            xr = np.linspace(*X_LIM, 200)
            ax.plot(xr, m * xr + b, color='black', linewidth=1.1,
                    linestyle='--', alpha=0.55, zorder=4)
            ax.text(0.05, 0.95, f'slope = {m:.2f}',
                    transform=ax.transAxes, fontsize=7.5, va='top', color='#333')

    ax.axhline(0, color='#bbb', linewidth=0.6, linestyle='--', zorder=1)
    ax.axvline(0, color='#bbb', linewidth=0.6, linestyle='--', zorder=1)
    ax.axhspan(0, Y_LIM[1],
               xmin=0, xmax=(0 - X_LIM[0]) / (X_LIM[1] - X_LIM[0]),
               color='#e8f5e9', alpha=0.3, zorder=0)
    ax.set_xlim(*X_LIM); ax.set_ylim(*Y_LIM)
    ax.set_xlabel(r'$\Delta\log(\mathrm{CHN}{\to}\mathrm{US})$', fontsize=8.5)
    ax.set_ylabel(r'$\Delta\log(\mathrm{MEX}{\to}\mathrm{US})$', fontsize=8.5)
    ax.set_title(title, fontsize=8.5, pad=5)
    ax.tick_params(labelsize=7.5)

fig1.suptitle('Figure 1. Pre$\\to$Post change in log trade flows by HS6 sector, '
              f'classified by trade route ({_yr_range})',
              fontsize=10, y=1.01)
plt.tight_layout(h_pad=2.5, w_pad=2)
fig1.savefig(f'{OUT_DIR}/figure_1{SUFFIX}.pdf', format='pdf')
fig1.savefig(f'{OUT_DIR}/figure_1{SUFFIX}.png', format='png')
plt.close()
print(f"  figure_1{SUFFIX}.pdf/.png saved.")


# ================================================================================
# FIGURE 2 -- Indexed aggregate trade flows
# ================================================================================

print("Generating Figure 2...")

def index_series(df, col):
    """Index to 2016-2017 average = 100."""
    pre_avg = df[(df['date'] >= PRE_START) & (df['date'] <= PRE_END)][col].mean()
    df = df.copy()
    df['idx'] = df[col] / pre_avg * 100
    return df

mex_idx = index_series(mex_tot, 'mex')
cu_idx  = index_series(cu_tot,  'cu')
cm_idx  = index_series(cm_tot,  'cm')

fig2, ax2 = plt.subplots(figsize=(7, 4.0))

EVENTS = [
    ('2018-03', 'S.232',    '#BA7517'),
    ('2018-07', 'S.301 L1', '#C0392B'),
    ('2018-09', 'S.301 L3', '#C0392B'),
    ('2020-01', 'Phase 1',  '#27AE60'),
]
if USE_2025:
    EVENTS.append(('2025-01', "Mex.'25", '#6A3D9A'))
for ds, label, col in EVENTS:
    xd = pd.Timestamp(ds)
    ax2.axvline(xd, color=col, linewidth=0.7, linestyle='--', dashes=(4,3), alpha=0.7, zorder=1)
    ax2.text(xd - pd.Timedelta(days=20), 415, label, fontsize=6.5, color=col,
             rotation=90, va='top', ha='right', alpha=0.85)

ax2.plot(mex_idx['date'], mex_idx['idx'], color='#1D9E75', linewidth=2.0,
         label='Mexico $\\to$ US', zorder=3)
ax2.plot(cu_idx['date'],  cu_idx['idx'],  color='#378ADD', linewidth=1.6,
         linestyle='--', dashes=(6,2), label='China $\\to$ US', zorder=3)
ax2.plot(cm_idx['date'],  cm_idx['idx'],  color='#E24B4A', linewidth=1.6,
         linestyle=(0,(3,1,1,1)), label='China $\\to$ Mexico', zorder=3)

ax2.axvspan(pd.Timestamp('2016-01-01'), pd.Timestamp('2018-01-01'),
            color='#f0f0f0', alpha=0.6, zorder=0)
ax2.text(pd.Timestamp('2017-01-01'), 20, 'pre-tariff\nbaseline',
         ha='center', va='bottom', fontsize=7.5, color='#888')
ax2.axhline(100, color='#999', linewidth=0.5, zorder=1)
ax2.set_ylabel('Index (2016--2017 avg = 100)', fontsize=9)
ax2.set_xlim(pd.Timestamp('2016-01-01'),
             pd.Timestamp('2026-01-01') if USE_2025 else pd.Timestamp('2025-01-01'))
ax2.set_ylim(0, 420)
ax2.yaxis.set_major_locator(ticker.MultipleLocator(100))
ax2.xaxis.set_major_locator(mdates.YearLocator())
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
ax2.tick_params(labelsize=8)
ax2.legend(handles=[
    Line2D([0],[0], color='#1D9E75', linewidth=2.0,  label='Mexico $\\to$ US'),
    Line2D([0],[0], color='#378ADD', linewidth=1.6,  linestyle='--', dashes=(6,2),
           label='China $\\to$ US'),
    Line2D([0],[0], color='#E24B4A', linewidth=1.6,  linestyle=(0,(3,1,1,1)),
           label='China $\\to$ Mexico'),
], fontsize=8.5, frameon=False, loc='upper left')
ax2.set_title(f'Figure 2. Manufacturing export flows, indexed to pre-tariff baseline ({_yr_range})',
              fontsize=10, fontweight='normal', loc='left', pad=8)

fig2.savefig(f'{OUT_DIR}/figure_2{SUFFIX}.pdf', format='pdf')
fig2.savefig(f'{OUT_DIR}/figure_2{SUFFIX}.png', format='png')
plt.close()
print(f"  figure_2{SUFFIX}.pdf/.png saved.")


# ================================================================================
# FIGURES 3 & 4 -- Event studies (dynamically loaded coefficients)
#
# Coefficients are read from event_study_2025_full.csv, produced by
# trade_model_pipeline.py (Section 10). Re-run the pipeline, then this
# script, to refresh both figures -- no manual copy-paste step.
# ================================================================================

es_path = f"{TABLES_DIR}/{ES_CSV_NAME}"
if not os.path.exists(es_path):
    raise FileNotFoundError(
        f"Could not find {es_path}. Run trade_model_pipeline.py first "
        f"(with --output {TABLES_DIR}) to produce event_study_2025_full.csv."
    )
es_full = pd.read_csv(es_path)

def to_records(df, outcome):
    sub = df[df['outcome'] == outcome].sort_values('rel_month')
    return [
        {'x': int(r.rel_month), 'y': r.coef_norm, 'ci_lo': r.ci_lo, 'ci_hi': r.ci_hi}
        for r in sub.itertuples()
    ]

MEX_ES = to_records(es_full, 'MEX_US')
CHN_ES = to_records(es_full, 'CHN_MEX')

MAX_RM = int(es_full['rel_month'].max())
MIN_RM = int(es_full['rel_month'].min())


def draw_event_study(ax, data, color, title, notes, ylim):
    xs    = np.array([d['x']    for d in data])
    ys    = np.array([d['y']    for d in data])
    ci_lo = np.array([d['ci_lo'] for d in data])
    ci_hi = np.array([d['ci_hi'] for d in data])

    # CI band
    ax.fill_between(xs, ci_lo, ci_hi, color=color, alpha=0.13, linewidth=0)
    # Line
    ax.plot(xs, ys, color=color, linewidth=1.8, zorder=3)
    # Points -- filled if significant
    for x, y, lo, hi in zip(xs, ys, ci_lo, ci_hi):
        sig = (lo > 0) or (hi < 0)
        ax.plot(x, y, marker='o',
                markersize=4 if sig else 3,
                color=color,
                markerfacecolor=color if sig else 'white',
                markeredgewidth=1.2, linewidth=0, zorder=4)

    # Reference lines
    ax.axvline(0, color='#444', linewidth=0.8, linestyle='--', dashes=(4,3), zorder=2)
    ax.axhline(0, color='#999', linewidth=0.5, zorder=1)
    # Pre-tariff shading
    ax.axvspan(xs.min()-0.5, 0, color='#f5f5f5', zorder=0)
    # Mexico's own 2025 tariff action, ~ relative month 78 (Jan 2025 - Jul 2018)
    has_2025_marker = xs.max() >= 78
    if has_2025_marker:
        ax.axvline(78, color='#6A3D9A', linewidth=0.8, linestyle=':', zorder=2)
        ax.text(78, ylim[1]*0.96, " Mex.'25", fontsize=6.5, color='#6A3D9A', va='top')

    # Extra right-hand padding when the "Mex.'25" label is present, so the
    # annotation has clear room to its right instead of crowding the frame.
    right_pad = 10 if has_2025_marker else 1
    ax.set_xlim(xs.min()-1, xs.max()+right_pad)
    ax.set_ylim(*ylim)
    ax.set_xlabel('Months relative to Section 301 List 1 (Jul 2018)', fontsize=9)
    ax.set_ylabel('Coefficient (normalized)', fontsize=9)
    step = 6 if xs.max() <= 30 else 12
    ax.xaxis.set_ticks(range((xs.min()//step)*step, int(xs.max())+1, step))
    ax.tick_params(labelsize=8)
    ax.set_title(title, fontsize=10, fontweight='normal', loc='left', pad=8)

    ax.legend(handles=[
        Line2D([0],[0], color=color, linewidth=1.8, label='coefficient'),
        mpatches.Patch(facecolor=color, alpha=0.25, label='95% CI'),
        Line2D([0],[0], marker='o', color=color, markersize=5,
               markerfacecolor=color, linewidth=0, label='significant at 5%'),
        Line2D([0],[0], marker='o', color=color, markersize=4,
               markerfacecolor='white', markeredgewidth=1.2,
               linewidth=0, label='insignificant'),
    ], fontsize=8, frameon=False, loc='upper left', ncol=2)

    return notes


# Y-limits widened from the 2016-2024 figures to accommodate the larger 2025
# swings (recompute dynamically with a small margin rather than hardcoding).
def auto_ylim(data, pad=0.15):
    los = [d['ci_lo'] for d in data]
    his = [d['ci_hi'] for d in data]
    lo, hi = min(los), max(his)
    span = hi - lo
    return (lo - span*pad, hi + span*pad)

_fig3_num = 3 if not USE_2025 else 5
_fig4_num = 4 if not USE_2025 else 6
ES_SPECS = [
    (_fig3_num, MEX_ES, '#1D9E75',
     f'Figure {_fig3_num}. Event study --- MEX$\\to$US manufacturing exports'
     f'{" (extended through Dec. 2025)" if USE_2025 else ""} (nearshoring test)',
     ('Notes: Coefficients from interacting the pre-tariff Chinese US import share with '
      'period dummies, normalized so the pre-period mean equals zero. Two-way FE '
      '(HS6 + year-month). SE clustered at HS2 level (41 clusters). December months '
      'excluded to remove Comtrade reporting artifacts. Filled circles denote months '
      'where the 95\\% CI excludes zero. Shaded region is the pre-tariff period. '
      f'Window covers {MIN_RM} to {MAX_RM} months relative to Jul 2018'
      f'{" (through Dec 2025)" if USE_2025 else ""}.'),
     auto_ylim(MEX_ES),
     f'figure_3{SUFFIX}'),
    (_fig4_num, CHN_ES, '#C0392B',
     f'Figure {_fig4_num}. Event study --- CHN$\\to$MEX manufacturing exports'
     f'{" (extended through Dec. 2025)" if USE_2025 else ""} (deflection test)',
     (f"Notes: Same specification as Figure {_fig3_num}. Outcome is Chinese exports into Mexico "
      "at the HS6-month level. The persistent negative shift from roughly month $+8$ "
      "onward" +
      (", and its sharp deepening after Mexico's own January 2025 "
       "tariff action (dotted line), is consistent with the deflection channel "
       "documented in the paper rather than simple transit pass-through."
       if USE_2025 else
       " is consistent with the deflection channel documented in the paper "
       "rather than simple transit pass-through.")),
     auto_ylim(CHN_ES),
     f'figure_4{SUFFIX}'),
]

import textwrap

for fig_num, data, color, title, notes, ylim, fname in ES_SPECS:
    print(f"Generating Figure {fig_num}...")
    # Wider relative-month window (through 2025) needs more vertical room for
    # the notes footer so it doesn't collide with the x-axis label.
    fig, ax = plt.subplots(figsize=(7, 5.0))
    draw_event_study(ax, data, color, title, notes, ylim)

    # Hard-wrap notes at 110 chars so they stay within the 7-inch figure width
    wrapped_notes = '\n'.join(textwrap.wrap(notes, width=110))
    fig.text(0.0, 0.01, wrapped_notes,
             fontsize=7.5, color='#555',
             transform=fig.transFigure,
             va='bottom', ha='left',
             multialignment='left',
             linespacing=1.4)

    fig.subplots_adjust(bottom=0.26, top=0.95, left=0.09, right=0.94)
    fig.savefig(f'{OUT_DIR}/{fname}.pdf', format='pdf', bbox_inches='tight')
    fig.savefig(f'{OUT_DIR}/{fname}.png', format='png', bbox_inches='tight')
    plt.close()
    print(f"  {fname}.pdf/.png saved.")

print("\nAll figures generated successfully.")
print(f"Output folder: {OUT_DIR}")
