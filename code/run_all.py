"""
run_all.py
==========
Master script — runs the full replication pipeline in order.

Usage:
  python run_all.py --data path/to/data --output path/to/tables --figures path/to/figures

Defaults (relative to repo root):
  --data    data/
  --output  tables/
  --figures figures/
"""

import argparse
import subprocess
import sys
import os

parser = argparse.ArgumentParser(description='Run full replication pipeline.')
parser.add_argument('--data',    default='data',    help='input data folder')
parser.add_argument('--output',  default='tables',  help='output folder for CSVs/tables')
parser.add_argument('--figures', default='figures', help='output folder for figures')
args = parser.parse_args()

# Resolve script paths relative to this file's location
ROOT = os.path.dirname(os.path.abspath(__file__))

has_2025_data = all(
    os.path.exists(os.path.join(args.data, f"{prefix}_2025.csv"))
    for prefix in ('mex_usa_exports', 'chn_mex_exports', 'chn_usa_exports')
)

steps = [
    {
        'script':  os.path.join(ROOT, 'trade_model_pipeline.py'),
        'args':    ['--data', args.data, '--output', args.output],
        'desc':    'Step 1/3 — Build panel and run all regressions (main, heterogeneity, '
                   'interaction test + threshold robustness, robustness checks, event '
                   'study, 2025 extension)',
    },
    {
        'script':  os.path.join(ROOT, 'generate_figures.py'),
        'args':    ['--data', args.data, '--output', args.figures, '--tables', args.output, '--no-2025'],
        'desc':    'Step 2/3 — Generate Figures 1-4 (2016-2024 baseline, the paper\'s main specification)',
    },
]

if has_2025_data:
    steps.append({
        'script':  os.path.join(ROOT, 'generate_figures.py'),
        'args':    ['--data', args.data, '--output', args.figures, '--tables', args.output],
        'desc':    'Step 3/3 — Generate Figures 3-4 extended through 2025 (Section 4.3)',
    })
else:
    print("2025 data files not found in the data folder -- skipping the 2025 extension "
          "(Figures 3-4 extended, Section 4.3). This is expected if you only downloaded "
          "2016-2024 data; it does not affect the main specification.")

print("=" * 60)
print("REPLICATION PIPELINE")
print("=" * 60)
print(f"  data:    {args.data}")
print(f"  tables:  {args.output}")
print(f"  figures: {args.figures}")
print()

for step in steps:
    print(f"\n{step['desc']}")
    print("-" * 60)
    cmd = [sys.executable, step['script']] + step['args']
    result = subprocess.run(cmd, check=True)

print("\n" + "=" * 60)
print("All steps completed successfully.")
print(f"Tables saved to:  {args.output}/")
print(f"Figures saved to: {args.figures}/")
print("=" * 60)
