[![DOI](https://zenodo.org/badge/1224043927.svg)](https://doi.org/10.5281/zenodo.24740030)

**Vladimir Márquez Stone & Seyka Sandoval**
Facultad de Economía, UNAM

Working paper available on SSRN: http://ssrn.com/abstract=6685999

# Competition and Dependence: Mexico, China, and the New Export Routes

## Data

Raw data is not included. Download from UN Comtrade Plus
(https://comtradeplus.un.org/) with these parameters:
- Reporters: Mexico, China
- Partners: USA, Mexico
- Classification: HS, monthly, 2016–2025 (2025 is partial-year, mirror-sourced; see below)
- Save to: data/

File naming convention:
  mex_usa_exports_{year}.csv
  chn_mex_exports_{year}.csv
  chn_usa_exports_{year}.csv

2025 files use UN Comtrade's standard "Plus" partner-mirror layout, since China had not
directly reported its own 2025 data at the time of writing. They are optional: the main
specification (2016–2024) runs without them, and only the 2025 extension (Section 4.3 of
the paper) requires them.

## Replication

Install dependencies:

    pip install -r requirements.txt

Run the full pipeline with one command:

    python code/run_all.py --data data/ --output tables/ --figures figures/

Or step by step:

    python code/trade_model_pipeline.py          # builds panel, runs all regressions and the event study
    python code/generate_figures.py --no-2025    # Figures 1-4 (2016-2024 baseline, the paper's main specification)
    python code/generate_figures.py              # Figures 3-4 extended through 2025 (Section 4.3); requires 2025
                                                  # data files and tables/event_study_2025_full.csv from step 1

Compile paper:

    cd paper
    pdflatex competition_dependence
    pdflatex competition_dependence

(No bibtex/biber step: citations are plain author-year text, not tied to a .bib file.)
