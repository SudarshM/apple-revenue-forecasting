# Apple Revenue Forecasting

Forecasting Apple's quarterly revenue by product category (FY2021-2025) and analyzing the variance between forecast and actual results.

## Question
How accurately can we forecast Apple's quarterly revenue by category, and what drives deviations from actual reported results?

## Data
`data/apple_quarterly_revenue_2021_2025.csv` ($ millions), sourced from Apple's 10-Q and 10-K filings.

## How to run
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python analysis.py
```

Charts and tables are written to `outputs/`.
