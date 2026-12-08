# Homework 3: Survival Analysis and Customer Lifetime Value

This project studies churn in a telecom company (1,000 subscribers, `telco.csv`). It fits four accelerated failure time (AFT) models (exponential, Weibull, log-normal, log-logistic), compares them, keeps the significant predictors, and uses the final log-normal model to calculate customer lifetime value (CLV), expected churn among active customers and an annual retention budget. The written report is the last section of the notebook.

## Files

| File | Description |
|---|---|
| `Homework_3.ipynb` | Code, outputs and final report |
| `telco.csv` | Input data |
| `customer_clv.csv` | Customer-level results written by the notebook (CLV, remaining CLV, 12-month conditional survival and churn risk, value at risk) |
| `requirements.txt` | Python dependencies |

## How to run

1. Install Python 3.10 or newer.
2. Install the dependencies: `pip install -r requirements.txt`
3. Start Jupyter from this folder: `jupyter notebook`
4. Open `Homework_3.ipynb` and choose *Kernel > Restart & Run All*.

The notebook reads `telco.csv` from the same folder and rewrites `customer_clv.csv`. The saved notebook was executed with Python 3.12, pandas 3.0, numpy 2.5, scipy 1.18, matplotlib 3.11 and lifelines 0.30. It was also re-run from scratch in a fresh virtual environment (pandas 2.3, numpy 2.5) with identical results.
