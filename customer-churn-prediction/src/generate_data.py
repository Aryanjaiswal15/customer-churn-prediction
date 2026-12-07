"""Create a synthetic telecom customer dataset (no real customers)."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

def main(n=5000, seed=42):
    rng = np.random.default_rng(seed)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.25, 0.20])
    internet = rng.choice(["Fiber", "DSL", "None"], n, p=[0.45, 0.35, 0.20])
    tenure = rng.integers(1, 73, n)
    calls = rng.poisson(1.5, n)
    base = pd.Series(internet).map({"Fiber": 80, "DSL": 55, "None": 25}).to_numpy()
    charges = np.round(base + rng.normal(0, 10, n), 2)

    # Churn probability depends on the features, plus randomness
    score = (-1.4 + 1.3 * (contract == "Month-to-month") - 1.0 * (contract == "Two year")
             - 0.035 * tenure + 0.35 * calls + 0.02 * (charges - 60) + 0.3 * (internet == "Fiber"))
    churn = rng.binomial(1, 1 / (1 + np.exp(-score)))

    df = pd.DataFrame({"tenure_months": tenure, "contract": contract, "internet_service": internet,
                       "monthly_charges": charges, "support_calls": calls, "churn": churn})
    # Add some missing values so there is real cleaning to do
    df.loc[rng.choice(n, 100, replace=False), "monthly_charges"] = np.nan
    df.to_csv(ROOT / "data" / "churn.csv", index=False)

if __name__ == "__main__":
    main()
