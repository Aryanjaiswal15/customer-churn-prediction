"""Exploratory data analysis: print a summary and save charts."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

def main():
    df = pd.read_csv(ROOT / "data" / "churn.csv", keep_default_na=False, na_values=[""])
    print("Shape:", df.shape)
    print("Missing values:\n", df.isna().sum())
    print("Churn rate:", round(df["churn"].mean(), 3))

    df["tenure_group"] = pd.cut(df["tenure_months"], [0, 12, 24, 48, 72],
                                labels=["0-12", "13-24", "25-48", "49-72"])
    for col, name in [("contract", "contract"), ("tenure_group", "tenure"), ("support_calls", "support_calls")]:
        rate = df.groupby(col, observed=True)["churn"].mean() * 100
        print("\n", rate.round(1))
        ax = rate.plot(kind="bar", figsize=(7, 4), color="#2a6fbb", rot=0)
        ax.set(title=f"Churn rate by {name.replace('_', ' ')}", ylabel="Churn rate (%)")
        plt.tight_layout()
        plt.savefig(ROOT / "images" / f"churn_by_{name}.png", dpi=150)
        plt.close()

if __name__ == "__main__":
    main()
