"""Exploratory data analysis: saves charts and a summary table.

Usage:
    python src/eda.py

Reads  data/processed/hdb_clean.csv
Writes reports/figures/*.png and reports/town_summary.csv
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "hdb_clean.csv"
FIG = ROOT / "reports" / "figures"

sns.set_theme(style="whitegrid")


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=120)
    plt.close(fig)
    print(f"  saved {name}")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA, parse_dates=["month"])

    # 1. Median price over time
    trend = df.groupby("month")["resale_price"].median()
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(trend.index, trend.values / 1000)
    ax.set(title="Median HDB resale price over time", xlabel="", ylabel="Price (S$ '000)")
    save(fig, "01_price_trend.png")

    # 2. Median price by town
    town = df.groupby("town")["resale_price"].median().sort_values()
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.barh(town.index, town.values / 1000)
    ax.set(title="Median resale price by town", xlabel="Price (S$ '000)")
    save(fig, "02_price_by_town.png")

    # 3. Price by flat type
    order = sorted(df["flat_type"].unique())
    fig, ax = plt.subplots(figsize=(9, 4))
    sns.boxplot(data=df, x="flat_type", y="resale_price", order=order, showfliers=False, ax=ax)
    ax.set(title="Resale price by flat type", xlabel="", ylabel="Price (S$)")
    save(fig, "03_price_by_flat_type.png")

    # 4. Remaining lease vs price per sqm
    sample = df.sample(min(len(df), 5000), random_state=42)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.scatterplot(data=sample, x="remaining_lease_years", y="price_per_sqm",
                    hue="region", alpha=0.4, s=12, ax=ax)
    ax.set(title="Remaining lease vs price per sqm", xlabel="Remaining lease (years)",
           ylabel="Price per sqm (S$)")
    save(fig, "04_lease_vs_price_sqm.png")

    # 5. Storey level vs price per sqm
    storey = df.groupby("storey_mid")["price_per_sqm"].median()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(storey.index, storey.values, marker="o")
    ax.set(title="Higher floors cost more per sqm", xlabel="Storey (midpoint of range)",
           ylabel="Median price per sqm (S$)")
    save(fig, "05_storey_vs_price_sqm.png")

    # Summary table by town
    summary = (df.groupby("town")
                 .agg(transactions=("resale_price", "size"),
                      median_price=("resale_price", "median"),
                      median_price_per_sqm=("price_per_sqm", "median"),
                      median_remaining_lease=("remaining_lease_years", "median"))
                 .round(0).sort_values("median_price", ascending=False))
    summary.to_csv(ROOT / "reports" / "town_summary.csv")
    print("  saved town_summary.csv")


if __name__ == "__main__":
    main()
