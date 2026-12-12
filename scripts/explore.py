"""Descriptive and inferential analysis restricted to training accounts."""

import json

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from scipy import stats

from src.data import CATS, NUM, load
from src.plots import save, style


def groups(d: pd.DataFrame, key: str) -> pd.DataFrame:
    g = d.groupby(key, observed=True).Churn.agg(["size", "sum", "mean"])
    intervals = [
        stats.binomtest(int(r["sum"]), int(r["size"])).proportion_ci(method="wilson")
        for _, r in g.iterrows()
    ]
    g["lower"], g["upper"] = zip(*intervals)
    return g.reset_index().rename(columns={key: "level"}).assign(feature=key)


def main() -> None:
    style()
    x, y = load("train")
    raw = pd.read_csv("data/processed/train.csv").replace(r"^\s*$", np.nan, regex=True)
    schema = raw.agg(["count", "nunique"]).T
    schema["missing"] = raw.isna().sum()
    schema["dtype"] = raw.dtypes
    schema.to_csv("reports/schema.csv")
    d = x.assign(Churn=y)
    d.describe(include="all").T.to_csv("reports/summary.csv")
    q = x[NUM].quantile
    width = 1.5 * (q(0.75) - q(0.25))
    flags = ((x[NUM] < q(0.25) - width) | (x[NUM] > q(0.75) + width)).sum()
    audit = {
        "rows": len(x),
        "duplicates": int(raw.duplicated().sum()),
        "duplicate_profiles": int(x.duplicated().sum()),
        "iqr_flags": flags.to_dict(),
        "churn": int(y.sum()),
        "prevalence": y.mean(),
        "median_abs_billing_gap": (x.MonthlyCharges * x.tenure - x.TotalCharges)
        .abs()
        .median(),
    }
    with open("reports/audit.json", "w") as f:
        json.dump(audit, f, indent=2)
    d["Lifecycle"] = pd.cut(
        x.tenure,
        [-1, 6, 12, 24, 48, 100],
        labels=["0–6", "7–12", "13–24", "25–48", "49+"],
    )
    cats = [*CATS, "SeniorCitizen", "Lifecycle"]
    pd.concat([groups(d, c) for c in cats]).to_csv("reports/segments.csv", index=False)
    tests = []
    for c in cats:
        s, p, df, exp = stats.chi2_contingency(pd.crosstab(d[c], y), correction=False)
        tests.append(
            {
                "feature": c,
                "test": "Chi2",
                "statistic": s,
                "p": p,
                "effect": np.sqrt(s / len(x)),
                "min_expected": exp.min(),
                "df": df,
            }
        )
    for c in NUM:
        a, b = x.loc[y == 1, c], x.loc[y == 0, c]
        u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        tests.append(
            {
                "feature": c,
                "test": "MWU",
                "statistic": u,
                "p": p,
                "effect": 2 * u / (len(a) * len(b)) - 1,
                "left_median": a.median(),
                "stayed_median": b.median(),
            }
        )
        for label, v in [("left", a), ("stayed", b)]:
            s, p = stats.shapiro(v)
            tests.append(
                {"feature": c, "test": "Shapiro " + label, "statistic": s, "p": p}
            )
    results = pd.DataFrame(tests)
    results["q"] = stats.false_discovery_control(results.p, method="bh")
    results.to_csv("reports/tests.csv", index=False)
    _, axes = plt.subplots(2, 2, figsize=(11, 7))
    sns.countplot(x=y.map({0: "Stayed", 1: "Left"}), ax=axes[0, 0], color="#107d81")
    for c, ax in zip(NUM, axes.flat[1:]):
        sns.histplot(data=d, x=c, hue="Churn", bins=25, multiple="stack", ax=ax)
    save("distributions")
    __, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    rates = d.pivot_table(
        index="Contract", columns="Lifecycle", values="Churn", observed=True
    )
    rates.to_csv("reports/cohorts.csv")
    sns.heatmap(rates, annot=True, fmt=".0%", cmap="YlOrRd", ax=axes[0], cbar=False)
    axes[0].set(
        title="Churn by contract and tenure", xlabel="Tenure in months", ylabel=""
    )
    corr = d[NUM + ["Churn"]].corr(method="spearman")
    corr.to_csv("reports/correlation.csv")
    sns.heatmap(
        corr, annot=True, fmt=".2f", cmap="vlag", center=0, cbar=False, ax=axes[1]
    )
    axes[1].set_title("Spearman correlation")
    for ax in axes:
        ax.tick_params(axis="y", rotation=0)
    save("cohorts")
    plt.figure(figsize=(8, 5))
    sns.scatterplot(
        x=x.tenure * x.MonthlyCharges,
        y=x.TotalCharges,
        hue=x.Contract,
        alpha=0.45,
        s=18,
    )
    plt.plot([0, 8500], [0, 8500], color="black", ls="--")
    plt.xlabel("Tenure × current monthly charge ($)")
    save("billing")


if __name__ == "__main__":
    main()
