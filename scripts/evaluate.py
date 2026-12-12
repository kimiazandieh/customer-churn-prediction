"""Locked test evaluation. No selection or fitting in this stage."""

import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn import metrics as m
from sklearn.calibration import CalibrationDisplay
from sklearn.inspection import permutation_importance

from src.data import SEED, load
from src.explain import explain
from src.plots import save, style
from src.policy import COST, SAVE, score, value


def main() -> None:
    style()
    bundle = joblib.load("models/churn.joblib")
    model, t = bundle["model"], bundle["threshold"]
    x, y = load("test")
    out = score(bundle, x)
    p = out.probability.to_numpy()
    precision, recall, _ = m.precision_recall_curve(y, p)
    summary = {
        "model": bundle["name"],
        "n": len(y),
        "threshold": t,
        "roc_auc": m.roc_auc_score(y, p),
        "ap": m.average_precision_score(y, p),
        "pr_auc": m.auc(recall, precision),
        "log_loss": m.log_loss(y, p),
        "brier": m.brier_score_loss(y, p),
        "raw_brier": m.brier_score_loss(y, bundle["base"].predict_proba(x)[:, 1]),
        "monthly_at_risk": out.monthly_at_risk.sum(),
    }
    _, axes = plt.subplots(1, 3, figsize=(12, 4))
    for (label, pred), ax in zip(
        [("Default", p >= 0.5), ("Threshold", p >= t), ("Campaign", out.contact)], axes
    ):
        cm = m.confusion_matrix(y, pred)
        summary[label] = {
            "accuracy": m.accuracy_score(y, pred),
            "balanced_accuracy": m.balanced_accuracy_score(y, pred),
            "precision": m.precision_score(y, pred),
            "recall": m.recall_score(y, pred),
            "f1": m.f1_score(y, pred),
            "matrix": cm.tolist(),
        }
        m.ConfusionMatrixDisplay(cm).plot(ax=ax, cmap="Blues", colorbar=False)
        ax.grid(False)
        ax.set_title(label)
    save("confusion")
    with open("reports/test.json", "w") as f:
        json.dump(summary, f, indent=2)
    scenarios = []
    for s in [0.05, 0.1, SAVE, 0.3]:
        for label, mask in {
            "None": np.zeros(len(y), bool),
            "All": np.ones(len(y), bool),
            "Default": p >= 0.5,
            "Campaign": out.contact.to_numpy(),
        }.items():
            gain = value(x) * s / SAVE
            scenarios.append(
                {
                    "strategy": label,
                    "save": s,
                    "contacts": mask.sum(),
                    "cost": COST * mask.sum(),
                    "expected_saves": p[mask].sum() * s,
                    "forecast_net": (p * gain - COST)[mask].sum(),
                    "label_based_net": (y * gain - COST)[mask].sum(),
                }
            )
    pd.DataFrame(scenarios).to_csv("reports/scenarios.csv", index=False)
    for_group = x.assign(actual=y, probability=p, contact=out.contact, risk=out.risk)
    audit = []
    for key in ["gender", "SeniorCitizen", "risk"]:
        for level, g in for_group.groupby(key):
            tn, fp, fn, tp = m.confusion_matrix(
                g.actual, g.contact, labels=[0, 1]
            ).ravel()
            audit.append(
                {
                    "group": key,
                    "level": level,
                    "n": len(g),
                    "prevalence": g.actual.mean(),
                    "score": g.probability.mean(),
                    "contact": g.contact.mean(),
                    "tpr": tp / (tp + fn),
                    "fpr": fp / (fp + tn),
                }
            )
    pd.DataFrame(audit).to_csv("reports/groups.csv", index=False)
    _, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    m.RocCurveDisplay.from_predictions(y, p, ax=axes[0], plot_chance_level=True)
    m.PrecisionRecallDisplay.from_predictions(y, p, ax=axes[1], plot_chance_level=True)
    for name, prob in [("Raw", bundle["base"].predict_proba(x)[:, 1]), ("Sigmoid", p)]:
        CalibrationDisplay.from_predictions(
            y, prob, n_bins=10, strategy="quantile", ax=axes[2], name=name
        )
    for ax, title in zip(axes, ["ROC", "Precision and recall", "Reliability"]):
        ax.set_title(title)
    save("performance")
    _, axes = plt.subplots(1, 2, figsize=(12, 5))
    table = pd.read_csv("reports/comparison.csv").sort_values("cv_ap")
    axes[0].barh(table.model, table.cv_ap, xerr=table.sd, color="#107d81")
    axes[0].set_title("Four-fold AP ± one SD")
    pd.read_csv("reports/learning.csv").set_index("n").plot(marker="o", ax=axes[1])
    axes[1].set(
        title="Learning curve", ylabel="Average precision", xlabel="Training rows"
    )
    save("comparison")
    imp = permutation_importance(
        model, x, y, scoring="average_precision", n_repeats=5, random_state=SEED
    )
    importance = pd.DataFrame(
        {"loss": imp.importances_mean, "sd": imp.importances_std}, index=x.columns
    ).sort_values("loss")
    importance.to_csv("reports/permutation.csv")
    sv, baseline = explain(bundle, x)
    global_sv = sv.abs().mean().sort_values()
    global_sv.to_csv("reports/shap.csv", header=["mean_absolute"])
    __, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].barh(
        importance.tail(10).index,
        importance.loss.tail(10),
        xerr=importance.sd.tail(10),
        color="#107d81",
    )
    axes[0].set_title("Permutation • drop in AP")
    global_sv.tail(10).plot.barh(
        ax=axes[1], color="#107d81", title="Mean absolute SHAP • raw margin"
    )
    save("importance")
    local = sv.iloc[0].sort_values(key=abs).tail(10)
    plt.figure(figsize=(8, 4))
    plt.barh(local.index, local, color=np.where(local > 0, "#d96640", "#107d81"))
    plt.title(f"First test account • calibrated risk {p[0]:.1%}")
    plt.xlabel(f"Raw score contribution • baseline {baseline[0]:.3f}")
    save("individual")


if __name__ == "__main__":
    main()
