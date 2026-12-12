"""Scoring and hypothetical economics in USD."""

import numpy as np
import pandas as pd

from src.data import validate

COST = 8.0
SAVE = 0.2
MONTHS = 6
MARGIN = 0.6


def value(x: pd.DataFrame) -> np.ndarray:
    return x.MonthlyCharges.to_numpy() * MONTHS * MARGIN * SAVE


def score(bundle: dict, frame: pd.DataFrame) -> pd.DataFrame:
    """Apply the frozen decision rule and rank eligible accounts by expected net."""
    x = validate(frame)
    p = bundle["model"].predict_proba(x)[:, 1]
    net = p * value(x) - COST
    out = pd.DataFrame(
        {
            "probability": p,
            "risk": pd.cut(
                p, [-1, 0.2, 0.5, np.inf], labels=["Low", "Medium", "High"], right=False
            ).astype(str),
            "monthly_at_risk": x.MonthlyCharges * p,
            "expected_net": net,
            "contact": (net > 0) & (p >= bundle["threshold"]),
        }
    )
    out.insert(
        0,
        "customerID",
        frame.customerID if "customerID" in frame else np.arange(1, len(frame) + 1),
    )
    out["priority"] = (
        out.expected_net.where(out.contact)
        .rank(ascending=False, method="first")
        .astype("Int64")
    )
    return out
