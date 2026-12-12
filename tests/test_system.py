"""Run after preparation, training and evaluation."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.data import RAW, load, validate
from src.explain import explain
from src.model import engineer
from src.policy import COST, score, value


@pytest.fixture(scope="module")
def bundle():
    return joblib.load("models/churn.joblib")


def test_partitions():
    parts = [
        pd.read_csv(f"data/processed/{key}.csv")
        for key in ["train", "cal", "val", "test"]
    ]
    assert [len(z) for z in parts] == [4225, 704, 705, 1409]
    assert pd.concat(parts).customerID.nunique() == 7043
    assert all(abs(z.Churn.eq("Yes").mean() - 0.265) < 0.002 for z in parts)


def test_zero_month():
    raw = pd.read_csv(RAW)
    empty = raw[raw.TotalCharges.str.strip() == ""]
    assert len(empty) == 11 and empty.tenure.eq(0).all()
    assert validate(empty).TotalCharges.eq(0).all()


@pytest.mark.parametrize(
    "field,bad",
    [
        ("Contract", "unknown"),
        ("tenure", -0.5),
        ("TotalCharges", " "),
        ("MonthlyCharges", np.inf),
        ("SeniorCitizen", 2),
        ("customerID", "=123"),
        ("PhoneService", "No"),
    ],
)
def test_invalid(field, bad):
    row = pd.read_csv(RAW).iloc[[1]].copy()
    row[field] = bad
    with pytest.raises(ValueError):
        validate(row)


def test_fitted_scope(bundle):
    x, _ = load("train")
    ct = bundle["base"][1]
    names = ct.get_feature_names_out()
    assert not any(
        n.startswith(("Churn", "gender", "customerID", "SeniorCitizen")) for n in names
    )
    np.testing.assert_allclose(
        ct.named_transformers_["num"].mean_, engineer(x)[ct.transformers_[0][2]].mean()
    )


def test_batch(bundle):
    x, _ = load("val")
    p = score(bundle, x)
    np.testing.assert_allclose(
        score(bundle, x.iloc[[4]].assign(Churn="Yes")).probability,
        p.probability.iloc[4],
    )
    assert np.array_equal(
        p.contact,
        (p.probability >= bundle["threshold"]) & (p.probability * value(x) > COST),
    )
    assert p.dropna().sort_values("priority").expected_net.is_monotonic_decreasing
    assert p.probability.between(0, 1).all()


def test_saved_metrics_and_shap(bundle):
    x, y = load("test")
    sv, _ = explain(bundle, x.head())
    assert len(sv) == 5
    metrics = json.loads(Path("reports/test.json").read_text())
    assert metrics["brier"] == pytest.approx(
        ((score(bundle, x).probability - y) ** 2).mean()
    )


def test_streamlit():
    app = AppTest.from_file("app.py", default_timeout=45).run()
    assert not app.exception
    assert len(app.radio[0].options) == 4
    app.radio[0].set_value("Model evidence").run()
    assert not app.exception
    app.radio[0].set_value("Account review").run()
    app.number_input[0].set_value(2).run()
    assert not app.exception and len(app.metric) == 3
