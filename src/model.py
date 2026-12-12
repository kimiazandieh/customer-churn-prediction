"""Fold-local feature construction and candidate estimators."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import VarianceThreshold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.data import CATS, NUM, SEED, SERVICES


def engineer(x: pd.DataFrame) -> pd.DataFrame:
    """Derive historical spend and service depth using one account at a time."""
    avg = x.TotalCharges / x.tenure.clip(lower=1)
    return x.assign(
        addons=x[SERVICES].eq("Yes").sum(axis=1),
        new_account=(x.tenure <= 6).astype(int),
        price_gap=(x.MonthlyCharges - avg).where(x.tenure > 0, 0),
    )


def pipeline(estimator):
    # Exclude gender and senior status from prediction, retain for audit.
    columns = ColumnTransformer(
        [
            ("num", StandardScaler(), NUM + ["addons", "new_account", "price_gap"]),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                [c for c in CATS if c != "gender"],
            ),
        ],
        verbose_feature_names_out=False,
    )
    return make_pipeline(
        FunctionTransformer(engineer),
        columns,
        VarianceThreshold().set_output(transform="pandas")
        if type(estimator).__name__ == "LGBMClassifier"
        else VarianceThreshold(),
        estimator,
    )


def candidates() -> dict:
    from catboost import CatBoostClassifier
    from lightgbm import LGBMClassifier
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier
    from xgboost import XGBClassifier

    seed = {"random_state": SEED}
    return {
        "Dummy": (DummyClassifier(), {}),
        "Logistic": (
            LogisticRegression(max_iter=1000, **seed),
            {"C": [0.01, 0.1, 1, 10], "class_weight": [None, "balanced"]},
        ),
        "KNN": (
            KNeighborsClassifier(),
            {"n_neighbors": [11, 31, 61], "weights": ["uniform", "distance"]},
        ),
        "Tree": (
            DecisionTreeClassifier(**seed),
            {"max_depth": [3, 5, 8], "min_samples_leaf": [15, 50]},
        ),
        "Forest": (
            RandomForestClassifier(n_estimators=100, **seed),
            {"max_depth": [6, 12, None], "min_samples_leaf": [3, 10]},
        ),
        "SVM": (SVC(**seed), {"C": [0.1, 1, 3], "gamma": ["scale", 0.01]}),
        "GradientBoosting": (
            GradientBoostingClassifier(**seed),
            {"n_estimators": [60, 120], "max_depth": [1, 2, 3]},
        ),
        "XGBoost": (
            XGBClassifier(n_jobs=1, **seed),
            {
                "n_estimators": [60, 120],
                "max_depth": [2, 4],
                "learning_rate": [0.05, 0.1],
            },
        ),
        "LightGBM": (
            LGBMClassifier(n_jobs=1, verbosity=-1, **seed),
            {"num_leaves": [5, 10, 20], "learning_rate": [0.03, 0.1]},
        ),
        "CatBoost": (
            CatBoostClassifier(
                verbose=False,
                allow_writing_files=False,
                thread_count=1,
                iterations=130,
                **seed,
            ),
            {"depth": [3, 5, 7], "learning_rate": [0.04, 0.1]},
        ),
    }
