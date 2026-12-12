"""Tune ranking on training folds, calibrate and freeze the campaign."""

import json
import logging
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, learning_curve

from src.data import SEED, load
from src.model import candidates, pipeline
from src.policy import COST, value


def main() -> None:
    x, y = load("train")
    a, b = load("cal")
    v, w = load("val")
    cv = StratifiedKFold(4, shuffle=True, random_state=SEED)
    rows = []
    fitted = {}
    for name, (est, params) in candidates().items():
        logging.getLogger(__name__).info("Fitting %s", name)
        pipe = pipeline(est)
        key = pipe.steps[-1][0]
        start = time.perf_counter()
        search = RandomizedSearchCV(
            pipe,
            {key + "__" + k: z for k, z in params.items()},
            n_iter=4 if params else 1,
            cv=cv,
            scoring={"ap": "average_precision", "auc": "roc_auc"},
            refit="ap",
            return_train_score=True,
            random_state=SEED,
            error_score="raise",
        ).fit(x, y)
        seconds = time.perf_counter() - start
        base = search.best_estimator_
        model = CalibratedClassifierCV(FrozenEstimator(base), method="sigmoid").fit(
            a, b
        )
        fitted[name] = (base, model)
        p = model.predict_proba(v)[:, 1]
        r, i = search.cv_results_, search.best_index_
        rows.append(
            {
                "model": name,
                "train_ap": r["mean_train_ap"][i],
                "cv_ap": search.best_score_,
                "sd": r["std_test_ap"][i],
                "cv_auc": r["mean_test_auc"][i],
                "seconds": seconds,
                "val_ap": average_precision_score(w, p),
                "val_brier": brier_score_loss(w, p),
                "params": json.dumps(search.best_params_),
            }
        )
        pd.DataFrame(rows).to_csv("reports/comparison.csv", index=False)
    table = pd.DataFrame(rows).set_index("model")
    # Shortlist competitive rankers, then minimize probability error for EV.
    name = table[table.cv_ap >= table.cv_ap.max() - 0.01].val_brier.idxmin()
    base, model = fitted[name]
    logging.getLogger(__name__).info("Selected %s", name)
    sizes, tr, va = learning_curve(
        base,
        x,
        y,
        cv=cv,
        scoring="average_precision",
        train_sizes=[0.15, 0.35, 0.6, 0.8, 1.0],
        shuffle=True,
        random_state=SEED,
    )
    pd.DataFrame({"n": sizes, "train": tr.mean(1), "validation": va.mean(1)}).to_csv(
        "reports/learning.csv", index=False
    )
    p = model.predict_proba(v)[:, 1]
    curve = []
    for t in np.arange(101) / 100:
        mask = (p >= t) & (p * value(v) > COST)
        curve.append(
            {
                "threshold": t,
                "contacts": mask.sum(),
                "net": ((w.to_numpy() * value(v) - COST) * mask).sum(),
            }
        )
    grid = pd.DataFrame(curve)
    grid.to_csv("reports/policy.csv", index=False)
    t = float(grid.loc[grid.net.idxmax(), "threshold"])
    joblib.dump(
        {"name": name, "model": model, "base": base, "threshold": t},
        "models/churn.joblib",
        compress=3,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
