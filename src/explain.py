"""Tree SHAP on the selected CatBoost pipeline, before sigmoid calibration."""

import numpy as np
import pandas as pd
from catboost import Pool


def explain(bundle: dict, x: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    base = bundle["base"]
    z = base[:-1].transform(x)
    names = base[2].get_feature_names_out(base[1].get_feature_names_out())
    if bundle["name"] != "CatBoost":
        raise ValueError("Refresh the SHAP adapter for this new champion")
    sv = base[-1].get_feature_importance(Pool(z), type="ShapValues", thread_count=1)
    np.testing.assert_allclose(
        sv.sum(axis=1), base[-1].predict(z, prediction_type="RawFormulaVal"), atol=1e-7
    )
    return pd.DataFrame(sv[:, :-1], columns=names), sv[:, -1]
