"""Pinned IBM snapshot, input contract and deterministic partitioning."""

import hashlib
import logging
from pathlib import Path
from urllib.request import urlopen

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
RAW = Path("data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")
DIGEST = "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"
SERVICES = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]
BINARY = ["Yes", "No"]
CATS = {
    "gender": ["Female", "Male"],
    **dict.fromkeys(
        ["Partner", "Dependents", "PhoneService", "PaperlessBilling"], BINARY
    ),
    "MultipleLines": BINARY + ["No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    **dict.fromkeys(SERVICES, BINARY + ["No internet service"]),
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
}
NUM = ["tenure", "MonthlyCharges", "TotalCharges"]
FIELDS = [*CATS, "SeniorCitizen", *NUM]


def validate(frame: pd.DataFrame) -> pd.DataFrame:
    """Reject malformed accounts before transformation. Return canonical predictors."""
    if "customerID" in frame and (
        frame.customerID.isna().any()
        or not frame.customerID.is_unique
        or frame.customerID.astype(str).str.match(r"^\s*[=+@-]").any()
    ):
        raise ValueError("Use unique, nonempty, spreadsheet-safe IDs")
    missing = set(FIELDS) - set(frame)
    if missing or frame.empty:
        raise ValueError(f"Empty input or missing fields {sorted(missing)}")
    x = frame[FIELDS].copy()
    for key, choices in CATS.items():
        if not x[key].isin(choices).all():
            raise ValueError(f"Invalid {key}. Allowed {choices}")
    x["TotalCharges"] = x.TotalCharges.mask(
        x.TotalCharges.astype(str).str.strip().eq("")
    )
    for key in ["SeniorCitizen", *NUM]:
        v = pd.to_numeric(x[key], errors="raise")
        if key == "TotalCharges":
            v = v.mask(v.isna() & (x.tenure == 0), 0)
        if v.isna().any() or not v.between(0, 1e9).all():
            raise ValueError(f"Missing or invalid {key}")
        x[key] = v
    if not x.SeniorCitizen.isin([0, 1]).all() or (x.tenure % 1 != 0).any():
        raise ValueError("Check senior flag and tenure")
    if ((x.PhoneService == "No") != (x.MultipleLines == "No phone service")).any():
        raise ValueError("Check phone and line status")
    for key in SERVICES:
        if ((x.InternetService == "No") != (x[key] == "No internet service")).any():
            raise ValueError(f"Check internet and {key}")
    return x


def prepare() -> None:
    """Check byte integrity before writing any split."""
    body = RAW.read_bytes() if RAW.exists() else urlopen(URL, timeout=45).read()
    if hashlib.sha256(body).hexdigest() != DIGEST:
        raise ValueError("Unexpected IBM snapshot. Verify source and checksum.")
    RAW.write_bytes(body)
    df = pd.read_csv(RAW)
    if (
        df.shape != (7043, 21)
        or set(df) != {"customerID", "Churn", *FIELDS}
        or not df.customerID.is_unique
        or not df.Churn.isin(BINARY).all()
    ):
        raise ValueError("Schema drift")
    validate(df)

    def split(d: pd.DataFrame, p: float):
        return train_test_split(d, test_size=p, stratify=d.Churn, random_state=SEED)

    dev, test = split(df, 0.2)
    train, aux = split(dev, 0.25)
    cal, val = split(aux, 0.5)
    for key, d in {"train": train, "cal": cal, "val": val, "test": test}.items():
        d.to_csv(f"data/processed/{key}.csv", index=False)
        logging.getLogger(__name__).info("%s rows %d", key, len(d))


def load(name: str) -> tuple[pd.DataFrame, pd.Series]:
    d = pd.read_csv(f"data/processed/{name}.csv")
    return validate(d), d.Churn.eq("Yes").astype(int)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    prepare()
