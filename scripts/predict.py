"""Batch inference from the repository root."""

import argparse

import joblib
import pandas as pd

from src.policy import score


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("--output", default="predictions.csv")
    args = parser.parse_args()
    try:
        result = score(joblib.load("models/churn.joblib"), pd.read_csv(args.input))
        result.to_csv(args.output, index=False)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
