# Working on this repository

Use Python 3.12 and run modules from the root. Follow README.md for the full rebuild. Keep the repository private and work on a review branch. Keep account rows, local predictions, credentials and joblib files out of Git. Load only trusted models.

Keep EDA on train. Keep learned transforms inside the CV pipeline. Use cal for the frozen sigmoid, val for model choice and policy, and test for locked evaluation. Any new iteration informed by these test results needs fresh evaluation data. Rebuild reports and notebooks after changes. If the winner changes, adapt src/explain.py and verify additivity. Document any change to financial assumptions in the UI and report. Run python -m pytest -q before proposing changes.
