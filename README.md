# Customer Churn Prediction and Customer Retention Optimization

Which accounts should a telecom team contact when outreach costs money? This project estimates churn risk, ranks eligible accounts by expected net contribution and shows how much the decision depends on intervention effectiveness.

**Held-out results** · 1,409 accounts · CatBoost · **0.846 ROC-AUC** · **0.669 average precision** · **0.136 Brier score**. The proposed campaign flags 669 accounts and reaches 309 of 374 observed churners. Financial results are simulations.

[Technical report](PROJECT_REPORT.md) · [راهنمای فارسی](LEARNING_GUIDE.md) · [Comparison CSV](reports/comparison.csv) · [Test JSON](reports/test.json)

![Local Streamlit portfolio view](docs/dashboard.png)

## Reproduce locally

Use 64-bit Python 3.12. From a GitHub account with access, clone the review branch or download its ZIP and open the extracted directory.

~~~bash
git clone --branch feature/retention https://github.com/kimiazandieh/customer-churn-prediction.git
cd customer-churn-prediction
~~~

**macOS** with Homebrew

~~~bash
brew install python@3.12 libomp
python3.12 -m venv .venv
source .venv/bin/activate
~~~

**Linux** with Python 3.12, venv and libgomp installed (Ubuntu 24.04 example)

~~~bash
sudo apt install python3.12-venv libgomp1
python3.12 -m venv .venv
source .venv/bin/activate
~~~

**Windows PowerShell** with Python 3.12 and the Microsoft Visual C++ x64 runtime

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
~~~

**All platforms** from the repository root

~~~bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
python -m src.data
python -m scripts.explore
python -m scripts.train
python -m scripts.evaluate
python -m pytest -q
python -m jupyter nbconvert --to notebook --execute notebooks/01_train.ipynb notebooks/02_decisions.ipynb --inplace
python -m scripts.predict data/processed/test.csv --output predictions.csv
python -m streamlit run app.py --server.address 127.0.0.1
~~~

Open http://127.0.0.1:8501. Use Portfolio to stress the save rate, Model evidence to inspect ranking, Account review to edit a held-out example and Batch scoring to download a CSV template or score an authorized file. Only load a locally built, trusted joblib. The app reads saved reports, so rerun evaluation after training. For CPU consistency set OMP_NUM_THREADS and OPENBLAS_NUM_THREADS to 1 before running. Direct packages are pinned. Transitive versions and elapsed time can vary. Linux x86-64 uses the CPU XGBoost wheel.

## Architecture and experiment

| Path | Responsibility |
|---|---|
| src/data.py → data/raw and data/processed | Verify the IBM bytes and schema, validate uploads, stratify by label |
| scripts/explore.py + src/plots.py | Training distributions, stratified rates, Wilson intervals, Shapiro–Wilk, chi-square, Mann–Whitney and Benjamini–Hochberg |
| src/model.py + scripts/train.py → models/churn.joblib | Fold-local transformations, randomized search, calibration, choice and threshold |
| src/policy.py + src/explain.py | Expected contribution, eligibility, ranking and CatBoost Tree SHAP |
| scripts/evaluate.py → reports/ | Locked test metrics, plots, permutation importance, subgroup and sensitivity tables |
| scripts/predict.py + app.py | Shared inference for command line and dashboard |
| notebooks/ | Executed training exploration and decision walkthrough |
| tests/ + .github/workflows/test.yml | Input, split, model, scoring and UI checks on rebuild |

The IBM sample describes 7,043 accounts across 21 columns including an ID and a binary last-month churn label. The test set was reserved before target analysis. The remaining split isolates training (4,225), sigmoid calibration (704) and validation (705). Contract type has a strong association with churn (Cramér’s V 0.419). Among month-to-month customers with up to six months of tenure, 54.6% churned in training.

![Contract and billing structure](reports/figures/cohorts.png)

Four-fold stratified search compares a prior baseline, logistic regression, KNN, decision tree, random forest, RBF SVM, gradient boosting, XGBoost, LightGBM and CatBoost. Among models within 0.01 of the best mean AP, the lowest validation Brier wins. At 0.50, accuracy is 80.8% and recall 55.9%. A 0.11 floor plus positive expected net raises recall to 82.6% and reduces precision from 66.3% to 46.2%.

![Model comparison and learning curve](reports/figures/comparison.png)
![Held-out discrimination and calibration](reports/figures/performance.png)

## Data rights and scope

The downloader uses [IBM’s sample](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv). The [Kaggle reference](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) lists “Data files © Original Authors”. The IBM repository has an [Apache 2.0 license](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/LICENSE). Do not infer separate redistribution rights for the data. Review source terms before reuse. Raw, processed and row-level prediction files stay local.

A single cross-section cannot establish temporal generalization or intervention effects. The calibrated model slightly worsened test Brier. Senior accounts have substantially higher false-positive rates. Validate feature timing, test on later cohorts and run a randomized pilot before operational use.
