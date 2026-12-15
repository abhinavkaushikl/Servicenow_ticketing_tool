<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/banner-light.svg">
    <img alt="ITSM SLA Breach Prediction" src="assets/banner-dark.svg">
  </picture>
</p>

<p align="center">
  <img src="assets/badges/tickets.svg" alt="50,000 ticket rows">
  <img src="assets/badges/models.svg" alt="RandomForest + XGBoost">
  <img src="assets/badges/balance.svg" alt="SMOTE">
  <img src="assets/badges/breachrate.svg" alt="20% breach rate">
</p>

<p align="center"><b>
  <a href="#what-this-is">What this is</a> ·
  <a href="#the-feature-pipeline">Feature pipeline</a> ·
  <a href="#run-it">Run it</a> ·
  <a href="#model-training--evaluation">Model training</a> ·
  <a href="#status--whats-not-wired-up-yet">Status</a> ·
  <a href="#project-layout">Layout</a>
</b></p>

Service ITSM tool for ticketing management — specifically, a feature
pipeline and model-training kit that predicts whether a ServiceNow-style
support ticket will **breach its SLA**, from a 50,000-row ITSM ticket
dataset.

## What this is

An ITSM team logs tickets with a priority, a due date and an SLA target. Of
the 50,000 tickets in [`data/raw/`](data/raw/), **20% breach their SLA**
(10,000 of 50,000) — an imbalance the pipeline corrects for with SMOTE
before anything gets trained.

<table>
<tr>
<td width="50%" valign="top">

**🧹 Null-safe**

High-null columns are dropped; categoricals fill with mode, numerics with
median. (`features/Missing_null_pipeline.py`)

</td>
<td width="50%" valign="top">

**⏱ ITSM-aware time features**

Business hours, weekend, month-end, and cyclical hour/day/month
encodings, plus real resolution and breach-hour math.
(`features/handletimeseriesdata.py`)

</td>
</tr>
<tr>
<td width="50%" valign="top">

**🔢 Strategy-logged encoding**

Every column gets one of four strategies — already-engineered, numeric,
one-hot, or label — and the choice is printed, not hidden.
(`features/Encodingfeatures.py`)

</td>
<td width="50%" valign="top">

**⚖️ Leak removal + SMOTE**

Columns that name the target (`resolution`, `sla`, `csat`, `mttr`, ...)
are dropped before training, then SMOTE balances the classes.
(`features/leakageandsmote.py`)

</td>
</tr>
</table>

## The feature pipeline

```
raw ticket (CSV, 35 cols)
   → null handling              drop >70%-null cols, fill the rest
   → time-series features       business hours, weekend/month-end, cyclical sin/cos
   → categorical encoding       one-hot (≤10 uniques) or label (>10 uniques)
   → leak removal + SMOTE       drop target-adjacent columns, balance classes
```

This is exactly what [`Sla_breach_training_pipeline.py`](Sla_breach_training_pipeline.py)
runs, in order, in `full_feature_pipeline()`. Each stage is its own small
class under [`features/`](features/), so it's also usable on its own:

```python
from features.Missing_null_pipeline import DataProcessor
from features.handletimeseriesdata import TimeSeriesProcessor
from features.Encodingfeatures import FeatureEncoder
from features.leakageandsmote import LeakyFeatureRemover, SMOTEHandler
```

<details>
<summary><b>What the time-series step actually derives</b></summary>

From every detected datetime column (`created_date`, `resolved_date`,
`due_date`, ...): year/month/day/hour/minute, day-of-week, week, quarter,
`is_weekend`, `is_monday`, `is_friday`, `is_business_hours` (9–17 on a
weekday), `is_month_end`, a time-of-day bucket, and cyclical `sin`/`cos`
pairs for hour, day-of-week and month.

Where a creation/resolution/due pair exists, it also derives
`resolution_time_hours`, `first_response_time_hours`, `time_to_due_hours`,
and — the actual label logic — `sla_breached` = resolution occurred after
the due date, with `sla_breach_hours` measuring the overrun.

</details>

## Run it

```bash
pip install pandas numpy scikit-learn imbalanced-learn xgboost mlflow joblib pyyaml
python Sla_breach_training_pipeline.py
```

This runs null handling → time features → encoding → leak removal + SMOTE
on [`data/raw/itsm_sla_tickets_dataset_extended.csv`](data/raw/itsm_sla_tickets_dataset_extended.csv),
writing the encoded intermediate to `data/processed/encoded_data.csv`, and
returns a balanced `(X, y)` ready for training.

> There's no `requirements.txt` pinned yet — the list above is every import
> the pipeline and training modules actually use.

## Model training & evaluation

Two more modules exist, independent of the feature pipeline, for the next
step:

* **[`models/Modeltraining_sla_breach.py`](models/Modeltraining_sla_breach.py)** —
  `ModelTrainer` wraps a `RandomForestClassifier` or an `XGBClassifier`
  behind one interface, with a `GridSearchCV` over a real parameter grid
  for each (tree depth/count and `class_weight` for the forest;
  depth/learning-rate/subsampling for XGBoost), scored on `f1`.
* **[`evaluation/model_evaluation/evaluation.py`](evaluation/model_evaluation/evaluation.py)** —
  `evaluate_and_save_best_model()` prints a classification report and
  confusion matrix, scores by ROC-AUC (falling back to accuracy if
  `predict_proba` isn't available), and only overwrites the saved model
  file if the new score actually beats the current best.

```python
from models.Modeltraining_sla_breach import ModelTrainer
from evaluation.model_evaluation.evaluation import evaluate_and_save_best_model

trainer = ModelTrainer(model_type="rf")   # or "xgb"
model = trainer.train_with_gridsearch(X_train, y_train)
evaluate_and_save_best_model(model, X_test, y_test, "models/best_model.joblib")
```

Experiment runs are tracked with **MLflow** — see [`mlruns/`](mlruns/) for
examples already logged (params, metrics, run names, git commit tags).

## Status — what's not wired up yet

In the spirit of not overstating what's done: the dashed segment in the
diagram above is dashed on purpose.

* `full_feature_pipeline()` in `Sla_breach_training_pipeline.py` stops at
  the balanced `(X, y)` — it does **not** call `ModelTrainer` or
  `evaluate_and_save_best_model` yet. Training is a separate, manual step
  today (see the snippet above).
* [`config/config.yaml`](config/config.yaml) has local Windows paths
  (`C:/Users/...`) from the original author's machine — update it (or pass
  paths directly) before relying on `utils/confighandler.py` /
  `utils/dataloader.py`. The pipeline script itself reads
  `data/raw/itsm_sla_tickets_dataset_extended.csv` directly, so it doesn't
  need the config to run.
* `requirements.txt` is currently empty; see **Run it** above for the real
  dependency list.
* [`notebooks/SLAbreach.ipynb`](notebooks/SLAbreach.ipynb) holds exploratory
  work and the fitted encoders (`categorical_encoders.pkl`,
  `label_encoders.pkl`) referenced nowhere else yet.

## Project layout

```
Sla_breach_training_pipeline.py   the wired entry point (null → time → encode → SMOTE)
features/
  Missing_null_pipeline.py        DataProcessor — drop/fill
  handletimeseriesdata.py         TimeSeriesProcessor — ITSM time features
  Encodingfeatures.py             FeatureEncoder — per-column strategy
  leakageandsmote.py              LeakyFeatureRemover, SMOTEHandler
models/
  Modeltraining_sla_breach.py     ModelTrainer (RF / XGBoost, grid search)
evaluation/model_evaluation/
  evaluation.py                   evaluate_and_save_best_model
utils/
  confighandler.py                ConfigReader (reads config/config.yaml)
  dataloader.py                   DataLoader (path-based CSV loading)
data/
  raw/                            the 50,000-row source dataset
  processed/                      intermediate CSVs the pipeline writes
mlruns/                            MLflow experiment tracking data
notebooks/                        exploratory notebook + fitted encoders
config/config.yaml                 data/model/log paths (needs updating — see Status)
```

---

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/footer-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/footer-light.svg">
    <img alt="" src="assets/footer-dark.svg">
  </picture>
</p>
