# Loan Default Prediction

Predict whether a loan applicant will **default** on their loan, and serve the model
through a basic prediction API.

This is **checkpoint-2** of the `ml-checkpoints` repo — an end-to-end ML project covering
data preprocessing, feature engineering, model comparison, cost-aware evaluation, and
deployment.

---

## Problem

Given an applicant's profile (age, income, loan amount, credit score, employment, etc.),
predict the probability that they will default (`Default = 1`) versus repay (`Default = 0`).

The dataset is **imbalanced** — only **11.6%** of loans default — and the two error types
have very different real-world costs, so the project treats evaluation as a **business
decision**, not just an accuracy score.

---

## Dataset

`data/Loan_default.csv` — 255,347 rows, 16 features + target. No missing values.

| Group | Columns |
|---|---|
| Numeric | `Age, Income, LoanAmount, CreditScore, MonthsEmployed, NumCreditLines, InterestRate, LoanTerm, DTIRatio` |
| Binary (Yes/No) | `HasMortgage, HasDependents, HasCoSigner` |
| Categorical | `Education, EmploymentType, MaritalStatus, LoanPurpose` |
| Identifier (dropped) | `LoanID` |
| Target | `Default` (0 / 1) |

---

## Approach

### 1. Preprocessing
- Split **before** any transformation (stratified 80/20) to prevent **data leakage**.
- A single scikit-learn `Pipeline` + `ColumnTransformer` handles everything, fit on train only:
  - Numeric → median imputation → `StandardScaler`
  - Categorical → most-frequent imputation → `OneHotEncoder(drop="if_binary", handle_unknown="ignore")`
- The imputers and `handle_unknown="ignore"` also make the model robust to incomplete or
  unseen inputs at serving time.

### 2. Feature engineering
Four ratio features encode affordability and risk more directly than the raw columns:

| Feature | Definition | Correlation with default |
|---|---|---|
| `TotalDebtBurden` | `LoanToIncome × InterestRate` | **+0.215** (strongest in dataset) |
| `LoanToIncome` | `LoanAmount / Income` | **+0.178** |
| `IncomePerCreditLine` | `Income / NumCreditLines` | −0.077 |
| `LoanAmountPerMonth` | `LoanAmount / LoanTerm` | +0.053 |

The two engineered ratios became the **strongest predictors in the whole dataset**,
outperforming every raw feature.

### 3. Model comparison
Five model families were trained on identical footing (with imbalance handling) and compared by AUC:

| Model | AUC (raw) | AUC (with FE) |
|---|---|---|
| **Logistic Regression** | 0.7532 | **0.7616** ← chosen |
| LightGBM | 0.7521 | 0.7538 |
| Random Forest | 0.7479 | 0.7471 |
| Decision Tree | 0.7231 | 0.7352 |
| XGBoost | 0.7223 | 0.7229 |

**The simplest model won.** This data carries mostly *linear* signal, so Logistic Regression
— fast, interpretable, and easy to deploy — beat the tree/boosting models. Feature engineering
helped the linear models most (they can't construct ratios themselves; trees already approximate them).

### 4. Evaluation (cost-aware)
Accuracy is misleading here — a do-nothing model that always predicts "no default" scores 88.4%.
Instead the project reports **AUC-ROC, precision, recall, and F1**, and tunes the **decision
threshold** to the business cost of errors:

- **False Negative** (approve a bad loan) ≈ **$50,000** (lost principal)
- **False Positive** (deny a good loan) ≈ **$5,000** (lost profit)

Sweeping thresholds to minimise total cost gives an optimal cutoff of **0.44** (below the naive
0.50). At 0.44 the model catches **~78%** of defaulters (up from 70% at 0.50), trading a little
precision for materially fewer costly missed defaults.

### 5. Deployment
The final pipeline (feature engineering + preprocessing + classifier) is saved with `joblib`
alongside its tuned threshold, and served via a **FastAPI** endpoint.

---

## Final model

- **Logistic Regression** with `class_weight="balanced"` on the engineered feature set
- **AUC-ROC: 0.7616**
- **Decision threshold: 0.44** (cost-optimised, saved with the model)

---

## Project structure

```
loan_default_prediction/
├── data/
│   └── Loan_default.csv          # raw dataset
├── notebooks/
│   └── loan_default.ipynb        # full EDA → preprocessing → modelling → evaluation
├── models/
│   └── loan_default_model.joblib # saved pipeline + threshold + expected columns
├── api/
│   ├── __init__.py
│   ├── features.py               # add_engineered_features (importable by model + API)
│   ├── schema.py                 # Pydantic request schema (input validation)
│   └── main.py                   # FastAPI app: /predict endpoint
├── pyproject.toml                # dependencies
└── uv.lock                       # pinned versions (reproducible env)
```

---

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
cd loan_default_prediction
uv sync          # creates .venv and installs pinned dependencies
```

## Run the notebook

```bash
uv run jupyter lab
```
Open `notebooks/loan_default.ipynb`. It runs top-to-bottom in a fresh environment
(paths are resolved from the project root, so the working directory doesn't matter).

> Note: model training uses `n_jobs=1` on the tree models to stay within memory on typical
> machines. Increase to `-1` for speed if you have RAM to spare.

## Run the API

From the **project root**:

```bash
uv run uvicorn api.main:app --reload --port 8001
```

Then open the interactive docs at **http://127.0.0.1:8001/docs**.

### Endpoints
| Method | Path | Purpose |
|---|---|---|
| `GET`  | `/`        | Health check (returns status + active threshold) |
| `POST` | `/predict` | Predict default risk for one applicant |

### Example request

```bash
curl -X POST http://127.0.0.1:8001/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Age": 35, "Income": 60000, "LoanAmount": 150000, "CreditScore": 640,
    "MonthsEmployed": 48, "NumCreditLines": 3, "InterestRate": 14.5,
    "LoanTerm": 36, "DTIRatio": 0.45, "Education": "Bachelor'\''s",
    "EmploymentType": "Full-time", "MaritalStatus": "Married",
    "HasMortgage": "Yes", "HasDependents": "Yes", "LoanPurpose": "Home",
    "HasCoSigner": "No"
  }'
```

### Example response

```json
{
  "default_probability": 0.4146,
  "threshold_used": 0.44,
  "prediction": "No Default",
  "risk_level": "Low"
}
```

The API applies the **cost-tuned 0.44 threshold** (loaded from the saved artifact), so its
decisions match the business-optimised operating point, not the naive 0.5 default.

---

## Key takeaways

- **Split before transforming** — the discipline that prevents data leakage.
- **Baseline first** — a simple model gave the target to beat; nothing complex actually beat it.
- **Accuracy is the wrong metric** on imbalanced, asymmetric-cost problems — use AUC, recall, and a
  cost-tuned threshold.
- **Feature engineering pays off most for simpler models** — the engineered ratios became the top
  predictors and lifted the linear model the most.
- **A saved model must be self-contained and importable** — custom functions live in a real module,
  and the pipeline bundles preprocessing + threshold so serving matches training exactly.
