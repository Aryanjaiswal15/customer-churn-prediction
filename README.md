<div align="center">

# Customer Churn Prediction

### Find the customers who are about to leave, before they do.

An end-to-end machine learning project that predicts telecom customer churn using Python and scikit-learn: data cleaning, exploratory analysis, a preprocessing pipeline, model comparison and evaluation.

![Python](https://img.shields.io/badge/Python-3.10+-3776ab?logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-data-150458?logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-f7931e?logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-charts-11557c)
![Status](https://img.shields.io/badge/status-complete-2e7d32)

[Problem](#the-problem) • [Dataset](#dataset) • [Workflow](#workflow) • [Results](#results) • [Findings](#key-findings) • [Run it](#getting-started) • [Roadmap](#roadmap)

</div>

---


---

## The Problem

Winning a new customer usually costs far more than keeping an existing one. A telecom company that can spot customers likely to leave can offer them a better plan, a call or a discount **in time**.

This project answers two questions:

1. **Who is likely to churn?** A model that scores each customer.
2. **Why?** Patterns in contract type, tenure and support calls that a retention team can act on.

---

## Dataset

5,000 synthetic customers with 5 features and a binary target. About **24.5%** of customers churn.

| Column | Type | Description |
|---|---|---|
| `tenure_months` | numeric | Months as a customer (1 to 72) |
| `contract` | categorical | Month-to-month, One year, Two year |
| `internet_service` | categorical | Fiber, DSL, None |
| `monthly_charges` | numeric | Monthly bill. **100 values are missing on purpose** |
| `support_calls` | numeric | Number of support calls |
| `churn` | target | 1 = customer left, 0 = stayed |

Missing values are included deliberately so the project shows real cleaning work.

---

## Workflow

```mermaid
flowchart LR
    A["Generate data<br/>5,000 rows"] --> B["Explore (EDA)<br/>charts + churn rates"]
    B --> C["Preprocess<br/>impute · scale · encode"]
    C --> D["Train 2 models<br/>LogReg · Random Forest"]
    D --> E["5-fold CV<br/>pick best model"]
    E --> F["Evaluate on<br/>20% held-out test set"]
```

1. **Data generation:** `src/generate_data.py` creates the dataset, with churn probability driven by the features plus randomness.
2. **Exploratory analysis:** `src/eda.py` prints a summary and saves churn-rate charts.
3. **Preprocessing:** median imputation and scaling for numbers, one-hot encoding for categories, all inside a scikit-learn `Pipeline`.
4. **Modelling:** Logistic Regression and Random Forest, both with `class_weight="balanced"` to handle the 75/25 class imbalance.
5. **Model selection:** the best model is chosen by **5-fold cross-validation on the training data**, not by the test set.
6. **Evaluation:** accuracy, precision, recall, F1 and ROC-AUC on a stratified 20% test set.

**Why a Pipeline?** Imputation and scaling are fitted only on training folds, which prevents **data leakage** from the test set.

---

## Results

| Model | CV ROC-AUC | Accuracy | Precision | Recall | F1 | Test ROC-AUC |
|---|---|---|---|---|---|---|
| **Logistic Regression** | **0.795** | 0.723 | 0.461 | 0.767 | 0.576 | **0.817** |
| Random Forest | 0.779 | 0.710 | 0.446 | 0.751 | 0.559 | 0.806 |

**Best model: Logistic Regression** (highest cross-validated ROC-AUC).

<div align="center">

![Confusion matrix](images/confusion_matrix.png)

</div>

On the 1,000-customer test set, the model:

- **Caught 188 of 245 churners** (recall 77%)
- **Missed 57 churners**
- **Wrongly flagged 220 loyal customers** (precision 46%)

**How to read this:** a model that predicts "nobody churns" would score about **75.5% accuracy** while finding no one, so accuracy alone is misleading here. Recall and ROC-AUC matter more. In retention work, missing a churner is often costlier than sending an unnecessary offer, so favouring recall is a reasonable trade-off. The threshold can be tuned to shift this balance.

---

## Key Findings

| Factor | Churn rate |
|---|---|
| **Month-to-month contract** | 35.8% |
| One-year contract | 13.2% |
| **Two-year contract** | 6.8% |
| **First year of tenure (0 to 12 months)** | 40.8% |
| 13 to 24 months | 31.8% |
| 25 to 48 months | 24.0% |
| **After four years (49 to 72 months)** | 13.9% |
| No support calls | 17.7% |
| Five support calls | 42.7% |

- **Contract type is the strongest signal.** Month-to-month customers churn about 5 times as often as two-year customers.
- **The first year is the danger zone.** Churn falls steadily as customers stay longer.
- **Repeated support calls are a warning sign.** Churn climbs with every extra call.

<div align="center">

![Churn by contract](images/churn_by_contract.png)
![Churn by tenure](images/churn_by_tenure.png)
![Churn by support calls](images/churn_by_support_calls.png)

</div>

**Suggested business actions:** offer incentives to move month-to-month customers onto longer contracts, run onboarding and check-ins during the first year, and escalate customers who contact support repeatedly.

---

## Getting Started

**Prerequisites:** Python 3.10 or newer.

```bash
git clone https://github.com/Aryanjaiswal15/customer-churn-prediction.git
cd customer-churn-prediction
pip install -r requirements.txt

python src/generate_data.py   # creates data/churn.csv
python src/eda.py             # prints summary, saves charts to images/
python src/train.py           # trains models, prints results, saves confusion matrix
```

Results are reproducible: all random seeds are fixed (`42`).

---

## Project Structure

```
customer-churn-prediction/
├── data/
│   └── churn.csv              # synthetic dataset (5,000 rows)
├── src/
│   ├── generate_data.py       # builds the dataset
│   ├── eda.py                 # exploratory analysis and charts
│   └── train.py               # preprocessing, models, evaluation
├── images/                    # charts and results.csv
├── requirements.txt
└── README.md
```

---

## Tech Stack

| Purpose | Tools |
|---|---|
| Language | Python |
| Data handling | pandas, NumPy |
| Modelling | scikit-learn (Pipeline, ColumnTransformer, LogisticRegression, RandomForestClassifier) |
| Visualisation | Matplotlib |

---

## Limitations

- The data is synthetic, so the patterns are the ones built into the generator and may be cleaner than real-world data.
- Only five features are used. Real churn data usually has many more.
- The decision threshold is the default 0.5 and has not been tuned.
- Hyperparameters were set by hand, not searched.

---

## Roadmap

- [ ] Re-run on a real public dataset (for example, Telco Customer Churn on Kaggle)
- [ ] Hyperparameter tuning with `GridSearchCV`
- [ ] Tune the decision threshold using a precision-recall curve
- [ ] Add feature importance / coefficient analysis
- [ ] Try gradient boosting (XGBoost or LightGBM)
- [ ] Build a Streamlit app that shows churn risk for a customer

---

## Author

**Aryan Jaiswal** · [GitHub](https://github.com/Aryanjaiswal15)
