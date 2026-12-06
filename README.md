# Diabetes Risk Screening with NHANES

**Can routine survey and lab measurements flag people at risk of diabetes before a diagnosis?**

Millions of Americans have diabetes without knowing it. A cheap screening model, built only on data that a basic check-up already collects, could tell clinics who to test first.

This team project (USF, ISM 6251) uses a **2,277-respondent subset of the CDC's National Health and Nutrition Examination Survey (NHANES 2013-2014)**: age, gender, BMI, physical activity, fasting glucose, oral glucose tolerance and insulin.

## Why the scores look modest

The dataset is **heavily imbalanced**: most respondents do not have diabetes. We chose to score models with a **macro average**, which weights the small diabetic class as much as the large healthy one. Weighted averages would have looked far better, but they would mostly reward predicting "healthy". For a screening tool, **recall** (not missing someone at risk) matters most.

## Results

Validation set, before tuning:

| Model | F1 (macro) | Recall (macro) | ROC AUC |
|---|---|---|---|
| **Logistic Regression** | **0.338** | **0.599** | **0.826** |
| Random Forest | 0.327 | 0.333 | 0.795 |
| XGBoost | 0.326 | 0.330 | 0.726 |
| SVM | 0.299 | 0.522 | n/a |
| KNN | 0.327 | 0.333 | 0.459 |

Logistic Regression was tuned (with `class_weight='balanced'`) and then scored once on the untouched test set:

| Final model (test set) | F1 | Recall | ROC AUC |
|---|---|---|---|
| Logistic Regression | 0.33 | 0.52 | 0.66 |

## What we would tell a clinic

- Use the model as a **first-pass screen** to flag high-risk patients for proper testing, never as a diagnosis.
- Recall dropped from validation to test, so the next step is **resampling** (SMOTE, undersampling) and more features before any real use.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook notebooks/diabetes_risk_nhanes.ipynb
```

The data loads directly from the UCI repository via `ucimlrepo` (dataset 887).

---

Team project, USF ISM 6251 · [Tasnim Shairy](https://github.com/tshairy) · Python · scikit-learn · imbalanced classification
