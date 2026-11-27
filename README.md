# Heart Disease Prediction (PRCP-1016)

Machine-learning project that predicts the presence of heart disease from 13 clinical measurements, and recommends how a hospital can use the predictions for early detection. Built as a DataMites capstone project (Healthcare domain).

> **Disclaimer:** this is a decision-support prototype trained on a small research dataset. It is not a diagnostic tool and must not replace clinical judgement.

## Problem Statement
1. Prepare a complete data analysis report on the given data.
2. Build a model that predicts potential heart disease using machine learning.
3. Suggest how the hospital can use the predictions to detect heart disease early and prevent life-threatening events.

Deliverables, all in one notebook: EDA report, models, model comparison report, report on challenges faced, and hospital suggestions.

## Dataset
- Source: DataMites project link (`PRCP-1016-HeartDieseasePred.zip`), downloaded automatically by the notebook.
- About 180 patients, 13 features plus a random `patient_id` and the target `heart_disease_present` (0 = no, 1 = yes).

| Feature | Type |
|---|---|
| age, resting_blood_pressure, serum_cholesterol_mg_per_dl, max_heart_rate_achieved | numeric |
| oldpeak_eq_st_depression | numeric (float) |
| num_major_vessels | numeric (0-3) |
| thal, chest_pain_type, resting_ekg_results, slope_of_peak_exercise_st_segment | categorical |
| sex, fasting_blood_sugar_gt_120_mg_per_dl, exercise_induced_angina | binary |

## Approach
1. **EDA:** integrity checks, target balance, distributions by target, categorical disease rates, correlation, statistical tests (Mann-Whitney, chi-square), mutual information, outlier detection.
2. **Preprocessing (inside a scikit-learn pipeline, so there is no leakage):** median/most-frequent imputation, standard scaling for numeric features, one-hot encoding for categorical features, `patient_id` dropped.
3. **Split:** 80/20 stratified train/test. The test set is used only for the final evaluation.
4. **Model comparison:** repeated stratified 5-fold cross-validation (3 repeats) on the training data.
5. **Tuning:** grid search optimising ROC-AUC, training data only.
6. **Selection:** best model chosen by cross-validated ROC-AUC (not by test score).
7. **Clinical threshold:** chosen from out-of-fold training predictions to reach at least 90% sensitivity.
8. **Explainability and fairness:** permutation importance, and subgroup performance by sex and age band.
9. **Uncertainty:** bootstrap 95% confidence intervals, since the test set is tiny.

## Models compared
Logistic Regression, KNN, SVM (RBF), Naive Bayes, Decision Tree, Random Forest, Gradient Boosting, and XGBoost (optional, if installed).

## Results
Run the notebook and fill in this table from section 13 ("Model Comparison Report"):

| Model | CV ROC-AUC | Test accuracy | Test recall | Test ROC-AUC |
|---|---|---|---|---|
| _best model_ | | | | |

**Recommended model:** _fill in after running_

Because the dataset is small, treat differences between top models as approximate (see the bootstrap intervals in the notebook).

## Repository structure
```
.
├── PRCP_1016_Heart_Disease_Prediction.ipynb   # full analysis (run this)
├── requirements.txt
├── README.md
├── data_heart/          # created on first run (downloaded data, git-ignored)
└── models/              # created on first run (saved model, git-ignored)
```

## How to run
```bash
# 1. (optional) create a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

# 2. install dependencies
pip install -r requirements.txt

# 3. open the notebook
jupyter notebook PRCP_1016_Heart_Disease_Prediction.ipynb
```
In Jupyter choose **Kernel -> Restart & Run All**. The notebook downloads the dataset into `data_heart/` and saves the best model to `models/heart_disease_model.joblib`. If the download fails (no internet), download the ZIP from the link in the notebook and place it in `data_heart/`.

### Predicting for a new patient
```python
result = predict_patient({
    "slope_of_peak_exercise_st_segment": 2, "thal": "reversible_defect",
    "resting_blood_pressure": 140, "chest_pain_type": 4, "num_major_vessels": 1,
    "fasting_blood_sugar_gt_120_mg_per_dl": 0, "resting_ekg_results": 2,
    "serum_cholesterol_mg_per_dl": 250, "oldpeak_eq_st_depression": 1.5,
    "sex": 1, "age": 58, "max_heart_rate_achieved": 140, "exercise_induced_angina": 1,
})
# {'probability_of_heart_disease': ..., 'triage': ..., 'threshold_used': ...}
```

## Hospital recommendations (summary)
1. Use the model for triage and screening, with a clinician reviewing every decision.
2. Record the most influential inputs consistently and digitally.
3. Use risk tiers to prioritise follow-up tests and appointments.
4. Run prevention programmes targeting blood pressure, cholesterol, blood sugar, smoking and inactivity.
5. Validate on the hospital's own patients and run a prospective pilot before relying on it.
6. Monitor performance, retrain, and protect patient privacy.
7. Collect larger, multi-site data that includes women and younger patients.

Full details are in section 14 of the notebook.

## Limitations
- Small dataset (about 180 patients) from a single source, with no external validation.
- A tiny test set, so metrics have wide confidence intervals.
- The model works from tests that have already been performed; it does not replace them.

## Tech stack
Python, pandas, NumPy, SciPy, scikit-learn, matplotlib, seaborn, joblib, Jupyter (optional: XGBoost).

## Author
_Your name_ | DataMites Capstone Project PRCP-1016
