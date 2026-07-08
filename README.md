# Fair & Explainable Credit Risk Model

A machine learning pipeline that predicts credit risk and audits the resulting model for **interpretability** (SHAP) and **fairness** (Fairlearn), motivated by the EU AI Act's obligations for high-risk AI systems.

## Motivation

Under the EU AI Act (Regulation (EU) 2024/1689), Annex III, point 5(b), AI systems used to evaluate the creditworthiness of natural persons are classified as **high-risk**. This classification brings explainability, bias-testing, and human-oversight obligations that become enforceable from 2 August 2026.

This project treats those two obligations — explainability and bias-testing — as concrete engineering requirements, rather than abstract compliance language, and builds a small end-to-end pipeline that satisfies both.

## Dataset

**Statlog (German Credit Data)**, donated by Prof. Hans Hofmann (1994), UCI Machine Learning Repository.
- 1,000 loan applicants, 20 attributes (7 numerical, 13 categorical)
- Target: `credit_risk` (Good / Bad)
- Includes demographic attributes (`personal_status_sex`, `age`) suitable for a fairness audit

## Project Structure

```
credit-fairness-project/
├── data/
│   └── german_credit.csv
├── notebooks/
│   ├── 01_eda.ipynb                # Exploratory data analysis
│   ├── 02_modeling_shap.ipynb      # Baseline models + SHAP explainability
│   └── 03_fairness_audit.ipynb     # Fairlearn audit + bias mitigation
├── src/
│   └── data_prep.py                # Shared preprocessing (load, encode, split)
├── requirements.txt
├── LICENSE
└── README.md
```

## Methodology

1. **EDA** — class balance, protected-attribute distribution, outcome rates by group
2. **Preprocessing** — one-hot encoding of categorical features; the sensitive attribute (`sex`) is **excluded from model features**, mirroring standard lending practice, and held out separately for fairness evaluation
3. **Baseline models** — Logistic Regression and Random Forest, both trained with class-balanced weighting due to a 700/300 class imbalance
4. **Explainability** — SHAP `TreeExplainer` on the Random Forest, producing global feature-importance and per-prediction attributions
5. **Fairness audit** — Fairlearn `MetricFrame`, Demographic Parity Difference, and Equalized Odds Difference, grouped by sex
6. **Bias mitigation** — Fairlearn `ExponentiatedGradient` with a `DemographicParity` constraint, compared against the unmitigated baseline

## Key Findings

**Model performance:** Random Forest reached ROC-AUC 0.782 (vs. 0.755 for Logistic Regression).

**SHAP:** The strongest predictors were checking-account status, credit history, loan duration, loan amount, and age — all standard, defensible lending signals rather than the sensitive attribute itself.

**Fairness audit:**

| Metric | Baseline | Mitigated |
|---|---|---|
| Accuracy | 0.700 | 0.724 |
| Demographic Parity Difference | 0.0081 | 0.0207 |
| Equalized Odds Difference | 0.0072 | 0.0400 |

The baseline model — trained without the sensitive attribute as a feature — already showed a very small fairness gap between male and female applicants. Applying the mitigation constraint did not reduce this gap further; it slightly increased it while improving accuracy. This is reported as-is rather than framed as a "bias found and fixed" narrative, because that is what the data actually showed.

## Visualizations

**Exploratory data analysis** — class balance and outcome rate by sex:

![EDA overview](notebooks/eda_overview.png)

**Age distribution by credit outcome:**

![Age distribution](notebooks/age_distribution.png)

**SHAP global feature importance** (Random Forest):

![SHAP feature importance](notebooks/shap_feature_importance.png)

**SHAP beeswarm** — direction and magnitude of each feature's effect per prediction:

![SHAP beeswarm](notebooks/shap_beeswarm.png)

**Fairness–accuracy tradeoff**, baseline vs. mitigated model:

![Fairness comparison](notebooks/fairness_comparison.png)

## Limitations

- The test set is small (250 records, ~77 female applicants), so the fairness metrics above carry meaningful sampling uncertainty and should not be read as precise population estimates
- Only `sex` was audited as a protected attribute; `age` and `foreign_worker` status were not formally tested for disparate impact, despite `age` appearing among the top SHAP features
- The dataset is from 1994; lending patterns and applicant demographics may not reflect present-day conditions
- This project is an educational audit, not the formal technical documentation required under EU AI Act Article 11 / Annex IV for an actual deployed system
- **Reproducibility:** the metrics above come from the environment used during development. When re-run against the pinned versions in `requirements.txt` on a different machine, exact values — especially the small fairness-gap numbers — can shift slightly, since `RandomForestClassifier` and `ExponentiatedGradient` are sensitive to minor version-to-version changes in scikit-learn/Fairlearn internals even with a fixed `random_state`. The overall conclusions (small baseline gap, accuracy–fairness tradeoff after mitigation) are the point; treat the individual decimals as approximate rather than exact.

## Tech Stack

Python, pandas, scikit-learn, SHAP, Fairlearn, matplotlib, seaborn

## How to Run

```bash
pip install -r requirements.txt
jupyter notebook notebooks/01_eda.ipynb
```

Run the notebooks in order (01 → 02 → 03); each is self-contained and reproducible via a fixed random seed.

## References

- European Union. *Regulation (EU) 2024/1689 (EU AI Act)*, Annex III, Point 5(b).
- Hofmann, H. (1994). *Statlog (German Credit Data)* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5NC77

## License

This project is licensed under the [MIT License](LICENSE).

## Author

**Aqeel Ahmad** — BS Computer Science, Government College University Faisalabad, Sahiwal Campus
[LinkedIn](https://www.linkedin.com/in/aqeel-ahmad-70536a285/)
