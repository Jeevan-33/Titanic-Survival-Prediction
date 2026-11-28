# 🚢 Titanic Survival Prediction

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Pipeline-orange?logo=scikit-learn)](https://scikit-learn.org/)
[![LightGBM](https://img.shields.io/badge/Model-LightGBM-green)](https://lightgbm.readthedocs.io/)
[![Kaggle](https://img.shields.io/badge/Competition-Kaggle-blue?logo=kaggle)](https://www.kaggle.com/competitions/titanic)

A complete machine-learning competition workflow to predict whether Titanic passengers survived. This project covers data exploration, preprocessing, cross-validation, feature experiments, Optuna tuning, out-of-fold (OOF) model comparison, blending, holdout evaluation, and Kaggle submission generation.

---

## 🎯 Objective

Predict the probability that each passenger survived (`Survived`: 0 = no, 1 = yes) using passenger attributes such as ticket class, sex, age, fare, family information, and embarkation port.

**Evaluation metric:** ROC-AUC

## 📊 Dataset

- Competition: [Titanic — Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic)
- Training rows: **891**
- Kaggle test rows: **418**
- Development split: **757 rows**
- Internal final holdout: **134 rows** (15% of original training data; stratified)

The Kaggle test set does not include target labels. The internal holdout was reserved for final evaluation.

## 🧰 Tools & Libraries

- Python, Pandas, NumPy
- Scikit-learn (pipelines, imputers, one-hot encoding, cross-validation, metrics)
- LightGBM, CatBoost, XGBoost
- Optuna
- Matplotlib, Seaborn
- Google Colab

## 🔄 Workflow

1. **Setup & split:** Competition review and stratified 85/15 development/holdout split.
2. **Exploratory data analysis:** Dataset shape, data types, target balance, missing values, distributions, and correlation.
3. **Adversarial validation:** Train-vs-test classification experiment.
4. **Baseline:** Majority-class sanity check and LightGBM with preprocessing in a Scikit-learn pipeline.
5. **Feature experiments:** Family size, alone indicator, title extraction, fare per person, and cabin availability.
6. **Hyperparameter tuning:** 30 Optuna trials for LightGBM.
7. **OOF comparison:** LightGBM, CatBoost, and XGBoost on shared stratified folds.
8. **Blending & seed averaging:** Compare equal-weight blending and multi-seed averaging.
9. **Final evaluation:** Evaluate selected tuned LightGBM once on the internal holdout.
10. **Submission:** Train on all labeled training rows, predict probabilities for 418 test rows, validate, and export `submission.csv`.

## 📈 Results

### Cross-validation & experiments

| Experiment | ROC-AUC |
|---|---:|
| Baseline LightGBM (5-fold mean) | 0.86980 ± 0.02342 |
| FamilySize feature experiment | 0.87036 |
| Optuna best 5-fold mean | **0.88861** |

Baseline fold scores:

| Fold | ROC-AUC |
|---|---:|
| 1 | 0.88518 |
| 2 | 0.87491 |
| 3 | 0.86346 |
| 4 | 0.89692 |
| 5 | 0.82851 |

### Out-of-fold model comparison

| Model | OOF ROC-AUC |
|---|---:|
| LightGBM | **0.88492** |
| CatBoost | 0.88260 |
| XGBoost | 0.87810 |
| Equal-weight blend (3 models) | 0.88819 |
| LightGBM 3-seed average | 0.88480 |

OOF prediction correlations:

| | LightGBM | CatBoost | XGBoost |
|---|---:|---:|---:|
| LightGBM | 1.0000 | 0.9578 | 0.9721 |
| CatBoost | 0.9578 | 1.0000 | 0.9259 |
| XGBoost | 0.9721 | 0.9259 | 1.0000 |

### Final holdout

| Metric | Score |
|---|---:|
| **ROC-AUC** | **0.79258** |
| Holdout size | 134 rows |

The holdout score is lower than the CV/OOF scores, indicating a gap between development cross-validation performance and this held-out sample. The holdout was not used for model selection or tuning.

## 🔍 Data observations

- Survival rate in development split: **38.44%**
- Missing `Cabin`: **77.54%**
- Missing `Age`: **19.55%**
- Missing `Embarked`: **0.26%**
- Majority-class baseline accuracy: **61.56%**

## 🧪 Feature experiments

Features explored or engineered:

- `FamilySize` = `SibSp + Parch + 1`
- `IsAlone`
- `Title` extracted from passenger name
- `FarePerPerson`
- `HasCabin`
- `TicketPrefix`
- `Deck`
- `LogFare`

**Experiment caveat:** In the notebook, FamilySize was evaluated with a pipeline that included the new feature. The IsAlone, Title, FarePerPerson, and HasCabin experiments reused a preprocessor defined from the original feature columns, so those added columns were not actually consumed by the model. Their scores matching baseline are therefore not valid evidence that these features are unhelpful. The engineered feature set was also not used in the final tuned model.

## ⚙️ Best Optuna parameters

The best trial achieved **0.88861 mean CV ROC-AUC** with:

```python
{
    "learning_rate": 0.0130367,
    "num_leaves": 37,
    "max_depth": 7,
    "min_child_samples": 27,
    "subsample": 0.9357047,
    "colsample_bytree": 0.8714902,
    "reg_lambda": 6.0993723
}
```

## 📦 Submission

The notebook creates a Kaggle-format submission with:

- `PassengerId`
- `Survived` (predicted probability between 0 and 1)

The generated file contains **418 predictions** and passed checks for row count, ID order, missing predictions, and probability range.

## ▶️ Run the notebook

1. Open `Titanic_Survival_Prediction.ipynb` in Google Colab.
2. Download the Kaggle competition files (`train.csv` and `test.csv`) from the competition page.
3. Upload the files to the Colab session (or update the notebook file paths).
4. Run the cells in order.
5. Download the generated `submission.csv`.

Install dependencies:

```bash
pip install numpy pandas scikit-learn lightgbm catboost xgboost optuna matplotlib seaborn
```

## 📁 Repository contents

```text
.
├── Titanic_Survival_Prediction.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

Dataset files and submission output are excluded from version control.

## 📝 Takeaways

- Use a held-out set only for final evaluation to reduce validation overfitting.
- Keep preprocessing inside the cross-validation pipeline to avoid leakage.
- Compare models using identical folds and OOF predictions.
- A blend can improve OOF performance when models make complementary predictions.
- Verify feature experiments actually reach the model before interpreting results.
- Investigate the CV-to-holdout gap before trusting a model's generalization.

---

## 👤 Author

Machine Learning & Kaggle practice project.
