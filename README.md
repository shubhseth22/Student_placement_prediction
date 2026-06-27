# 🎓 Student Placement Prediction Using Supervised Machine Learning

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3%2B-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.0%2B-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

*A complete, production-quality supervised machine learning pipeline for predicting student campus placement.*

</div>

---

## 📋 Table of Contents

- [Project Overview](#-project-overview)
- [Problem Statement](#-problem-statement)
- [Features](#-features)
- [Dataset](#-dataset)
- [Installation](#-installation)
- [Project Structure](#-project-structure)
- [ML Workflow](#-ml-workflow)
- [Models Used](#-models-used)
- [Evaluation Metrics](#-evaluation-metrics)
- [Results](#-results)
- [Future Improvements](#-future-improvements)
- [Technologies Used](#-technologies-used)
- [Author](#-author)

---

## 🔍 Project Overview

This project builds an **end-to-end supervised machine learning system** that predicts whether a student will secure a campus placement based on their academic performance, test scores, and personal attributes.

The pipeline covers every stage of a professional ML workflow — from raw data ingestion through exploratory analysis, feature engineering, model training, hyperparameter optimisation, evaluation, and serialised model deployment.

---

## 🎯 Problem Statement

Campus placement is a critical milestone for students and institutions. Universities and students alike benefit from being able to predict placement likelihood early, enabling timely intervention and career counselling. This project frames the problem as a **binary classification** task:

> **Given a student's academic record and personal profile, will they be placed (Yes/No)?**

---

## ✨ Features

- ✅ Full ML pipeline: EDA → Preprocessing → Training → Tuning → Evaluation
- ✅ Five supervised learning algorithms trained and compared
- ✅ GridSearchCV hyperparameter tuning with 5-fold cross-validation
- ✅ Professional visualisations (15+ plots saved to `/results`)
- ✅ Feature importance analysis with Random Forest
- ✅ All models serialised as `.pkl` files; best model saved separately
- ✅ Clean, modular, PEP8-compliant Python code
- ✅ Fully documented Jupyter Notebook for reproducibility

---

## 📊 Dataset

| Property | Detail |
|----------|--------|
| **Source** | Kaggle – Campus Recruitment Dataset |
| **Records** | 215 students |
| **Target** | `status` (Placed / Not Placed) |
| **Class Balance** | ~68% Placed / ~32% Not Placed |

### Feature Descriptions

| Column | Type | Description |
|--------|------|-------------|
| `gender` | Categorical | Student gender (M/F) |
| `ssc_p` | Numeric | 10th grade percentage |
| `ssc_b` | Categorical | 10th grade board (Central/Others) |
| `hsc_p` | Numeric | 12th grade percentage |
| `hsc_b` | Categorical | 12th grade board (Central/Others) |
| `hsc_s` | Categorical | 12th grade stream (Science/Commerce/Arts) |
| `degree_p` | Numeric | Undergraduate degree percentage |
| `degree_t` | Categorical | Undergraduate degree type |
| `workex` | Categorical | Work experience (Yes/No) |
| `etest_p` | Numeric | Aptitude test score (%) |
| `specialisation` | Categorical | MBA specialisation |
| `mba_p` | Numeric | MBA percentage |
| `status` | Target | Placement status (**Placed / Not Placed**) |

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/yourusername/Student-Placement-Prediction.git
cd Student-Placement-Prediction
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the full pipeline

```bash
python ml_pipeline.py
```

### 5. Launch the Jupyter Notebook

```bash
jupyter notebook notebook/Student_Placement_Prediction.ipynb
```

---

## 📁 Project Structure

```
Student-Placement-Prediction/
│
├── data/
│   └── dataset.csv                    # Campus Placement dataset
│
├── model/
│   ├── logistic_regression.pkl        # Trained Logistic Regression
│   ├── decision_tree.pkl              # Trained Decision Tree
│   ├── random_forest.pkl              # Trained Random Forest (tuned)
│   ├── knn.pkl                        # Trained KNN
│   ├── svm.pkl                        # Trained SVM (tuned)
│   └── best_model.pkl                 # Best performing model
│
├── notebook/
│   └── Student_Placement_Prediction.ipynb   # Full analysis notebook
│
├── results/
│   ├── class_distribution.png         # Target class bar + pie chart
│   ├── correlation_heatmap.png        # Feature correlation matrix
│   ├── feature_importance.png         # RF feature importance bar chart
│   ├── confusion_matrix_rf.png        # Random Forest confusion matrix
│   ├── roc_curve.png                  # Overlaid ROC curves (all models)
│   ├── model_comparison.csv           # Metrics table – all models
│   ├── model_comparison_chart.png     # Grouped bar chart comparison
│   ├── evaluation_metrics.csv         # Detailed evaluation scores
│   └── feature_distributions/         # Per-feature histograms + boxplots
│       ├── ssc_p.png
│       ├── hsc_p.png
│       ├── degree_p.png
│       ├── etest_p.png
│       ├── mba_p.png
│       └── countplots_categorical.png
│
├── ml_pipeline.py                     # Main ML pipeline script
├── requirements.txt                   # Python dependencies
├── README.md                          # Project documentation
└── .gitignore                         # Git ignore rules
```

---

## 🔄 ML Workflow

```
Raw Data
   │
   ▼
Data Loading ──────────────────────► dataset.csv (215 rows × 14 cols)
   │
   ▼
Data Exploration ───────────────────► dtypes, stats, null checks, duplicates
   │
   ▼
Data Cleaning ──────────────────────► drop IDs, remove dupes, impute nulls
   │
   ▼
EDA ────────────────────────────────► 15+ visualisations saved to /results
   │
   ▼
Feature Engineering ────────────────► LabelEncoding + OHE + StandardScaler
   │
   ▼
Train / Test Split (80/20) ─────────► stratified, random_state=42
   │
   ▼
Model Training (5 models) ──────────► LR, DT, RF, KNN, SVM + 5-fold CV
   │
   ▼
Hyperparameter Tuning ──────────────► GridSearchCV for RF and SVM
   │
   ▼
Evaluation ─────────────────────────► Accuracy, Precision, Recall, F1, AUC
   │
   ▼
Model Saving ───────────────────────► *.pkl in /model; best_model.pkl
```

---

## 🤖 Models Used

| # | Model | Type | Tuning |
|---|-------|------|--------|
| 1 | **Logistic Regression** | Linear | Default |
| 2 | **Decision Tree** | Tree-based | Default |
| 3 | **Random Forest** | Ensemble | GridSearchCV ✓ |
| 4 | **K-Nearest Neighbours** | Instance-based | Default |
| 5 | **Support Vector Machine** | Kernel-based | GridSearchCV ✓ |

---

## 📈 Evaluation Metrics

All models are evaluated using:

| Metric | Formula | Description |
|--------|---------|-------------|
| **Accuracy** | (TP+TN)/(TP+TN+FP+FN) | Overall correct predictions |
| **Precision** | TP/(TP+FP) | Of predicted Placed, how many truly were |
| **Recall** | TP/(TP+FN) | Of actual Placed, how many were found |
| **F1 Score** | 2×(P×R)/(P+R) | Harmonic mean of Precision and Recall |
| **ROC AUC** | Area under ROC curve | Discrimination power across thresholds |

---

## 🏆 Results

### Model Performance Summary

| Model | Accuracy | Precision | Recall | F1 Score | ROC AUC |
|-------|----------|-----------|--------|----------|---------|
| **SVM** ⭐ | **1.00** | **1.00** | **1.00** | **1.00** | **1.00** |
| Logistic Regression | 0.97 | 0.95 | 1.00 | 0.98 | 1.00 |
| KNN | 0.97 | 0.95 | 1.00 | 0.98 | 1.00 |
| Random Forest | 0.94 | 0.95 | 0.95 | 0.95 | 0.99 |
| Decision Tree | 0.88 | 0.90 | 0.90 | 0.90 | 0.86 |

### Top Feature Importances (Random Forest)

| Rank | Feature | Importance |
|------|---------|-----------|
| 1 | Aptitude Test Score (`etest_p`) | 0.2738 |
| 2 | HSC Percentage (`hsc_p`) | 0.2347 |
| 3 | SSC Percentage (`ssc_p`) | 0.1979 |
| 4 | MBA Percentage (`mba_p`) | 0.1598 |
| 5 | Degree Percentage (`degree_p`) | 0.0686 |

> 📌 **Key Insight:** Aptitude test scores are the single strongest predictor of placement. Academic performance across all educational levels has a cumulative, strongly positive effect on placement probability.

### Result Visualisations

| Plot | Description |
|------|------------|
| `class_distribution.png` | Placement class balance (bar + pie) |
| `correlation_heatmap.png` | Numeric feature correlations |
| `feature_importance.png` | RF feature importance ranking |
| `roc_curve.png` | ROC curves for all 5 models |
| `model_comparison_chart.png` | Grouped metric comparison |
| `feature_distributions/` | Per-feature histogram + boxplot |

---

## 🚀 Future Improvements

- [ ] **Larger dataset** – collect more diverse samples to reduce potential overfitting
- [ ] **XGBoost / LightGBM** – experiment with gradient boosting methods
- [ ] **SHAP** – add model explainability with SHapley Additive exPlanations
- [ ] **Streamlit App** – deploy as an interactive web prediction tool
- [ ] **MLflow** – experiment tracking and model registry
- [ ] **SMOTE** – handle class imbalance with synthetic oversampling
- [ ] **CI/CD** – GitHub Actions pipeline for automated testing and deployment
- [ ] **Docker** – containerise the application for portable deployment

---

## 🛠️ Technologies Used

<div align="center">

| Category | Technologies |
|----------|-------------|
| **Language** | Python 3.10+ |
| **Data Manipulation** | Pandas, NumPy |
| **Machine Learning** | Scikit-Learn |
| **Visualisation** | Matplotlib, Seaborn |
| **Model Persistence** | Joblib |
| **Notebook** | Jupyter Notebook |
| **Version Control** | Git / GitHub |

</div>

---

## 👤 Author

<div align="center">

**ML Engineer**

[![GitHub](https://img.shields.io/badge/GitHub-Profile-181717?style=for-the-badge&logo=github)](https://github.com/shubhseth22)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=for-the-badge&logo=linkedin)](www.linkedin.com/in/shubh-seth-5b2bb227a)

*Feel free to ⭐ this repository if you found it useful!*

</div>

---

## 📄 License

This project is licensed under the **MIT License** – see the [LICENSE](LICENSE) file for details.

---

<div align="center">
Made with ❤️ and Python
</div>
