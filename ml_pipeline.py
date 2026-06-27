"""
Student Placement Prediction - Main ML Pipeline
================================================
Author      : ML Engineer
Description : End-to-end supervised ML pipeline for predicting student placement.
              Covers data loading, EDA, preprocessing, feature engineering,
              model training, hyperparameter tuning, evaluation, and model saving.
"""

# =============================================================================
# 1. IMPORT LIBRARIES
# =============================================================================
import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # Non-interactive backend for server environments
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    classification_report, roc_curve
)

warnings.filterwarnings("ignore")

# =============================================================================
# GLOBAL PATHS
# =============================================================================
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_PATH   = os.path.join(BASE_DIR, "data", "dataset.csv")
MODEL_DIR   = os.path.join(BASE_DIR, "model")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FEAT_DIR    = os.path.join(RESULTS_DIR, "feature_distributions")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FEAT_DIR, exist_ok=True)

# Matplotlib / Seaborn aesthetics
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({
    "figure.dpi": 120,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
})


# =============================================================================
# 2. DATA LOADING
# =============================================================================

def load_dataset(path: str) -> pd.DataFrame:
    """Load the CSV dataset and return a DataFrame."""
    print("\n[INFO] Loading dataset...")
    df = pd.read_csv(path)
    print(f"       Shape : {df.shape}")
    print(f"       Columns: {list(df.columns)}")
    return df


# =============================================================================
# 3. DATA EXPLORATION
# =============================================================================

def explore_data(df: pd.DataFrame) -> None:
    """Print dataset overview: dtypes, statistics, missing values, duplicates."""
    print("\n" + "="*60)
    print("DATASET OVERVIEW")
    print("="*60)
    print(df.head())
    print("\n--- Data Types ---")
    print(df.dtypes)
    print("\n--- Descriptive Statistics ---")
    print(df.describe())
    print("\n--- Missing Values ---")
    print(df.isnull().sum())
    print(f"\n--- Duplicate Rows: {df.duplicated().sum()} ---")


# =============================================================================
# 4. DATA CLEANING
# =============================================================================

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Perform data cleaning:
      - Drop irrelevant columns (serial numbers etc.)
      - Remove duplicates
      - Handle missing values
      - Standardise target column name
    """
    print("\n[INFO] Cleaning data...")

    # Drop serial-number-like columns if present
    drop_cols = [c for c in df.columns if c.lower() in ("sl_no", "serial_no", "id")]
    if drop_cols:
        df.drop(columns=drop_cols, inplace=True)
        print(f"       Dropped columns: {drop_cols}")

    # Remove duplicate rows
    before = len(df)
    df.drop_duplicates(inplace=True)
    print(f"       Duplicates removed: {before - len(df)}")

    # Standardise target column name → 'status'
    target_candidates = ["status", "placed", "placement_status"]
    for col in df.columns:
        if col.lower() in target_candidates:
            df.rename(columns={col: "status"}, inplace=True)
            break

    # Fill numeric missing values with median
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    for col in num_cols:
        if df[col].isnull().any():
            df[col].fillna(df[col].median(), inplace=True)
            print(f"       Filled missing in '{col}' with median.")

    # Fill categorical missing values with mode
    cat_cols = df.select_dtypes(include="object").columns.tolist()
    for col in cat_cols:
        if df[col].isnull().any():
            df[col].fillna(df[col].mode()[0], inplace=True)
            print(f"       Filled missing in '{col}' with mode.")

    print(f"       Final shape: {df.shape}")
    return df


# =============================================================================
# 5. EXPLORATORY DATA ANALYSIS (EDA)
# =============================================================================

def plot_class_distribution(df: pd.DataFrame) -> None:
    """Bar chart of target class distribution."""
    counts = df["status"].value_counts()
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(counts.index, counts.values,
                  color=["#2ecc71", "#e74c3c"], edgecolor="white", width=0.5)
    ax.bar_label(bars, padding=5, fontsize=11)
    ax.set_title("Class Distribution – Placement Status", fontweight="bold")
    ax.set_xlabel("Placement Status")
    ax.set_ylabel("Count")
    ax.set_ylim(0, counts.max() * 1.18)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "class_distribution.png"))
    plt.close()
    print("       Saved: class_distribution.png")


def plot_correlation_heatmap(df: pd.DataFrame, num_cols: list) -> None:
    """Heatmap of numeric feature correlations."""
    fig, ax = plt.subplots(figsize=(10, 8))
    corr = df[num_cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f",
                cmap="RdYlGn", linewidths=0.5, ax=ax,
                vmin=-1, vmax=1, center=0)
    ax.set_title("Correlation Heatmap – Numeric Features", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "correlation_heatmap.png"))
    plt.close()
    print("       Saved: correlation_heatmap.png")


def plot_feature_distributions(df: pd.DataFrame, num_cols: list) -> None:
    """Histogram + KDE for each numeric feature (saved individually)."""
    for col in num_cols:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        # Histogram
        axes[0].hist(df[col].dropna(), bins=20, color="#3498db",
                     edgecolor="white", alpha=0.85)
        axes[0].set_title(f"Distribution – {col}")
        axes[0].set_xlabel(col)
        axes[0].set_ylabel("Frequency")

        # Boxplot per class
        placed     = df[df["status"] == "Placed"][col].dropna()
        not_placed = df[df["status"] == "Not Placed"][col].dropna()
        axes[1].boxplot([placed, not_placed],
                        tick_labels=["Placed", "Not Placed"],
                        patch_artist=True,
                        boxprops=dict(facecolor="#2ecc71", color="black"),
                        medianprops=dict(color="red", linewidth=2))
        axes[1].set_title(f"Boxplot by Status – {col}")
        axes[1].set_ylabel(col)

        plt.tight_layout()
        safe_name = col.replace(" ", "_").replace("/", "_")
        plt.savefig(os.path.join(FEAT_DIR, f"{safe_name}.png"))
        plt.close()

    print(f"       Saved {len(num_cols)} feature distribution plots.")


def plot_countplots(df: pd.DataFrame, cat_cols: list) -> None:
    """Countplots for categorical features vs placement status."""
    plot_cols = [c for c in cat_cols if c != "status"]
    cols_per_row = 3
    rows = (len(plot_cols) + cols_per_row - 1) // cols_per_row
    fig, axes = plt.subplots(rows, cols_per_row,
                             figsize=(15, 5 * rows))
    axes = axes.flatten()
    for idx, col in enumerate(plot_cols):
        sns.countplot(data=df, x=col, hue="status",
                      ax=axes[idx], palette=["#e74c3c", "#2ecc71"])
        axes[idx].set_title(f"{col} vs Placement")
        axes[idx].set_xlabel(col)
        axes[idx].tick_params(axis="x", rotation=30)
    # Hide unused subplots
    for j in range(len(plot_cols), len(axes)):
        axes[j].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(FEAT_DIR, "countplots_categorical.png"))
    plt.close()
    print("       Saved: countplots_categorical.png")


def perform_eda(df: pd.DataFrame) -> None:
    """Orchestrate all EDA plots."""
    print("\n[INFO] Performing EDA...")
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    cat_cols = df.select_dtypes(include="object").columns.tolist()

    plot_class_distribution(df)
    if len(num_cols) >= 2:
        plot_correlation_heatmap(df, num_cols)
    plot_feature_distributions(df, num_cols)
    if cat_cols:
        plot_countplots(df, cat_cols)


# =============================================================================
# 6. FEATURE ENGINEERING & PREPROCESSING
# =============================================================================

def preprocess(df: pd.DataFrame):
    """
    Encode categorical features, scale numeric ones, split into train/test.

    Returns
    -------
    X_train, X_test, y_train, y_test, feature_names, label_encoders, scaler
    """
    print("\n[INFO] Preprocessing features...")

    df = df.copy()

    # --- Target encoding ---
    le_target = LabelEncoder()
    df["status"] = le_target.fit_transform(df["status"])   # Placed=1, Not Placed=0
    y = df["status"]
    # Remove salary to avoid target leakage
    X = df.drop(columns=["status", "salary"], errors="ignore")

    # --- Identify column types ---
    num_cols = X.select_dtypes(include=np.number).columns.tolist()
    cat_cols = X.select_dtypes(include="object").columns.tolist()

    # --- Label-encode binary / ordinal categoricals ---
    label_encoders = {}
    binary_cats = [c for c in cat_cols if X[c].nunique() <= 2]
    ohe_cats    = [c for c in cat_cols if X[c].nunique() > 2]

    for col in binary_cats:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        label_encoders[col] = le
        print(f"       Label-encoded '{col}': {dict(zip(le.classes_, le.transform(le.classes_)))}")

    # --- One-Hot Encode high-cardinality categoricals ---
    if ohe_cats:
        X = pd.get_dummies(X, columns=ohe_cats, drop_first=True)
        print(f"       One-hot encoded: {ohe_cats}")

    # Convert boolean columns to integers
    bool_cols = X.select_dtypes(include=["bool"]).columns
    if len(bool_cols) > 0:
        X[bool_cols] = X[bool_cols].astype(int)

    # Fill any remaining missing values
    X = X.fillna(0)

    print("\nChecking missing values...")
    print("Total NaNs:", X.isnull().sum().sum())
    assert X.isnull().sum().sum() == 0, "Dataset still contains NaN values!"

    feature_names = X.columns.tolist()

    # --- Train / Test split (80 / 20, stratified) ---
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # --- Feature scaling ---
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float64)
    X_test  = scaler.transform(X_test).astype(np.float64)

    print(f"       Training set : {X_train.shape}")
    print(f"       Test set      : {X_test.shape}")
    print(f"       Features      : {len(feature_names)}")

    return X_train, X_test, y_train, y_test, feature_names, label_encoders, scaler, le_target


# =============================================================================
# 7. MODEL TRAINING
# =============================================================================

def get_base_models() -> dict:
    """Return a dictionary of baseline ML models."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree":       DecisionTreeClassifier(random_state=42),
        "Random Forest":       RandomForestClassifier(random_state=42),
        "KNN":                 KNeighborsClassifier(),
        "SVM":                 SVC(probability=True, random_state=42),
    }


def train_models(models: dict, X_train, y_train) -> dict:
    """Train all baseline models and return them."""
    print("\n[INFO] Training models...")
    trained = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")
        print(f"       {name:25s} CV Accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
        trained[name] = model
    return trained


# =============================================================================
# 8. HYPERPARAMETER TUNING
# =============================================================================

def tune_random_forest(X_train, y_train) -> RandomForestClassifier:
    """GridSearchCV tuning for Random Forest."""
    print("\n[INFO] Tuning Random Forest...")
    param_grid = {
        "n_estimators":      [50, 100, 200],
        "max_depth":         [None, 5, 10],
        "min_samples_split": [2, 5],
        "max_features":      ["sqrt", "log2"],
    }
    rf = RandomForestClassifier(random_state=42)
    grid = GridSearchCV(rf, param_grid, cv=5, scoring="accuracy",
                        n_jobs=-1, verbose=0)
    grid.fit(X_train, y_train)
    print(f"       Best params : {grid.best_params_}")
    print(f"       Best CV acc : {grid.best_score_:.4f}")
    return grid.best_estimator_


def tune_svm(X_train, y_train) -> SVC:
    """GridSearchCV tuning for SVM."""
    print("\n[INFO] Tuning SVM...")
    param_grid = {
        "C":      [0.1, 1, 10],
        "kernel": ["rbf", "linear"],
        "gamma":  ["scale", "auto"],
    }
    svm = SVC(probability=True, random_state=42)
    grid = GridSearchCV(svm, param_grid, cv=5, scoring="accuracy",
                        n_jobs=-1, verbose=0)
    grid.fit(X_train, y_train)
    print(f"       Best params : {grid.best_params_}")
    print(f"       Best CV acc : {grid.best_score_:.4f}")
    return grid.best_estimator_


# =============================================================================
# 9. MODEL EVALUATION
# =============================================================================

def evaluate_model(name: str, model, X_test, y_test) -> dict:
    """Compute classification metrics for a single model."""
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "Model":     name,
        "Accuracy":  accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall":    recall_score(y_test, y_pred, zero_division=0),
        "F1 Score":  f1_score(y_test, y_pred, zero_division=0),
        "ROC AUC":   roc_auc_score(y_test, y_proba),
    }
    return metrics


def plot_confusion_matrix(name: str, model, X_test, y_test) -> None:
    """Save a styled confusion matrix for a given model."""
    y_pred = model.predict(X_test)
    cm     = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Not Placed", "Placed"],
                yticklabels=["Not Placed", "Placed"],
                linewidths=1, ax=ax)
    ax.set_title(f"Confusion Matrix – {name}", fontweight="bold")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.tight_layout()
    safe = name.lower().replace(" ", "_")
    plt.savefig(os.path.join(RESULTS_DIR, f"confusion_matrix_{safe}.png"))
    plt.close()


def plot_roc_curves(models: dict, X_test, y_test) -> None:
    """Overlay ROC curves for all models on one figure."""
    fig, ax = plt.subplots(figsize=(9, 7))
    colors = ["#3498db", "#e74c3c", "#2ecc71", "#f39c12", "#9b59b6"]

    for (name, model), color in zip(models.items(), colors):
        y_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc = roc_auc_score(y_test, y_proba)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})", color=color, lw=2)

    ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Random Classifier")
    ax.set_title("ROC Curves – All Models", fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "roc_curve.png"))
    plt.close()
    print("       Saved: roc_curve.png")


def plot_feature_importance(model, feature_names: list) -> None:
    """Horizontal bar chart of Random Forest feature importances."""
    importances = model.feature_importances_
    indices     = np.argsort(importances)[::-1]
    top_n       = min(15, len(feature_names))

    fig, ax = plt.subplots(figsize=(10, 7))
    colors_bar = plt.cm.RdYlGn(np.linspace(0.3, 0.9, top_n))
    bars = ax.barh(
        range(top_n),
        importances[indices[:top_n]][::-1],
        color=colors_bar
    )
    ax.set_yticks(range(top_n))
    ax.set_yticklabels([feature_names[i] for i in indices[:top_n]][::-1])
    ax.set_title("Feature Importance – Random Forest (Top Features)", fontweight="bold")
    ax.set_xlabel("Importance Score")
    ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=9)
    ax.set_xlim(0, importances.max() * 1.18)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "feature_importance.png"))
    plt.close()
    print("       Saved: feature_importance.png")

    print("\n       Top Feature Importances:")
    for rank, idx in enumerate(indices[:top_n], 1):
        print(f"       {rank:2d}. {feature_names[idx]:35s} {importances[idx]:.4f}")


def plot_model_comparison(results_df: pd.DataFrame) -> None:
    """Grouped bar chart comparing all models across metrics."""
    metrics   = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC AUC"]
    x         = np.arange(len(results_df))
    width     = 0.15
    colors    = ["#3498db", "#2ecc71", "#e74c3c", "#f39c12", "#9b59b6"]

    fig, ax = plt.subplots(figsize=(14, 7))
    for i, (metric, color) in enumerate(zip(metrics, colors)):
        offset = (i - 2) * width
        rects  = ax.bar(x + offset, results_df[metric], width,
                        label=metric, color=color, alpha=0.85, edgecolor="white")
        ax.bar_label(rects, fmt="%.2f", padding=2, fontsize=7, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(results_df["Model"], rotation=20, ha="right")
    ax.set_ylim(0, 1.25)
    ax.set_title("Model Comparison – All Metrics", fontweight="bold")
    ax.set_ylabel("Score")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(axis="y", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "model_comparison_chart.png"))
    plt.close()
    print("       Saved: model_comparison_chart.png")


# =============================================================================
# 10. MODEL SAVING
# =============================================================================

FILENAME_MAP = {
    "Logistic Regression": "logistic_regression.pkl",
    "Decision Tree":       "decision_tree.pkl",
    "Random Forest":       "random_forest.pkl",
    "KNN":                 "knn.pkl",
    "SVM":                 "svm.pkl",
}


def save_models(models: dict) -> None:
    """Persist every model to disk as a .pkl file."""
    print("\n[INFO] Saving models...")
    for name, model in models.items():
        fname = FILENAME_MAP.get(name, name.lower().replace(" ", "_") + ".pkl")
        path  = os.path.join(MODEL_DIR, fname)
        joblib.dump(model, path)
        print(f"       Saved: {fname}")


def save_best_model(models: dict, results_df: pd.DataFrame) -> str:
    """Select and save the best model (highest F1 Score)."""
    best_row   = results_df.loc[results_df["F1 Score"].idxmax()]
    best_name  = best_row["Model"]
    best_model = models[best_name]

    path = os.path.join(MODEL_DIR, "best_model.pkl")
    joblib.dump(best_model, path)
    print(f"\n[INFO] Best Model: {best_name}  (F1={best_row['F1 Score']:.4f})")
    print(f"       Saved as: best_model.pkl")
    return best_name


# =============================================================================
# 11. MAIN ORCHESTRATION
# =============================================================================

def main():
    print("\n" + "="*60)
    print("  STUDENT PLACEMENT PREDICTION – ML PIPELINE")
    print("="*60)

    # ── Load ──────────────────────────────────────────────────
    df = load_dataset(DATA_PATH)
    explore_data(df)

    # ── Clean ─────────────────────────────────────────────────
    df = clean_data(df)

    # ── EDA ───────────────────────────────────────────────────
    perform_eda(df)

    # ── Preprocess ────────────────────────────────────────────
    (X_train, X_test, y_train, y_test,
     feature_names, le_dict, scaler, le_target) = preprocess(df)

    # ── Train base models ─────────────────────────────────────
    base_models  = get_base_models()
    trained      = train_models(base_models, X_train, y_train)

    # ── Hyperparameter tuning ─────────────────────────────────
    trained["Random Forest"] = tune_random_forest(X_train, y_train)
    trained["SVM"]           = tune_svm(X_train, y_train)

    # ── Evaluate all models ───────────────────────────────────
    print("\n[INFO] Evaluating models...")
    all_metrics = []
    for name, model in trained.items():
        metrics = evaluate_model(name, model, X_test, y_test)
        all_metrics.append(metrics)
        plot_confusion_matrix(name, model, X_test, y_test)
        print(f"       {name:25s} Acc={metrics['Accuracy']:.4f}  "
              f"F1={metrics['F1 Score']:.4f}  AUC={metrics['ROC AUC']:.4f}")

    # Save a combined RF confusion matrix for quick reference
    plot_confusion_matrix("rf", trained["Random Forest"], X_test, y_test)

    # ── ROC Curves ────────────────────────────────────────────
    plot_roc_curves(trained, X_test, y_test)

    # ── Feature Importance ────────────────────────────────────
    plot_feature_importance(trained["Random Forest"], feature_names)

    # ── Results DataFrames ────────────────────────────────────
    results_df = pd.DataFrame(all_metrics).set_index("Model").reset_index()
    results_df = results_df.round(4)

    plot_model_comparison(results_df)

    # Save CSVs
    comp_path = os.path.join(RESULTS_DIR, "model_comparison.csv")
    eval_path = os.path.join(RESULTS_DIR, "evaluation_metrics.csv")
    results_df.to_csv(comp_path, index=False)
    results_df.to_csv(eval_path, index=False)
    print(f"\n[INFO] Saved: model_comparison.csv")
    print(f"[INFO] Saved: evaluation_metrics.csv")

    print("\n--- Model Comparison Table ---")
    print(results_df.to_string(index=False))

    # ── Save Models ───────────────────────────────────────────
    save_models(trained)
    best_name = save_best_model(trained, results_df)

    # ── Final Summary ─────────────────────────────────────────
    print("\n" + "="*60)
    print("  PIPELINE COMPLETE")
    print(f"  Best Model: {best_name}")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
