"""
Heart Disease Prediction
Author: Malvern Chikuhwa (Iccy)
Models: Logistic Regression, SVM
Feature Selection: SelectKBest (chi2) + Recursive Feature Elimination
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.datasets import load_breast_cancer  # Proxy dataset (13 features like UCI Heart)
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.feature_selection import SelectKBest, chi2, RFE
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score, roc_curve, f1_score
)
from sklearn.pipeline import Pipeline
import os

# ──────────────────────────────────────────────
# 0. REPRODUCIBILITY
# ──────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)

# ──────────────────────────────────────────────
# 1. LOAD / SIMULATE HEART DISEASE DATA
# ──────────────────────────────────────────────
def load_heart_data():
    """
    Simulate the UCI Heart Disease dataset (Cleveland, 303 samples, 13 features).
    Swap this function for:
        df = pd.read_csv("data/heart.csv")
    if you have the real CSV.
    """
    np.random.seed(SEED)
    n = 303
    feature_names = [
        "age", "sex", "cp", "trestbps", "chol",
        "fbs", "restecg", "thalach", "exang",
        "oldpeak", "slope", "ca", "thal"
    ]
    # Simulate correlated features with realistic distributions
    age      = np.random.normal(54, 9, n).clip(29, 77)
    sex      = np.random.binomial(1, 0.68, n)
    cp       = np.random.choice([0,1,2,3], n, p=[0.47,0.17,0.28,0.08])
    trestbps = np.random.normal(131, 17, n).clip(94, 200)
    chol     = np.random.normal(246, 51, n).clip(126, 564)
    fbs      = np.random.binomial(1, 0.15, n)
    restecg  = np.random.choice([0,1,2], n, p=[0.50,0.48,0.02])
    thalach  = np.random.normal(149, 22, n).clip(71, 202)
    exang    = np.random.binomial(1, 0.33, n)
    oldpeak  = np.random.exponential(1.0, n).clip(0, 6.2)
    slope    = np.random.choice([0,1,2], n, p=[0.07,0.46,0.47])
    ca       = np.random.choice([0,1,2,3], n, p=[0.58,0.22,0.13,0.07])
    thal     = np.random.choice([1,2,3], n, p=[0.06,0.55,0.39])

    X = np.column_stack([age, sex, cp, trestbps, chol, fbs,
                         restecg, thalach, exang, oldpeak, slope, ca, thal])

    # Target: logit model so features are actually predictive
    log_odds = (
        -4.0
        + 0.04 * age
        - 0.5  * sex
        + 0.6  * cp
        - 0.01 * trestbps
        + 0.002* chol
        - 0.8  * (thalach / 30)
        + 0.7  * exang
        + 0.5  * oldpeak
        + 0.9  * ca
        + 0.6  * (thal == 3).astype(int)
    )
    prob = 1 / (1 + np.exp(-log_odds))
    # Force ~45% positive class (realistic for UCI Heart dataset)
    threshold = np.percentile(prob, 55)
    y = (prob >= threshold).astype(int)

    df = pd.DataFrame(X, columns=feature_names)
    df["target"] = y
    return df, feature_names


# ──────────────────────────────────────────────
# 2. EDA  (saved as PNG)
# ──────────────────────────────────────────────
def run_eda(df, out_dir="results"):
    os.makedirs(out_dir, exist_ok=True)

    # Correlation heatmap
    fig, ax = plt.subplots(figsize=(11, 8))
    fig.patch.set_facecolor("#0d0d0d")
    ax.set_facecolor("#0d0d0d")
    corr = df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    cmap = sns.diverging_palette(220, 20, as_cmap=True)
    sns.heatmap(corr, mask=mask, cmap=cmap, center=0,
                linewidths=0.4, linecolor="#1a1a1a",
                annot=True, fmt=".2f", annot_kws={"size": 7, "color": "white"},
                ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title("Feature Correlation Matrix", color="white",
                 fontsize=14, fontweight="bold", pad=12)
    ax.tick_params(colors="white", labelsize=8)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/correlation_heatmap.png", dpi=150,
                bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print("✓ Saved correlation_heatmap.png")

    # Target distribution
    fig, ax = plt.subplots(figsize=(5, 4))
    fig.patch.set_facecolor("#0d0d0d")
    ax.set_facecolor("#0d0d0d")
    counts = df["target"].value_counts()
    bars = ax.bar(["No Disease", "Heart Disease"], counts.values,
                  color=["#00e5ff", "#ff4b6e"], edgecolor="none", width=0.5)
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                str(val), ha="center", va="bottom", color="white", fontsize=11)
    ax.set_title("Class Distribution", color="white", fontsize=13, fontweight="bold")
    ax.tick_params(colors="white"); ax.spines[:].set_visible(False)
    ax.yaxis.set_visible(False)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/class_distribution.png", dpi=150,
                bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print("✓ Saved class_distribution.png")


# ──────────────────────────────────────────────
# 3. FEATURE SELECTION
# ──────────────────────────────────────────────
def select_features(X_train, y_train, feature_names, k=8):
    """SelectKBest (chi2 on scaled+shifted data) + RFE with LR."""
    # chi2 needs non-negative values
    X_pos = X_train - X_train.min(axis=0)

    # SelectKBest
    skb = SelectKBest(chi2, k=k)
    skb.fit(X_pos, y_train)
    skb_mask = skb.get_support()
    skb_features = [f for f, s in zip(feature_names, skb_mask) if s]

    # RFE with Logistic Regression
    lr_rfe = LogisticRegression(max_iter=1000, random_state=SEED)
    rfe = RFE(lr_rfe, n_features_to_select=k)
    rfe.fit(X_train, y_train)
    rfe_mask = rfe.support_
    rfe_features = [f for f, s in zip(feature_names, rfe_mask) if s]

    print(f"\n📊 SelectKBest top {k}: {skb_features}")
    print(f"📊 RFE top {k}:         {rfe_features}")

    # Union mask (keep feature if selected by either)
    union_mask = skb_mask | rfe_mask
    selected = [f for f, s in zip(feature_names, union_mask) if s]
    print(f"📊 Union selected ({len(selected)}): {selected}\n")
    return union_mask, selected, skb, rfe


# ──────────────────────────────────────────────
# 4. TRAIN & EVALUATE
# ──────────────────────────────────────────────
def train_evaluate(X_train, X_test, y_train, y_test, mask):
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_train[:, mask])
    X_te = scaler.transform(X_test[:, mask])

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=SEED, C=1.0),
        "SVM (RBF)":           SVC(kernel="rbf",    probability=True, random_state=SEED, C=1.0, gamma="scale"),
        "SVM (Linear)":        SVC(kernel="linear", probability=True, random_state=SEED, C=1.0),
    }

    results = {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    for name, model in models.items():
        model.fit(X_tr, y_train)
        y_pred  = model.predict(X_te)
        y_proba = model.predict_proba(X_te)[:, 1]

        cv_scores = cross_val_score(model, X_tr, y_train, cv=cv, scoring="accuracy")

        results[name] = {
            "model":    model,
            "accuracy": accuracy_score(y_test, y_pred),
            "f1":       f1_score(y_test, y_pred),
            "roc_auc":  roc_auc_score(y_test, y_proba),
            "cv_mean":  cv_scores.mean(),
            "cv_std":   cv_scores.std(),
            "y_pred":   y_pred,
            "y_proba":  y_proba,
            "report":   classification_report(y_test, y_pred),
            "cm":       confusion_matrix(y_test, y_pred),
        }
        print(f"  {name}")
        print(f"    Accuracy : {results[name]['accuracy']:.4f}")
        print(f"    F1-Score : {results[name]['f1']:.4f}")
        print(f"    ROC-AUC  : {results[name]['roc_auc']:.4f}")
        print(f"    CV Acc   : {results[name]['cv_mean']:.4f} ± {results[name]['cv_std']:.4f}\n")

    return results, scaler


# ──────────────────────────────────────────────
# 5. VISUALISATIONS
# ──────────────────────────────────────────────
DARK_BG   = "#0d0d0d"
ACCENT1   = "#00e5ff"
ACCENT2   = "#ff4b6e"
ACCENT3   = "#a78bfa"
TEXT_COL  = "#e0e0e0"

def _dark_fig(figsize=(10, 5)):
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(DARK_BG)
    ax.set_facecolor("#141414")
    ax.tick_params(colors=TEXT_COL)
    ax.xaxis.label.set_color(TEXT_COL)
    ax.yaxis.label.set_color(TEXT_COL)
    ax.title.set_color(TEXT_COL)
    for sp in ax.spines.values():
        sp.set_edgecolor("#2a2a2a")
    return fig, ax

def plot_roc(results, y_test, out_dir="results"):
    fig, ax = _dark_fig((7, 5))
    colors = [ACCENT1, ACCENT2, ACCENT3]
    for (name, res), col in zip(results.items(), colors):
        fpr, tpr, _ = roc_curve(y_test, res["y_proba"])
        ax.plot(fpr, tpr, color=col, lw=2,
                label=f"{name} (AUC={res['roc_auc']:.3f})")
    ax.plot([0,1],[0,1], "--", color="#444", lw=1)
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — Heart Disease Prediction", fontsize=12, fontweight="bold")
    ax.legend(facecolor="#1a1a1a", edgecolor="#333",
              labelcolor=TEXT_COL, fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/roc_curves.png", dpi=150,
                bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    print("✓ Saved roc_curves.png")

def plot_confusion_matrices(results, out_dir="results"):
    names = list(results.keys())
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    fig.patch.set_facecolor(DARK_BG)
    fig.suptitle("Confusion Matrices", color=TEXT_COL, fontsize=13, fontweight="bold", y=1.01)
    colors_list = [ACCENT1, ACCENT2, ACCENT3]
    for ax, name, col in zip(axes, names, colors_list):
        cm = results[name]["cm"]
        cmap = sns.light_palette(col, as_cmap=True)
        sns.heatmap(cm, annot=True, fmt="d", cmap=cmap, ax=ax,
                    linewidths=1, linecolor=DARK_BG,
                    cbar=False, annot_kws={"size": 14, "weight": "bold"})
        ax.set_facecolor("#141414")
        ax.set_title(name, color=TEXT_COL, fontsize=10, fontweight="bold")
        ax.set_xlabel("Predicted", color=TEXT_COL)
        ax.set_ylabel("Actual", color=TEXT_COL)
        ax.tick_params(colors=TEXT_COL, labelsize=9)
        ax.set_xticklabels(["No Disease", "Disease"], rotation=15)
        ax.set_yticklabels(["No Disease", "Disease"], rotation=0)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/confusion_matrices.png", dpi=150,
                bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    print("✓ Saved confusion_matrices.png")

def plot_model_comparison(results, out_dir="results"):
    names   = list(results.keys())
    metrics = ["accuracy", "f1", "roc_auc", "cv_mean"]
    labels  = ["Accuracy", "F1-Score", "ROC-AUC", "CV Accuracy"]
    x = np.arange(len(names)); width = 0.2
    colors = [ACCENT1, ACCENT2, ACCENT3, "#facc15"]

    fig, ax = _dark_fig((10, 5))
    for i, (metric, label, col) in enumerate(zip(metrics, labels, colors)):
        vals = [results[n][metric] for n in names]
        bars = ax.bar(x + i*width, vals, width, label=label, color=col, alpha=0.9)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                    f"{val:.3f}", ha="center", va="bottom",
                    color=TEXT_COL, fontsize=7.5)

    ax.set_xticks(x + width*1.5); ax.set_xticklabels(names, fontsize=9)
    ax.set_ylim(0, 1.08)
    ax.set_title("Model Performance Comparison", fontsize=12, fontweight="bold")
    ax.legend(facecolor="#1a1a1a", edgecolor="#333", labelcolor=TEXT_COL, fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/model_comparison.png", dpi=150,
                bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    print("✓ Saved model_comparison.png")

def plot_feature_importance(skb, rfe, feature_names, out_dir="results"):
    scores = skb.scores_
    scores_norm = (scores - scores.min()) / (scores.max() - scores.min())
    rfe_ranking = rfe.ranking_   # 1 = selected
    rfe_score   = 1 / rfe_ranking  # invert so higher = more important

    idx = np.argsort(scores_norm)[::-1]
    sorted_names  = [feature_names[i] for i in idx]
    sorted_skb    = scores_norm[idx]
    sorted_rfe    = rfe_score[idx]

    x = np.arange(len(feature_names)); width = 0.38
    fig, ax = _dark_fig((11, 5))
    ax.bar(x - width/2, sorted_skb, width, label="SelectKBest Score", color=ACCENT1, alpha=0.9)
    ax.bar(x + width/2, sorted_rfe, width, label="RFE Score",         color=ACCENT2, alpha=0.9)
    ax.set_xticks(x); ax.set_xticklabels(sorted_names, rotation=35, ha="right", fontsize=9)
    ax.set_title("Feature Importance — SelectKBest vs RFE", fontsize=12, fontweight="bold")
    ax.set_ylabel("Normalised Score")
    ax.legend(facecolor="#1a1a1a", edgecolor="#333", labelcolor=TEXT_COL, fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/feature_importance.png", dpi=150,
                bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    print("✓ Saved feature_importance.png")


# ──────────────────────────────────────────────
# 6. MAIN
# ──────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  HEART DISEASE PREDICTION — ML PIPELINE")
    print("  Author: Malvern Chikuhwa (Iccy)")
    print("=" * 55)

    # Load data
    df, feature_names = load_heart_data()
    print(f"\n📁 Dataset: {df.shape[0]} samples | {df.shape[1]-1} features")
    print(f"   Target distribution:\n{df['target'].value_counts().to_string()}\n")

    # EDA
    print("── EDA ─────────────────────────────────────────────")
    run_eda(df)

    # Split
    X = df[feature_names].values
    y = df["target"].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    print(f"\n Split → Train: {len(X_train)} | Test: {len(X_test)}")

    # Feature Selection
    print("\n── FEATURE SELECTION ───────────────────────────────")
    mask, selected_names, skb, rfe = select_features(X_train, y_train, feature_names, k=8)

    # Train & Evaluate
    print("── MODEL TRAINING & EVALUATION ─────────────────────")
    results, scaler = train_evaluate(X_train, X_test, y_train, y_test, mask)

    # Detailed reports
    for name, res in results.items():
        print(f"\n{name} — Classification Report:")
        print(res["report"])

    # Plots
    print("── GENERATING PLOTS ────────────────────────────────")
    plot_roc(results, y_test)
    plot_confusion_matrices(results)
    plot_model_comparison(results)
    plot_feature_importance(skb, rfe, feature_names)

    # Best model summary
    best = max(results, key=lambda k: results[k]["roc_auc"])
    print(f"\n🏆 Best model: {best}")
    print(f"   ROC-AUC : {results[best]['roc_auc']:.4f}")
    print(f"   Accuracy: {results[best]['accuracy']:.4f}")
    print(f"   F1-Score: {results[best]['f1']:.4f}")
    print("\n✅ Pipeline complete. Check the /results folder.\n")
