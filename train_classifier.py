"""
train_classifier.py — Stage 2B: Supervised Attack Classification Engine
=======================================================================
Role in Architecture:
    Classifies incoming network flows into specific known threat categories:
    `Benign`, `DDoS`, `PortScan`, and `BruteForce`.

Why Random Forest?
    - Handles nonlinear interactions between ports, TCP flags, and packet rates
      naturally (e.g., high SYN + short duration -> PortScan vs high SYN + huge
      forward packet volume -> DDoS).
    - Provides calibrated class probabilities (`predict_proba`) used by the
      real-time detector to score confidence and trigger severity levels.
    - Exposes feature importances so we can explain *which* network behaviors
      drive intrusion decisions during lab evaluations.

Outputs:
    - models/rf_classifier.joblib
    - logs/confusion_matrix.png & logs/feature_importance.png
    - logs/evaluation_metrics.json
"""

from __future__ import annotations

import json
from typing import Any, Dict, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")  # Non-interactive backend for headless / CLI execution

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from rich.console import Console
from rich.table import Table
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

import config

console = Console()


def _load_processed_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load the scaled train/test CSVs written by data_preprocessing.py (Stage 1)."""
    if not config.TRAIN_DATA_PATH.exists() or not config.TEST_DATA_PATH.exists():
        raise FileNotFoundError(
            "Preprocessed datasets not found. Run `python main.py --preprocess` first."
        )
    train_df = pd.read_csv(config.TRAIN_DATA_PATH)
    test_df = pd.read_csv(config.TEST_DATA_PATH)
    return train_df, test_df


def _plot_confusion_matrix(
    y_true: pd.Series,
    y_pred: np.ndarray,
    labels: list[str],
    accuracy: float,
) -> None:
    """Export a clean annotated Confusion Matrix heatmap.

    Rows are the true classes, columns the predicted classes: the diagonal holds the
    correct predictions and every off-diagonal cell is one kind of mistake (e.g. the
    Benign row / BruteForce column counts benign flows wrongly flagged as attacks).
    """
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    sns.set_theme(style="white")
    fig, ax = plt.subplots(figsize=(8, 6.5), dpi=150)

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar_kws={"label": "Flow Count"},
        linewidths=0.5,
        linecolor="#d0d7de",
        ax=ax,
    )
    ax.set_title(
        f"Sentinels NIDS — Random Forest Confusion Matrix (Accuracy: {accuracy * 100:.2f}%)",
        fontsize=12,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlabel("Predicted Class", fontsize=11, fontweight="bold")
    ax.set_ylabel("Actual Class", fontsize=11, fontweight="bold")

    plt.tight_layout()
    plt.savefig(config.CONFUSION_MATRIX_PATH, bbox_inches="tight")
    plt.close(fig)


def _plot_feature_importance(model: RandomForestClassifier) -> None:
    """Export a horizontal bar chart of Random Forest feature importances.

    Importance = how much a feature reduces Gini impurity across all splits of all
    trees, normalised to sum to 1. A high value means the trees rely on it often;
    it does not prove the feature *causes* the class (see the port ablation in
    LAB_REPORT.md Section 4.5).
    """
    importances = model.feature_importances_
    order = np.argsort(importances)  # ascending, so the most important bar is drawn on top
    sorted_features = [config.FEATURE_COLUMNS[i] for i in order]
    sorted_scores = importances[order]

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(9, 6), dpi=150)
    colors = sns.color_palette("viridis", len(sorted_features))
    ax.barh(sorted_features, sorted_scores, color=colors)
    ax.set_title("Sentinels NIDS — Random Forest Feature Importances", fontsize=12, fontweight="bold")
    ax.set_xlabel("Importance Score (Gini Reduction)", fontsize=10)
    ax.set_ylabel("Network Flow Feature", fontsize=10)

    # Extra x-axis room so the value labels next to each bar fit inside the plot
    ax.set_xlim(0, float(sorted_scores.max()) * 1.16)
    for idx, val in enumerate(sorted_scores):
        ax.text(val + 0.003, idx, f"{val:.3f}", va="center", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(config.FEATURE_IMPORTANCE_PATH, bbox_inches="tight")
    plt.close(fig)


def run_classifier_training() -> Dict[str, Any]:
    """Train Random Forest classifier, evaluate metrics, save model and visual reports.

    Steps: load the scaled split -> fit the forest on the training part -> predict
    the held-out test part -> compute accuracy and per-class precision/recall/F1 ->
    save the model, two plots and a JSON summary (shown in the dashboard).
    Returns that summary as a dictionary.
    """
    config.ensure_directories()
    console.rule("[bold green]Sentinels — Stage 2B: Supervised Attack Classification[/bold green]")

    train_df, test_df = _load_processed_data()
    X_train = train_df[config.FEATURE_COLUMNS]
    y_train = train_df[config.LABEL_COLUMN]
    X_test = test_df[config.FEATURE_COLUMNS]
    y_test = test_df[config.LABEL_COLUMN]

    console.print(
        f"[cyan]Training Random Forest Classifier "
        f"(n_estimators={config.RF_N_ESTIMATORS}, max_depth={config.RF_MAX_DEPTH})...[/cyan]"
    )

    # Hyperparameters come from config.py. class_weight="balanced" weights each class
    # inversely to its size, so the smaller BruteForce class counts as much as the
    # others; n_jobs=-1 trains the trees on all CPU cores in parallel.
    clf = RandomForestClassifier(
        n_estimators=config.RF_N_ESTIMATORS,
        max_depth=config.RF_MAX_DEPTH,
        min_samples_split=config.RF_MIN_SAMPLES_SPLIT,
        min_samples_leaf=config.RF_MIN_SAMPLES_LEAF,
        class_weight="balanced",
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    # Determine present target classes in canonical order
    present_labels = [c for c in config.TARGET_CLASSES if c in set(y_test.unique()) | set(y_train.unique())]

    # Macro averages give every class equal weight, regardless of how many flows it has.
    # Precision = of the flows predicted as a class, how many really were;
    # recall = of the flows of a class, how many were found; F1 = their harmonic mean.
    acc = float(accuracy_score(y_test, y_pred))
    prec_macro = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_test, y_pred, average="macro", zero_division=0))

    report_dict = classification_report(
        y_test,
        y_pred,
        labels=present_labels,
        output_dict=True,
        zero_division=0,
    )

    # Render rich per-class evaluation table
    metrics_table = Table(
        title=f"Random Forest Classification Metrics (Overall Accuracy: {acc * 100:.2f}%)",
        show_header=True,
    )
    metrics_table.add_column("Traffic Class", style="bold cyan")
    metrics_table.add_column("Precision", justify="right")
    metrics_table.add_column("Recall", justify="right")
    metrics_table.add_column("F1-Score", justify="right")
    metrics_table.add_column("Support", justify="right")

    for cls in present_labels:
        cls_metrics = report_dict[cls]
        metrics_table.add_row(
            cls,
            f"{cls_metrics['precision']:.4f}",
            f"{cls_metrics['recall']:.4f}",
            f"{cls_metrics['f1-score']:.4f}",
            f"{int(cls_metrics['support']):,}",
        )

    metrics_table.add_section()
    metrics_table.add_row(
        "[bold]Macro Average[/bold]",
        f"[bold]{prec_macro:.4f}[/bold]",
        f"[bold]{rec_macro:.4f}[/bold]",
        f"[bold]{f1_macro:.4f}[/bold]",
        f"[bold]{len(y_test):,}[/bold]",
    )
    console.print(metrics_table)

    # Save trained classifier, plots, and JSON metrics (joblib stores the whole fitted
    # model, so realtime_detector.py can load it without retraining)
    joblib.dump(clf, config.RF_CLASSIFIER_PATH)
    _plot_confusion_matrix(y_test, y_pred, labels=present_labels, accuracy=acc)
    _plot_feature_importance(clf)

    summary_metrics: Dict[str, Any] = {
        "accuracy": round(acc, 4),
        "macro_precision": round(prec_macro, 4),
        "macro_recall": round(rec_macro, 4),
        "macro_f1": round(f1_macro, 4),
        "per_class": {
            cls: {
                "precision": round(float(report_dict[cls]["precision"]), 4),
                "recall": round(float(report_dict[cls]["recall"]), 4),
                "f1_score": round(float(report_dict[cls]["f1-score"]), 4),
                "support": int(report_dict[cls]["support"]),
            }
            for cls in present_labels
        },
        # Eight most important features, highest first
        "top_features": [
            {"feature": feat, "importance": round(float(imp), 4)}
            for feat, imp in sorted(
                zip(config.FEATURE_COLUMNS, clf.feature_importances_),
                key=lambda item: item[1],
                reverse=True,
            )[:8]
        ],
    }

    with open(config.EVALUATION_METRICS_PATH, "w", encoding="utf-8") as fh:
        json.dump(summary_metrics, fh, indent=2)

    console.print(f"[green]Saved Random Forest model:[/green]      {config.RF_CLASSIFIER_PATH}")
    console.print(f"[green]Saved Confusion Matrix plot:[/green]    {config.CONFUSION_MATRIX_PATH}")
    console.print(f"[green]Saved Feature Importance plot:[/green]  {config.FEATURE_IMPORTANCE_PATH}")
    console.print(f"[green]Saved Evaluation Metrics JSON:[/green]  {config.EVALUATION_METRICS_PATH}")

    return summary_metrics


if __name__ == "__main__":
    run_classifier_training()
