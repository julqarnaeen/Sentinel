"""
train_classifier.py — Step 2B: train the model that names the attack
=====================================================================
What this file does:
    Trains a Random Forest: a "supervised" model, meaning it learns from flows
    that come with the right answer. Afterwards it can label new flows as
    `Benign`, `DDoS`, `PortScan` or `BruteForce`.

Why a Random Forest?
    - It is a group of decision trees (each one a chain of yes/no questions like
      "more than 100 packets?"). Each tree votes, and the most votes wins.
    - It can combine clues: many "let's connect" flags in a short time looks like
      a port scan, but many of them with a huge number of packets looks like DDoS.
    - The share of trees that agree tells us how sure it is (used to set the alert level).
    - It reports which features it relied on most, so we can explain its decisions.

What it saves:
    - models/rf_classifier.joblib
    - logs/confusion_matrix.png and logs/feature_importance.png
    - logs/evaluation_metrics.json
"""

from __future__ import annotations

import json
from typing import Any, Dict, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")  # save charts straight to files, without opening a window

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

# When this file is started directly (python sentinels/<name>.py), Python only looks
# inside sentinels/, so add the project folder so that "from sentinels import ..." works.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path

    _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

from sentinels import config

console = Console()


def _load_processed_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load the train and test tables saved by data_preprocessing.py (step 1)."""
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
    """Save a confusion matrix: a table of right and wrong answers.

    Each row is the real answer, each column is what the model guessed. The
    diagonal (top-left to bottom-right) counts correct guesses; every other box
    is one kind of mistake (e.g. row Benign, column BruteForce = normal flows the
    model wrongly called password guessing).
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
    """Save a bar chart showing which features the Random Forest relied on most.

    A feature's importance is how much its questions helped the trees separate the
    classes, added up over all trees (all importances add up to 1). A high value
    means the trees use it a lot; it does not prove that feature *causes* the attack
    (see the port experiment in ablation_cv.py).
    """
    importances = model.feature_importances_
    order = np.argsort(importances)  # smallest first, so the most important bar ends up on top
    sorted_features = [config.FEATURE_COLUMNS[i] for i in order]
    sorted_scores = importances[order]

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(9, 6), dpi=150)
    colors = sns.color_palette("viridis", len(sorted_features))
    ax.barh(sorted_features, sorted_scores, color=colors)
    ax.set_title("Sentinels NIDS — Random Forest Feature Importances", fontsize=12, fontweight="bold")
    ax.set_xlabel("Importance Score (Gini Reduction)", fontsize=10)
    ax.set_ylabel("Network Flow Feature", fontsize=10)

    # Leave extra room on the right so the numbers next to each bar fit
    ax.set_xlim(0, float(sorted_scores.max()) * 1.16)
    for idx, val in enumerate(sorted_scores):
        ax.text(val + 0.003, idx, f"{val:.3f}", va="center", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(config.FEATURE_IMPORTANCE_PATH, bbox_inches="tight")
    plt.close(fig)


def run_classifier_training() -> Dict[str, Any]:
    """Train the Random Forest, test it, and save the model and its charts.

    Steps: load the data -> train on the 80% training part -> predict the 20% test
    part it has never seen -> work out the scores -> save the model, two charts
    and a summary file (shown in the dashboard). Returns the summary.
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

    # The settings come from config.py. class_weight="balanced" gives smaller classes
    # more weight, so the smaller BruteForce class counts as much as the others.
    # n_jobs=-1 builds several trees at once, using every CPU core.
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

    # Which of the 4 classes appear in the data, in our usual order
    present_labels = [c for c in config.TARGET_CLASSES if c in set(y_test.unique()) | set(y_train.unique())]

    # The scores (each class counts equally, however many flows it has):
    # accuracy  = share of all flows guessed right;
    # precision = when it says "DDoS", how often is it really DDoS?
    # recall    = of all real DDoS flows, how many did it find?
    # F1        = one number that balances precision and recall.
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

    # Print a table with the scores for each class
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

    # Save the trained model, the charts and the scores. joblib saves the whole
    # model to a file, so realtime_detector.py can load it without training again.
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
        # The 8 most important features, most important first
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
