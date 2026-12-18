"""
train_clustering.py — Step 2A: train the two models that learn without answers
================================================================================
What this file does:
    Trains two "unsupervised" models. Unsupervised means they never see the
    right answers (Benign, DDoS, ...); they only look at the numbers and find
    patterns on their own. This lets them notice strange traffic even if it
    does not match any attack we know.

The two models:
    1. K-Means (4 groups): sorts all flows into 4 groups of similar behaviour,
       without looking at the answers. Only afterwards do we check what kind of
       traffic ended up in each group, and give each group a risk level
       (LOW / MEDIUM / HIGH) that the detector shows next to each flow.
    2. Isolation Forest: learns what *normal* traffic looks like, using normal
       flows only. Anything very different from normal (a flood, a scan, or a
       brand-new attack) gets a negative "strangeness" score.

What it saves:
    - models/kmeans.joblib, models/isolation_forest.joblib, models/cluster_profiles.json
    - logs/pca_clusters.png (a 2D picture of the groups and the unusual flows)
    - logs/clustering_metrics.json (the grouping score and how many attacks were flagged)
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
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import silhouette_score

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


def _profile_clusters(
    cluster_ids: np.ndarray,
    labels: pd.Series,
) -> Dict[str, Dict[str, Any]]:
    """Describe each K-Means group and give it a risk level.

    K-Means made the groups without seeing the answers. Now, afterwards, we look
    at which kinds of traffic ended up in each group, and give the group a risk
    level based on how much of it is attack traffic:
        70% or more attacks -> HIGH,  30% or more -> MEDIUM,  otherwise LOW.
    The detector shows this level next to each flow's group.
    """
    profiles: Dict[str, Dict[str, Any]] = {}
    for cid in sorted(np.unique(cluster_ids)):
        mask = cluster_ids == cid
        subset_labels = labels[mask]
        total = int(mask.sum())
        counts = subset_labels.value_counts().to_dict()
        dominant_label = str(subset_labels.mode().iloc[0]) if total > 0 else "Unknown"  # the most common kind of traffic in this group
        benign_count = int(counts.get("Benign", 0))
        attack_ratio = 1.0 - (benign_count / total) if total > 0 else 0.0

        if attack_ratio >= 0.70:
            risk_level = "HIGH"
        elif attack_ratio >= 0.30:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"

        profiles[str(int(cid))] = {
            "cluster_id": int(cid),
            "size": total,
            "dominant_label": dominant_label,
            "attack_ratio": round(attack_ratio, 4),
            "risk_level": risk_level,
            "class_breakdown": {str(k): int(v) for k, v in counts.items()},
        }
    return profiles


def _plot_pca_clusters(
    X_test: np.ndarray,
    y_test: pd.Series,
    kmeans_model: KMeans,
    kmeans_preds: np.ndarray,
    iso_preds: np.ndarray,
    sil_score: float,
) -> None:
    """Draw two side-by-side pictures: the K-Means groups, and the unusual flows.

    Each flow has 15 numbers, and we cannot draw 15 dimensions. PCA squeezes the 15
    numbers down to 2, keeping as much of the differences between flows as it can,
    so we can draw them on a flat chart. It is only an approximation: groups that
    overlap in the picture may still be separate in the full data. The axis labels
    show how much of the differences each axis keeps.
    """
    pca = PCA(n_components=2, random_state=config.RANDOM_STATE)
    X_pca = pca.fit_transform(X_test)
    centroids_pca = pca.transform(kmeans_model.cluster_centers_)  # squeeze the group centres to 2D as well
    var_ratio = pca.explained_variance_ratio_ * 100.0

    # Draw a random sample of points if there are too many, so the chart stays readable
    max_plot_points = 3000
    if len(X_pca) > max_plot_points:
        rng = np.random.default_rng(config.RANDOM_STATE)
        idx = rng.choice(len(X_pca), size=max_plot_points, replace=False)
    else:
        idx = np.arange(len(X_pca))

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), dpi=150)

    # Left picture: the K-Means groups and their centres
    palette = sns.color_palette("tab10", n_colors=config.KMEANS_N_CLUSTERS)
    for cid in range(config.KMEANS_N_CLUSTERS):
        mask = kmeans_preds[idx] == cid
        axes[0].scatter(
            X_pca[idx][mask, 0],
            X_pca[idx][mask, 1],
            s=18,
            alpha=0.60,
            color=palette[cid],
            label=f"Cluster {cid}",
        )
    axes[0].scatter(
        centroids_pca[:, 0],
        centroids_pca[:, 1],
        s=180,
        c="black",
        marker="X",
        edgecolors="white",
        linewidths=1.2,
        label="Centroids",
        zorder=5,
    )
    axes[0].set_title(
        f"K-Means Traffic Clusters (k={config.KMEANS_N_CLUSTERS}, Silhouette={sil_score:.3f})",
        fontsize=12,
        fontweight="bold",
    )
    axes[0].set_xlabel(f"PC1 ({var_ratio[0]:.1f}% variance)")
    axes[0].set_ylabel(f"PC2 ({var_ratio[1]:.1f}% variance)")
    axes[0].legend(frameon=True, fontsize=9)

    # Right picture: flows the Isolation Forest calls normal vs unusual
    normal_mask = iso_preds[idx] == 1
    anomaly_mask = iso_preds[idx] == -1
    axes[1].scatter(
        X_pca[idx][normal_mask, 0],
        X_pca[idx][normal_mask, 1],
        s=16,
        alpha=0.55,
        color="#2ca02c",
        label=f"Normal ({int(normal_mask.sum())})",
    )
    axes[1].scatter(
        X_pca[idx][anomaly_mask, 0],
        X_pca[idx][anomaly_mask, 1],
        s=22,
        alpha=0.70,
        color="#d62728",
        marker="^",
        label=f"Anomaly ({int(anomaly_mask.sum())})",
    )
    # Write on the chart what share of the attacks it flagged (flagged attacks / all attacks)
    is_actual_attack = (y_test.values != "Benign")
    attack_recall = (
        float(((iso_preds == -1) & is_actual_attack).sum()) / max(int(is_actual_attack.sum()), 1)
    )
    axes[1].set_title(
        f"Isolation Forest Anomaly Detection (Attack Recall={attack_recall * 100:.1f}%)",
        fontsize=12,
        fontweight="bold",
    )
    axes[1].set_xlabel(f"PC1 ({var_ratio[0]:.1f}% variance)")
    axes[1].set_ylabel(f"PC2 ({var_ratio[1]:.1f}% variance)")
    axes[1].legend(frameon=True, fontsize=9)

    # Zoom in so a few extreme points do not squash all the other points into a corner
    all_x = np.concatenate([X_pca[idx, 0], centroids_pca[:, 0]])
    all_y = np.concatenate([X_pca[idx, 1], centroids_pca[:, 1]])
    x_lo, x_hi = np.percentile(all_x, [1, 99])
    y_lo, y_hi = np.percentile(all_y, [1, 99])
    x_pad = max((x_hi - x_lo) * 0.12, 0.5)
    y_pad = max((y_hi - y_lo) * 0.12, 0.5)
    for ax in axes:
        ax.set_xlim(x_lo - x_pad, x_hi + x_pad)
        ax.set_ylim(y_lo - y_pad, y_hi + y_pad)

    fig.suptitle("Sentinels NIDS — Unsupervised 2D PCA Traffic Analysis", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(config.PCA_PLOT_PATH, bbox_inches="tight")
    plt.close(fig)


def run_clustering_training() -> Dict[str, Any]:
    """Train K-Means and the Isolation Forest, check how well they did, and save them.

    Returns a dictionary with: the grouping score, the share of attacks the
    Isolation Forest flagged, the share of normal flows it wrongly flagged, and
    the description of each group. The same is saved to logs/clustering_metrics.json
    for the dashboard.
    """
    config.ensure_directories()
    console.rule("[bold magenta]Sentinels — Stage 2A: Unsupervised Clustering & Anomaly Detection[/bold magenta]")

    train_df, test_df = _load_processed_data()
    X_train = train_df[config.FEATURE_COLUMNS].values
    y_train = train_df[config.LABEL_COLUMN]
    X_test = test_df[config.FEATURE_COLUMNS].values
    y_test = test_df[config.LABEL_COLUMN]

    # 1. K-Means: sort the flows into 4 groups, without using the answers.
    # It places 4 centre points and puts each flow in the group of the nearest centre.
    # "Nearest" is measured with all 15 numbers, which is why they must be on a similar scale.
    console.print(f"[cyan]Training K-Means (n_clusters={config.KMEANS_N_CLUSTERS})...[/cyan]")
    kmeans = KMeans(
        n_clusters=config.KMEANS_N_CLUSTERS,
        n_init=config.KMEANS_N_INIT,
        random_state=config.RANDOM_STATE,
    )
    train_clusters = kmeans.fit_predict(X_train)
    test_clusters = kmeans.predict(X_test)

    # Silhouette score (from -1 to 1): is each flow much closer to its own group than to
    # the next group? Higher = the groups are more clearly separate.
    sil_sample = min(config.SILHOUETTE_SAMPLE_SIZE, len(X_test))
    sil_score = float(
        silhouette_score(
            X_test,
            test_clusters,
            sample_size=sil_sample,
            random_state=config.RANDOM_STATE,
        )
    )
    cluster_profiles = _profile_clusters(train_clusters, y_train)

    # Print a table describing each group
    cluster_table = Table(
        title=f"K-Means Cluster Profiles (Silhouette Score: {sil_score:.4f})",
        show_header=True,
    )
    cluster_table.add_column("Cluster", justify="center", style="bold cyan")
    cluster_table.add_column("Samples", justify="right")
    cluster_table.add_column("Dominant Traffic", style="bold")
    cluster_table.add_column("Attack Share", justify="right")
    cluster_table.add_column("Risk Tier", justify="center")

    for cid, info in cluster_profiles.items():
        risk_color = {"HIGH": "red", "MEDIUM": "yellow", "LOW": "green"}[info["risk_level"]]
        cluster_table.add_row(
            cid,
            f"{info['size']:,}",
            info["dominant_label"],
            f"{info['attack_ratio'] * 100:.1f}%",
            f"[{risk_color}]{info['risk_level']}[/{risk_color}]",
        )
    console.print(cluster_table)

    # 2. Isolation Forest: learn what normal traffic looks like.
    # It keeps cutting the data at random places. A strange flow gets separated from
    # the rest after only a few cuts, so it gets a low (negative) score. Because it only
    # learns from normal flows, "strange" means "unlike normal traffic". If there are
    # fewer than 50 normal flows, it learns from all flows instead.
    console.print("[cyan]Training Isolation Forest anomaly detector on normal traffic baseline...[/cyan]")
    benign_mask = (y_train == "Benign").values
    X_iso_train = X_train[benign_mask] if benign_mask.sum() >= 50 else X_train

    iso_forest = IsolationForest(
        n_estimators=config.ISOLATION_FOREST_ESTIMATORS,
        contamination=config.ISOLATION_FOREST_CONTAMINATION,
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
    )
    iso_forest.fit(X_iso_train)
    iso_test_preds = iso_forest.predict(X_test)  # 1 = normal, -1 = unusual

    # Check it on the test data:
    # false alarm rate = share of normal flows wrongly flagged; detection rate = share of attacks flagged
    is_benign_test = (y_test == "Benign").values
    is_attack_test = ~is_benign_test
    benign_fp_rate = float(((iso_test_preds == -1) & is_benign_test).sum()) / max(int(is_benign_test.sum()), 1)
    attack_detect_rate = float(((iso_test_preds == -1) & is_attack_test).sum()) / max(int(is_attack_test.sum()), 1)

    iso_table = Table(title="Isolation Forest Anomaly Evaluation (Test Set)", show_header=True)
    iso_table.add_column("Traffic Subset", style="bold cyan")
    iso_table.add_column("Total Flows", justify="right")
    iso_table.add_column("Flagged Anomalous", justify="right")
    iso_table.add_column("Rate (%)", justify="right")
    for cls in config.TARGET_CLASSES:
        cls_mask = (y_test == cls).values
        cls_total = int(cls_mask.sum())
        cls_flagged = int(((iso_test_preds == -1) & cls_mask).sum())
        rate = (cls_flagged / cls_total * 100.0) if cls_total else 0.0
        iso_table.add_row(cls, f"{cls_total:,}", f"{cls_flagged:,}", f"{rate:.1f}%")
    console.print(iso_table)

    # Save the models, the group descriptions, and the picture
    joblib.dump(kmeans, config.KMEANS_MODEL_PATH)
    joblib.dump(iso_forest, config.ISOLATION_FOREST_PATH)
    with open(config.CLUSTER_PROFILES_PATH, "w", encoding="utf-8") as fh:
        json.dump(cluster_profiles, fh, indent=2)

    _plot_pca_clusters(
        X_test=X_test,
        y_test=y_test,
        kmeans_model=kmeans,
        kmeans_preds=test_clusters,
        iso_preds=iso_test_preds,
        sil_score=sil_score,
    )

    console.print(f"[green]Saved K-Means model:[/green]          {config.KMEANS_MODEL_PATH}")
    console.print(f"[green]Saved Isolation Forest model:[/green] {config.ISOLATION_FOREST_PATH}")
    console.print(f"[green]Saved Cluster Profiles:[/green]       {config.CLUSTER_PROFILES_PATH}")
    console.print(f"[green]Saved 2D PCA cluster plot:[/green]    {config.PCA_PLOT_PATH}")

    metrics_payload = {
        "silhouette_score": round(sil_score, 4),
        "isolation_forest_attack_recall": round(attack_detect_rate, 4),
        "isolation_forest_benign_fpr": round(benign_fp_rate, 4),
        "cluster_profiles": cluster_profiles,
    }
    with open(config.CLUSTERING_METRICS_PATH, "w", encoding="utf-8") as fh:
        json.dump(metrics_payload, fh, indent=2)

    return metrics_payload


if __name__ == "__main__":
    run_clustering_training()
