"""
experiment_zero_day.py — Leave-One-Attack-Out Zero-Day Detection Test
=====================================================================
Purpose:
    Sentinels claims it can flag *zero-day* (never-seen) attacks through the
    Isolation Forest, even when the Random Forest has never been trained on
    them. This experiment tests that claim directly.

    For each attack class A in {DDoS, PortScan, BruteForce}:
      1. Remove A from the training data completely, so A is a true zero-day.
      2. Train the scaler, Random Forest (on the remaining classes) and
         Isolation Forest (on benign traffic only), exactly like the main
         pipeline.
      3. Show the system the unseen A flows and the benign test flows, and
         apply the same hybrid fusion rule as `realtime_detector.py`:
            alert  if  RF predicts any attack class
                   or  RF predicts Benign and IF anomaly score < threshold
      4. Record who caught each A flow: the Random Forest (mislabelled as a
         different, known attack), the Isolation Forest zero-day rule, or
         nobody (missed, i.e. shown as Benign).

    As a reference, the same flows are also scored by a model that *was*
    trained on A ("seen" condition), showing how much detection is lost when
    the attack is new.

    The test is repeated over stratified k folds (mean ± std) and for two
    feature sets: all 15 features, and without destination_port/protocol
    (see experiment_ablation_cv.py for why the port matters).

Outputs:
    - logs/zero_day_results.json
    - logs/zero_day_report.md   (Markdown tables ready for LAB_REPORT.md)

Usage:
    python main.py --zero-day
    python experiment_zero_day.py --folds 5
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

import config
from data_preprocessing import _balance_classes, has_external_datasets
from experiment_ablation_cv import FEATURE_SETS, load_clean_dataset

console = Console()

ZERO_DAY_JSON_PATH: Path = config.LOGS_DIR / "zero_day_results.json"
ZERO_DAY_REPORT_PATH: Path = config.LOGS_DIR / "zero_day_report.md"

ATTACK_CLASSES: List[str] = [c for c in config.TARGET_CLASSES if c != "Benign"]
ZERO_DAY_FEATURE_SETS: List[str] = ["all_features", "no_port_no_protocol"]
# Alternative Isolation Forest thresholds, set so that this share of *training* benign
# flows would be flagged (the shipped threshold corresponds to roughly 5%).
TARGET_BENIGN_FPRS: List[float] = [0.05, 0.10, 0.20]


# ---------------------------------------------------------------------------
# Model building (mirrors data_preprocessing / train_clustering / train_classifier)
# ---------------------------------------------------------------------------
def _build_scaler() -> Pipeline:
    """log1p + StandardScaler, as fitted in data_preprocessing.py."""
    return Pipeline(
        steps=[
            ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scaler", StandardScaler()),
        ]
    )


def _build_rf(n_estimators: int, seed: int) -> RandomForestClassifier:
    """Random Forest with the same settings as train_classifier.py."""
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=config.RF_MAX_DEPTH,
        min_samples_split=config.RF_MIN_SAMPLES_SPLIT,
        min_samples_leaf=config.RF_MIN_SAMPLES_LEAF,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
    )


def _build_iso(seed: int) -> IsolationForest:
    """Isolation Forest with the same settings as train_clustering.py."""
    return IsolationForest(
        n_estimators=config.ISOLATION_FOREST_ESTIMATORS,
        contamination=config.ISOLATION_FOREST_CONTAMINATION,
        random_state=seed,
        n_jobs=-1,
    )


class _HybridSystem:
    """Scaler + Random Forest + Isolation Forest, fused like SentinelDetector.analyze_flow."""

    def __init__(self, n_estimators: int, seed: int) -> None:
        """Create untrained copies of the three models."""
        self.scaler = _build_scaler()
        self.rf = _build_rf(n_estimators, seed)
        self.iso = _build_iso(seed)

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "_HybridSystem":
        """Fit the scaler and RF on all given flows, and the Isolation Forest on the benign ones.

        Also stores the Isolation Forest's scores on its own training flows, which are
        used later to pick thresholds without looking at any test labels.
        """
        X_scaled = self.scaler.fit_transform(X)
        self.rf.fit(X_scaled, y)
        benign = y == "Benign"
        iso_train = X_scaled[benign] if benign.sum() >= 50 else X_scaled
        self.iso.fit(iso_train)
        self.train_benign_scores = self.iso.decision_function(iso_train)
        return self

    def score(self, X: pd.DataFrame) -> Dict[str, np.ndarray]:
        """Score flows and return, per flow, which part of the system raised an alert."""
        X_scaled = self.scaler.transform(X)
        rf_pred = self.rf.predict(X_scaled)
        iso_score = self.iso.decision_function(X_scaled)  # < 0 = anomaly
        rf_alert = rf_pred != "Benign"
        # Same rule as realtime_detector: zero-day alert only when RF says Benign
        iso_alert = (~rf_alert) & (iso_score < 0) & (iso_score < config.ZERO_DAY_ANOMALY_SCORE_THRESHOLD)
        return {
            "rf_pred": rf_pred,
            "iso_score": iso_score,
            "rf_alert": rf_alert,
            "iso_alert": iso_alert,
            "alert": rf_alert | iso_alert,
        }


# ---------------------------------------------------------------------------
# Experiment
# ---------------------------------------------------------------------------
def _summary(values: List[float]) -> Dict[str, float]:
    """Mean and sample standard deviation (ddof=1) of the per-fold values."""
    arr = np.asarray(values, dtype=float)
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0}


def run_zero_day_experiment(
    raw_dir: Optional[Path] = None,
    force_synthetic: bool = False,
    n_folds: int = 5,
    n_estimators: int = config.RF_N_ESTIMATORS,
    seed: int = config.RANDOM_STATE,
    feature_sets: Optional[List[str]] = None,
    output_json: Path = ZERO_DAY_JSON_PATH,
    output_md: Path = ZERO_DAY_REPORT_PATH,
) -> Dict[str, object]:
    """Run the leave-one-attack-out zero-day test and save JSON + Markdown reports."""
    config.ensure_directories()
    console.rule("[bold blue]Sentinels — Experiment: Leave-One-Attack-Out Zero-Day Test[/bold blue]")
    started = time.time()

    clean_df = load_clean_dataset(raw_dir, force_synthetic)
    df = _balance_classes(clean_df, config.MAX_SAMPLES_PER_CLASS, seed)
    # The generated synthetic CSV in data/raw/ does not count as real data
    using_real = has_external_datasets(raw_dir) and not force_synthetic
    labels = df[config.LABEL_COLUMN].values
    feature_sets = feature_sets or ZERO_DAY_FEATURE_SETS
    # Only attack classes present in the loaded data can be held out (e.g. the two
    # Friday CICIDS2017 files contain no BruteForce flows); a benign baseline is required.
    attacks = [a for a in ATTACK_CLASSES if a in set(labels)]
    if "Benign" not in set(labels) or not attacks:
        raise ValueError("The zero-day test needs Benign flows and at least one attack class in the data.")
    missing = [a for a in ATTACK_CLASSES if a not in attacks]
    if missing:
        console.print(f"[yellow]Skipping attack classes not in the data: {', '.join(missing)}[/yellow]")
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    splits = list(skf.split(df, labels))

    results: Dict[str, object] = {
        "meta": {
            "data_source": "CICIDS2017 files in data/raw/" if using_real else "synthetic dataset",
            "n_rows": int(len(df)),
            "class_counts": {k: int(v) for k, v in df[config.LABEL_COLUMN].value_counts().items()},
            "n_folds": n_folds,
            "n_estimators": n_estimators,
            "seed": seed,
            "zero_day_threshold": config.ZERO_DAY_ANOMALY_SCORE_THRESHOLD,
            "held_out_attacks": attacks,
            "iso_contamination": config.ISOLATION_FOREST_CONTAMINATION,
        },
        "feature_sets": {},
    }

    for fs_name in feature_sets:
        columns = FEATURE_SETS[fs_name]["columns"]
        X = df[columns]
        console.print(f"\n[bold]Feature set: {fs_name}[/bold] ({len(columns)} features)")

        # Fold-level accumulators
        per_attack: Dict[str, Dict[str, List[float]]] = {
            a: {k: [] for k in ("seen_detect", "rf_detect", "iso_detect", "hybrid_detect", "missed",
                                "benign_false_alarm", "iso_auc")}
            | {f"if_detect_at_{int(f * 100)}": [] for f in TARGET_BENIGN_FPRS}
            | {f"if_false_alarm_at_{int(f * 100)}": [] for f in TARGET_BENIGN_FPRS}
            for a in attacks
        }
        predicted_as: Dict[str, Dict[str, int]] = {a: {} for a in attacks}

        for fold_idx, (train_idx, test_idx) in enumerate(splits, start=1):
            y_train, y_test = labels[train_idx], labels[test_idx]

            # Reference: system trained on every class ("seen" condition)
            seen_system = _HybridSystem(n_estimators, seed).fit(X.iloc[train_idx], y_train)
            seen_scores = seen_system.score(X.iloc[test_idx])

            for attack in attacks:
                # Remove the held-out attack from training so it is a true zero-day
                keep = y_train != attack
                system = _HybridSystem(n_estimators, seed).fit(X.iloc[train_idx][keep], y_train[keep])

                # Test on benign flows (for false alarms) and the unseen attack only
                eval_mask = np.isin(y_test, ["Benign", attack])
                scores = system.score(X.iloc[test_idx][eval_mask])
                y_eval = y_test[eval_mask]
                is_attack = y_eval == attack
                is_benign = ~is_attack

                acc = per_attack[attack]
                acc["seen_detect"].append(float(seen_scores["alert"][y_test == attack].mean()))
                acc["rf_detect"].append(float(scores["rf_alert"][is_attack].mean()))
                acc["iso_detect"].append(float(scores["iso_alert"][is_attack].mean()))
                acc["hybrid_detect"].append(float(scores["alert"][is_attack].mean()))
                acc["missed"].append(float((~scores["alert"][is_attack]).mean()))
                acc["benign_false_alarm"].append(float(scores["alert"][is_benign].mean()))
                # ROC-AUC of the anomaly score: chance that a random attack flow scores
                # as more anomalous than a random benign flow (0.5 = no better than chance)
                acc["iso_auc"].append(
                    float(roc_auc_score(is_attack.astype(int), -scores["iso_score"]))
                )
                # Isolation Forest alone, with thresholds chosen from training benign scores
                for fpr in TARGET_BENIGN_FPRS:
                    thr = float(np.quantile(system.train_benign_scores, fpr))
                    flagged = scores["iso_score"] < thr
                    acc[f"if_detect_at_{int(fpr * 100)}"].append(float(flagged[is_attack].mean()))
                    acc[f"if_false_alarm_at_{int(fpr * 100)}"].append(float(flagged[is_benign].mean()))
                for cls, cnt in pd.Series(scores["rf_pred"][is_attack]).value_counts().items():
                    predicted_as[attack][str(cls)] = predicted_as[attack].get(str(cls), 0) + int(cnt)

            console.print(f"  fold {fold_idx}/{n_folds} done ({time.time() - started:.0f}s)")

        fs_result = {}
        for attack in attacks:
            fs_result[attack] = {k: _summary(v) for k, v in per_attack[attack].items()}
            total = sum(predicted_as[attack].values())
            fs_result[attack]["rf_predicted_as"] = {
                k: round(v / total, 4) for k, v in sorted(predicted_as[attack].items(), key=lambda kv: -kv[1])
            }
        results["feature_sets"][fs_name] = fs_result
        _print_table(fs_name, fs_result)

    results["meta"]["runtime_seconds"] = round(time.time() - started, 1)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(results, indent=2))
    output_md.write_text(render_markdown(results))
    console.print(f"[green]Saved results:[/green] {output_json}")
    console.print(f"[green]Saved Markdown tables:[/green] {output_md}")
    return results


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def _pct(stat: Dict[str, float]) -> str:
    """Format a {mean, std} fraction pair as "mean% ± std"."""
    return f"{stat['mean'] * 100:.1f}% ± {stat['std'] * 100:.1f}"


def _print_table(fs_name: str, fs_result: Dict[str, Dict[str, object]]) -> None:
    """Print the per-attack detection table for one feature set."""
    table = Table(title=f"Zero-day detection — {fs_name}", show_header=True)
    for col in ("Unseen attack", "Detected when seen", "Detected as zero-day",
                "  by RF (wrong class)", "  by IF rule", "Missed", "Benign false alarms", "IF ROC-AUC"):
        table.add_column(col, justify="right" if col != "Unseen attack" else "left")
    for attack, r in fs_result.items():
        table.add_row(
            attack, _pct(r["seen_detect"]), _pct(r["hybrid_detect"]), _pct(r["rf_detect"]),
            _pct(r["iso_detect"]), _pct(r["missed"]), _pct(r["benign_false_alarm"]),
            f"{r['iso_auc']['mean']:.3f}",
        )
    console.print(table)


def render_markdown(results: Dict[str, object]) -> str:
    """Build the Markdown report (logs/zero_day_report.md) from the results dictionary."""
    meta = results["meta"]
    lines = [
        "# Leave-One-Attack-Out Zero-Day Test",
        "",
        f"- Data source: {meta['data_source']} ({meta['n_rows']:,} balanced flows)",
        f"- Stratified {meta['n_folds']}-fold CV, seed {meta['seed']}; values are mean ± std across folds",
        f"- Random Forest: {meta['n_estimators']} trees; Isolation Forest: trained on benign flows only, "
        f"contamination {meta['iso_contamination']}; zero-day rule: RF says Benign and IF score < "
        f"{meta['zero_day_threshold']}",
        "",
        "Columns: *Detected when seen* = alert rate when the attack was in the training data; "
        "*Detected as zero-day* = alert rate when it was not; split into alerts raised by the Random Forest "
        "(predicting some other, known attack class) and by the Isolation Forest zero-day rule. "
        "*Benign false alarms* = alert rate on benign test flows for the model trained without that attack.",
        "",
    ]
    for fs_name, fs_result in results["feature_sets"].items():
        lines += [
            f"## Feature set: `{fs_name}`",
            "",
            "| Unseen attack | Detected when seen | Detected as zero-day | by RF (wrong class) | by IF rule "
            "| Missed | Benign false alarms | IF ROC-AUC |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for attack, r in fs_result.items():
            lines.append(
                f"| {attack} | {_pct(r['seen_detect'])} | **{_pct(r['hybrid_detect'])}** | "
                f"{_pct(r['rf_detect'])} | {_pct(r['iso_detect'])} | {_pct(r['missed'])} | "
                f"{_pct(r['benign_false_alarm'])} | {r['iso_auc']['mean']:.3f} ± {r['iso_auc']['std']:.3f} |"
            )
        lines += [
            "",
            "Isolation Forest alone with looser thresholds (threshold = score quantile of *training* benign "
            "flows; cells show unseen-attack detection rate / false-alarm rate on benign test flows):",
            "",
            "| Unseen attack | " + " | ".join(f"Target {int(f * 100)}% benign flagged" for f in TARGET_BENIGN_FPRS) + " |",
            "| :--- |" + " ---: |" * len(TARGET_BENIGN_FPRS),
        ]
        for attack, r in fs_result.items():
            cells = [
                f"{_pct(r[f'if_detect_at_{int(f * 100)}'])} / {_pct(r[f'if_false_alarm_at_{int(f * 100)}'])}"
                for f in TARGET_BENIGN_FPRS
            ]
            lines.append(f"| {attack} | " + " | ".join(cells) + " |")
        lines += ["", "Random Forest predictions for the unseen attack's flows:", ""]
        for attack, r in fs_result.items():
            parts = ", ".join(f"{k} {v * 100:.1f}%" for k, v in r["rf_predicted_as"].items())
            lines.append(f"- {attack}: {parts}")
        lines.append("")
    return "\n".join(lines)


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Command-line options when this file is run directly (python experiment_zero_day.py)."""
    parser = argparse.ArgumentParser(description="Leave-one-attack-out zero-day detection test")
    parser.add_argument("--folds", type=int, default=5, help="Number of CV folds (default 5)")
    parser.add_argument("--trees", type=int, default=config.RF_N_ESTIMATORS, help="Random Forest trees")
    parser.add_argument("--synthetic", action="store_true", help="Force the synthetic dataset")
    parser.add_argument("--raw-dir", type=Path, default=None, help="Directory with CICIDS2017 files")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = _parse_args()
    run_zero_day_experiment(
        raw_dir=args.raw_dir,
        force_synthetic=args.synthetic,
        n_folds=args.folds,
        n_estimators=args.trees,
    )
