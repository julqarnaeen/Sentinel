"""
experiment_ablation_cv.py — Feature Ablation & Stratified Cross-Validation
==========================================================================
Purpose:
    The headline Random Forest result (99.87% accuracy, single 80/20 split) is
    a single number from one random split. This experiment asks two questions a
    reviewer will ask about it:

    1. Does the model rely on the destination port as a shortcut?
       In CICIDS2017 the port almost identifies the class on its own
       (DDoS -> port 80, BruteForce -> ports 21/22). We retrain with the port
       removed and compare. `protocol` is removed together with the port in the
       strict variant, because CICIDS2017 has no protocol column and
       `_normalize_dataframe` infers it *from the port*, so it leaks port
       information too.

    2. How stable is the score?
       Instead of one split we use stratified k-fold cross-validation and
       report mean ± standard deviation for every metric.

    Every configuration is run on two versions of the data:
      - "original": exactly the cleaned + balanced data used by the main
        pipeline (comparable to the lab report numbers);
      - "deduplicated": identical flow rows removed before balancing. CICIDS2017
        contains many byte-for-byte duplicate flows, which land on both sides of
        a random split and inflate test scores.

    The scaler (log1p + StandardScaler) is fitted inside each fold on that
    fold's training part only, so no test information leaks into training.

Outputs:
    - logs/ablation_cv_results.json  (all fold-level and summary numbers)
    - logs/ablation_cv_report.md     (Markdown tables ready for LAB_REPORT.md)

Usage:
    python main.py --ablation                # 5 folds, default RF settings
    python experiment_ablation_cv.py --folds 5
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

import config
from data_preprocessing import (
    _balance_classes,
    _discover_raw_datasets,
    _normalize_dataframe,
    generate_synthetic_dataset,
)

console = Console()

ABLATION_JSON_PATH: Path = config.LOGS_DIR / "ablation_cv_results.json"
ABLATION_REPORT_PATH: Path = config.LOGS_DIR / "ablation_cv_report.md"

# The two features that carry port information (protocol is derived from the port)
PORT_FEATURES: List[str] = ["destination_port", "protocol"]

# Feature sets compared in the ablation (name -> (description, columns))
FEATURE_SETS: Dict[str, Dict[str, object]] = {
    "all_features": {
        "description": "All 15 features (as in the main pipeline)",
        "columns": list(config.FEATURE_COLUMNS),
    },
    "no_port": {
        "description": "Without destination_port",
        "columns": [c for c in config.FEATURE_COLUMNS if c != "destination_port"],
    },
    "no_port_no_protocol": {
        "description": "Without destination_port and protocol (protocol is inferred from the port)",
        "columns": [c for c in config.FEATURE_COLUMNS if c not in PORT_FEATURES],
    },
    "port_only": {
        "description": "Only destination_port and protocol (how far the port alone gets)",
        "columns": list(PORT_FEATURES),
    },
}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_clean_dataset(raw_dir: Optional[Path] = None, force_synthetic: bool = False) -> pd.DataFrame:
    """Load and clean raw data exactly like `run_preprocessing` does (before balancing)."""
    source_dir = raw_dir if raw_dir is not None else config.RAW_DATA_DIR
    dataset_files = [] if force_synthetic else _discover_raw_datasets(source_dir)
    if not dataset_files:
        console.print("[yellow]No CICIDS2017 files in data/raw/ — using the synthetic dataset.[/yellow]")
        raw_df = generate_synthetic_dataset()
    else:
        frames = []
        for path in dataset_files:
            console.print(f"  • Reading [bold]{path.name}[/bold]...")
            if path.suffix.lower() == ".parquet":
                frames.append(pd.read_parquet(path))
            else:
                frames.append(pd.read_csv(path, low_memory=False))
        raw_df = pd.concat(frames, ignore_index=True)
    return _normalize_dataframe(raw_df)


def build_dataset_variants(clean_df: pd.DataFrame, seed: int) -> Dict[str, pd.DataFrame]:
    """Return the 'original' and 'deduplicated' balanced datasets."""
    # Two rows count as duplicates only if all 15 features AND the label are identical
    subset = config.FEATURE_COLUMNS + [config.LABEL_COLUMN]
    deduped = clean_df.drop_duplicates(subset=subset).reset_index(drop=True)
    return {
        "original": _balance_classes(clean_df, config.MAX_SAMPLES_PER_CLASS, seed),
        "deduplicated": _balance_classes(deduped, config.MAX_SAMPLES_PER_CLASS, seed),
    }


# ---------------------------------------------------------------------------
# Model & cross-validation
# ---------------------------------------------------------------------------
def build_model(n_estimators: int, seed: int) -> Pipeline:
    """Same preprocessing and Random Forest settings as the main pipeline.

    Wrapping scaler + model in one Pipeline means `fit` learns the scaling from the
    fold's training rows only, which is what keeps cross-validation leak-free.
    """
    return Pipeline(
        steps=[
            ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scaler", StandardScaler()),
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_depth=config.RF_MAX_DEPTH,
                    min_samples_split=config.RF_MIN_SAMPLES_SPLIT,
                    min_samples_leaf=config.RF_MIN_SAMPLES_LEAF,
                    class_weight="balanced",
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def cross_validate_feature_set(
    df: pd.DataFrame,
    columns: List[str],
    n_folds: int,
    n_estimators: int,
    seed: int,
) -> Dict[str, object]:
    """Run stratified k-fold CV for one feature set and return fold + summary metrics.

    The data is split into `n_folds` parts with the same class mix; each part is
    the test set once while the model trains on the rest. Feature importances are
    averaged over the folds.
    """
    X = df[columns]
    y = df[config.LABEL_COLUMN].values
    classes = [c for c in config.TARGET_CLASSES if c in set(y)]
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    folds: List[Dict[str, object]] = []
    importances = np.zeros(len(columns))
    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):
        model = build_model(n_estimators, seed)
        model.fit(X.iloc[train_idx], y[train_idx])
        y_pred = model.predict(X.iloc[test_idx])
        y_true = y[test_idx]

        per_class = f1_score(y_true, y_pred, labels=classes, average=None, zero_division=0)
        folds.append(
            {
                "fold": fold_idx,
                "accuracy": float(accuracy_score(y_true, y_pred)),
                "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
                "per_class_f1": {cls: float(v) for cls, v in zip(classes, per_class)},
            }
        )
        importances += model.named_steps["rf"].feature_importances_

    def _summary(values: List[float]) -> Dict[str, float]:
        """Mean and sample standard deviation (ddof=1) of the per-fold values."""
        arr = np.asarray(values, dtype=float)
        return {"mean": float(arr.mean()), "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0}

    importances /= n_folds
    return {
        "folds": folds,
        "accuracy": _summary([f["accuracy"] for f in folds]),
        "macro_f1": _summary([f["macro_f1"] for f in folds]),
        "per_class_f1": {cls: _summary([f["per_class_f1"][cls] for f in folds]) for cls in classes},
        "feature_importance": dict(
            sorted(
                ((col, float(v)) for col, v in zip(columns, importances)),
                key=lambda kv: kv[1],
                reverse=True,
            )
        ),
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def _fmt(stat: Dict[str, float], pct: bool = False) -> str:
    """Format a {mean, std} pair as "mean ± std" (as a percentage when pct=True)."""
    if pct:
        return f"{stat['mean'] * 100:.2f}% ± {stat['std'] * 100:.2f}"
    return f"{stat['mean']:.4f} ± {stat['std']:.4f}"


def render_markdown(results: Dict[str, object]) -> str:
    """Build Markdown tables summarising the experiment."""
    meta = results["meta"]
    lines = [
        "# Feature Ablation & Cross-Validation Results",
        "",
        f"- Data source: {meta['data_source']}",
        f"- Cross-validation: stratified {meta['n_folds']}-fold, shuffled, seed {meta['seed']}",
        f"- Model: Random Forest ({meta['n_estimators']} trees, max_depth {config.RF_MAX_DEPTH}, "
        "class_weight=balanced) after log1p + StandardScaler fitted per fold",
        "- Values are mean ± standard deviation across folds",
        "",
    ]
    for variant, info in results["variants"].items():
        lines += [
            f"## Dataset: {variant} ({info['n_rows']:,} flows; "
            f"{info['duplicate_share'] * 100:.1f}% exact duplicate rows)",
            "",
        ]
        classes = list(next(iter(info["feature_sets"].values()))["per_class_f1"].keys())
        header = "| Feature set | Accuracy | Macro F1 | " + " | ".join(f"{c} F1" for c in classes) + " |"
        lines += [header, "|" + " :--- |" + " ---: |" * (2 + len(classes))]
        for name, fs in info["feature_sets"].items():
            row = [f"`{name}`", _fmt(fs["accuracy"], pct=True), _fmt(fs["macro_f1"])]
            row += [_fmt(fs["per_class_f1"][c]) for c in classes]
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
        top = list(info["feature_sets"]["no_port_no_protocol"]["feature_importance"].items())[:5]
        lines.append(
            "Top features without port/protocol: "
            + ", ".join(f"`{k}` ({v:.3f})" for k, v in top)
        )
        lines.append("")
    return "\n".join(lines)


def _print_table(variant: str, info: Dict[str, object]) -> None:
    """Print accuracy and macro F1 per feature set for one dataset variant."""
    table = Table(title=f"Ablation + {info['n_folds']}-fold CV — {variant} data", show_header=True)
    table.add_column("Feature set", style="bold cyan")
    table.add_column("Accuracy", justify="right")
    table.add_column("Macro F1", justify="right")
    for name, fs in info["feature_sets"].items():
        table.add_row(name, _fmt(fs["accuracy"], pct=True), _fmt(fs["macro_f1"]))
    console.print(table)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def run_ablation_cv(
    raw_dir: Optional[Path] = None,
    force_synthetic: bool = False,
    n_folds: int = 5,
    n_estimators: int = config.RF_N_ESTIMATORS,
    seed: int = config.RANDOM_STATE,
    output_json: Path = ABLATION_JSON_PATH,
    output_md: Path = ABLATION_REPORT_PATH,
) -> Dict[str, object]:
    """Run the port ablation under stratified k-fold CV on both dataset variants."""
    config.ensure_directories()
    console.rule("[bold blue]Sentinels — Experiment: Port Ablation & Cross-Validation[/bold blue]")

    started = time.time()
    clean_df = load_clean_dataset(raw_dir, force_synthetic)
    # Recorded in the report so results from synthetic data are never mistaken for real ones
    using_real = bool(_discover_raw_datasets(raw_dir or config.RAW_DATA_DIR)) and not force_synthetic
    variants = build_dataset_variants(clean_df, seed)

    results: Dict[str, object] = {
        "meta": {
            "data_source": "CICIDS2017 files in data/raw/" if using_real else "synthetic dataset",
            "n_clean_rows": int(len(clean_df)),
            "n_folds": n_folds,
            "n_estimators": n_estimators,
            "seed": seed,
            "feature_sets": {k: v["description"] for k, v in FEATURE_SETS.items()},
        },
        "variants": {},
    }

    for variant, df in variants.items():
        dup_share = float(df.duplicated(subset=config.FEATURE_COLUMNS + [config.LABEL_COLUMN]).mean())
        console.print(
            f"\n[bold]{variant}[/bold]: {len(df):,} flows, {dup_share * 100:.1f}% exact duplicates — "
            f"class counts {df[config.LABEL_COLUMN].value_counts().to_dict()}"
        )
        info: Dict[str, object] = {
            "n_rows": int(len(df)),
            "n_folds": n_folds,
            "duplicate_share": dup_share,
            "class_counts": {k: int(v) for k, v in df[config.LABEL_COLUMN].value_counts().items()},
            "feature_sets": {},
        }
        for name, spec in FEATURE_SETS.items():
            console.print(f"  • {name} ...", end=" ")
            t0 = time.time()
            info["feature_sets"][name] = cross_validate_feature_set(
                df, spec["columns"], n_folds, n_estimators, seed
            )
            fs = info["feature_sets"][name]
            console.print(f"macro F1 {_fmt(fs['macro_f1'])}  ({time.time() - t0:.0f}s)")
        results["variants"][variant] = info
        _print_table(variant, info)

    results["meta"]["runtime_seconds"] = round(time.time() - started, 1)

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(results, indent=2))
    output_md.write_text(render_markdown(results))
    console.print(f"[green]Saved results:[/green] {output_json}")
    console.print(f"[green]Saved Markdown tables:[/green] {output_md}")
    return results


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Command-line options when this file is run directly (python experiment_ablation_cv.py)."""
    parser = argparse.ArgumentParser(description="Port ablation + stratified k-fold CV experiment")
    parser.add_argument("--folds", type=int, default=5, help="Number of CV folds (default 5)")
    parser.add_argument("--trees", type=int, default=config.RF_N_ESTIMATORS, help="Random Forest trees")
    parser.add_argument("--synthetic", action="store_true", help="Force the synthetic dataset")
    parser.add_argument("--raw-dir", type=Path, default=None, help="Directory with CICIDS2017 files")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = _parse_args()
    run_ablation_cv(
        raw_dir=args.raw_dir,
        force_synthetic=args.synthetic,
        n_folds=args.folds,
        n_estimators=args.trees,
    )
