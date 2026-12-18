"""
sentinels/ablation_cv.py — Extra test: remove the port, and test many times
=============================================================================
What this file does:
    Our main Random Forest score (99.87% correct) comes from ONE random 80/20
    split of the data. This experiment checks two things a teacher might ask:

    1. Is the model "cheating" by looking at the port number?
       In this dataset the port almost gives away the answer by itself
       (DDoS -> port 80, BruteForce -> ports 21/22). So we train again without
       the port and compare. In the strict version we also remove `protocol`,
       because the dataset has no protocol column and we guess it FROM the port,
       so it carries the same hint.

    2. Is the score steady, or was the one split just lucky?
       Instead of one split we use k-fold cross-validation: cut the data into
       k equal parts (each with the same mix of classes), test on each part once
       while training on the rest, and report the average ± how much it varied.

    Every setup is run on two versions of the data:
      - "original": the same cleaned and balanced data the main program uses
        (so the numbers can be compared with the lab report);
      - "deduplicated": exact copies of the same flow removed first (same values in
        all 15 features). The dataset has many identical rows; a copy can land in
        both the training and the test part, which makes the test look easier than
        it really is. Note: once the port is removed, some rows become identical
        again on the remaining features. Removing those too was checked and gives
        slightly HIGHER scores (99.69% without port and protocol), so the result holds.

    The scaling step is learned again for each part, from that part's training
    rows only, so nothing about the test rows sneaks into training.

What it produces:
    - logs/ablation_cv_results.json  (every number, for each part and the averages)
    - logs/ablation_cv_report.md     (the result tables)

Usage:
    python main.py --ablation                # 5 folds, default RF settings
    python -m sentinels.ablation_cv --folds 5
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

# When this file is started directly (python sentinels/<name>.py), Python only looks
# inside sentinels/, so add the project folder so that "from sentinels import ..." works.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path

    _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

from sentinels import config
from sentinels.data_preprocessing import (
    _balance_classes,
    _discover_raw_datasets,
    _normalize_dataframe,
    check_raw_dir,
    generate_synthetic_dataset,
    has_external_datasets,
    load_clean_raw_files,
)

console = Console()

ABLATION_JSON_PATH: Path = config.LOGS_DIR / "ablation_cv_results.json"
ABLATION_REPORT_PATH: Path = config.LOGS_DIR / "ablation_cv_report.md"

# The two features that give away the port (protocol is guessed from the port)
PORT_FEATURES: List[str] = ["destination_port", "protocol"]

# The feature lists we compare (name -> (description, columns))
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
# Loading the data
# ---------------------------------------------------------------------------
def load_clean_dataset(raw_dir: Optional[Path] = None, force_synthetic: bool = False) -> pd.DataFrame:
    """Load and clean the raw data the same way step 1 does (before evening out the classes)."""
    check_raw_dir(raw_dir)
    source_dir = raw_dir if raw_dir is not None else config.RAW_DATA_DIR
    dataset_files = [] if force_synthetic else _discover_raw_datasets(source_dir)
    if not dataset_files:
        console.print(f"[yellow]No CICIDS2017 files in {source_dir} (or --synthetic given) — using the synthetic dataset.[/yellow]")
        return _normalize_dataframe(generate_synthetic_dataset())
    return load_clean_raw_files(dataset_files)


def build_dataset_variants(clean_df: pd.DataFrame, seed: int) -> Dict[str, pd.DataFrame]:
    """Return both versions of the data: 'original' and 'deduplicated' (copies removed)."""
    # Two rows count as copies only if all 15 features AND the answer are the same
    subset = config.FEATURE_COLUMNS + [config.LABEL_COLUMN]
    deduped = clean_df.drop_duplicates(subset=subset).reset_index(drop=True)
    return {
        "original": _balance_classes(clean_df, config.MAX_SAMPLES_PER_CLASS, seed),
        "deduplicated": _balance_classes(deduped, config.MAX_SAMPLES_PER_CLASS, seed),
    }


# ---------------------------------------------------------------------------
# The model and the k-part testing
# ---------------------------------------------------------------------------
def build_model(n_estimators: int, seed: int) -> Pipeline:
    """The same scaling and Random Forest settings as the main program.

    The scaler and the model are joined into one unit, so when it trains it learns
    the scaling from the training rows only. That keeps the test rows truly unseen.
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
    """Train and test `n_folds` times for one feature list; return each score and the averages.

    The data is cut into `n_folds` parts, each with the same mix of classes. Each
    part is used once for testing while the model trains on the others. How useful
    each feature was is averaged over all the runs.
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
        """The average of the scores, and how much they spread around it (standard deviation)."""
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
# Writing the results
# ---------------------------------------------------------------------------
def _fmt(stat: Dict[str, float], pct: bool = False) -> str:
    """Write an average and its spread as "average ± spread" (as a percentage when pct=True)."""
    if pct:
        return f"{stat['mean'] * 100:.2f}% ± {stat['std'] * 100:.2f}"
    return f"{stat['mean']:.4f} ± {stat['std']:.4f}"


def render_markdown(results: Dict[str, object]) -> str:
    """Build the result tables (in Markdown) for the report."""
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
    """Print the scores for each feature list, for one version of the data."""
    table = Table(title=f"Ablation + {info['n_folds']}-fold CV — {variant} data", show_header=True)
    table.add_column("Feature set", style="bold cyan")
    table.add_column("Accuracy", justify="right")
    table.add_column("Macro F1", justify="right")
    for name, fs in info["feature_sets"].items():
        table.add_row(name, _fmt(fs["accuracy"], pct=True), _fmt(fs["macro_f1"]))
    console.print(table)


# ---------------------------------------------------------------------------
# Where the experiment starts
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
    """Run the whole experiment: every feature list, on both versions of the data."""
    config.ensure_directories()
    console.rule("[bold blue]Sentinels — Experiment: Port Ablation & Cross-Validation[/bold blue]")

    started = time.time()
    clean_df = load_clean_dataset(raw_dir, force_synthetic)
    # Note in the report whether real data was used, so made-up test data is never
    # mistaken for real results (the made-up CSV in data/raw/ does not count as real)
    using_real = has_external_datasets(raw_dir) and not force_synthetic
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
    """The options you can type when running this file on its own (python -m sentinels.ablation_cv)."""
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
