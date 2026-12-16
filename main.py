"""
main.py — Unified Command-Line Entry Point for Sentinels NIDS
=============================================================
Role in Architecture:
    Orchestrates every stage of the Sentinels Machine Learning pipeline from a
    single terminal command so the entire project is easy to run and present:

        python main.py --preprocess     # Stage 1: Clean, split & scale dataset
        python main.py --train          # Stage 2: Train K-Means, Isolation Forest & RF
        python main.py --detect-sim     # Stage 3: Safe lab replay (CSV or PCAP)
        python main.py --detect-live    # Stage 3: Live network sniffing (Npcap/libpcap)
        python main.py --all            # Run Stages 1 -> 2 -> 3 demo end-to-end
        python main.py --ablation       # Experiment: port ablation + 5-fold CV
        python main.py --zero-day       # Experiment: leave-one-attack-out zero-day test

How it works:
    `build_parser()` defines every command-line flag, and `main()` runs the
    requested stages in pipeline order. Each stage lives in its own module and
    reads/writes files on disk (data/processed/, models/, logs/), so stages
    can also be run one at a time: `--train` simply loads what `--preprocess`
    saved earlier.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel

import config
# Each pipeline stage is exposed as one plain function by its module
from data_preprocessing import run_preprocessing
from experiment_ablation_cv import run_ablation_cv
from experiment_zero_day import run_zero_day_experiment
from realtime_detector import run_live, run_simulation
from train_classifier import run_classifier_training
from train_clustering import run_clustering_training

# Rich console used for coloured terminal output (banner and error messages)
console = Console()


def build_parser() -> argparse.ArgumentParser:
    """Define all command-line flags, grouped by stage so `--help` stays readable.

    Stage flags (e.g. --train) choose *what* to run; the option groups below
    them only change *how* a stage runs (which data, which capture file, ...).
    """
    parser = argparse.ArgumentParser(
        prog="sentinels",
        description=(
            "Sentinels — Real-Time Network Intrusion Detection System (NIDS) "
            "combining Unsupervised Anomaly Clustering & Supervised Attack Classification."
        ),
    )

    # Pipeline stage flags: several can be combined, e.g. `--preprocess --train`
    stage_group = parser.add_argument_group("Pipeline Stages")
    stage_group.add_argument(
        "--preprocess",
        action="store_true",
        help="Clean raw dataset CSVs (or generate realistic synthetic lab data), split, and scale.",
    )
    stage_group.add_argument(
        "--train",
        action="store_true",
        help="Train both Unsupervised Clustering (K-Means + Isolation Forest) and Supervised Random Forest.",
    )
    stage_group.add_argument(
        "--train-clustering",
        action="store_true",
        help="Train only the Unsupervised Anomaly Clustering models (K-Means + Isolation Forest).",
    )
    stage_group.add_argument(
        "--train-classifier",
        action="store_true",
        help="Train only the Supervised Random Forest Classifier.",
    )
    stage_group.add_argument(
        "--detect-sim",
        action="store_true",
        help="Run Real-Time NIDS in safe Traffic Simulation / Replay mode (CSV or PCAP).",
    )
    stage_group.add_argument(
        "--detect-live",
        action="store_true",
        help="Run Real-Time NIDS on a live network interface (requires Npcap/libpcap & admin/root).",
    )
    stage_group.add_argument(
        "--all",
        action="store_true",
        help="Run the complete pipeline end-to-end: preprocess -> train -> simulated detection demo.",
    )
    stage_group.add_argument(
        "--ablation",
        action="store_true",
        help="Run the port-ablation experiment with stratified k-fold cross-validation.",
    )
    stage_group.add_argument(
        "--zero-day",
        action="store_true",
        help="Run the leave-one-attack-out zero-day detection test (Isolation Forest + Random Forest).",
    )
    stage_group.add_argument(
        "--folds",
        type=int,
        default=5,
        help="Number of cross-validation folds for --ablation and --zero-day (default: 5).",
    )

    # Preprocessing options: where the raw data comes from
    prep_group = parser.add_argument_group("Preprocessing Options")
    prep_group.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        help="Optional directory containing raw CICIDS2017 CSV files (default: data/raw/).",
    )
    prep_group.add_argument(
        "--synthetic",
        action="store_true",
        help="Force generating a fresh synthetic lab dataset even if raw CSVs exist.",
    )

    # Detection options: input source and timing for the real-time engine
    detect_group = parser.add_argument_group("Real-Time Detection Options")
    detect_group.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Custom flow CSV file to replay in --detect-sim mode.",
    )
    detect_group.add_argument(
        "--pcap",
        type=Path,
        default=None,
        help="PCAP/PCAPNG capture file to replay in --detect-sim mode.",
    )
    detect_group.add_argument(
        "--delay",
        type=float,
        default=config.SIMULATION_DELAY_SECONDS,
        help=f"Delay in seconds between simulated flows (default: {config.SIMULATION_DELAY_SECONDS}).",
    )
    detect_group.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of flows to process in --detect-sim mode.",
    )
    detect_group.add_argument(
        "--interface",
        type=str,
        default=config.NETWORK_INTERFACE,
        help="Network interface name for --detect-live mode (default: auto-detect).",
    )
    detect_group.add_argument(
        "--window",
        type=float,
        default=config.FLOW_WINDOW_SECONDS,
        help=f"Sliding flow aggregation window in seconds (default: {config.FLOW_WINDOW_SECONDS}).",
    )
    detect_group.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Optional capture duration in seconds for --detect-live mode.",
    )
    detect_group.add_argument(
        "--no-live-ui",
        action="store_true",
        help="Print scrolling console alerts instead of the live full-screen Rich dashboard.",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse the flags and run the requested stages in pipeline order.

    `argv` lets the tests call `main([...])` directly; when it is None,
    argparse reads the real command line. Returns a process exit code:
    0 on success, 1 when a stage fails with an expected error.
    """
    parser = build_parser()
    args = parser.parse_args(argv)

    # With no stage flag at all, show a short quick-start banner instead of doing nothing
    any_action = any(
        [
            args.preprocess,
            args.train,
            args.train_clustering,
            args.train_classifier,
            args.detect_sim,
            args.detect_live,
            args.all,
            args.ablation,
            args.zero_day,
        ]
    )

    if not any_action:
        console.print(
            Panel.fit(
                "[bold cyan]Sentinels — Real-Time Network Intrusion Detection System (NIDS)[/bold cyan]\n\n"
                "Quick Start Commands:\n"
                "  [green]python main.py --preprocess[/green]    Clean/prepare dataset & fit scaler\n"
                "  [green]python main.py --train[/green]         Train K-Means, Isolation Forest & Random Forest\n"
                "  [green]python main.py --detect-sim[/green]    Run safe simulated real-time detection demo\n"
                "  [green]python main.py --detect-live[/green]   Run live packet sniffing (Admin/Root + Npcap)\n"
                "  [green]python main.py --all[/green]           Run full pipeline end-to-end\n"
                "  [green]python main.py --ablation[/green]      Port ablation + k-fold cross-validation experiment\n"
                "  [green]python main.py --zero-day[/green]      Leave-one-attack-out zero-day detection test",
                border_style="blue",
            )
        )
        return 0

    # Stages run in this fixed order (preprocess -> train -> detect), so a
    # combined command such as `--preprocess --train --detect-sim` always
    # produces the files each later stage needs.
    try:
        if args.all or args.preprocess:
            run_preprocessing(raw_dir=args.raw_dir, force_synthetic=args.synthetic)

        if args.all or args.train or args.train_clustering:
            run_clustering_training()

        if args.all or args.train or args.train_classifier:
            run_classifier_training()

        if args.all or args.detect_sim:
            # `--all` is a quick demo, so it replays only 30 flows unless --limit says otherwise
            sim_limit = args.limit if args.limit is not None else (30 if args.all else None)
            run_simulation(
                csv_path=args.csv,
                pcap_path=args.pcap,
                delay=args.delay,
                limit=sim_limit,
                no_live_ui=args.no_live_ui,
            )

        # Experiments retrain their own models from data/raw/ and never touch models/
        if args.ablation:
            run_ablation_cv(raw_dir=args.raw_dir, force_synthetic=args.synthetic, n_folds=args.folds)

        if args.zero_day:
            run_zero_day_experiment(raw_dir=args.raw_dir, force_synthetic=args.synthetic, n_folds=args.folds)

        if args.detect_live:
            run_live(
                interface=args.interface,
                window_seconds=args.window,
                duration=args.duration,
                no_live_ui=args.no_live_ui,
            )

    # Expected problems (missing models or data, bad input, no capture rights)
    # are shown as one readable line instead of a Python traceback.
    except (FileNotFoundError, ValueError, RuntimeError, PermissionError) as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        return 1

    return 0


if __name__ == "__main__":
    # Pass main()'s return value to the shell as the exit code
    sys.exit(main())
