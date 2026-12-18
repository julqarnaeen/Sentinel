"""
main.py — The one command that runs everything
================================================
What this file does:
    This is the file you run. You tell it which steps you want, and it
    runs them in the right order:

        python main.py --preprocess     # Step 1: clean the dataset, split it, put numbers on one scale
        python main.py --train          # Step 2: train the three models
        python main.py --detect-sim     # Step 3: replay saved traffic and look for attacks (safe)
        python main.py --detect-live    # Step 3: watch real network traffic (needs admin rights)
        python main.py --all            # do steps 1, 2 and 3 one after another
        python main.py --ablation       # experiment: how much does the port number help?
        python main.py --zero-day       # experiment: can it spot an attack it never saw?

How it works:
    `build_parser()` lists every option you can type, and `main()` runs the
    steps you asked for. Each step saves its results to files (in data/processed/,
    models/ and logs/), so you can also run one step at a time: `--train`
    simply loads what `--preprocess` saved earlier.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel

from sentinels import config
# Each step lives in its own file and is started by one function
from sentinels.data_preprocessing import run_preprocessing
from sentinels.ablation_cv import run_ablation_cv
from sentinels.zero_day import run_zero_day_experiment
from sentinels.realtime_detector import run_live, run_simulation
from sentinels.train_classifier import run_classifier_training
from sentinels.train_clustering import run_clustering_training

# Prints coloured text in the terminal (the welcome box and error messages)
console = Console()


def build_parser() -> argparse.ArgumentParser:
    """List every option the user can type, in groups so `--help` is easy to read.

    Step options (like --train) choose *what* to run. The other options only
    change *how* a step runs (which data, which capture file, and so on).
    """
    parser = argparse.ArgumentParser(
        prog="sentinels",
        description=(
            "Sentinels — Real-Time Network Intrusion Detection System (NIDS) "
            "combining Unsupervised Anomaly Clustering & Supervised Attack Classification."
        ),
    )

    # Step options: you can use several at once, e.g. `--preprocess --train`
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

    # Options for step 1: where to find the original data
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

    # Options for step 3: what traffic to check and how fast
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
    """Read the options the user typed and run the chosen steps in order.

    The tests pass their own options in `argv`; normally it is None and the
    options are read from the command line. Returns 0 if everything worked,
    or 1 if a step stopped with a known problem (like a missing file).
    """
    parser = build_parser()
    args = parser.parse_args(argv)

    # Catch impossible option values straight away, with a short message
    # (parser.error prints it and stops with exit code 2).
    if args.folds < 2:
        parser.error("--folds must be 2 or more")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be 1 or more")
    # (math.isfinite also refuses "inf" and "nan", which float() accepts)
    if not math.isfinite(args.delay) or args.delay < 0:
        parser.error("--delay must be a normal number, 0 or more")
    if args.duration is not None and (not math.isfinite(args.duration) or args.duration <= 0):
        parser.error("--duration must be a normal number above 0 seconds")
    if not math.isfinite(args.window) or args.window <= 0:
        parser.error("--window must be a normal number above 0 seconds")
    if args.csv is not None and args.pcap is not None:
        parser.error("use either --csv or --pcap, not both")

    # If no step was chosen, show a short help box instead of doing nothing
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

    # Steps always run in the same order (clean -> train -> detect), so if you
    # ask for several at once, each step finds the files the previous one made.
    try:
        if args.all or args.preprocess:
            run_preprocessing(raw_dir=args.raw_dir, force_synthetic=args.synthetic)

        if args.all or args.train or args.train_clustering:
            run_clustering_training()

        if args.all or args.train or args.train_classifier:
            run_classifier_training()

        if args.all or args.detect_sim:
            # `--all` is a quick demo, so it only replays 30 flows (unless --limit says otherwise)
            sim_limit = args.limit if args.limit is not None else (30 if args.all else None)
            run_simulation(
                csv_path=args.csv,
                pcap_path=args.pcap,
                delay=args.delay,
                limit=sim_limit,
                no_live_ui=args.no_live_ui,
                window_seconds=args.window,
            )

        # The experiments train their own models and never change the saved ones in models/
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

    # Known problems (missing models or data, a bad file, no permission to capture)
    # are shown as one short message instead of a long Python error.
    # (OSError also covers "file not found", "no permission" and "that is a folder".)
    except (OSError, ValueError, RuntimeError) as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        return 1
    # Ctrl+C: stop quietly instead of printing a long Python error
    except KeyboardInterrupt:
        console.print("[yellow]Interrupted.[/yellow]")
        return 130

    return 0


if __name__ == "__main__":
    # Tell the terminal whether the run worked (0) or failed (1)
    sys.exit(main())
