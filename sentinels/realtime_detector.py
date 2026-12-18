"""
realtime_detector.py — Step 3B: check each flow and raise alerts
=================================================================
What this file does:
    For every flow that comes in (replayed from a file with `--detect-sim`, or
    captured live with `--detect-live`), it asks all three trained models for
    their opinion and turns their answers into one alert level.

How one flow is checked:
    1. Put the flow's 15 numbers on the same scale used during training.
    2. The two models that learned without answers:
         - K-Means says which behaviour group the flow belongs to (and that group's risk level).
         - Isolation Forest says whether the flow looks unusual, with a score.
    3. The model that learned with answers:
         - Random Forest names the class (`Benign`, `DDoS`, `PortScan`,
           `BruteForce`) and says how sure it is.
    4. Combine the answers into one alert level:
         - Attack, and also unusual -> CRITICAL or HIGH.
         - Attack only -> HIGH or MEDIUM.
         - Called normal, but very unusual -> MEDIUM "Zero-Day / Unknown Anomaly"
           (a possible new attack the Random Forest was never taught).
         - Otherwise -> NORMAL.

What it produces:
    - A colourful live table in the terminal (or simple lines if there is no full terminal).
    - Saved alerts in `logs/alerts.csv` and `logs/alerts.log`.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from collections import Counter, deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Deque, Dict, Optional

import joblib
import numpy as np
import pandas as pd
from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table

# When this file is started directly (python sentinels/<name>.py), Python only looks
# inside sentinels/, so add the project folder so that "from sentinels import ..." works.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path

    _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

from sentinels import config
from sentinels.data_preprocessing import _normalize_dataframe, read_raw_dataset_file
from sentinels.feature_extractor import LivePacketSniffer, extract_flows_from_pcap

console = Console()

# The columns of logs/alerts.csv, in order (the dashboard's Alert Logs tab reads this file)
ALERT_CSV_HEADERS = [
    "timestamp",
    "src_ip",
    "dst_ip",
    "destination_port",
    "protocol",
    "predicted_class",
    "confidence",
    "cluster_id",
    "cluster_risk",
    "is_anomaly",
    "anomaly_score",
    "severity",
    "verdict",
    "ground_truth",
]


def _text(value: Any) -> str:
    """Turn a value into text for the logs; an empty cell (None or NaN) becomes ""."""
    if value is None or (isinstance(value, float) and value != value):  # NaN is not equal to itself
        return ""
    return str(value)


@dataclass
class DetectionResult:
    """Everything the detector found out about one flow.

    It holds: which flow it was (time, addresses, port, protocol), what each model
    said (Random Forest class and how sure; K-Means group and its risk level;
    Isolation Forest flag and score), and the final alert level and verdict.
    `ground_truth` is the real answer when replaying labelled data, so we can see
    whether the prediction was right.
    """

    timestamp: str
    src_ip: str
    dst_ip: str
    destination_port: int
    protocol: str
    predicted_class: str
    confidence: float
    cluster_id: int
    cluster_risk: str
    is_anomaly: bool
    anomaly_score: float
    severity: str
    verdict: str
    ground_truth: str = ""


class SentinelDetector:
    """The detector: loads the scaler and the three models, and checks flows one at a time."""

    def __init__(self) -> None:
        """Load the scaler, the three trained models and the group risk levels from models/."""
        config.ensure_directories()
        self._validate_artifacts()

        self.scaler = joblib.load(config.SCALER_PATH)
        self.kmeans = joblib.load(config.KMEANS_MODEL_PATH)
        self.iso_forest = joblib.load(config.ISOLATION_FOREST_PATH)
        self.rf_classifier = joblib.load(config.RF_CLASSIFIER_PATH)
        # Training used every CPU core, but here we check ONE flow at a time. Starting
        # many workers for a single flow is slower and can flood the screen with
        # warnings, so prediction uses one core.
        self.rf_classifier.n_jobs = 1
        self.iso_forest.n_jobs = 1

        if config.CLUSTER_PROFILES_PATH.exists():
            with open(config.CLUSTER_PROFILES_PATH, "r", encoding="utf-8") as fh:
                self.cluster_profiles: Dict[str, Dict[str, Any]] = json.load(fh)
        else:
            self.cluster_profiles = {}

        self._ensure_alert_log_headers()

    @staticmethod
    def _validate_artifacts() -> None:
        """Stop straight away with a clear message if a trained model file is missing."""
        required = [
            config.SCALER_PATH,
            config.KMEANS_MODEL_PATH,
            config.ISOLATION_FOREST_PATH,
            config.RF_CLASSIFIER_PATH,
        ]
        missing = [str(p.name) for p in required if not p.exists()]
        if missing:
            raise FileNotFoundError(
                f"Missing trained model artifacts: {', '.join(missing)}. "
                "Run `python main.py --preprocess` and `python main.py --train` first."
            )

    @staticmethod
    def _ensure_alert_log_headers() -> None:
        """Create logs/alerts.csv with its column names if it is missing or empty."""
        path = config.ALERTS_CSV_PATH
        if not path.exists() or path.stat().st_size == 0:
            with open(config.ALERTS_CSV_PATH, "w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow(ALERT_CSV_HEADERS)

    def analyze_flow(self, flow: Dict[str, Any], log_alert: bool = True) -> DetectionResult:
        """Check one flow with all three models and decide on an alert level.

        `flow` holds the 15 features (anything extra, like IP addresses, is only
        for display). Returns a DetectionResult. If `log_alert` is True, any result
        that is not NORMAL is also written to the alert log files.
        """
        # A missing feature counts as 0, and negative numbers become 0, just like in
        # training (the scaler's log step cannot handle numbers below -1).
        feature_row = {col: max(0.0, float(flow.get(col, 0.0))) for col in config.FEATURE_COLUMNS}
        raw_df = pd.DataFrame([feature_row], columns=config.FEATURE_COLUMNS)

        # Put the numbers on the same scale that was learned from the training data
        scaled_array = self.scaler.transform(raw_df)
        scaled_df = pd.DataFrame(scaled_array, columns=config.FEATURE_COLUMNS)

        # 1. The models that learned without answers: K-Means group and Isolation Forest score
        cluster_id = int(self.kmeans.predict(scaled_array)[0])
        cluster_risk = str(self.cluster_profiles.get(str(cluster_id), {}).get("risk_level", "UNKNOWN"))

        iso_pred = int(self.iso_forest.predict(scaled_array)[0])  # 1 = normal, -1 = unusual
        anomaly_score = float(self.iso_forest.decision_function(scaled_array)[0])
        is_anomaly = iso_pred == -1

        # 2. The model that learned with answers: the Random Forest
        probs = self.rf_classifier.predict_proba(scaled_df)[0]
        # For each class: the share of trees that voted for it. Take the class with the most votes.
        best_idx = int(probs.argmax())
        predicted_class = str(self.rf_classifier.classes_[best_idx])
        confidence = float(probs[best_idx])

        # 3. Combine the answers into one alert level:
        #    - Random Forest says attack, Isolation Forest says unusual, and it is
        #      DDoS or the Random Forest is at least 85% sure                         -> CRITICAL
        #    - Random Forest says attack, and it is unusual or at least 70% sure     -> HIGH
        #    - Random Forest says attack, but is not very sure                       -> MEDIUM
        #    - Random Forest says normal, but the flow is very unusual (< -0.02)     -> MEDIUM, possible new attack
        #    - otherwise                                                             -> NORMAL
        if predicted_class != "Benign":
            if is_anomaly and (predicted_class == "DDoS" or confidence >= 0.85):
                severity = "CRITICAL"
                verdict = f"{predicted_class} (Confirmed Anomaly)"
            elif is_anomaly or confidence >= config.HIGH_CONFIDENCE_THRESHOLD:
                severity = "HIGH"
                verdict = f"{predicted_class} Attack"
            else:
                severity = "MEDIUM"
                verdict = f"Suspected {predicted_class}"
        elif is_anomaly and anomaly_score < config.ZERO_DAY_ANOMALY_SCORE_THRESHOLD:
            severity = "MEDIUM"
            verdict = "Zero-Day / Unknown Anomaly"
        else:
            severity = "NORMAL"
            verdict = "Benign"

        proto_num = int(round(float(flow.get("protocol", 0))))
        proto_name = config.PROTOCOL_NAME_MAP.get(proto_num, str(proto_num))

        result = DetectionResult(
            timestamp=str(
                flow.get("timestamp")
                or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            ),
            src_ip=_text(flow.get("src_ip")) or "0.0.0.0",
            dst_ip=_text(flow.get("dst_ip")) or "0.0.0.0",
            destination_port=int(round(float(flow.get("destination_port", 0)))),
            protocol=proto_name,
            predicted_class=predicted_class,
            confidence=confidence,
            cluster_id=cluster_id,
            cluster_risk=cluster_risk,
            is_anomaly=is_anomaly,
            anomaly_score=anomaly_score,
            severity=severity,
            verdict=verdict,
            ground_truth=_text(flow.get(config.LABEL_COLUMN)),
        )

        # Only suspicious flows are saved, so the log files stay small and useful
        if log_alert and result.severity != "NORMAL":
            self._log_alert(result)

        return result

    @staticmethod
    def _log_alert(result: DetectionResult) -> None:
        """Save an alert to logs/alerts.csv (a table) and logs/alerts.log (plain text)."""
        # The alert file may have been deleted while the program runs (for example
        # from the dashboard), so make sure it still has its header row
        SentinelDetector._ensure_alert_log_headers()
        with open(config.ALERTS_CSV_PATH, "a", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(
                [
                    result.timestamp,
                    result.src_ip,
                    result.dst_ip,
                    result.destination_port,
                    result.protocol,
                    result.predicted_class,
                    f"{result.confidence:.4f}",
                    result.cluster_id,
                    result.cluster_risk,
                    result.is_anomaly,
                    f"{result.anomaly_score:.4f}",
                    result.severity,
                    result.verdict,
                    result.ground_truth,
                ]
            )

        log_line = (
            f"[{result.timestamp}] [{result.severity}] {result.verdict} | "
            f"{result.src_ip} -> {result.dst_ip}:{result.destination_port}/{result.protocol} | "
            f"Class={result.predicted_class} ({result.confidence * 100:.1f}%) | "
            f"Cluster={result.cluster_id} ({result.cluster_risk}) | "
            f"Anomaly={result.is_anomaly} (score={result.anomaly_score:.3f})\n"
        )
        with open(config.ALERTS_LOG_PATH, "a", encoding="utf-8") as fh:
            fh.write(log_line)


# ---------------------------------------------------------------------------
# The live table shown in the terminal
# ---------------------------------------------------------------------------
class _DashboardState:
    """Keeps the running totals and the latest flows for the live terminal table."""

    def __init__(self, mode_label: str, max_recent: int = 18) -> None:
        """Start all counts at zero; only the latest `max_recent` flows are kept for the table."""
        self.mode_label = mode_label
        self.total_flows = 0
        self.alerts_logged = 0
        self.zero_day_count = 0
        self.class_counts: Counter[str] = Counter()
        self.recent: Deque[DetectionResult] = deque(maxlen=max_recent)  # when full, the oldest flow drops off by itself
        self.start_time = time.time()

    def record(self, res: DetectionResult) -> None:
        """Count one checked flow and put it at the top of the list."""
        self.total_flows += 1
        self.class_counts[res.predicted_class] += 1
        if res.severity != "NORMAL":
            self.alerts_logged += 1
        if res.verdict.startswith("Zero-Day"):
            self.zero_day_count += 1
        self.recent.appendleft(res)

    def render(self) -> Layout:
        """Build the screen: a one-line summary of the totals above the table of flows."""
        elapsed = max(time.time() - self.start_time, 0.01)
        fps = self.total_flows / elapsed  # how many flows were checked per second

        summary_text = (
            f"[bold cyan]Mode:[/bold cyan] {self.mode_label}   |   "
            f"[bold]Flows:[/bold] {self.total_flows:,} ({fps:.1f}/s)   |   "
            f"[green]Benign:[/green] {self.class_counts['Benign']:,}   |   "
            f"[bold red]DDoS:[/bold red] {self.class_counts['DDoS']:,}   |   "
            f"[yellow]PortScan:[/yellow] {self.class_counts['PortScan']:,}   |   "
            f"[magenta]BruteForce:[/magenta] {self.class_counts['BruteForce']:,}   |   "
            f"[bold orange1]Zero-Day:[/bold orange1] {self.zero_day_count:,}   |   "
            f"[bold red]Alerts Logged:[/bold red] {self.alerts_logged:,}"
        )

        table = Table(
            title="Sentinels Real-Time Intrusion Detection Feed",
            expand=True,
            show_lines=False,
        )
        table.add_column("Time", style="dim", width=19)
        table.add_column("Source -> Destination", min_width=28)
        table.add_column("Proto", justify="center", width=6)
        table.add_column("RF Class", width=11)
        table.add_column("Conf", justify="right", width=6)
        table.add_column("Clst", justify="center", width=4)
        table.add_column("Anom", justify="center", width=5)
        table.add_column("Severity", justify="center", width=10)
        table.add_column("Verdict", min_width=22)

        sev_styles = {
            "CRITICAL": "bold white on red",
            "HIGH": "bold red",
            "MEDIUM": "bold yellow",
            "NORMAL": "green",
        }

        for r in self.recent:
            sev_style = sev_styles.get(r.severity, "white")
            anom_str = "[red]YES[/red]" if r.is_anomaly else "[green]no[/green]"
            endpoint = f"{r.src_ip} -> {r.dst_ip}:{r.destination_port}"
            table.add_row(
                r.timestamp,
                endpoint,
                r.protocol,
                r.predicted_class,
                f"{r.confidence * 100:.0f}%",
                str(r.cluster_id),
                anom_str,
                f"[{sev_style}]{r.severity}[/{sev_style}]",
                f"[{sev_style}]{r.verdict}[/{sev_style}]",
            )

        layout = Layout()
        layout.split_column(
            Layout(Panel(summary_text, title="Sentinels NIDS Telemetry", border_style="blue"), size=3),
            Layout(table),
        )
        return layout


def _print_result_line(r: DetectionResult) -> None:
    """Print one short coloured line for a flow (used when the live table is turned off)."""
    sev_color = {
        "CRITICAL": "bold red",
        "HIGH": "red",
        "MEDIUM": "yellow",
        "NORMAL": "green",
    }.get(r.severity, "white")
    anom_tag = "ANOM" if r.is_anomaly else "ok"
    console.print(
        f"[dim]{r.timestamp}[/dim] "
        f"[{sev_color}][{r.severity:8s}][/{sev_color}] "
        f"{r.src_ip:>15s} -> {r.dst_ip}:{r.destination_port:<5d} ({r.protocol:4s}) | "
        f"RF={r.predicted_class:<10s} ({r.confidence * 100:5.1f}%) | "
        f"C={r.cluster_id} | Iso={anom_tag:4s} | "
        f"[{sev_color}]{r.verdict}[/{sev_color}]"
    )


def _print_final_summary(state: _DashboardState) -> None:
    """Print the final summary: flows per class, possible new attacks, and where the logs are."""
    summary = Table(title="Sentinels Detection Session Summary", show_header=True)
    summary.add_column("Metric", style="bold cyan")
    summary.add_column("Value", justify="right")
    summary.add_row("Total Flows Analyzed", f"{state.total_flows:,}")
    summary.add_row("Benign Flows", f"{state.class_counts['Benign']:,}")
    summary.add_row("DDoS Detected", f"{state.class_counts['DDoS']:,}")
    summary.add_row("PortScan Detected", f"{state.class_counts['PortScan']:,}")
    summary.add_row("BruteForce Detected", f"{state.class_counts['BruteForce']:,}")
    summary.add_row("Zero-Day / Unknown Anomalies", f"{state.zero_day_count:,}")
    summary.add_row("Total Alerts Logged", f"{state.alerts_logged:,}")
    summary.add_row("Alerts CSV", str(config.ALERTS_CSV_PATH))
    summary.add_row("Alerts Log", str(config.ALERTS_LOG_PATH))
    console.print(summary)


# ---------------------------------------------------------------------------
# Starting detection: replaying saved traffic, or watching live traffic
# ---------------------------------------------------------------------------
def load_replay_csv(csv_path: Path) -> pd.DataFrame:
    """Load the flows to replay from a CSV file (our own files or original CICIDS2017 files).

    Our own files (like simulation_traffic.csv) already use our 15 column names. An
    original CICIDS2017 file uses names like " Destination Port", which the detector
    would not recognise (every feature would quietly become 0), so those files are
    cleaned the same way as the training data. Rows with empty or "Infinity" values
    are thrown away instead of being checked as zeros.
    Raises ValueError if the file's columns cannot be matched to the 15 features.
    """
    df = read_raw_dataset_file(csv_path)
    if any(col not in df.columns for col in config.FEATURE_COLUMNS):
        # A replay file does not need the right answers (real traffic has none). But the
        # cleaning step expects an answer column, so we add a temporary one and empty
        # it again afterwards.
        has_label = any(
            config.COLUMN_ALIASES.get(str(col).strip().lower()) == config.LABEL_COLUMN for col in df.columns
        )
        if not has_label:
            df = df.assign(**{config.LABEL_COLUMN: "benign"})
        try:
            # Keep flows with attack names the models were not trained on (like "Bot"):
            # they are replayed with their original name as the right answer.
            df = _normalize_dataframe(df, keep_unknown_labels=True)
        except ValueError as exc:
            raise ValueError(f"{csv_path.name} cannot be replayed: {exc}") from exc
        if not has_label:
            df[config.LABEL_COLUMN] = ""

    # astype(float) also works for a file with column names but no rows
    features = df[config.FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce").astype(float)
    bad_rows = ~np.isfinite(features).all(axis=1)
    if bad_rows.any():
        console.print(f"[yellow]Skipping {int(bad_rows.sum()):,} row(s) with empty or infinite feature values.[/yellow]")
    # A port is a whole number from 0 to 65535 and a protocol one from 0 to 255;
    # anything else cannot be real traffic
    port, proto = features["destination_port"], features["protocol"]
    impossible = ~bad_rows & ~(
        port.between(0, 65535) & (port % 1 == 0) & proto.between(0, 255) & (proto % 1 == 0)
    )
    if impossible.any():
        console.print(f"[yellow]Skipping {int(impossible.sum()):,} row(s) with an impossible port or protocol number.[/yellow]")
    df = df[~(bad_rows | impossible)]
    if df.empty:
        raise ValueError(f"{csv_path.name} contains no usable flows to replay.")
    return df.reset_index(drop=True)


def run_simulation(
    csv_path: Optional[Path] = None,
    pcap_path: Optional[Path] = None,
    delay: float = config.SIMULATION_DELAY_SECONDS,
    limit: Optional[int] = None,
    no_live_ui: bool = False,
    window_seconds: float = config.FLOW_WINDOW_SECONDS,
) -> Dict[str, Any]:
    """Replay saved flows (from a CSV or a .pcap file) through the detector, one by one.

    By default it replays data/processed/simulation_traffic.csv: the test flows saved
    in step 1, which the models never saw while training. `delay` pauses between
    flows so it looks like live traffic. Returns a small summary (used by the tests).
    """
    detector = SentinelDetector()
    console.rule("[bold yellow]Sentinels — Stage 3: Real-Time NIDS (Simulated Replay Mode)[/bold yellow]")

    if pcap_path is not None:
        if not pcap_path.exists():
            raise FileNotFoundError(f"PCAP file not found: {pcap_path}")
        console.print(f"[cyan]Extracting flows from PCAP:[/cyan] {pcap_path}")
        flows = extract_flows_from_pcap(pcap_path, window_seconds=window_seconds)
        mode_label = f"PCAP Replay ({pcap_path.name})"
    else:
        source_csv = csv_path if csv_path is not None else config.SIMULATION_DATA_PATH
        if not source_csv.exists():
            # Give the right advice: a wrong --csv path is a typo, while a missing default
            # file means step 1 has not been run yet.
            if csv_path is not None:
                raise FileNotFoundError(f"CSV file not found: {source_csv}")
            raise FileNotFoundError(
                f"Simulation dataset not found at {source_csv}. Run `python main.py --preprocess` first."
            )
        sim_df = load_replay_csv(source_csv)
        flows = sim_df.to_dict(orient="records")
        mode_label = f"CSV Simulation ({source_csv.name})"

    if limit is not None and limit > 0:
        flows = flows[:limit]

    state = _DashboardState(mode_label=mode_label)
    # The live table needs a real terminal window. If the output goes to a file
    # (or --no-live-ui is used), print one line per flow instead.
    use_live = sys.stdout.isatty() and not no_live_ui

    try:
        if use_live:
            with Live(state.render(), console=console, refresh_per_second=6) as live:
                for flow in flows:
                    # Give each replayed flow the current time, as if it had just arrived
                    flow["timestamp"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
                    result = detector.analyze_flow(flow)
                    state.record(result)
                    live.update(state.render())
                    if delay > 0:
                        time.sleep(delay)
        else:
            for flow in flows:
                flow["timestamp"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
                result = detector.analyze_flow(flow)
                state.record(result)
                _print_result_line(result)
                if delay > 0:
                    time.sleep(delay)
    except KeyboardInterrupt:
        # Show what was found so far, then pass Ctrl+C on so main.py stops every
        # later step too (and reports exit code 130)
        console.print("\n[yellow]Simulation interrupted by user.[/yellow]")
        _print_final_summary(state)
        raise

    _print_final_summary(state)
    return {
        "total_flows": state.total_flows,
        "alerts_logged": state.alerts_logged,
        "zero_day_count": state.zero_day_count,
        "class_counts": dict(state.class_counts),
    }


def run_live(
    interface: Optional[str] = config.NETWORK_INTERFACE,
    window_seconds: float = config.FLOW_WINDOW_SECONDS,
    duration: Optional[float] = None,
    no_live_ui: bool = False,
) -> Dict[str, Any]:
    """Watch live traffic on a network card and check each flow as it finishes.

    The packet listener calls `_on_flow...` for every finished flow, so detection
    happens while traffic arrives. Needs admin rights and a packet-capture driver
    (Npcap on Windows, libpcap on Linux/Mac). Runs until Ctrl+C, or for `duration` seconds.
    """
    detector = SentinelDetector()
    console.rule("[bold red]Sentinels — Stage 3: Real-Time NIDS (Live Sniffing Mode)[/bold red]")

    iface_label = interface or "Default Interface"
    console.print(
        f"[cyan]Listening on:[/cyan] [bold]{iface_label}[/bold] "
        f"(window={window_seconds:.1f}s). Press Ctrl+C to stop."
    )

    state = _DashboardState(mode_label=f"Live Sniffer ({iface_label})")
    use_live = sys.stdout.isatty() and not no_live_ui
    interrupted = False

    if use_live:
        with Live(state.render(), console=console, refresh_per_second=4) as live:
            def _on_flow(flow: Dict[str, Any]) -> None:
                """Called by the packet listener for each finished flow."""
                res = detector.analyze_flow(flow)
                state.record(res)
                live.update(state.render())

            sniffer = LivePacketSniffer(
                on_flow=_on_flow,
                interface=interface,
                window_seconds=window_seconds,
            )
            try:
                sniffer.start(duration=duration)
            except KeyboardInterrupt:
                console.print("\n[yellow]Live capture stopped by user.[/yellow]")
                interrupted = True
            except PermissionError as exc:
                raise PermissionError(
                    "Live packet capture requires Administrator/root privileges and Npcap (Windows) or libpcap (Linux)."
                ) from exc
    else:
        def _on_flow_plain(flow: Dict[str, Any]) -> None:
            """Same as _on_flow, but prints one line instead of updating the live table."""
            res = detector.analyze_flow(flow)
            state.record(res)
            _print_result_line(res)

        sniffer = LivePacketSniffer(
            on_flow=_on_flow_plain,
            interface=interface,
            window_seconds=window_seconds,
        )
        try:
            sniffer.start(duration=duration)
        except KeyboardInterrupt:
            console.print("\n[yellow]Live capture stopped by user.[/yellow]")
            interrupted = True
        except PermissionError as exc:
            raise PermissionError(
                "Live packet capture requires Administrator/root privileges and Npcap (Windows) or libpcap (Linux)."
            ) from exc

    _print_final_summary(state)
    if interrupted:
        # Pass Ctrl+C on to main.py, so it reports exit code 130
        raise KeyboardInterrupt
    return {
        "total_flows": state.total_flows,
        "alerts_logged": state.alerts_logged,
        "zero_day_count": state.zero_day_count,
        "class_counts": dict(state.class_counts),
    }


if __name__ == "__main__":
    # Running this file on its own replays 50 flows as a quick demo
    run_simulation(limit=50)
