"""
realtime_detector.py — Stage 3B: Real-Time Hybrid NIDS Engine & Alert Logger
============================================================================
Role in Architecture:
    Runs both trained ML engines in parallel on every incoming network flow
    (whether replayed from CSV/PCAP in `--detect-sim` or sniffed live via
    Scapy in `--detect-live`) and turns raw predictions into actionable alerts.

Hybrid Decision Fusion:
    1. Scale the incoming 15-feature flow using the saved `StandardScaler`.
    2. Unsupervised Engine:
         - K-Means assigns the flow to a behavioral cluster (with risk tier).
         - Isolation Forest outputs an anomaly flag & continuous anomaly score.
    3. Supervised Engine:
         - Random Forest predicts the attack class (`Benign`, `DDoS`,
           `PortScan`, `BruteForce`) and its confidence probability.
    4. Fusion Verdict:
         - Attack class + Isolation Forest anomaly -> CRITICAL / HIGH confirmed alert.
         - Attack class alone -> HIGH / MEDIUM signature alert.
         - Benign class + strong Isolation Forest outlier -> MEDIUM "Zero-Day /
           Unknown Anomaly" alert (demonstrating why unsupervised ML matters!).
         - Otherwise -> NORMAL (`Benign`).

Outputs:
    - Color-coded real-time `rich` CLI dashboard (with non-TTY fallback).
    - Persistent incident logs in `logs/alerts.csv` and `logs/alerts.log`.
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

import config
from data_preprocessing import _normalize_dataframe, read_raw_dataset_file
from feature_extractor import LivePacketSniffer, extract_flows_from_pcap

console = Console()

# Column order of logs/alerts.csv (also read by the dashboard's Alert Logs tab)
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


@dataclass
class DetectionResult:
    """Structured output returned by Sentinels for each analyzed network flow.

    Holds the flow's identity (time, IPs, port, protocol), what each model said
    (RF class + confidence, K-Means cluster + risk tier, Isolation Forest flag +
    score) and the fused result (severity + verdict). `ground_truth` is the real
    label when replaying labelled data, so predictions can be compared with it.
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
    """Hybrid NIDS engine combining StandardScaler + K-Means + Isolation Forest + Random Forest."""

    def __init__(self) -> None:
        """Load the four trained models (and cluster risk profiles) saved by the trainers."""
        config.ensure_directories()
        self._validate_artifacts()

        self.scaler = joblib.load(config.SCALER_PATH)
        self.kmeans = joblib.load(config.KMEANS_MODEL_PATH)
        self.iso_forest = joblib.load(config.ISOLATION_FOREST_PATH)
        self.rf_classifier = joblib.load(config.RF_CLASSIFIER_PATH)

        if config.CLUSTER_PROFILES_PATH.exists():
            with open(config.CLUSTER_PROFILES_PATH, "r", encoding="utf-8") as fh:
                self.cluster_profiles: Dict[str, Dict[str, Any]] = json.load(fh)
        else:
            self.cluster_profiles = {}

        self._ensure_alert_log_headers()

    @staticmethod
    def _validate_artifacts() -> None:
        """Fail early with a clear message if any trained model file is missing."""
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
        """Create logs/alerts.csv with its header row the first time the detector runs."""
        if not config.ALERTS_CSV_PATH.exists():
            with open(config.ALERTS_CSV_PATH, "w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow(ALERT_CSV_HEADERS)

    def analyze_flow(self, flow: Dict[str, Any], log_alert: bool = True) -> DetectionResult:
        """Scale a single flow and run both unsupervised and supervised engines.

        `flow` is a dict with the 15 feature columns (extra keys such as IPs are
        only used for display). Returns a DetectionResult; when `log_alert` is True,
        any non-NORMAL result is also appended to the alert logs.
        """
        # Missing features default to 0 and negatives are clipped, exactly as in training
        # (log1p in the scaler cannot handle values below -1).
        feature_row = {col: max(0.0, float(flow.get(col, 0.0))) for col in config.FEATURE_COLUMNS}
        raw_df = pd.DataFrame([feature_row], columns=config.FEATURE_COLUMNS)

        # Same log1p + StandardScaler transform that was fitted on the training data
        scaled_array = self.scaler.transform(raw_df)
        scaled_df = pd.DataFrame(scaled_array, columns=config.FEATURE_COLUMNS)

        # 1. Unsupervised Engine: K-Means Cluster + Isolation Forest Anomaly Score
        cluster_id = int(self.kmeans.predict(scaled_array)[0])
        cluster_risk = str(self.cluster_profiles.get(str(cluster_id), {}).get("risk_level", "UNKNOWN"))

        iso_pred = int(self.iso_forest.predict(scaled_array)[0])  # 1 = normal, -1 = anomaly
        anomaly_score = float(self.iso_forest.decision_function(scaled_array)[0])
        is_anomaly = iso_pred == -1

        # 2. Supervised Engine: Random Forest Classifier
        probs = self.rf_classifier.predict_proba(scaled_df)[0]
        # Class probabilities = share of the trees voting for each class; take the top one
        best_idx = int(probs.argmax())
        predicted_class = str(self.rf_classifier.classes_[best_idx])
        confidence = float(probs[best_idx])

        # 3. Hybrid Fusion Logic: combine both engines into one severity level.
        #    - RF says attack, Isolation Forest flags an anomaly, and the class is
        #      DDoS or RF confidence >= 0.85                                         -> CRITICAL
        #    - RF says attack, with the anomaly flag or confidence >= 0.70           -> HIGH
        #    - RF says attack with low confidence                                    -> MEDIUM
        #    - RF says Benign but the flow is a clear outlier (score < -0.02)        -> MEDIUM zero-day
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
            src_ip=str(flow.get("src_ip", "0.0.0.0")),
            dst_ip=str(flow.get("dst_ip", "0.0.0.0")),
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
            ground_truth=str(flow.get(config.LABEL_COLUMN, "")),
        )

        # Only suspicious flows are logged, so the log files stay small and useful
        if log_alert and result.severity != "NORMAL":
            self._log_alert(result)

        return result

    @staticmethod
    def _log_alert(result: DetectionResult) -> None:
        """Persist non-normal security alerts to both logs/alerts.csv and logs/alerts.log."""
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
# Rich Real-Time CLI Dashboard
# ---------------------------------------------------------------------------
class _DashboardState:
    """Maintains rolling statistics and recent flows for the real-time Rich UI."""

    def __init__(self, mode_label: str, max_recent: int = 18) -> None:
        """Start empty counters; only the latest `max_recent` flows are kept for the table."""
        self.mode_label = mode_label
        self.total_flows = 0
        self.alerts_logged = 0
        self.zero_day_count = 0
        self.class_counts: Counter[str] = Counter()
        self.recent: Deque[DetectionResult] = deque(maxlen=max_recent)  # oldest entries drop off automatically
        self.start_time = time.time()

    def record(self, res: DetectionResult) -> None:
        """Update the counters with one analysed flow and put it at the top of the feed."""
        self.total_flows += 1
        self.class_counts[res.predicted_class] += 1
        if res.severity != "NORMAL":
            self.alerts_logged += 1
        if res.verdict.startswith("Zero-Day"):
            self.zero_day_count += 1
        self.recent.appendleft(res)

    def render(self) -> Layout:
        """Build the full-screen layout: a one-line telemetry summary above the flow table."""
        elapsed = max(time.time() - self.start_time, 0.01)
        fps = self.total_flows / elapsed  # flows analysed per second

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
    """Compact color-coded console line for non-interactive / scrolling mode."""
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
    """Print the end-of-session table: flows per class, zero-day count and log locations."""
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
# Entry Functions: Simulation Replay & Live Sniffing
# ---------------------------------------------------------------------------
def load_replay_csv(csv_path: Path) -> pd.DataFrame:
    """Load flows to replay from a CSV, accepting Sentinels files and raw CICIDS2017 exports.

    Sentinels' own files (e.g. simulation_traffic.csv) already use the 15 canonical
    column names. A raw CICIDS2017 CSV uses names like " Destination Port", which the
    detector would not find (every feature would silently become 0), so such files
    go through the same cleaning as training data. Rows with empty or infinite
    feature values are dropped instead of being scored as zeros.
    Raises ValueError if the file cannot be mapped to the 15 features.
    """
    df = read_raw_dataset_file(csv_path)
    if any(col not in df.columns for col in config.FEATURE_COLUMNS):
        # Labels are optional for replay (real captured traffic has none). The cleaning
        # function needs a label column, so unlabelled files get a temporary one that
        # is blanked again afterwards.
        has_label = any(
            config.COLUMN_ALIASES.get(str(col).strip().lower()) == config.LABEL_COLUMN for col in df.columns
        )
        if not has_label:
            df = df.assign(**{config.LABEL_COLUMN: "benign"})
        try:
            df = _normalize_dataframe(df)
        except ValueError as exc:
            raise ValueError(f"{csv_path.name} cannot be replayed: {exc}") from exc
        if not has_label:
            df[config.LABEL_COLUMN] = ""

    features = df[config.FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    bad_rows = ~np.isfinite(features).all(axis=1)
    if bad_rows.any():
        console.print(f"[yellow]Skipping {int(bad_rows.sum()):,} row(s) with empty or infinite feature values.[/yellow]")
        df = df[~bad_rows]
    if df.empty:
        raise ValueError(f"{csv_path.name} contains no usable flows to replay.")
    return df.reset_index(drop=True)


def run_simulation(
    csv_path: Optional[Path] = None,
    pcap_path: Optional[Path] = None,
    delay: float = config.SIMULATION_DELAY_SECONDS,
    limit: Optional[int] = None,
    no_live_ui: bool = False,
) -> Dict[str, Any]:
    """Replay flows from simulation CSV or a PCAP file through the real-time detection engine.

    By default it replays data/processed/simulation_traffic.csv: the unscaled test
    flows saved by preprocessing, which the models never saw during training.
    `delay` pauses between flows so the replay looks like live traffic. Returns a
    small summary dictionary (used by the tests).
    """
    detector = SentinelDetector()
    console.rule("[bold yellow]Sentinels — Stage 3: Real-Time NIDS (Simulated Replay Mode)[/bold yellow]")

    if pcap_path is not None:
        if not pcap_path.exists():
            raise FileNotFoundError(f"PCAP file not found: {pcap_path}")
        console.print(f"[cyan]Extracting flows from PCAP:[/cyan] {pcap_path}")
        flows = extract_flows_from_pcap(pcap_path)
        mode_label = f"PCAP Replay ({pcap_path.name})"
    else:
        source_csv = csv_path if csv_path is not None else config.SIMULATION_DATA_PATH
        if not source_csv.exists():
            raise FileNotFoundError(
                f"Simulation dataset not found at {source_csv}. Run `python main.py --preprocess` first."
            )
        sim_df = load_replay_csv(source_csv)
        flows = sim_df.to_dict(orient="records")
        mode_label = f"CSV Simulation ({source_csv.name})"

    if limit is not None and limit > 0:
        flows = flows[:limit]

    state = _DashboardState(mode_label=mode_label)
    # The full-screen Rich UI needs a real terminal; when output is piped to a file
    # (or --no-live-ui is given) print one scrolling line per flow instead.
    use_live = sys.stdout.isatty() and not no_live_ui

    try:
        if use_live:
            with Live(state.render(), console=console, refresh_per_second=6) as live:
                for flow in flows:
                    # Stamp each replayed flow with the current time, as if it had just arrived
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
        console.print("\n[yellow]Simulation interrupted by user.[/yellow]")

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
    """Capture live network packets on an interface and detect intrusions in real time.

    The sniffer calls the `_on_flow...` callback for every finished flow window, so
    detection runs as traffic arrives. Needs root/Administrator rights and
    libpcap/Npcap. Runs until Ctrl+C, or for `duration` seconds if given.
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

    if use_live:
        with Live(state.render(), console=console, refresh_per_second=4) as live:
            def _on_flow(flow: Dict[str, Any]) -> None:
                """Called by the sniffer's flusher thread for each finished flow."""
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
            except PermissionError as exc:
                raise PermissionError(
                    "Live packet capture requires Administrator/root privileges and Npcap (Windows) or libpcap (Linux)."
                ) from exc
    else:
        def _on_flow_plain(flow: Dict[str, Any]) -> None:
            """Same as _on_flow, but prints a scrolling line instead of updating the UI."""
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
        except PermissionError as exc:
            raise PermissionError(
                "Live packet capture requires Administrator/root privileges and Npcap (Windows) or libpcap (Linux)."
            ) from exc

    _print_final_summary(state)
    return {
        "total_flows": state.total_flows,
        "alerts_logged": state.alerts_logged,
        "zero_day_count": state.zero_day_count,
        "class_counts": dict(state.class_counts),
    }


if __name__ == "__main__":
    # Running this file directly gives a quick 50-flow replay demo
    run_simulation(limit=50)
