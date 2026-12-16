"""
data_preprocessing.py — Stage 1: Data Cleaning, Preparation & Scaling
=====================================================================
Role in Architecture:
    Prepares labeled network flow data for both ML engines.

Pipeline Steps:
    1. Discover raw CSVs in `data/raw/` (e.g., CICIDS2017 captures). If none are
       present yet, generate a realistic CICIDS2017-formatted synthetic dataset
       so the project can be trained and demonstrated safely in any lab.
    2. Normalize messy column headers (CICIDS2017 includes leading spaces) and
       map raw attack labels (e.g., FTP-Patator, SSH-Patator) into Sentinels'
       4 unified classes: Benign, DDoS, PortScan, BruteForce.
    3. Clean NaN, +/-Inf, and negative timing artifacts, then cap extreme class
       imbalance so no single class dominates training.
    4. Perform a stratified 80/20 train/test split and fit `StandardScaler` ONLY
       on the training fold to prevent data leakage into the test evaluation.
    5. Persist scaled train/test CSVs, the fitted scaler (`models/scaler.joblib`),
       and an unscaled `simulation_traffic.csv` for realistic `--detect-sim` runs.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

import config

console = Console()


# ---------------------------------------------------------------------------
# Synthetic Realistic Flow Dataset Generator (Safe Lab Fallback)
# ---------------------------------------------------------------------------
def _generate_class_flows(
    label: str,
    n_samples: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Generate realistic network flow feature distributions modeled after CICIDS2017.

    Each class draws its features from hand-chosen probability distributions
    (log-normal durations, Poisson flag counts, ...) that mimic how that traffic
    type behaves. Rates such as bytes/s are then *derived* from the drawn packet
    counts and durations, so the features stay physically consistent.

    Limitation: these distributions are simpler than real traffic. Models score
    higher here than on CICIDS2017, and the zero-day test works far better on this
    data than on real flows (see LAB_REPORT.md Section 4.6), so use it to check the
    pipeline runs, not to report results.
    """
    if label == "Benign":
        # Benign traffic: standard web/DNS/mail ports, balanced forward & backward
        # packets, varied payload sizes, and normal TCP handshake/teardown flags.
        ports = rng.choice(
            [80, 443, 53, 22, 8080, 123, 587, 993, 3306],
            size=n_samples,
            p=[0.28, 0.36, 0.16, 0.04, 0.05, 0.03, 0.03, 0.03, 0.02],
        )
        # UDP for DNS/NTP, TCP for most others
        protocol = np.where(np.isin(ports, [53, 123]), 17, 6)
        flow_duration = rng.lognormal(mean=11.5, sigma=2.0, size=n_samples)  # microseconds
        total_fwd_packets = np.clip(rng.lognormal(mean=2.0, sigma=1.0, size=n_samples), 1, 200).astype(int)
        total_bwd_packets = np.clip(
            total_fwd_packets * rng.uniform(0.6, 1.5, size=n_samples), 1, 220
        ).astype(int)
        packet_length_mean = np.clip(rng.normal(loc=420, scale=220, size=n_samples), 48, 1450)
        packet_length_std = np.clip(rng.normal(loc=280, scale=160, size=n_samples), 0, 650)

        duration_sec = np.maximum(flow_duration / 1e6, 1e-4)
        total_pkts = total_fwd_packets + total_bwd_packets
        flow_packets_per_s = total_pkts / duration_sec
        flow_bytes_per_s = (total_pkts * packet_length_mean) / duration_sec

        is_tcp = (protocol == 6).astype(int)
        syn_flag_count = is_tcp * rng.choice([0, 1, 2], size=n_samples, p=[0.20, 0.70, 0.10])
        ack_flag_count = is_tcp * np.clip((total_pkts * rng.uniform(0.5, 0.95, size=n_samples)).astype(int), 0, 400)
        rst_flag_count = is_tcp * rng.choice([0, 1], size=n_samples, p=[0.94, 0.06])
        fin_flag_count = is_tcp * rng.choice([0, 1, 2], size=n_samples, p=[0.25, 0.45, 0.30])
        psh_flag_count = is_tcp * np.clip((total_pkts * rng.uniform(0.15, 0.45, size=n_samples)).astype(int), 0, 150)
        packet_iat_mean = flow_duration / np.maximum(total_pkts - 1, 1)

    elif label == "DDoS":
        # DDoS flood: targets web/DNS services with extreme forward packet volume,
        # minimal backward replies, tiny inter-arrival times, and heavy SYN bursts.
        ports = rng.choice([80, 443, 53, 8080], size=n_samples, p=[0.50, 0.30, 0.12, 0.08])
        protocol = np.where(ports == 53, rng.choice([17, 6], size=n_samples, p=[0.7, 0.3]), 6)
        flow_duration = rng.lognormal(mean=10.2, sigma=1.4, size=n_samples)
        total_fwd_packets = np.clip(rng.lognormal(mean=4.8, sigma=0.75, size=n_samples), 25, 2500).astype(int)
        total_bwd_packets = np.clip(rng.poisson(lam=2.5, size=n_samples), 0, 25).astype(int)
        packet_length_mean = np.clip(rng.normal(loc=115, scale=85, size=n_samples), 40, 620)
        packet_length_std = np.clip(rng.normal(loc=28, scale=25, size=n_samples), 0, 180)

        duration_sec = np.maximum(flow_duration / 1e6, 1e-4)
        total_pkts = total_fwd_packets + total_bwd_packets
        flow_packets_per_s = (total_pkts / duration_sec) * rng.uniform(1.2, 3.0, size=n_samples)
        flow_bytes_per_s = (total_pkts * packet_length_mean) / duration_sec

        is_tcp = (protocol == 6).astype(int)
        syn_flag_count = is_tcp * np.clip((total_fwd_packets * rng.uniform(0.4, 0.95, size=n_samples)).astype(int), 1, 2000)
        ack_flag_count = is_tcp * np.clip((total_bwd_packets * rng.uniform(0.3, 1.0, size=n_samples)).astype(int), 0, 50)
        rst_flag_count = is_tcp * rng.choice([0, 1, 2], size=n_samples, p=[0.70, 0.22, 0.08])
        fin_flag_count = is_tcp * rng.choice([0, 1], size=n_samples, p=[0.88, 0.12])
        psh_flag_count = is_tcp * np.clip(rng.poisson(lam=1.0, size=n_samples), 0, 15)
        packet_iat_mean = np.clip(flow_duration / np.maximum(total_pkts * rng.uniform(2.0, 5.0, size=n_samples), 1), 1.0, 5e4)

    elif label == "PortScan":
        # PortScan reconnaissance: probes many destination ports in milliseconds
        # using tiny 1–3 packet flows characterized by SYN probes and RST replies.
        common_scan_ports = rng.choice(
            [21, 22, 23, 25, 53, 80, 110, 139, 143, 443, 445, 1433, 3306, 3389, 8080],
            size=n_samples,
        )
        random_ports = rng.integers(1, 65535, size=n_samples)
        ports = np.where(rng.random(n_samples) < 0.45, common_scan_ports, random_ports)
        protocol = rng.choice([6, 17], size=n_samples, p=[0.92, 0.08])
        flow_duration = np.clip(rng.lognormal(mean=4.2, sigma=1.1, size=n_samples), 10, 8000)
        total_fwd_packets = rng.choice([1, 2, 3], size=n_samples, p=[0.62, 0.30, 0.08])
        total_bwd_packets = rng.choice([0, 1, 2], size=n_samples, p=[0.42, 0.52, 0.06])
        packet_length_mean = np.clip(rng.normal(loc=54, scale=10, size=n_samples), 40, 110)
        packet_length_std = np.clip(rng.normal(loc=4, scale=5, size=n_samples), 0, 35)

        duration_sec = np.maximum(flow_duration / 1e6, 1e-5)
        total_pkts = total_fwd_packets + total_bwd_packets
        flow_packets_per_s = total_pkts / duration_sec
        flow_bytes_per_s = (total_pkts * packet_length_mean) / duration_sec

        is_tcp = (protocol == 6).astype(int)
        syn_flag_count = is_tcp * rng.choice([1, 2], size=n_samples, p=[0.88, 0.12])
        ack_flag_count = is_tcp * rng.choice([0, 1], size=n_samples, p=[0.55, 0.45])
        rst_flag_count = is_tcp * rng.choice([0, 1, 2], size=n_samples, p=[0.18, 0.74, 0.08])
        fin_flag_count = is_tcp * rng.choice([0, 1], size=n_samples, p=[0.85, 0.15])
        psh_flag_count = np.zeros(n_samples, dtype=int)
        packet_iat_mean = flow_duration / np.maximum(total_pkts, 1)

    elif label == "BruteForce":
        # BruteForce credential stuffing: sustained TCP sessions to SSH/FTP/RDP
        # with repeated small login exchanges (high ACK + PSH flag counts).
        ports = rng.choice([22, 21, 3389, 23, 80], size=n_samples, p=[0.46, 0.32, 0.12, 0.06, 0.04])
        protocol = np.full(n_samples, 6, dtype=int)
        flow_duration = rng.lognormal(mean=14.6, sigma=0.95, size=n_samples)
        total_fwd_packets = np.clip(rng.normal(loc=24, scale=8, size=n_samples), 8, 70).astype(int)
        total_bwd_packets = np.clip(rng.normal(loc=28, scale=9, size=n_samples), 8, 80).astype(int)
        packet_length_mean = np.clip(rng.normal(loc=145, scale=42, size=n_samples), 64, 340)
        packet_length_std = np.clip(rng.normal(loc=115, scale=40, size=n_samples), 20, 290)

        duration_sec = np.maximum(flow_duration / 1e6, 1e-3)
        total_pkts = total_fwd_packets + total_bwd_packets
        flow_packets_per_s = total_pkts / duration_sec
        flow_bytes_per_s = (total_pkts * packet_length_mean) / duration_sec

        syn_flag_count = rng.choice([1, 2], size=n_samples, p=[0.78, 0.22])
        ack_flag_count = np.clip((total_pkts * rng.uniform(0.75, 0.95, size=n_samples)).astype(int), 10, 140)
        rst_flag_count = rng.choice([0, 1, 2], size=n_samples, p=[0.65, 0.25, 0.10])
        fin_flag_count = rng.choice([1, 2], size=n_samples, p=[0.40, 0.60])
        psh_flag_count = np.clip((total_pkts * rng.uniform(0.35, 0.65, size=n_samples)).astype(int), 5, 90)
        packet_iat_mean = flow_duration / np.maximum(total_pkts - 1, 1)

    else:
        raise ValueError(f"Unsupported traffic class: {label}")

    df = pd.DataFrame(
        {
            "destination_port": ports.astype(float),
            "protocol": protocol.astype(float),
            "flow_duration": flow_duration.astype(float),
            "total_fwd_packets": total_fwd_packets.astype(float),
            "total_bwd_packets": total_bwd_packets.astype(float),
            "packet_length_mean": packet_length_mean.astype(float),
            "packet_length_std": packet_length_std.astype(float),
            "flow_bytes_per_s": flow_bytes_per_s.astype(float),
            "flow_packets_per_s": flow_packets_per_s.astype(float),
            "syn_flag_count": syn_flag_count.astype(float),
            "ack_flag_count": ack_flag_count.astype(float),
            "rst_flag_count": rst_flag_count.astype(float),
            "fin_flag_count": fin_flag_count.astype(float),
            "psh_flag_count": psh_flag_count.astype(float),
            "packet_iat_mean": packet_iat_mean.astype(float),
            config.LABEL_COLUMN: label,
        }
    )

    # Inject a little multiplicative measurement noise (normal, 4% standard deviation)
    # so no two flows are exact copies; np.maximum keeps values non-negative.
    noise_cols = [
        "flow_duration",
        "packet_length_mean",
        "packet_length_std",
        "flow_bytes_per_s",
        "flow_packets_per_s",
        "packet_iat_mean",
    ]
    for col in noise_cols:
        df[col] = np.maximum(0.0, df[col] * rng.normal(1.0, 0.04, size=n_samples))

    return df


def generate_synthetic_dataset(
    output_path: Path = config.SYNTHETIC_DATASET_PATH,
    seed: int = config.RANDOM_STATE,
) -> pd.DataFrame:
    """Generate and persist a realistic synthetic CICIDS2017-style flow dataset."""
    config.ensure_directories()
    rng = np.random.default_rng(seed)  # seeded generator -> identical dataset on every run
    frames = [
        _generate_class_flows(label, count, rng)
        for label, count in config.SYNTHETIC_CLASS_COUNTS.items()
    ]
    df = pd.concat(frames, ignore_index=True)
    # Shuffle so the classes are mixed rather than stored in blocks
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df.to_csv(output_path, index=False)
    console.print(
        f"[cyan]Generated synthetic network flow dataset:[/cyan] {output_path} ({len(df):,} rows)"
    )
    return df


# ---------------------------------------------------------------------------
# Raw CSV Discovery & Schema Normalization
# ---------------------------------------------------------------------------
def _discover_raw_datasets(raw_dir: Path) -> List[Path]:
    """Find CSV or Parquet files inside raw_dir (preferring real datasets over synthetic fallback)."""
    if not raw_dir.exists():
        return []
    all_files = sorted(
        list(raw_dir.glob("*.csv")) + list(raw_dir.glob("*.parquet"))
    )
    # A previously generated synthetic file is only used when no real dataset is present
    external_files = [p for p in all_files if p.name != config.SYNTHETIC_DATASET_PATH.name]
    return external_files if external_files else all_files


def has_external_datasets(raw_dir: Optional[Path] = None) -> bool:
    """True when raw_dir holds a real dataset file, not just the generated synthetic one."""
    source_dir = raw_dir if raw_dir is not None else config.RAW_DATA_DIR
    return any(p.name != config.SYNTHETIC_DATASET_PATH.name for p in _discover_raw_datasets(source_dir))


def read_raw_dataset_file(path: Path) -> pd.DataFrame:
    """Read one raw CSV or Parquet dataset file.

    Most CICIDS2017 CSVs are plain UTF-8, but the Thursday web-attack file stores the
    dash in "Web Attack – Brute Force" as the Windows-1252 byte 0x96, which is not
    valid UTF-8. Such files are re-read as Latin-1, which decodes every byte; the
    dash then becomes the character U+0096, the spelling config.RAW_LABEL_MAPPING expects.
    """
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    try:
        return pd.read_csv(path, low_memory=False)
    except UnicodeDecodeError:
        return pd.read_csv(path, low_memory=False, encoding="latin-1")


def safe_raw_upload_path(filename: str) -> Path:
    """Return where an uploaded dataset file may be saved: always directly inside data/raw/.

    The name comes from the user's browser, so any folder part is stripped
    ("../../x.csv" -> "x.csv"), and only .csv / .parquet names are accepted.
    Raises ValueError for anything else.
    """
    name = Path(str(filename).replace("\\", "/")).name
    if not name or name in {".", ".."} or Path(name).suffix.lower() not in {".csv", ".parquet"}:
        raise ValueError(f"Not an accepted dataset file name: {filename!r}")
    dest = (config.RAW_DATA_DIR / name).resolve()
    if dest.parent != config.RAW_DATA_DIR.resolve():
        raise ValueError(f"Not an accepted dataset file name: {filename!r}")
    return dest


def invalidate_trained_models() -> List[Path]:
    """Delete trained model files that were built on top of an older scaler.

    The K-Means, Isolation Forest and Random Forest models only make sense together
    with the exact scaler they were trained on. When preprocessing fits a new scaler,
    keeping the old models would make the detector silently give wrong answers, so
    they are removed and must be retrained. Returns the files that were deleted.
    """
    removed = []
    for path in (
        config.KMEANS_MODEL_PATH,
        config.ISOLATION_FOREST_PATH,
        config.RF_CLASSIFIER_PATH,
        config.CLUSTER_PROFILES_PATH,
    ):
        if path.exists():
            path.unlink()
            removed.append(path)
    return removed


def _normalize_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Map raw CSV columns (CICIDS2017 or custom) into Sentinels' 15-feature canonical schema."""
    # Step 1: rename columns. CICIDS2017 headers have leading spaces and mixed case
    # (" Destination Port"), so each header is stripped and lower-cased before lookup.
    rename_map = {}
    for col in raw_df.columns:
        normalized_key = col.strip().lower()
        if normalized_key in config.COLUMN_ALIASES:
            canonical = config.COLUMN_ALIASES[normalized_key]
            # Avoid overwriting if duplicate alias already mapped
            if canonical not in rename_map.values():
                rename_map[col] = canonical

    df = raw_df.rename(columns=rename_map).copy()

    if config.LABEL_COLUMN not in df.columns:
        raise ValueError(
            f"Dataset is missing a '{config.LABEL_COLUMN}' column. Found columns: {list(raw_df.columns)[:10]}"
        )

    # CICIDS2017 MachineLearningCVE CSVs omit 'Protocol'; infer TCP vs UDP cleanly when absent
    if "protocol" not in df.columns:
        udp_ports = {53, 67, 68, 69, 123, 161, 162, 500, 514, 1900, 5353}
        tcp_flag_cols = [c for c in ("syn_flag_count", "ack_flag_count", "rst_flag_count", "fin_flag_count", "psh_flag_count") if c in df.columns]
        has_tcp_flags = df[tcp_flag_cols].fillna(0).sum(axis=1) > 0 if tcp_flag_cols else pd.Series(False, index=df.index)
        is_udp_port = df["destination_port"].isin(udp_ports) if "destination_port" in df.columns else pd.Series(False, index=df.index)
        df["protocol"] = np.where(is_udp_port & (~has_tcp_flags), 17.0, 6.0)

    # Step 2: every one of the 15 model features must now be present
    missing_features = [c for c in config.FEATURE_COLUMNS if c not in df.columns]
    if missing_features:
        raise ValueError(f"Dataset is missing required feature columns: {missing_features}")

    # Step 3: map raw labels (e.g. "SSH-Patator") to the 4 classes; labels that are not
    # in RAW_LABEL_MAPPING become NaN and those rows are dropped.
    # The dash in "Web Attack – Brute Force" arrives differently depending on how the
    # file was saved or converted: Windows-1252 byte 0x96 (read as U+0096), a real
    # en/em dash, or the replacement character U+FFFD. All become a plain hyphen.
    df[config.LABEL_COLUMN] = (
        df[config.LABEL_COLUMN]
        .astype(str)
        .str.replace("[\u0096\u2013\u2014\ufffd]", "-", regex=True)
        .str.strip()
        .str.lower()
        .map(config.RAW_LABEL_MAPPING)
    )
    df = df.dropna(subset=[config.LABEL_COLUMN])

    # Step 4: keep only the 15 features + label (CICIDS2017 has ~79 columns)
    df = df[config.FEATURE_COLUMNS + [config.LABEL_COLUMN]].copy()

    # Step 5: force numeric types and drop rows with NaN or +/-Inf. CICIDS2017 contains
    # "Infinity" in Flow Bytes/s when a flow's duration is 0 (division by zero).
    for col in config.FEATURE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.replace([np.inf, -np.inf], np.nan).dropna()

    # Clip negative timing/size artifacts sometimes seen in CICIDS2017 captures
    non_negative_cols = [
        "destination_port",
        "protocol",
        "flow_duration",
        "total_fwd_packets",
        "total_bwd_packets",
        "packet_length_mean",
        "packet_length_std",
        "flow_bytes_per_s",
        "flow_packets_per_s",
        "syn_flag_count",
        "ack_flag_count",
        "rst_flag_count",
        "fin_flag_count",
        "psh_flag_count",
        "packet_iat_mean",
    ]
    for col in non_negative_cols:
        df[col] = df[col].clip(lower=0.0)

    return df.reset_index(drop=True)


def _balance_classes(df: pd.DataFrame, max_per_class: int, seed: int) -> pd.DataFrame:
    """Cap overly large classes so training remains balanced and responsive.

    Classes larger than `max_per_class` are randomly down-sampled; smaller classes
    are kept whole (no oversampling). Balanced data stops the classifier from simply
    favouring the majority class, but note that real networks are mostly benign,
    so accuracy on balanced data is not the same as accuracy in deployment.
    """
    balanced_parts = []
    for label, group in df.groupby(config.LABEL_COLUMN):
        if len(group) > max_per_class:
            group = group.sample(n=max_per_class, random_state=seed)
        balanced_parts.append(group)
    return (
        pd.concat(balanced_parts, ignore_index=True)
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )


def _attach_simulation_metadata(raw_test_df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Attach realistic source/destination IPs so --detect-sim mirrors live network telemetry.

    The flow datasets used here contain no IP addresses, so the replay invents them
    purely for display: benign flows come from internal 192.168.1.x hosts, attacks
    from a small pool of external addresses. The models never see these IPs.
    """
    rng = np.random.default_rng(seed + 101)
    n = len(raw_test_df)
    labels = raw_test_df[config.LABEL_COLUMN].values

    internal_hosts = [f"192.168.1.{i}" for i in range(10, 60)]
    server_hosts = ["10.0.0.10", "10.0.0.22", "10.0.0.53", "10.0.0.80", "10.0.0.44"]
    external_attackers = [
        "185.220.101.42",
        "45.155.205.91",
        "103.145.12.77",
        "198.51.100.23",
        "203.0.113.88",
        "91.134.208.15",
    ]

    src_ips = []
    dst_ips = []
    for lbl in labels:
        if lbl == "Benign":
            src_ips.append(str(rng.choice(internal_hosts)))
            dst_ips.append(str(rng.choice(server_hosts)))
        else:
            src_ips.append(str(rng.choice(external_attackers)))
            dst_ips.append(str(rng.choice(server_hosts)))

    sim_df = raw_test_df.copy()
    sim_df.insert(0, "dst_ip", dst_ips)
    sim_df.insert(0, "src_ip", src_ips)
    return sim_df


# ---------------------------------------------------------------------------
# Main Preprocessing Pipeline
# ---------------------------------------------------------------------------
def run_preprocessing(
    raw_dir: Optional[Path] = None,
    force_synthetic: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    """Execute full preprocessing: load -> clean -> balance -> split -> scale -> save.

    Returns the scaled train and test DataFrames and the fitted scaler. The same
    results are also written to data/processed/ and models/scaler.joblib so the
    training stages can run later as separate commands.
    """
    config.ensure_directories()
    source_dir = raw_dir if raw_dir is not None else config.RAW_DATA_DIR

    console.rule("[bold blue]Sentinels — Stage 1: Data Preprocessing[/bold blue]")

    dataset_files = [] if force_synthetic else _discover_raw_datasets(source_dir)
    if not dataset_files:
        console.print(
            "[yellow]No external dataset CSV/Parquet files found in data/raw/. "
            "Generating realistic CICIDS2017-formatted synthetic traffic for lab use...[/yellow]"
        )
        raw_df = generate_synthetic_dataset()
    else:
        console.print(f"[green]Loading {len(dataset_files)} raw dataset file(s) from:[/green] {source_dir}")
        frames = []
        for path in dataset_files:
            console.print(f"  • Reading [bold]{path.name}[/bold]...")
            frames.append(read_raw_dataset_file(path))
        raw_df = pd.concat(frames, ignore_index=True)

    cleaned_df = _normalize_dataframe(raw_df)
    if cleaned_df.empty:
        raise RuntimeError("No valid rows remained after cleaning and label mapping.")

    balanced_df = _balance_classes(
        cleaned_df,
        max_per_class=config.MAX_SAMPLES_PER_CLASS,
        seed=config.RANDOM_STATE,
    )

    # Display class distribution table
    dist_table = Table(title="Cleaned & Balanced Dataset Distribution", show_header=True)
    dist_table.add_column("Traffic Class", style="bold cyan")
    dist_table.add_column("Sample Count", justify="right")
    dist_table.add_column("Share (%)", justify="right")
    total_rows = len(balanced_df)
    for cls in config.TARGET_CLASSES:
        count = int((balanced_df[config.LABEL_COLUMN] == cls).sum())
        pct = (count / total_rows * 100.0) if total_rows else 0.0
        dist_table.add_row(cls, f"{count:,}", f"{pct:.1f}%")
    dist_table.add_row("[bold]Total[/bold]", f"[bold]{total_rows:,}[/bold]", "[bold]100.0%[/bold]")
    console.print(dist_table)

    # Stratified train/test split: `stratify=y` keeps the same class proportions in
    # both parts, so every class is represented in the test set.
    X = balanced_df[config.FEATURE_COLUMNS]
    y = balanced_df[config.LABEL_COLUMN]

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y,
    )

    # Save unscaled test flows for realistic real-time simulation replay (--detect-sim)
    sim_raw_df = X_test_raw.copy()
    sim_raw_df[config.LABEL_COLUMN] = y_test.values
    sim_df = _attach_simulation_metadata(sim_raw_df.reset_index(drop=True), seed=config.RANDOM_STATE)
    sim_df.to_csv(config.SIMULATION_DATA_PATH, index=False)

    # Fit log1p + StandardScaler strictly on training data to avoid data leakage.
    # Heavy-tailed network metrics (Flow Bytes/s, Flow Duration, IAT) span 8+ orders of
    # magnitude in CICIDS2017; log1p compression prevents single extreme outliers from
    # dominating Euclidean distances in K-Means and Isolation Forest.
    scaler = Pipeline(
        steps=[
            ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scaler", StandardScaler()),
        ]
    )
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train_raw),
        columns=config.FEATURE_COLUMNS,
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test_raw),
        columns=config.FEATURE_COLUMNS,
    )

    train_df = X_train_scaled.copy()
    train_df[config.LABEL_COLUMN] = y_train.values

    test_df = X_test_scaled.copy()
    test_df[config.LABEL_COLUMN] = y_test.values

    # Persist artifacts so the training stages and the detector can load them later
    train_df.to_csv(config.TRAIN_DATA_PATH, index=False)
    test_df.to_csv(config.TEST_DATA_PATH, index=False)
    joblib.dump(scaler, config.SCALER_PATH)
    # The old models were trained with the previous scaler, so they are no longer valid
    stale_models = invalidate_trained_models()

    console.print(f"[green]Saved scaled train set:[/green] {config.TRAIN_DATA_PATH} ({len(train_df):,} rows)")
    console.print(f"[green]Saved scaled test set:[/green]  {config.TEST_DATA_PATH} ({len(test_df):,} rows)")
    console.print(f"[green]Saved simulation data:[/green]  {config.SIMULATION_DATA_PATH} ({len(sim_df):,} rows)")
    console.print(f"[green]Saved StandardScaler:[/green]   {config.SCALER_PATH}")
    if stale_models:
        console.print(
            "[yellow]Removed models trained with the previous scaler "
            f"({', '.join(p.name for p in stale_models)}). "
            "Run `python main.py --train` before detecting.[/yellow]"
        )

    return train_df, test_df, scaler


if __name__ == "__main__":
    run_preprocessing()
