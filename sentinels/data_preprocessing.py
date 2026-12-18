"""
data_preprocessing.py — Step 1: clean the data and get it ready for training
============================================================================
What this file does:
    Turns the raw dataset into clean tables that the models can learn from.

The steps:
    1. Look for dataset files in `data/raw/` (for example the CICIDS2017 files).
       If there are none, make up a realistic practice dataset instead, so the
       project can still be run and shown.
    2. Tidy the column names (CICIDS2017 has stray spaces in them) and rename
       the many attack names (like "FTP-Patator" or "SSH-Patator") into our
       four answers: Benign, DDoS, PortScan, BruteForce.
    3. Throw away broken rows (empty cells, "Infinity"), set impossible negative
       values to 0, and limit very large classes so that no single class drowns
       out the others.
    4. Split the data: 80% to train on, 20% kept aside for testing. Then put all
       numbers on a similar scale. The scale is learned from the training part
       ONLY, so nothing about the test data "leaks" into training (that would
       make the test score look better than it really is).
    5. Save the train and test tables, the fitted scaler (`models/scaler.joblib`),
       and an unscaled copy of the test flows (`simulation_traffic.csv`) that
       `--detect-sim` replays like live traffic.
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

# When this file is started directly (python sentinels/<name>.py), Python only looks
# inside sentinels/, so add the project folder so that "from sentinels import ..." works.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path

    _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

from sentinels import config

console = Console()


# ---------------------------------------------------------------------------
# Practice dataset maker (used only when no real dataset is available)
# ---------------------------------------------------------------------------
def _generate_class_flows(
    label: str,
    n_samples: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Make up realistic-looking flows for one class, imitating CICIDS2017.

    For each kind of traffic we pick random numbers from ranges that match how
    that traffic usually behaves (for example: floods send many packets very
    quickly). Rates like bytes per second are then calculated from the packet
    counts and durations, so the numbers agree with each other.

    Warning: made-up data is simpler than real traffic. Models score higher on
    it than on CICIDS2017, and the zero-day test looks much better here than on
    real data (see the zero-day experiment). Use it to check that the code
    runs, not to report results.
    """
    if label == "Benign":
        # Normal traffic: common services (web, DNS, mail), packets flowing both
        # ways, mixed packet sizes, and the usual "hello" and "goodbye" TCP flags.
        ports = rng.choice(
            [80, 443, 53, 22, 8080, 123, 587, 993, 3306],
            size=n_samples,
            p=[0.28, 0.36, 0.16, 0.04, 0.05, 0.03, 0.03, 0.03, 0.02],
        )
        # DNS and time-sync (ports 53, 123) use UDP; everything else here uses TCP
        protocol = np.where(np.isin(ports, [53, 123]), 17, 6)
        flow_duration = rng.lognormal(mean=11.5, sigma=2.0, size=n_samples)  # in microseconds; mostly short, a few very long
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
        # DDoS flood: huge numbers of packets sent to a web or DNS server, almost
        # no replies, almost no gap between packets, and lots of "let's connect" (SYN) flags.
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
        # Port scan: knocks on many different ports very quickly, using tiny flows of
        # 1 to 3 packets: a "let's connect" (SYN) and often a "go away" (RST) reply.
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
        # Password guessing: long connections to login services (SSH, FTP, remote
        # desktop) with many small back-and-forth login messages.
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

    # Wiggle every number by a few percent (about 4%) so no two flows are exact
    # copies; np.maximum makes sure no number goes below zero.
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
    output_path: Optional[Path] = None,
    seed: int = config.RANDOM_STATE,
) -> pd.DataFrame:
    """Make the whole practice dataset (all four classes) and save it as a CSV file."""
    # Look the default up only now (not when Python first reads this file), so the
    # tests can point it at a temporary folder.
    if output_path is None:
        output_path = config.SYNTHETIC_DATASET_PATH
    config.ensure_directories()
    rng = np.random.default_rng(seed)  # fixed seed, so the same dataset is made every time
    frames = [
        _generate_class_flows(label, count, rng)
        for label, count in config.SYNTHETIC_CLASS_COUNTS.items()
    ]
    df = pd.concat(frames, ignore_index=True)
    # Shuffle the rows so the classes are mixed instead of sitting in blocks
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df.to_csv(output_path, index=False)
    console.print(
        f"[cyan]Generated synthetic network flow dataset:[/cyan] {output_path} ({len(df):,} rows)"
    )
    return df


# ---------------------------------------------------------------------------
# Finding dataset files and tidying their columns
# ---------------------------------------------------------------------------
def _discover_raw_datasets(raw_dir: Path) -> List[Path]:
    """List the dataset files (CSV or Parquet) in raw_dir, preferring real data over practice data."""
    if not raw_dir.exists():
        return []
    # Compare the ending in lower case, so "X.CSV" is found as well as "x.csv"
    all_files = sorted(
        p for p in raw_dir.iterdir() if p.is_file() and p.suffix.lower() in {".csv", ".parquet"}
    )
    # The made-up practice file is only used when there is no real dataset
    external_files = [p for p in all_files if p.name != config.SYNTHETIC_DATASET_PATH.name]
    return external_files if external_files else all_files


def has_external_datasets(raw_dir: Optional[Path] = None) -> bool:
    """Return True if raw_dir has a real dataset file, not only the made-up practice file."""
    source_dir = raw_dir if raw_dir is not None else config.RAW_DATA_DIR
    return any(p.name != config.SYNTHETIC_DATASET_PATH.name for p in _discover_raw_datasets(source_dir))


def read_raw_dataset_file(path: Path) -> pd.DataFrame:
    """Read one dataset file (CSV or Parquet) into a table.

    Text files can be saved with different "encodings" (ways of storing letters).
    Most CICIDS2017 files use the common one (UTF-8), but the Thursday web-attack
    file stores the dash in "Web Attack – Brute Force" in an old Windows format,
    and reading it the normal way fails. If that happens we read it again with a
    format (Latin-1) that accepts every byte, and the dash then matches the
    spelling listed in config.RAW_LABEL_MAPPING.
    """
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    try:
        return pd.read_csv(path, low_memory=False)
    except UnicodeDecodeError:
        return pd.read_csv(path, low_memory=False, encoding="latin-1")


def load_clean_raw_files(dataset_files: List[Path]) -> pd.DataFrame:
    """Read and clean each dataset file, then join them into one table.

    Each file is cleaned on its own BEFORE joining. Different files can spell the
    same column differently (the original CICIDS2017 CSVs put a space in front of
    names, the Parquet files do not). Joining first would make two separate
    columns, and every row of one file would then be thrown away as "empty".
    """
    frames = []
    for path in dataset_files:
        console.print(f"  • Reading [bold]{path.name}[/bold]...")
        try:
            frames.append(_normalize_dataframe(read_raw_dataset_file(path)))
        except (pd.errors.EmptyDataError, ValueError) as exc:
            # One empty or broken file should not stop the whole run: skip it and say why
            message = "the file is empty" if isinstance(exc, pd.errors.EmptyDataError) else str(exc)
            console.print(f"[yellow]  Skipping {path.name}: {message}[/yellow]")
    if not frames:
        raise ValueError("None of the dataset files in the folder could be used (see the messages above).")
    return pd.concat(frames, ignore_index=True)


def check_raw_dir(raw_dir: Optional[Path]) -> None:
    """Stop with a clear message if a dataset folder was given but does not exist."""
    if raw_dir is not None and not Path(raw_dir).is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {raw_dir}")


def safe_raw_upload_path(filename: str) -> Path:
    """Decide where an uploaded file is saved: always straight inside data/raw/.

    The file name comes from the user's browser, so we cannot trust it. Any folder
    part is removed ("../../x.csv" becomes "x.csv"), so the file cannot be written
    somewhere else on the computer, and only .csv and .parquet files are accepted.
    Anything else raises a ValueError.
    """
    name = Path(str(filename).replace("\\", "/")).name
    if not name or name in {".", ".."} or Path(name).suffix.lower() not in {".csv", ".parquet"}:
        raise ValueError(f"Not an accepted dataset file name: {filename!r}")
    dest = (config.RAW_DATA_DIR / name).resolve()
    if dest.parent != config.RAW_DATA_DIR.resolve():
        raise ValueError(f"Not an accepted dataset file name: {filename!r}")
    return dest


def invalidate_trained_models() -> List[Path]:
    """Delete saved models that were trained with an older scaler.

    The models only work with the exact scaler they were trained with. When
    preprocessing makes a new scaler, the old models would quietly give wrong
    answers, so we delete them and they must be trained again.
    Returns the list of files that were deleted.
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


def _normalize_dataframe(raw_df: pd.DataFrame, keep_unknown_labels: bool = False) -> pd.DataFrame:
    """Turn a raw dataset table into our standard table: the 15 features plus the label.

    For training, rows whose attack name we do not know are thrown away. For replay
    (`keep_unknown_labels=True`) they are kept with their original name (like "Bot"),
    because unknown attacks are exactly what the zero-day check is meant to catch.
    """
    # Step 1: rename the columns. CICIDS2017 column names have extra spaces and mixed
    # capitals (" Destination Port"), so we trim and lowercase them before looking them up.
    rename_map = {}
    for col in raw_df.columns:
        normalized_key = col.strip().lower()
        if normalized_key in config.COLUMN_ALIASES:
            canonical = config.COLUMN_ALIASES[normalized_key]
            # If two columns mean the same thing, keep the first one
            if canonical not in rename_map.values():
                rename_map[col] = canonical

    df = raw_df.rename(columns=rename_map).copy()
    # A column that already has one of our names (like "label") is not renamed when
    # another column was renamed to that name first. Keep only the first one, so the
    # table never has two columns with the same name.
    df = df.loc[:, ~df.columns.duplicated()]

    if config.LABEL_COLUMN not in df.columns:
        raise ValueError(
            f"Dataset is missing a '{config.LABEL_COLUMN}' column. Found columns: {list(raw_df.columns)[:10]}"
        )

    # CICIDS2017 has no protocol column, so we work it out: a flow is UDP if it goes to a
    # typical UDP port (DNS, time-sync, ...) and has no TCP flags; otherwise it is TCP.
    if "protocol" not in df.columns:
        udp_ports = {53, 67, 68, 69, 123, 161, 162, 500, 514, 1900, 5353}
        tcp_flag_cols = [c for c in ("syn_flag_count", "ack_flag_count", "rst_flag_count", "fin_flag_count", "psh_flag_count") if c in df.columns]
        has_tcp_flags = df[tcp_flag_cols].fillna(0).sum(axis=1) > 0 if tcp_flag_cols else pd.Series(False, index=df.index)
        is_udp_port = df["destination_port"].isin(udp_ports) if "destination_port" in df.columns else pd.Series(False, index=df.index)
        df["protocol"] = np.where(is_udp_port & (~has_tcp_flags), 17.0, 6.0)

    # Step 2: check that all 15 features are now there
    missing_features = [c for c in config.FEATURE_COLUMNS if c not in df.columns]
    if missing_features:
        raise ValueError(f"Dataset is missing required feature columns: {missing_features}")

    # Step 3: rename attack names (like "SSH-Patator") to our 4 answers. Names we do
    # not know become empty, and those rows are thrown away.
    # The dash in "Web Attack – Brute Force" can arrive as several different
    # characters, depending on how the file was saved. We turn them all into a plain "-".
    original_labels = (
        df[config.LABEL_COLUMN]
        .astype(str)
        .str.replace("[\u0096\u2013\u2014\ufffd]", "-", regex=True)
        .str.strip()
    )
    df[config.LABEL_COLUMN] = original_labels.str.lower().map(config.RAW_LABEL_MAPPING)
    if keep_unknown_labels:
        df[config.LABEL_COLUMN] = df[config.LABEL_COLUMN].fillna(original_labels)
    df = df.dropna(subset=[config.LABEL_COLUMN])

    # Step 4: keep only the 15 features and the label (CICIDS2017 has about 79 columns)
    df = df[config.FEATURE_COLUMNS + [config.LABEL_COLUMN]].copy()

    # Step 5: make sure every value is a number, and drop rows with empty cells or
    # "Infinity". CICIDS2017 writes "Infinity" for bytes/second when a flow lasted 0 seconds.
    for col in config.FEATURE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.replace([np.inf, -np.inf], np.nan).dropna()

    # A few CICIDS2017 rows have negative times or sizes, which is impossible; set them to 0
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
    """Keep at most `max_per_class` flows of each class, so the classes are roughly equal.

    Bigger classes are cut down by picking flows at random; smaller classes are kept
    as they are (nothing is copied to make them bigger). Equal classes stop the model
    from just guessing the most common answer. Note: a real network is mostly normal
    traffic, so a score on equal classes is not the same as a score on a real network.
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
    """Add made-up sender and receiver addresses so the replay looks like real traffic.

    The dataset has no IP addresses, so we invent them, only for display: normal flows
    come from inside the network (192.168.1.x), attacks come from a few outside
    addresses. The models never see these addresses.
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
# The main cleaning step
# ---------------------------------------------------------------------------
def run_preprocessing(
    raw_dir: Optional[Path] = None,
    force_synthetic: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    """Run the whole of step 1: load -> clean -> balance -> split -> scale -> save.

    Returns the scaled train and test tables and the fitted scaler. They are also
    saved to data/processed/ and models/scaler.joblib, so training can be run
    later as a separate command.
    """
    config.ensure_directories()
    check_raw_dir(raw_dir)
    source_dir = raw_dir if raw_dir is not None else config.RAW_DATA_DIR

    console.rule("[bold blue]Sentinels — Stage 1: Data Preprocessing[/bold blue]")

    dataset_files = [] if force_synthetic else _discover_raw_datasets(source_dir)
    if not dataset_files:
        reason = "--synthetic was given" if force_synthetic else f"no dataset CSV/Parquet files found in {source_dir}"
        console.print(
            f"[yellow]Using synthetic data ({reason}). "
            "Generating realistic CICIDS2017-formatted synthetic traffic for lab use...[/yellow]"
        )
        cleaned_df = _normalize_dataframe(generate_synthetic_dataset())
    else:
        console.print(f"[green]Loading {len(dataset_files)} raw dataset file(s) from:[/green] {source_dir}")
        cleaned_df = load_clean_raw_files(dataset_files)

    if cleaned_df.empty:
        raise RuntimeError("No valid rows remained after cleaning and label mapping.")

    # A class with fewer than 2 flows cannot be split into a training and a test part,
    # so it is left out (with a warning) instead of crashing the split below.
    class_sizes = cleaned_df[config.LABEL_COLUMN].value_counts()
    too_small = class_sizes[class_sizes < 2]
    if len(too_small):
        console.print(f"[yellow]Leaving out classes with fewer than 2 flows: {', '.join(too_small.index)}[/yellow]")
        cleaned_df = cleaned_df[~cleaned_df[config.LABEL_COLUMN].isin(too_small.index)]
    if cleaned_df[config.LABEL_COLUMN].nunique() < 2:
        raise RuntimeError("The data needs at least 2 traffic classes (for example Benign and one attack).")

    balanced_df = _balance_classes(
        cleaned_df,
        max_per_class=config.MAX_SAMPLES_PER_CLASS,
        seed=config.RANDOM_STATE,
    )

    # Print a table showing how many flows each class has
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

    # Each class needs at least one flow in both parts, so a very small dataset
    # cannot be split. Stop with a clear message instead of a confusing error.
    n_classes = balanced_df[config.LABEL_COLUMN].nunique()
    n_test = int(np.ceil(len(balanced_df) * config.TEST_SIZE))
    if n_test < n_classes or len(balanced_df) - n_test < n_classes:
        raise RuntimeError(
            f"Too few flows ({len(balanced_df)}) to split {n_classes} classes into a training "
            "and a test part. Add more data."
        )

    # Split into train (80%) and test (20%). `stratify=y` keeps the same mix of
    # classes in both parts, so every class appears in the test set.
    X = balanced_df[config.FEATURE_COLUMNS]
    y = balanced_df[config.LABEL_COLUMN]

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y,
    )

    # Save the test flows with their original numbers, so --detect-sim can replay them
    sim_raw_df = X_test_raw.copy()
    sim_raw_df[config.LABEL_COLUMN] = y_test.values
    sim_df = _attach_simulation_metadata(sim_raw_df.reset_index(drop=True), seed=config.RANDOM_STATE)
    sim_df.to_csv(config.SIMULATION_DATA_PATH, index=False)

    # Put all numbers on a similar scale, learned from the training data only.
    # Some features range from 0 to hundreds of millions (bytes per second, duration).
    # Without help, one huge value would push everything else aside. So first we take
    # log(1 + x), which shrinks big numbers (1,000,000 becomes about 14), then
    # StandardScaler shifts each feature so it averages 0 with a spread of 1.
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

    # Save everything so training and detection can load it later
    train_df.to_csv(config.TRAIN_DATA_PATH, index=False)
    test_df.to_csv(config.TEST_DATA_PATH, index=False)
    joblib.dump(scaler, config.SCALER_PATH)
    # Models trained with the old scaler no longer match, so delete them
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
