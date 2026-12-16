"""
config.py — Central Configuration for Sentinels NIDS
====================================================
Role in Architecture:
    Single source of truth for every other module in the project. Keeping all
    directory paths, network feature names, dataset mappings, and ML
    hyperparameters in one place ensures that offline training (CICIDS2017 CSVs)
    and real-time detection (Scapy live packets / simulation replay) always agree
    on the exact same 15-feature schema and model artifact locations.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional

# Prevent noisy joblib/loky physical-core lookup warnings on Windows 11 (where wmic is removed)
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

# ---------------------------------------------------------------------------
# Directory & File Paths
# ---------------------------------------------------------------------------
# All paths are built from the folder containing this file, so the project works
# no matter which directory `python main.py` is started from.
BASE_DIR: Path = Path(__file__).resolve().parent

DATA_DIR: Path = BASE_DIR / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
MODELS_DIR: Path = BASE_DIR / "models"
LOGS_DIR: Path = BASE_DIR / "logs"

# Processed dataset files (written by data_preprocessing.py, read by the trainers)
SYNTHETIC_DATASET_PATH: Path = RAW_DATA_DIR / "synthetic_network_flows.csv"
TRAIN_DATA_PATH: Path = PROCESSED_DATA_DIR / "train_scaled.csv"
TEST_DATA_PATH: Path = PROCESSED_DATA_DIR / "test_scaled.csv"
SIMULATION_DATA_PATH: Path = PROCESSED_DATA_DIR / "simulation_traffic.csv"

# Saved ML models & artifacts (written by the trainers, loaded by realtime_detector.py)
SCALER_PATH: Path = MODELS_DIR / "scaler.joblib"
KMEANS_MODEL_PATH: Path = MODELS_DIR / "kmeans.joblib"
ISOLATION_FOREST_PATH: Path = MODELS_DIR / "isolation_forest.joblib"
RF_CLASSIFIER_PATH: Path = MODELS_DIR / "rf_classifier.joblib"
CLUSTER_PROFILES_PATH: Path = MODELS_DIR / "cluster_profiles.json"

# Output logs & evaluation visualizations (shown in the dashboard and the lab report)
ALERTS_CSV_PATH: Path = LOGS_DIR / "alerts.csv"
ALERTS_LOG_PATH: Path = LOGS_DIR / "alerts.log"
PCA_PLOT_PATH: Path = LOGS_DIR / "pca_clusters.png"
CONFUSION_MATRIX_PATH: Path = LOGS_DIR / "confusion_matrix.png"
FEATURE_IMPORTANCE_PATH: Path = LOGS_DIR / "feature_importance.png"
EVALUATION_METRICS_PATH: Path = LOGS_DIR / "evaluation_metrics.json"
CLUSTERING_METRICS_PATH: Path = LOGS_DIR / "clustering_metrics.json"

# ---------------------------------------------------------------------------
# Network Capture & Real-Time Engine Settings
# ---------------------------------------------------------------------------
NETWORK_INTERFACE: Optional[str] = None  # None = auto-select default interface
# Live packets are grouped into flows over this window. Note: CICIDS2017 flows can last
# up to 120 s, so short windows make live flows look different from the training data.
FLOW_WINDOW_SECONDS: float = 3.0         # Sliding aggregation window (2–5 seconds)
SIMULATION_DELAY_SECONDS: float = 0.25   # Default delay between replayed flows in sim mode

# IANA protocol numbers, the same values stored in IP headers and in the datasets
PROTOCOL_MAP: Dict[str, int] = {
    "ICMP": 1,
    "TCP": 6,
    "UDP": 17,
    "OTHER": 0,
}

# Reverse lookup used when printing alerts
PROTOCOL_NAME_MAP: Dict[int, str] = {
    1: "ICMP",
    6: "TCP",
    17: "UDP",
    0: "OTHER",
}

# ---------------------------------------------------------------------------
# Feature Schema & Target Labels
# ---------------------------------------------------------------------------
# 15 core network flow features shared between offline datasets and live packet extraction
# (the order matters: models are trained on columns in exactly this order).
FEATURE_COLUMNS: List[str] = [
    "destination_port",    # target service (80 web, 22 SSH, 21 FTP, ...); a strong shortcut, see LAB_REPORT 4.5
    "protocol",            # 6 = TCP, 17 = UDP, 1 = ICMP (inferred from the port for CICIDS2017)
    "flow_duration",       # first to last packet of the flow, in microseconds
    "total_fwd_packets",   # packets sent by the initiator (client -> server)
    "total_bwd_packets",   # packets sent back (server -> client); near 0 for floods and scans
    "packet_length_mean",  # average payload size in bytes
    "packet_length_std",   # spread of payload sizes (0 = every packet identical)
    "flow_bytes_per_s",    # throughput of the flow
    "flow_packets_per_s",  # packet rate; very high for floods
    "syn_flag_count",      # TCP connection-open requests
    "ack_flag_count",      # TCP acknowledgements (normal two-way conversation)
    "rst_flag_count",      # TCP resets, e.g. a closed port answering a scan
    "fin_flag_count",      # TCP graceful connection closes
    "psh_flag_count",      # TCP "push data now" flags, common in interactive traffic
    "packet_iat_mean",     # mean inter-arrival time between packets, in microseconds
]

# Name of the target column after normalisation
LABEL_COLUMN: str = "label"

# The four classes the Random Forest predicts (also the display order everywhere)
TARGET_CLASSES: List[str] = [
    "Benign",
    "DDoS",
    "PortScan",
    "BruteForce",
]

# Maps common CICIDS2017 / custom CSV column names (lowercased, stripped) to canonical schema.
# Several spellings are listed because CICIDS2017 exports and the CSE-CIC-IDS2018 /
# CICFlowMeter tools name the same column differently (e.g. "Tot Fwd Pkts").
COLUMN_ALIASES: Dict[str, str] = {
    "destination port": "destination_port",
    "dst port": "destination_port",
    "dst_port": "destination_port",
    "destination_port": "destination_port",
    "protocol": "protocol",
    "flow duration": "flow_duration",
    "flow_duration": "flow_duration",
    "total fwd packets": "total_fwd_packets",
    "tot fwd pkts": "total_fwd_packets",
    "total_fwd_packets": "total_fwd_packets",
    "total backward packets": "total_bwd_packets",
    "tot bwd pkts": "total_bwd_packets",
    "total_bwd_packets": "total_bwd_packets",
    "packet length mean": "packet_length_mean",
    "pkt len mean": "packet_length_mean",
    "packet_length_mean": "packet_length_mean",
    "packet length std": "packet_length_std",
    "pkt len std": "packet_length_std",
    "packet_length_std": "packet_length_std",
    "flow bytes/s": "flow_bytes_per_s",
    "flow byts/s": "flow_bytes_per_s",
    "flow_bytes_per_s": "flow_bytes_per_s",
    "flow packets/s": "flow_packets_per_s",
    "flow pkts/s": "flow_packets_per_s",
    "flow_packets_per_s": "flow_packets_per_s",
    "syn flag count": "syn_flag_count",
    "syn flag cnt": "syn_flag_count",
    "syn_flag_count": "syn_flag_count",
    "ack flag count": "ack_flag_count",
    "ack flag cnt": "ack_flag_count",
    "ack_flag_count": "ack_flag_count",
    "rst flag count": "rst_flag_count",
    "rst flag cnt": "rst_flag_count",
    "rst_flag_count": "rst_flag_count",
    "fin flag count": "fin_flag_count",
    "fin flag cnt": "fin_flag_count",
    "fin_flag_count": "fin_flag_count",
    "psh flag count": "psh_flag_count",
    "psh flag cnt": "psh_flag_count",
    "psh_flag_count": "psh_flag_count",
    "flow iat mean": "packet_iat_mean",
    "packet_iat_mean": "packet_iat_mean",
    "label": "label",
    "attack_cat": "label",
}

# Maps raw dataset attack labels (lowercased) to Sentinels unified 4-class taxonomy.
# Labels not listed here (e.g. Bot, Infiltration) are dropped during preprocessing.
# Caution: the "dos ..." entries are single-source DoS attacks grouped with DDoS for
# simplicity; they only matter if the Wednesday CICIDS2017 file is added.
RAW_LABEL_MAPPING: Dict[str, str] = {
    "benign": "Benign",
    "normal": "Benign",
    "ddos": "DDoS",
    "dos hulk": "DDoS",
    "dos goldeneye": "DDoS",
    "dos slowloris": "DDoS",
    "dos slowhttptest": "DDoS",
    "portscan": "PortScan",
    "port scan": "PortScan",
    "ftp-patator": "BruteForce",
    "ssh-patator": "BruteForce",
    "bruteforce": "BruteForce",
    "brute force": "BruteForce",
    "web attack - brute force": "BruteForce",
    "web attack \x96 brute force": "BruteForce",
}

# ---------------------------------------------------------------------------
# Machine Learning Hyperparameters
# ---------------------------------------------------------------------------
# Fixed seed so every run gives the same splits, samples and models (reproducibility)
RANDOM_STATE: int = 42
# 80/20 train/test split
TEST_SIZE: float = 0.20
MAX_SAMPLES_PER_CLASS: int = 15_000  # Caps huge CICIDS2017 classes for fast lab training

# Synthetic fallback dataset distribution (used when data/raw/ has no external CSVs)
SYNTHETIC_CLASS_COUNTS: Dict[str, int] = {
    "Benign": 4000,
    "DDoS": 2000,
    "PortScan": 2000,
    "BruteForce": 2000,
}

# Unsupervised Engine (K-Means + Isolation Forest)
# k = 4 because there are four traffic classes; cluster labels are interpreted afterwards
KMEANS_N_CLUSTERS: int = 4
KMEANS_N_INIT: int = 10            # restarts from 10 random centroid sets, keeps the best
SILHOUETTE_SAMPLE_SIZE: int = 3000  # silhouette is O(n^2), so it is computed on a sample

ISOLATION_FOREST_ESTIMATORS: int = 150  # number of random isolation trees
# Share of the (benign) training flows treated as outliers; this sets the anomaly cut-off,
# so about 5% of normal traffic is flagged. Fitted on benign baseline for anomaly detection.
ISOLATION_FOREST_CONTAMINATION: float = 0.05

# Supervised Engine (Random Forest Classifier)
RF_N_ESTIMATORS: int = 150     # number of decision trees that vote
RF_MAX_DEPTH: int = 20         # depth limit keeps trees from memorising single flows
RF_MIN_SAMPLES_SPLIT: int = 4  # a node needs at least 4 flows before it can split
RF_MIN_SAMPLES_LEAF: int = 2   # every leaf keeps at least 2 flows (less overfitting)

# Real-time Detection Thresholds
# RF probability above which an attack prediction is reported as HIGH severity
HIGH_CONFIDENCE_THRESHOLD: float = 0.70
# Isolation Forest score (< 0 = anomaly) below which a flow the RF calls Benign is still
# raised as a zero-day alert. Stricter threshold for flagging Benign as zero-day.
# LAB_REPORT 4.6 shows this catches few unseen attacks on real data.
ZERO_DAY_ANOMALY_SCORE_THRESHOLD: float = -0.02


def ensure_directories() -> None:
    """Create all required project directories if they do not exist.

    Called at the start of every stage, so a fresh clone (where data/, models/ and
    logs/ may be missing or empty) works without any manual setup.
    """
    for directory in (DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, LOGS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
