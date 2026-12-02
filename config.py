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
BASE_DIR: Path = Path(__file__).resolve().parent

DATA_DIR: Path = BASE_DIR / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
MODELS_DIR: Path = BASE_DIR / "models"
LOGS_DIR: Path = BASE_DIR / "logs"

# Processed dataset files
SYNTHETIC_DATASET_PATH: Path = RAW_DATA_DIR / "synthetic_network_flows.csv"
TRAIN_DATA_PATH: Path = PROCESSED_DATA_DIR / "train_scaled.csv"
TEST_DATA_PATH: Path = PROCESSED_DATA_DIR / "test_scaled.csv"
SIMULATION_DATA_PATH: Path = PROCESSED_DATA_DIR / "simulation_traffic.csv"

# Saved ML models & artifacts
SCALER_PATH: Path = MODELS_DIR / "scaler.joblib"
KMEANS_MODEL_PATH: Path = MODELS_DIR / "kmeans.joblib"
ISOLATION_FOREST_PATH: Path = MODELS_DIR / "isolation_forest.joblib"
RF_CLASSIFIER_PATH: Path = MODELS_DIR / "rf_classifier.joblib"
CLUSTER_PROFILES_PATH: Path = MODELS_DIR / "cluster_profiles.json"

# Output logs & evaluation visualizations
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
FLOW_WINDOW_SECONDS: float = 3.0         # Sliding aggregation window (2–5 seconds)
SIMULATION_DELAY_SECONDS: float = 0.25   # Default delay between replayed flows in sim mode

PROTOCOL_MAP: Dict[str, int] = {
    "ICMP": 1,
    "TCP": 6,
    "UDP": 17,
    "OTHER": 0,
}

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
FEATURE_COLUMNS: List[str] = [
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

LABEL_COLUMN: str = "label"

TARGET_CLASSES: List[str] = [
    "Benign",
    "DDoS",
    "PortScan",
    "BruteForce",
]

# Maps common CICIDS2017 / custom CSV column names (lowercased, stripped) to canonical schema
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

# Maps raw dataset attack labels (lowercased) to Sentinels unified 4-class taxonomy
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
RANDOM_STATE: int = 42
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
KMEANS_N_CLUSTERS: int = 4
KMEANS_N_INIT: int = 10
SILHOUETTE_SAMPLE_SIZE: int = 3000

ISOLATION_FOREST_ESTIMATORS: int = 150
ISOLATION_FOREST_CONTAMINATION: float = 0.05  # Fitted on benign baseline for anomaly detection

# Supervised Engine (Random Forest Classifier)
RF_N_ESTIMATORS: int = 150
RF_MAX_DEPTH: int = 20
RF_MIN_SAMPLES_SPLIT: int = 4
RF_MIN_SAMPLES_LEAF: int = 2

# Real-time Detection Thresholds
HIGH_CONFIDENCE_THRESHOLD: float = 0.70
ZERO_DAY_ANOMALY_SCORE_THRESHOLD: float = -0.02  # Stricter threshold for flagging Benign as zero-day


def ensure_directories() -> None:
    """Create all required project directories if they do not exist."""
    for directory in (DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, LOGS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
