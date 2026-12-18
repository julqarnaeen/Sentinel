"""
config.py — Settings for the whole Sentinels project
=====================================================
What this file does:
    Every other file reads its settings from here: folder names, the list of
    15 numbers we measure for each network connection, how dataset labels are
    renamed, and the settings of each machine learning model.

    Keeping them in one file means training and live detection always use
    exactly the same settings. If two files had their own copies, they could
    slowly drift apart and the models would give wrong answers.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional

# On some Windows 11 computers a helper library prints a warning while it counts
# the CPU cores. Telling it the number of cores up front stops that warning.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

# ---------------------------------------------------------------------------
# Folders and files
# ---------------------------------------------------------------------------
# Every path starts from the folder this file is in, so the project works
# no matter which folder you run `python main.py` from.
BASE_DIR: Path = Path(__file__).resolve().parent.parent  # the project folder (one level above sentinels/)

DATA_DIR: Path = BASE_DIR / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"              # the original dataset files go here
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"  # cleaned, ready-to-train copies go here
MODELS_DIR: Path = BASE_DIR / "models"             # trained models are saved here
LOGS_DIR: Path = BASE_DIR / "logs"                 # alerts, charts and results go here

# Data files: written by data_preprocessing.py, then read by the training files
SYNTHETIC_DATASET_PATH: Path = RAW_DATA_DIR / "synthetic_network_flows.csv"
TRAIN_DATA_PATH: Path = PROCESSED_DATA_DIR / "train_scaled.csv"
TEST_DATA_PATH: Path = PROCESSED_DATA_DIR / "test_scaled.csv"
SIMULATION_DATA_PATH: Path = PROCESSED_DATA_DIR / "simulation_traffic.csv"

# Saved models: written by the training files, then loaded by realtime_detector.py
SCALER_PATH: Path = MODELS_DIR / "scaler.joblib"
KMEANS_MODEL_PATH: Path = MODELS_DIR / "kmeans.joblib"
ISOLATION_FOREST_PATH: Path = MODELS_DIR / "isolation_forest.joblib"
RF_CLASSIFIER_PATH: Path = MODELS_DIR / "rf_classifier.joblib"
CLUSTER_PROFILES_PATH: Path = MODELS_DIR / "cluster_profiles.json"

# Alerts, charts and scores (shown in the dashboard and used in the lab report)
ALERTS_CSV_PATH: Path = LOGS_DIR / "alerts.csv"
ALERTS_LOG_PATH: Path = LOGS_DIR / "alerts.log"
PCA_PLOT_PATH: Path = LOGS_DIR / "pca_clusters.png"
CONFUSION_MATRIX_PATH: Path = LOGS_DIR / "confusion_matrix.png"
FEATURE_IMPORTANCE_PATH: Path = LOGS_DIR / "feature_importance.png"
EVALUATION_METRICS_PATH: Path = LOGS_DIR / "evaluation_metrics.json"
CLUSTERING_METRICS_PATH: Path = LOGS_DIR / "clustering_metrics.json"

# ---------------------------------------------------------------------------
# Live capture settings
# ---------------------------------------------------------------------------
NETWORK_INTERFACE: Optional[str] = None  # which network card to listen on (None = the default one)
# Live packets are grouped into "flows" (one conversation between two computers)
# every few seconds. Note: in the training data one flow can last up to 120 seconds,
# so these short live flows look a bit different from what the models learned.
FLOW_WINDOW_SECONDS: float = 3.0         # group packets every 3 seconds (2 to 5 works well)
SIMULATION_DELAY_SECONDS: float = 0.25   # pause between flows when replaying saved traffic

# Every packet says which protocol it uses as a number. These are the standard numbers.
PROTOCOL_MAP: Dict[str, int] = {
    "ICMP": 1,   # used by "ping"
    "TCP": 6,    # used by web, SSH, FTP: a reliable two-way connection
    "UDP": 17,   # used by DNS and video: fast, no connection
    "OTHER": 0,
}

# The same table turned around, to print a name instead of a number
PROTOCOL_NAME_MAP: Dict[int, str] = {
    1: "ICMP",
    6: "TCP",
    17: "UDP",
    0: "OTHER",
}

# ---------------------------------------------------------------------------
# The 15 numbers we measure for every flow, and the answers we predict
# ---------------------------------------------------------------------------
# These 15 "features" describe one network conversation. The dataset and the live
# packet reader both produce them. Keep the order: the models expect the columns
# in exactly this order.
FEATURE_COLUMNS: List[str] = [
    "destination_port",    # which service was contacted (80 = web, 22 = SSH, 21 = FTP)
    "protocol",            # 6 = TCP, 17 = UDP, 1 = ICMP (worked out from the port in CICIDS2017)
    "flow_duration",       # how long the conversation lasted, in microseconds
    "total_fwd_packets",   # packets sent by the computer that started the conversation
    "total_bwd_packets",   # packets sent back by the other side; almost 0 for floods and scans
    "packet_length_mean",  # average amount of data per packet, in bytes
    "packet_length_std",   # how much packet sizes vary (0 = all packets the same size)
    "flow_bytes_per_s",    # how many bytes per second were sent
    "flow_packets_per_s",  # how many packets per second were sent; very high for floods
    "syn_flag_count",      # "let's connect" requests
    "ack_flag_count",      # "got it" replies, normal in a two-way conversation
    "rst_flag_count",      # "connection refused / reset", e.g. a closed port answering a scan
    "fin_flag_count",      # "I'm done, goodbye" messages
    "psh_flag_count",      # "deliver this data now" flags, common when someone types or clicks
    "packet_iat_mean",     # average gap between two packets, in microseconds
]

# Name of the column that holds the right answer (Benign, DDoS, ...)
LABEL_COLUMN: str = "label"

# The four answers the Random Forest can give (also the order they are shown in)
TARGET_CLASSES: List[str] = [
    "Benign",      # normal traffic
    "DDoS",        # many computers flooding a server to knock it offline
    "PortScan",    # someone checking which doors (ports) are open on a computer
    "BruteForce",  # someone guessing passwords over and over
]

# Different datasets spell the same column in different ways (for example
# "Total Fwd Packets" or "Tot Fwd Pkts"). This table turns every spelling
# (written in lowercase) into our one standard name.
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

# The dataset uses many attack names. This table groups them into our four answers.
# Any name not listed here (for example "Bot" or "Infiltration") is thrown away.
# Note: the "dos ..." names are attacks from a single computer, grouped with DDoS
# to keep things simple. They only appear if the Wednesday CICIDS2017 file is added.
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
    # The same attacks as spelled in the newer CSE-CIC-IDS2018 dataset
    "ddos attacks-loic-http": "DDoS",
    "ddos attack-hoic": "DDoS",
    "ddos attack-loic-udp": "DDoS",
    "dos attacks-hulk": "DDoS",
    "dos attacks-goldeneye": "DDoS",
    "dos attacks-slowloris": "DDoS",
    "dos attacks-slowhttptest": "DDoS",
    "ftp-bruteforce": "BruteForce",
    "ssh-bruteforce": "BruteForce",
    "brute force -web": "BruteForce",
}

# ---------------------------------------------------------------------------
# Model settings
# ---------------------------------------------------------------------------
# A fixed "random seed": every run shuffles the data the same way, so the
# results are the same each time you run the project.
RANDOM_STATE: int = 42
# Keep 20% of the data aside for testing; train on the other 80%
TEST_SIZE: float = 0.20
MAX_SAMPLES_PER_CLASS: int = 15_000  # use at most 15,000 flows per class so training stays fast

# How many fake flows to make when no real dataset is in data/raw/
SYNTHETIC_CLASS_COUNTS: Dict[str, int] = {
    "Benign": 4000,
    "DDoS": 2000,
    "PortScan": 2000,
    "BruteForce": 2000,
}

# K-Means: sorts flows into groups of similar behaviour, without being told the answers.
# We ask for 4 groups because there are 4 kinds of traffic.
KMEANS_N_CLUSTERS: int = 4
KMEANS_N_INIT: int = 10             # try 10 different starting points and keep the best result
SILHOUETTE_SAMPLE_SIZE: int = 3000  # the grouping score is slow on big data, so use 3,000 flows

# Isolation Forest: gives each flow a "how unusual is this?" score.
ISOLATION_FOREST_ESTIMATORS: int = 150  # number of random trees it uses
# It learns from normal traffic only. This value says "treat the strangest 5% of
# normal traffic as unusual", which sets where "unusual" begins.
ISOLATION_FOREST_CONTAMINATION: float = 0.05

# Random Forest: many decision trees that each vote for an answer; the most votes wins.
RF_N_ESTIMATORS: int = 150     # number of trees that vote
RF_MAX_DEPTH: int = 20         # limit how deep a tree can grow, so it learns patterns, not single flows
RF_MIN_SAMPLES_SPLIT: int = 4  # a tree only makes a new split if at least 4 flows reach it
RF_MIN_SAMPLES_LEAF: int = 2   # every final answer in a tree must be backed by at least 2 flows

# Alert thresholds used during detection
# If the Random Forest is at least 70% sure a flow is an attack, call it HIGH
HIGH_CONFIDENCE_THRESHOLD: float = 0.70
# If the Random Forest says "normal" but the Isolation Forest score is below this
# (more negative = stranger), raise a "possible new attack" (zero-day) alert.
# The zero-day experiment shows this catches few truly new attacks on real data.
ZERO_DAY_ANOMALY_SCORE_THRESHOLD: float = -0.02


def ensure_directories() -> None:
    """Create the data, models and logs folders if they are missing.

    Every stage calls this first, so a fresh download of the project
    works without creating any folders by hand.
    """
    for directory in (DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, LOGS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
