# Sentinels: Real-Time Network Intrusion Detection System (NIDS)

> **Course:** Machine Learning Lab  
> **Department:** Computer Science & Engineering, Green University  
> **Project Title:** Sentinels — Real-Time Network Intrusion Detection System (NIDS)

---

## 1. Project Overview

**Sentinels** is a Python-based Real-Time Network Intrusion Detection System (NIDS) designed to monitor network packet traffic, group anomalous behavior using unsupervised machine learning, and classify known cyberattacks in real time.

Modern networks face constant threats such as **Distributed Denial of Service (DDoS)** floods, **Port Scans** (reconnaissance), and **Brute-Force** credential attacks. Sentinels combines two complementary ML paradigms:
1. **Unsupervised Anomaly Clustering** — Identifies unusual traffic patterns and potential zero-day anomalies without relying solely on known attack signatures.
2. **Supervised Attack Classification** — Classifies flagged or incoming traffic flows into specific categories: `Benign`, `DDoS`, `PortScan`, and `BruteForce`.

---

## 2. Prerequisites & Everything Needed Before Building

Before writing and running the Python modules, the following tools, libraries, and data are required:

### A. System & Environment Requirements
- **Python:** Version `3.10` or higher.
- **Packet Capture Driver:**
  - **Windows:** [Npcap](https://npcap.com/) (installed with WinPcap API-compatible mode enabled) for live packet sniffing.
  - **Linux:** `libpcap` (`sudo apt install libpcap-dev`) and root/sudo privileges (or `CAP_NET_RAW`) for live interface capture.
- **Note for Lab Demos:** Sentinels will also support a **Traffic Simulation / Replay Mode** (reading from a CSV or PCAP sample) so the real-time detector can be tested safely in any lab environment without needing to launch actual attacks on the university network.

### B. Required Python Libraries (`requirements.txt`)
| Library | Purpose |
| :--- | :--- |
| `scikit-learn` | ML algorithms (Random Forest, Isolation Forest, K-Means, StandardScaler, evaluation metrics) |
| `pandas` | Dataset loading, cleaning, and tabular feature manipulation |
| `numpy` | Numerical operations and array processing |
| `scapy` | Live network packet sniffing and packet header inspection |
| `joblib` | Saving and loading trained ML models and scalers |
| `matplotlib` & `seaborn` | Generating confusion matrices, cluster plots, and evaluation graphs |
| `rich` | Clean, color-coded real-time CLI alert dashboard |
| `streamlit` & `altair` | *(Optional)* Dark-mode SOC web dashboard UI (`dashboard.py`) |

### C. Dataset Requirements
To train and benchmark the models, we use labeled network flow datasets:
- **Primary Recommended Dataset:** **CICIDS2017** (Canadian Institute for Cybersecurity) — specifically the traffic captures containing:
  - `Benign` (Normal traffic)
  - `DDoS` (LOIC / volumetric flood)
  - `PortScan` (Nmap-style port sweeping)
  - `BruteForce` (`FTP-Patator`, `SSH-Patator`)
- **Alternative Lightweight Datasets:** **NSL-KDD** or **UNSW-NB15** (useful if hardware RAM is limited).

### D. Core Network Flow Features
Live packets captured by `scapy` are aggregated over a short sliding time window (e.g., 2–5 seconds) into flow features that match the training dataset:
- `Destination Port` & `Protocol` (TCP/UDP/ICMP)
- `Flow Duration`
- `Total Fwd Packets` & `Total Bwd Packets`
- `Packet Length Mean` & `Packet Length Std`
- `Flow Bytes/s` & `Flow Packets/s`
- `SYN`, `ACK`, `RST`, `FIN`, `PSH` TCP Flag Counts
- `Packet Inter-Arrival Time (IAT) Mean`

---

## 3. System Architecture

```text
+-----------------------+      +---------------------------+
|  Live Network Traffic |      |  Traffic Simulator / CSV  |
|   (Scapy Sniffer)     |      |    (Safe Lab Demo Mode)   |
+-----------+-----------+      +-------------+-------------+
            |                                |
            +---------------+----------------+
                            |
                            v
            +-------------------------------+
            |    Flow Feature Extractor     |
            | (Windowed Packet Aggregation) |
            +---------------+---------------+
                            |
                            v
            +-------------------------------+
            |   Preprocessing & Scaling     |
            |       (StandardScaler)        |
            +---------------+---------------+
                            |
            +---------------+---------------+
            |                               |
            v                               v
+-----------------------+       +-----------------------+
| Unsupervised Engine   |       |  Supervised Engine    |
| (K-Means / Isolation  |       |   (Random Forest      |
|  Forest Clustering)   |       |     Classifier)       |
+-----------+-----------+       +-----------+-----------+
            |                               |
            +---------------+---------------+
                            |
                            v
            +-------------------------------+
            |  Real-Time Alert & Log Engine |
            | (CLI Dashboard + alerts.log)  |
            +-------------------------------+
```

---

## 4. Python Project Structure — How Many `.py` Files Are Needed?

This project requires **7 core `.py` files**, organized cleanly by responsibility so each stage of the Machine Learning pipeline is modular, testable, and easy to present in a lab evaluation:

| # | File Name | Role & Responsibilities |
| :-: | :--- | :--- |
| **1** | `config.py` | **Central Configuration.** Stores directory paths (`data/`, `models/`, `logs/`), network interface name, sliding window duration, feature column names, target attack labels, and model hyperparameters. |
| **2** | `data_preprocessing.py` | **Data Cleaning & Preparation.** Loads raw dataset CSVs, drops `NaN`/`Inf` rows, maps raw attack names into unified classes (`Benign`, `DDoS`, `PortScan`, `BruteForce`), balances/splits train & test sets, fits `StandardScaler`, and saves processed data + scaler. |
| **3** | `train_clustering.py` | **Unsupervised Anomaly Clustering.** Trains **K-Means** (to cluster traffic profiles) and **Isolation Forest** (to score anomaly outliers). Evaluates silhouette score, saves clustering models, and generates 2D PCA cluster visualizations. |
| **4** | `train_classifier.py` | **Supervised Attack Classification.** Trains a **Random Forest Classifier** on the scaled features to classify specific cyberattacks. Prints accuracy, precision, recall, F1-score, saves the model, and exports a confusion matrix plot. |
| **5** | `feature_extractor.py` | **Live Packet-to-Flow Converter.** Uses `scapy` packet callbacks to group packets by `(src_ip, dst_ip, dst_port, protocol)` within a time window and computes the exact statistical features expected by the ML models. |
| **6** | `realtime_detector.py` | **Real-Time NIDS Engine.** Loads the saved scaler, clustering model, and classifier. Runs either **live packet sniffing** or **simulated traffic replay**, outputs real-time color-coded alerts for anomalies/attacks, and logs incidents to `logs/alerts.csv`. |
| **7** | `main.py` | **Unified CLI Entry Point.** Provides a single command-line interface (`--preprocess`, `--train`, `--detect-live`, `--detect-sim`) to run any stage of the Sentinels pipeline. |

### Complete Directory Layout
```text
Sentinel/
├── readme.md
├── requirements.txt
├── .gitignore
├── .streamlit/
│   └── config.toml         # Dark SOC theme for optional Streamlit UI
├── data/
│   ├── raw/                # Drop raw CICIDS2017 CSVs here (auto-generates synthetic fallback if empty)
│   └── processed/          # Scaled train/test splits & simulation replay CSV
├── models/                 # Saved .joblib models (scaler, kmeans, isolation_forest, rf_classifier) + cluster_profiles.json
├── logs/                   # Real-time alerts (alerts.csv, alerts.log), metrics JSON & plots (.png)
├── config.py               # Central configuration & 15-feature schema
├── data_preprocessing.py   # Data cleaning, CICIDS2017 mapping, synthetic fallback & StandardScaler
├── train_clustering.py     # K-Means + Isolation Forest training & 2D PCA cluster visualization
├── train_classifier.py     # Random Forest training, evaluation report & confusion matrix
├── feature_extractor.py    # Scapy live packet-to-flow window aggregator & PCAP reader
├── realtime_detector.py    # Hybrid real-time detection engine, alert logger & Rich CLI dashboard
├── main.py                 # Unified CLI entry point
└── dashboard.py            # (Optional) Streamlit SOC web dashboard
```

---

## 5. Execution Workflow

Run the pipeline from the `Sentinel/` directory:

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Preprocess the dataset** *(uses CSVs in `data/raw/` if present, or generates a realistic synthetic lab dataset automatically)*:
   ```bash
   python main.py --preprocess
   ```
3. **Train both ML engines (Clustering + Classification):**
   ```bash
   python main.py --train
   ```
4. **Run Real-Time Intrusion Detection:**
   - **Simulated traffic mode (safe for lab demo):**
     ```bash
     python main.py --detect-sim --limit 100
     ```
   - **PCAP replay mode:**
     ```bash
     python main.py --detect-sim --pcap path/to/capture.pcap
     ```
   - **Live network interface mode (requires Admin/root + Npcap/libpcap):**
     ```bash
     python main.py --detect-live
     ```
   - **Run full pipeline end-to-end (Preprocess → Train → Simulated Demo):**
     ```bash
     python main.py --all
     ```
   - **Launch optional Streamlit SOC Dashboard (for later UI polishing/demos):**
     ```bash
     streamlit run dashboard.py
     ```

---

## 6. Expected Lab Deliverables & Evaluation Metrics
- **Clustering Metrics:** Silhouette Score, K-Means cluster risk profiles, Isolation Forest anomaly recall, and visual 2D PCA separation (`logs/pca_clusters.png`).
- **Classification Metrics:** Accuracy, Precision, Recall, F1-Score per attack class (`Benign`, `DDoS`, `PortScan`, `BruteForce`), Confusion Matrix (`logs/confusion_matrix.png`), and Feature Importances (`logs/feature_importance.png`).
- **Real-Time Demonstration:** Live or replayed packet stream showing sub-second hybrid classification and anomaly alerts logged to `logs/alerts.csv` and `logs/alerts.log`.

---

## 7. Project Status — What Is Done & What Is Left

### ✅ Completed
- [x] Project directory layout (`data/`, `models/`, `logs/`), `requirements.txt`, and `.gitignore`.
- [x] All **7 core Python modules** (`config.py`, `data_preprocessing.py`, `train_clustering.py`, `train_classifier.py`, `feature_extractor.py`, `realtime_detector.py`, `main.py`) with explanatory comments throughout.
- [x] CICIDS2017 column/label normalization + realistic synthetic traffic generator fallback when `data/raw/` is empty.
- [x] Unsupervised engine (**K-Means** + **Isolation Forest**) with post-hoc cluster risk profiling and 2D PCA plots (`logs/pca_clusters.png`).
- [x] Supervised engine (**Random Forest**) with per-class metrics (`logs/evaluation_metrics.json`), Confusion Matrix (`logs/confusion_matrix.png`), and Feature Importance plot (`logs/feature_importance.png`).
- [x] Hybrid real-time detection engine with zero-day anomaly flagging, `rich` CLI dashboard, and persistent `logs/alerts.csv` + `logs/alerts.log` logging.
- [x] End-to-end verification on synthetic lab data (`99.80%` Random Forest test accuracy, `0.9981` macro F1, `4` separated K-Means traffic clusters, verified `FlowAggregator` bidirectional packet windowing).
- [x] Initial dark-mode Streamlit SOC dashboard scaffold (`dashboard.py` + `.streamlit/config.toml`) saved for later UI refinement.

### ⏳ Remaining Work
- [ ] **Real CICIDS2017 Training:** Download and place the official CICIDS2017 CSVs (`Benign`, `DDoS`, `PortScan`, `FTP-Patator`, `SSH-Patator`) into `data/raw/` and re-run `--preprocess` and `--train` to record final benchmark metrics.
- [ ] **Live Sniffing Verification:** Install `scapy` + Npcap (Windows) / `libpcap` (Linux) and verify `python main.py --detect-live` on a live network interface with Administrator/root privileges.
- [ ] **Automated Unit Tests (Optional):** Add a `pytest` suite covering CICIDS2017 CSV edge cases, `FlowAggregator`, and hybrid verdict thresholds.
- [ ] **Streamlit UI Refinement (Deferred for Later):** Review and polish `dashboard.py` once real dataset training is complete.
- [ ] **Final Lab Report & Presentation:** Embed final real-dataset plots and metrics from `logs/` into the CSE ML Lab report.
