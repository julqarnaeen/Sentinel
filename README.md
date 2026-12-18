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

The code is **11 `.py` files**: the `sentinels/` package (eight modules plus `__init__.py`), `main.py` for the command line and `dashboard.py` for the web page, organized cleanly by responsibility so each stage of the Machine Learning pipeline is modular, testable, and easy to present in a lab evaluation:

| # | File Name | Role & Responsibilities |
| :-: | :--- | :--- |
| **1** | `sentinels/config.py` | **Central Configuration.** Stores directory paths (`data/`, `models/`, `logs/`), network interface name, sliding window duration, feature column names, target attack labels, and model hyperparameters. |
| **2** | `sentinels/data_preprocessing.py` | **Data Cleaning & Preparation.** Loads raw dataset CSVs, drops `NaN`/`Inf` rows, maps raw attack names into unified classes (`Benign`, `DDoS`, `PortScan`, `BruteForce`), balances/splits train & test sets, fits `StandardScaler`, and saves processed data + scaler. |
| **3** | `sentinels/train_clustering.py` | **Unsupervised Anomaly Clustering.** Trains **K-Means** (to cluster traffic profiles) and **Isolation Forest** (to score anomaly outliers). Evaluates silhouette score, saves clustering models, and generates 2D PCA cluster visualizations. |
| **4** | `sentinels/train_classifier.py` | **Supervised Attack Classification.** Trains a **Random Forest Classifier** on the scaled features to classify specific cyberattacks. Prints accuracy, precision, recall, F1-score, saves the model, and exports a confusion matrix plot. |
| **5** | `sentinels/feature_extractor.py` | **Live Packet-to-Flow Converter.** Uses `scapy` packet callbacks to group packets by `(src_ip, dst_ip, dst_port, protocol)` within a time window and computes the exact statistical features expected by the ML models. |
| **6** | `sentinels/realtime_detector.py` | **Real-Time NIDS Engine.** Loads the saved scaler, clustering model, and classifier. Runs either **live packet sniffing** or **simulated traffic replay**, outputs real-time color-coded alerts for anomalies/attacks, and logs incidents to `logs/alerts.csv`. |
| **7** | `main.py` | **Unified CLI Entry Point.** Provides a single command-line interface (`--preprocess`, `--train`, `--detect-live`, `--detect-sim`) to run any stage of the Sentinels pipeline. |
| **8** | `sentinels/ablation_cv.py` | **Port Ablation Experiment.** 5-fold cross-validation with and without `destination_port`, on the original and deduplicated data (`--ablation`). |
| **9** | `sentinels/zero_day.py` | **Zero-Day Experiment.** Hides one attack type from training and checks whether the system still flags it (`--zero-day`). |
| **10** | `dashboard.py` | **Web Dashboard.** Streamlit page with the live monitor, model charts, flow inspector and alert logs (`streamlit run dashboard.py`). |

### Complete Directory Layout
```text
Sentinel/
├── README.md
├── requirements.txt
├── main.py                     # Command-line entry point (--preprocess, --train, --detect-sim, ...)
├── dashboard.py                # Web dashboard (streamlit run dashboard.py)
├── sentinels/                  # All the project code
│   ├── config.py               # Settings: folders, the 15 features, model settings
│   ├── data_preprocessing.py   # Clean CICIDS2017, balance classes, split, scale
│   ├── train_clustering.py     # K-Means + Isolation Forest training and PCA plot
│   ├── train_classifier.py     # Random Forest training, scores and confusion matrix
│   ├── feature_extractor.py    # Turns packets (live or .pcap) into flows
│   ├── realtime_detector.py    # Checks each flow with all models and raises alerts
│   ├── ablation_cv.py          # Experiment: remove the port + 5-fold cross-validation
│   └── zero_day.py             # Experiment: hide one attack type, see if it is still caught
├── tests/
│   └── test_sentinels.py       # 39 automatic tests (pytest)
├── data/
│   ├── raw/                    # CICIDS2017 files (you download them)
│   └── processed/              # Made by --preprocess
├── models/                     # Made by --train
├── logs/                       # Made when you run it: charts, scores, reports, alerts
└── .streamlit/config.toml      # Dashboard colour theme
```

### What is in each folder (and why some are missing on GitHub)

| Folder | What it holds | On GitHub? |
| :--- | :--- | :--- |
| `data/raw/` | The CICIDS2017 dataset files you download (about 83 MB). | **No** — too big for git. Create the folder (`mkdir -p data/raw`) and put the downloaded files in it (Section 2C). |
| `data/processed/` | The cleaned train/test files made by `--preprocess` (about 19 MB). | **No** — they are rebuilt from `data/raw/` in a minute. |
| `models/` | The trained scaler and models (`.joblib`) and `cluster_profiles.json` (about 8 MB). | **No** — they are rebuilt by `--train`. Run Step 2 below to create them. |
| `logs/` | The results: charts (`.png`), scores (`.json`), experiment reports (`.md`) and the alert logs. | **No** — made when you run `--train`, `--ablation`, `--zero-day` or detection. |
| `tests/` | The automatic checks (`pytest`). | Yes |

`data/`, `models/` and `logs/` are not on GitHub: the program creates them the first time it runs. Build the models on your own computer with `python main.py --preprocess` and `python main.py --train`.

---

## 5. How to Run This Project

> **No WSL / Ubuntu or GPU required.** Sentinels runs natively on **Windows, Linux, or macOS** using Python `3.10+` on a normal laptop CPU.

### Step 1: Clone & Install Dependencies
```bash
git clone https://github.com/julqarnaeen/Sentinel.git
cd Sentinel
pip install -r requirements.txt
```

### Step 2: Preprocess & Train the ML Models
*(Uses any CICIDS2017 `.csv` / `.parquet` files placed inside `data/raw/`. If `data/raw/` is empty or missing, Sentinels automatically generates a realistic synthetic lab dataset so you can test immediately.)*

To reproduce the reported results, download these three files from the `machine_learning/` folder of the public Hugging Face mirror [bvsam/cic-ids-2017](https://huggingface.co/datasets/bvsam/cic-ids-2017/tree/main/machine_learning) (about 83 MB in total) into `data/raw/` (create it first with `mkdir -p data/raw`):
- `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv.parquet`
- `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv.parquet`
- `Tuesday-WorkingHours.pcap_ISCX.csv.parquet`

> The dashboard's Flow Inspector presets are real CICIDS2017 flows. With models trained on the synthetic fallback data, the DDoS and SSH Brute-Force presets are not recognised, so train on the real files before a demo.
```bash
python main.py --preprocess
python main.py --train
```
This saves the trained models in `models/` and evaluation plots (`pca_clusters.png`, `confusion_matrix.png`, `feature_importance.png`) in `logs/`.

### Step 3: Run Real-Time Intrusion Detection
Choose any mode below:

- **Option A — Dark-Mode SOC Web Dashboard (Recommended for Demos):**
  ```bash
  streamlit run dashboard.py
  ```
  Then open **http://localhost:8501** in your browser and click **Start Live Stream** or explore the **Model Analytics**, **Interactive Flow Inspector**, and **Alert Logs** tabs.

- **Option B — Safe Terminal Simulation Replay (CLI):**
  ```bash
  python main.py --detect-sim --limit 100
  ```

- **Option C — Offline Wireshark `.pcap` File Replay:**
  ```bash
  python main.py --detect-sim --pcap path/to/capture.pcap
  ```

- **Option D — One-Command Full Pipeline (Preprocess → Train → Simulated Demo):**
  ```bash
  python main.py --all
  ```

- **Option E — Live Network Interface Sniffing (Optional):**
  > The live and `.pcap` modes run, but they rarely detect attacks: some features are computed differently from the CICIDS2017 training data. For a demo, use Options A or B.
  - **Windows:** Install [Npcap](https://npcap.com/) (tick *WinPcap API-compatible Mode*) and open an **Administrator** terminal.
  - **Linux / macOS:** Install `libpcap` (`sudo apt install libpcap-dev`) and run with `sudo`.
  ```bash
  python main.py --detect-live
  ```

### Step 4: Run the Robustness Experiment (Optional)
Retrains the Random Forest with and without the destination port, under stratified 5-fold cross-validation, on both the original and a deduplicated copy of the data. Takes about 2–5 minutes on a laptop CPU with the CICIDS2017 files in `data/raw/`.
```bash
python main.py --ablation
```
Results are saved to `logs/ablation_cv_report.md` (Markdown tables) and `logs/ablation_cv_results.json`. Removing the port lowers macro F1 only from 0.999 to about 0.984, so the model does not depend on the port alone.

To test zero-day detection, hold out each attack class in turn and check whether the system still raises an alert on it (about 3–5 minutes):
```bash
python main.py --zero-day
```
Results: `logs/zero_day_report.md` and `logs/zero_day_results.json`.

### Step 5: Run Automated Tests (Optional)
```bash
python -m pytest tests/test_sentinels.py -v
```

---

## 6. Expected Lab Deliverables & Evaluation Metrics
- **Clustering Metrics:** Silhouette Score, K-Means cluster risk profiles, Isolation Forest anomaly recall, and visual 2D PCA separation (`logs/pca_clusters.png`).
- **Classification Metrics:** Accuracy, Precision, Recall, F1-Score per attack class (`Benign`, `DDoS`, `PortScan`, `BruteForce`), Confusion Matrix (`logs/confusion_matrix.png`), and Feature Importances (`logs/feature_importance.png`).
- **Real-Time Demonstration:** Live or replayed packet stream showing sub-second hybrid classification and anomaly alerts logged to `logs/alerts.csv` and `logs/alerts.log`.

---

## 7. Real CICIDS2017 Benchmark Results & Project Status

Trained & evaluated on **58,832 balanced flows** from the official **CICIDS2017** dataset (`Friday-WorkingHours-Afternoon-DDos`, `Friday-WorkingHours-Afternoon-PortScan`, and `Tuesday-WorkingHours` `FTP-Patator`/`SSH-Patator`, split 80/20 into 47,065 train / 11,767 test flows):

| Metric | Result (Real CICIDS2017) |
| :--- | :--- |
| **Random Forest Accuracy** | **`99.87%`** (`11,752 / 11,767` correct) |
| **Random Forest Macro F1-Score** | **`0.9987`** (Benign `0.9977` · DDoS `0.9988` · PortScan `0.9998` · BruteForce `0.9986`) |
| **K-Means Silhouette Score (`k=4`)** | **`0.4862`** (PortScan and part of the normal traffic get their own clusters; DDoS and BruteForce share clusters, so the cluster risk level is only a rough hint — 56% of normal test flows fall in a HIGH-risk cluster) |
| **Isolation Forest Benign FPR** | **`5.0%`** (baseline novelty detector for zero-day anomalies) |
| **Unseen-attack detection (leave-one-attack-out)** | **`0–5%`** at the shipped threshold — zero-day detection does not yet work on real data |
| **5-Fold CV Accuracy (all features)** | **`99.90% ± 0.03`** |
| **5-Fold CV Accuracy without port & protocol** | **`98.40% ± 0.14`** (`99.51%` on deduplicated data; port alone gives `96.03%`). About 16% of test flows have an exact copy in the training data; the deduplicated result shows this does not inflate the score. |
| **Automated Test Suite (`pytest`)** | **39 tests** (`python -m pytest tests/test_sentinels.py -v`); the trained-model and dashboard tests are skipped until you run `--preprocess` and `--train` |

### ✅ Completed
- [x] Project directory layout (`data/`, `models/`, `logs/`, `tests/`), `requirements.txt`, and `.gitignore`.
- [x] All Python modules (the eight in `sentinels/`, `main.py` and `dashboard.py`) with clear architectural and inline comments.
- [x] Real **CICIDS2017** CSV & Parquet ingestion with `log1p + StandardScaler` pipeline (plus synthetic fallback when `data/raw/` is empty).
- [x] Unsupervised engine (**K-Means** + **Isolation Forest**) with post-hoc cluster risk profiling and 2D PCA plots (`logs/pca_clusters.png`).
- [x] Supervised engine (**Random Forest**) with per-class metrics (`logs/evaluation_metrics.json`), Confusion Matrix (`logs/confusion_matrix.png`), and Feature Importance plot (`logs/feature_importance.png`).
- [x] Hybrid real-time detection engine (`--detect-sim`, `--pcap`, `--detect-live`) with zero-day anomaly flagging, `rich` CLI dashboard, and `logs/alerts.csv` + `logs/alerts.log`.
- [x] Scapy packet capture & `.pcap` replay verified via automated `pytest` suite (`tests/test_sentinels.py`).
- [x] Dark-mode Streamlit SOC web dashboard (`dashboard.py` + `.streamlit/config.toml`), checked by a page-load test (`AppTest`).
- [x] Port-ablation + stratified 5-fold cross-validation experiment (`sentinels/ablation_cv.py`, `python main.py --ablation`).
- [x] Leave-one-attack-out zero-day test (`sentinels/zero_day.py`, `python main.py --zero-day`).

### 📝 Local Machine Prerequisite (Only for Live Sniffing Mode)
- To run `python main.py --detect-live` on Windows, install [Npcap](https://npcap.com/) (with *WinPcap API-compatible mode* enabled) and run the command in an Administrator terminal. All other modes (`--preprocess`, `--train`, `--detect-sim`, `--pcap`, and `streamlit run dashboard.py`) work immediately without Npcap.
