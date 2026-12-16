# Sentinels: Real-Time Network Intrusion Detection System (NIDS)

> **Course:** Machine Learning Lab  
> **Department:** Computer Science & Engineering, Green University  
> **Project Title:** Sentinels — Hybrid Unsupervised & Supervised Real-Time NIDS  

---

## 1. Abstract

Modern campus and enterprise networks are continuously exposed to volumetric **Distributed Denial of Service (DDoS)** floods, automated **Port Scans**, and credential **Brute-Force** attacks. Traditional signature-only intrusion detection systems struggle against mutated or zero-day threats, while purely unsupervised anomaly detectors lack actionable attack labels.

**Sentinels** addresses both limitations by combining **Unsupervised Anomaly Clustering** (**K-Means** + **Isolation Forest**) with **Supervised Attack Classification** (**Random Forest**) over a unified 15-feature network flow pipeline. Evaluated on **58,832 balanced flows** from the official **CICIDS2017** benchmark dataset, Sentinels achieves **99.87% overall classification accuracy** (`0.9987` macro F1-score) and separates all four traffic classes into distinct unsupervised K-Means clusters (**Silhouette Score = `0.4862`**), while supporting real-time CSV replay, offline `.pcap` analysis, live Scapy packet capture, and an interactive SOC web dashboard.

---

## 2. System Architecture & Pipeline

```text
Live Network Packets (Scapy)   /   PCAP Capture   /   CICIDS2017 Replay
                                 │
                                 ▼
              Flow Feature Extractor (3s Sliding Window)
              15 Statistical Bidirectional Flow Features
                                 │
                                 ▼
        Preprocessing Pipeline (log1p + StandardScaler, train-only fit)
                                 │
                 ┌───────────────┴───────────────┐
                 ▼                               ▼
       Unsupervised Engine                Supervised Engine
   K-Means (k=4) + Isolation Forest    Random Forest (150 trees)
                 │                               │
                 └───────────────┬───────────────┘
                                 ▼
      Hybrid Fusion Engine (Confirmed Attacks + Zero-Day Anomalies)
            Rich CLI Dashboard + Streamlit SOC UI + alerts.csv
```

### Core Engineered Flow Features (15 Total)
Every offline dataset row and live Scapy flow window maps onto the same 15 features defined in `config.py`:
1. `destination_port` — Target service port (e.g., `80`, `443`, `22`, `21`, or ephemeral scan ports)
2. `protocol` — Transport protocol (`TCP=6`, `UDP=17`, `ICMP=1`)
3. `flow_duration` — Elapsed flow duration (microseconds)
4. `total_fwd_packets` & `total_bwd_packets` — Bidirectional packet asymmetry
5. `packet_length_mean` & `packet_length_std` — Payload size distribution
6. `flow_bytes_per_s` & `flow_packets_per_s` — Volumetric throughput rates
7. `syn_flag_count`, `ack_flag_count`, `rst_flag_count`, `fin_flag_count`, `psh_flag_count` — TCP state machine indicators
8. `packet_iat_mean` — Mean packet inter-arrival time (microseconds)

---

## 3. Dataset & Preprocessing (CICIDS2017)

We trained and evaluated on three official **CICIDS2017** captures (`MachineLearningCVE` Parquet exports):
- `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv.parquet` (`Benign`, `DDoS`)
- `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv.parquet` (`Benign`, `PortScan`)
- `Tuesday-WorkingHours.pcap_ISCX.csv.parquet` (`Benign`, `FTP-Patator`, `SSH-Patator` → `BruteForce`)

| Traffic Class | Cleaned & Balanced Flows | Train Split (80%) | Test Split (20%) |
| :--- | ---: | ---: | ---: |
| `Benign` | 15,000 | 12,000 | 3,000 |
| `DDoS` | 15,000 | 12,000 | 3,000 |
| `PortScan` | 15,000 | 12,000 | 3,000 |
| `BruteForce` | 13,832 | 11,065 | 2,767 |
| **Total** | **58,832** | **47,065** | **11,767** |

### Key Engineering Finding: `log1p` Before `StandardScaler`
In raw CICIDS2017 data, heavy-tailed features such as `Flow Bytes/s` and `Flow Duration` span 8+ orders of magnitude. Applying raw linear `StandardScaler` allowed a single extreme benign outlier to hijack an entire K-Means centroid (Silhouette = `0.3833`). Wrapping `FunctionTransformer(np.log1p)` before `StandardScaler` inside a `scikit-learn` `Pipeline` (fit strictly on the 80% training split to prevent data leakage) eliminated the outlier distortion, raised K-Means Silhouette from **`0.3833` → `0.4862`**, and cleanly separated all four traffic classes into distinct clusters.

---

## 4. Experimental Results

### 4.1 Unsupervised Clustering (K-Means, `k = 4`)
- **Silhouette Score:** **`0.4862`**
- K-Means fit strictly without labels discovered all four traffic behaviors naturally:

| Cluster ID | Training Samples | Dominant Traffic | Attack Share | Assigned Risk Tier |
| :---: | ---: | :--- | ---: | :---: |
| `0` | 13,210 | `BruteForce` | 74.9% | `HIGH` |
| `1` | 12,597 | `PortScan` | 94.9% | `HIGH` |
| `2` | 16,011 | `DDoS` | 82.5% | `HIGH` |
| `3` | 5,247 | `Benign` | 0.0% | `LOW` |

### 4.2 Unsupervised Novelty Detection (Isolation Forest)
Trained strictly on the **Benign** training baseline (`contamination = 0.05`, `150` trees):
- **Benign False-Positive Rate:** `5.0%` (`149 / 3,000` flows)
- Used alongside Random Forest in hybrid fusion to raise `MEDIUM` **Zero-Day / Unknown Anomaly** alerts whenever an unlabeled anomaly strongly deviates from normal network traffic (`anomaly_score < -0.02`).

![2D PCA Cluster & Anomaly Analysis](logs/pca_clusters.png)

### 4.3 Supervised Attack Classification (Random Forest, `150` Trees)
Evaluated on **11,767 held-out CICIDS2017 test flows**:
- **Overall Accuracy:** **`99.87%`** (`11,752 / 11,767` correct — only 15 errors total)
- **Macro Precision / Recall / F1-Score:** **`0.9987` / `0.9987` / `0.9987`**

| Traffic Class | Precision | Recall | F1-Score | Test Support |
| :--- | ---: | ---: | ---: | ---: |
| `Benign` | 0.9973 | 0.9980 | 0.9977 | 3,000 |
| `DDoS` | 0.9997 | 0.9980 | 0.9988 | 3,000 |
| `PortScan` | 1.0000 | 0.9997 | 0.9998 | 3,000 |
| `BruteForce` | 0.9978 | 0.9993 | 0.9986 | 2,767 |
| **Macro Average** | **0.9987** | **0.9987** | **0.9987** | **11,767** |

![Random Forest Confusion Matrix](logs/confusion_matrix.png)

### 4.4 Feature Importance Analysis
The top discriminative flow features on CICIDS2017 were `destination_port` (`0.253`), `packet_length_mean` (`0.125`), `total_fwd_packets` (`0.103`), `packet_length_std` (`0.097`), and `flow_duration` (`0.080`), confirming that port targeting, payload distribution, and packet asymmetry are the strongest indicators distinguishing benign browsing from DDoS, PortScan, and BruteForce attacks.

![Random Forest Feature Importances](logs/feature_importance.png)

### 4.5 Robustness Check: Port Ablation & 5-Fold Cross-Validation
The results above come from a single random 80/20 split, and the most important feature is the destination port. In CICIDS2017 the port almost identifies the class by itself: **128,022 of 128,025 DDoS flows target port 80**, and **every BruteForce flow targets port 21 or 22**. A model that memorises ports would score well here but fail against an attacker who simply uses a different port. We therefore ran an ablation experiment (`python main.py --ablation`, code in `experiment_ablation_cv.py`):

- **Stratified 5-fold cross-validation** instead of one split, reported as mean ± standard deviation. The log1p + StandardScaler step is refitted inside every fold on that fold's training data only.
- **Four feature sets:** all 15 features; without `destination_port`; without `destination_port` and `protocol` (CICIDS2017 has no protocol column, so `protocol` is inferred *from the port* and leaks the same information); and the port features alone.
- **Two dataset versions:** the original balanced data (58,832 flows, of which **13.7% are exact duplicate rows**) and a deduplicated version (52,406 flows), because identical rows can fall on both sides of a split and inflate scores.

| Feature set | Original data: Accuracy | Original: Macro F1 | Deduplicated: Accuracy | Deduplicated: Macro F1 |
| :--- | ---: | ---: | ---: | ---: |
| All 15 features | 99.90% ± 0.03 | 0.9991 ± 0.0003 | 99.90% ± 0.02 | 0.9990 ± 0.0002 |
| Without port | 98.39% ± 0.13 | 0.9836 ± 0.0014 | 99.51% ± 0.08 | 0.9940 ± 0.0009 |
| Without port & protocol | 98.40% ± 0.14 | 0.9837 ± 0.0014 | 99.51% ± 0.07 | 0.9939 ± 0.0009 |
| Port & protocol only | 96.03% ± 0.30 | 0.9603 ± 0.0030 | 95.46% ± 0.21 | 0.9584 ± 0.0020 |

Per-class F1 without port & protocol (original data): Benign `0.968`, DDoS `0.999`, PortScan `1.000`, BruteForce `0.968`. Full per-class tables are written to `logs/ablation_cv_report.md`.

**Findings:**
1. **The single-split result is stable.** Cross-validation gives 99.90% ± 0.03, consistent with the 99.87% reported in Section 4.3.
2. **The port is a strong shortcut.** The port alone already reaches 96% accuracy, so most of the headline score could be achieved without looking at traffic behaviour at all.
3. **The behavioural features still work without it.** With port and protocol removed, accuracy stays at 98.4% (99.5% on deduplicated data). DDoS and PortScan are unaffected (F1 ≥ 0.998): they are recognised from flow volume, packet sizes and flag patterns, not from the port.
4. **The loss is concentrated in Benign vs BruteForce, and has a concrete cause.** Without the port, **2,962 BruteForce flows (21% of the class) have feature vectors identical to Benign flows**. These are short, repeated login connections, and no classifier can separate identical inputs. Deduplication collapses most of these copies, which is why the port-free model scores higher on the deduplicated data.

**Implication for deployment:** with port features, the model is likely to miss BruteForce attacks against services on non-standard ports. The port-free model is the more honest estimate of how well Sentinels recognises attack *behaviour*; distinguishing short failed logins from normal short connections would need extra features (e.g. connection counts per source over time).

---

## 5. Real-Time Engine, Testing & Reproducibility

- **Hybrid Alert Fusion:** Combines Random Forest class probability, K-Means cluster risk tier, and Isolation Forest anomaly score into `NORMAL`, `MEDIUM`, `HIGH`, and `CRITICAL` verdicts logged to `logs/alerts.csv` and `logs/alerts.log`.
- **Automated Verification (`tests/test_sentinels.py`):** 6 `pytest` tests covering CICIDS2017 header/label normalization, bidirectional `FlowAggregator` windowing, real Scapy packet parsing + `.pcap` replay, trained model inference, CLI execution, and the ablation/cross-validation experiment. The trained-model test is skipped until `--preprocess` and `--train` have been run.
- **Reproduce End-to-End:**
  ```bash
  pip install -r requirements.txt
  python main.py --preprocess
  python main.py --train
  python main.py --detect-sim --limit 100
  python main.py --ablation        # Section 4.5 robustness experiment
  streamlit run dashboard.py
  ```

---

## 6. Conclusion

Sentinels demonstrates that combining **log-scaled unsupervised clustering/anomaly detection** with a **supervised Random Forest classifier** delivers both near-perfect known-attack classification (`99.87%` accuracy on real CICIDS2017 flows) and explainable behavioral cluster/anomaly visibility in real time, while remaining lightweight enough to train and run on a standard laptop CPU. Cross-validation confirms the result is stable (`99.90% ± 0.03`), and the port ablation (Section 4.5) shows that the classifier still reaches `98.4%` accuracy from traffic behaviour alone, with the remaining errors concentrated in BruteForce flows that are indistinguishable from benign connections without the port.
