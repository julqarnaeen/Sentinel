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
Every offline dataset row and live Scapy flow window is described by the same 15 features defined in `config.py` (the live extractor computes some of them differently from CICIDS2017; see Section 4.7):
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
- **Caveat:** Section 4.6 tests this zero-day capability directly and finds that, with this threshold, it catches almost none of the truly unseen attacks on CICIDS2017.

*Chart: 2D PCA view of the clusters and anomalies — saved as `logs/pca_clusters.png` when you run `python main.py --train`.*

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

*Chart: Random Forest confusion matrix — saved as `logs/confusion_matrix.png` when you run `python main.py --train`.*

### 4.4 Feature Importance Analysis
The top discriminative flow features on CICIDS2017 were `destination_port` (`0.253`), `packet_length_mean` (`0.125`), `total_fwd_packets` (`0.103`), `packet_length_std` (`0.097`), and `flow_duration` (`0.080`), confirming that port targeting, payload distribution, and packet asymmetry are the strongest indicators distinguishing benign browsing from DDoS, PortScan, and BruteForce attacks.

*Chart: Random Forest feature importances — saved as `logs/feature_importance.png` when you run `python main.py --train`.*

### 4.5 Robustness Check: Port Ablation & 5-Fold Cross-Validation
The results above come from a single random 80/20 split, and the most important feature is the destination port. In CICIDS2017 the port almost identifies the class by itself: **128,022 of 128,025 DDoS flows target port 80**, and **every BruteForce flow targets port 21 or 22**. A model that memorises ports would score well here but fail against an attacker who simply uses a different port. We therefore ran an ablation experiment (`python main.py --ablation`, code in `sentinels/ablation_cv.py`):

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

### 4.6 Zero-Day Test: Leave-One-Attack-Out
Sentinels claims the Isolation Forest can flag attacks the Random Forest has never seen. We tested this directly (`python main.py --zero-day`, code in `sentinels/zero_day.py`). For each attack class in turn, that class was **removed from training entirely**; the scaler, Random Forest and benign-only Isolation Forest were trained exactly as in the main pipeline, and the real-time fusion rule was applied to the unseen attack flows and the benign test flows. An unseen attack counts as detected if the Random Forest calls it *any* attack class, or if the Random Forest calls it Benign and the Isolation Forest score is below `-0.02` (the zero-day rule). Stratified 5-fold CV, all 15 features:

| Unseen attack | Detected when it *was* in training | Detected as zero-day | of which by RF | of which by IF rule | Benign false alarms | IF ROC-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| DDoS | 99.8% | **0.0%** | 0.0% | 0.0% | 2.6% | 0.850 |
| PortScan | 100.0% | **4.8%** ± 1.6 | 1.8% | 3.0% | 2.6% | 0.928 |
| BruteForce | 100.0% | **4.5%** ± 4.5 | 0.1% | 4.3% | 2.5% | 0.833 |

Without port and protocol the picture is the same or worse (0.0%, 2.3% and 0.6% detected). Full tables: `logs/zero_day_report.md`.

**Findings:**
1. **The zero-day mechanism does not work at the shipped threshold.** 95–100% of every unseen attack is classified as normal traffic. The Random Forest labels almost all unseen flows `Benign` (it can only choose among the classes it was trained on), and the Isolation Forest rarely overrules it.
2. **The reason is that these attacks are not *rare*.** Benign traffic in CICIDS2017 is very varied (DNS, HTTPS, NTP, ...), so the 5% most unusual benign flows look stranger to the Isolation Forest than a uniform flood of simple attack flows. Not a single DDoS flow scored below the benign 5% tail.
3. **The anomaly score still carries signal** (ROC-AUC 0.83–0.93), so detection is a threshold trade-off. Setting the threshold from training benign scores:

| Unseen attack | Threshold flags 5% of benign | 10% of benign | 20% of benign |
| :--- | ---: | ---: | ---: |
| DDoS | 0.1% detected | 13.1% | 92.2% |
| PortScan | 14.4% | 91.6% | 100.0% |
| BruteForce | 13.3% | 28.8% | 74.9% |

   Catching most unseen attacks costs 10–20% false alarms on benign traffic, which would be far too many for a real network.
4. **Synthetic data hides the problem.** On the synthetic fallback dataset the same test detects 89% of unseen DDoS and 100% of unseen PortScan, which is why the problem was not visible earlier. Claims about zero-day detection must be checked on real traffic.

**Implication:** Sentinels should present the Isolation Forest as a weak secondary signal, not as reliable zero-day protection. Realistic improvements would be per-service baselines (one anomaly model per destination service, so DNS traffic is not compared to HTTPS traffic), and features that describe a *source's* behaviour over time (connection rate, number of distinct ports contacted), which is where floods and scans actually differ from normal users.

### 4.7 Live Capture vs Training Features
The real-time engine reuses the 15 feature *names* for live packets (`--detect-live`) and `.pcap` files, but `feature_extractor.py` computes three of them differently from the CICFlowMeter tool that produced CICIDS2017:

| Aspect | CICIDS2017 (training data) | Sentinels live / `.pcap` extractor |
| :--- | :--- | :--- |
| Flow length | Whole connection, up to 120 s | Cut into 3-second windows |
| `packet_length_*` | Payload bytes only (an empty TCP packet = 0) | Whole packet incl. headers (an empty TCP packet ≈ 54) |
| TCP flag columns | Almost always 0 or 1 per flow | Number of packets carrying each flag |

Because the models learned the CICIDS2017 meaning of these values, live flows fall outside what they were trained on. We measured the effect:
- **Replaying CICIDS2017 flows** (`--detect-sim`, or a raw CICIDS2017 CSV with `--csv`): detected correctly; a 30-flow raw sample of 15 Benign and 15 DDoS flows gave exactly 15 Benign and 15 DDoS.
- **`.pcap` replay** of a test capture containing normal web traffic, a port scan, a SYN flood and repeated SSH logins: all 72 flows were classified Benign by the Random Forest; only the Isolation Forest raised 11 zero-day alerts.
- **Live capture** on the loopback interface: all 62 flows raised zero-day alerts, because loopback traffic has near-zero delays and extreme packet rates.

**Implication:** the classification results in Sections 4.3–4.5 apply to CICIDS2017-style flows. Using Sentinels on live traffic would need the training features and the live features to be computed the same way: either retrain on flows produced by `feature_extractor.py` from the CICIDS2017 `.pcap` captures, or compute live features with CICFlowMeter itself. We leave this as future work.

---

## 5. Real-Time Engine, Testing & Reproducibility

- **Hybrid Alert Fusion:** Combines Random Forest class probability, K-Means cluster risk tier, and Isolation Forest anomaly score into `NORMAL`, `MEDIUM`, `HIGH`, and `CRITICAL` verdicts logged to `logs/alerts.csv` and `logs/alerts.log`.
- **Automated Verification (`tests/test_sentinels.py`):** 22 `pytest` tests covering CICIDS2017 header/label normalization, bidirectional `FlowAggregator` windowing, real Scapy packet parsing + `.pcap` replay, trained model inference, CLI execution, the ablation/cross-validation and zero-day experiments, and regression tests for the bugs fixed after a full code review. The trained-model test is skipped until `--preprocess` and `--train` have been run.
- **Reproduce End-to-End:**
  ```bash
  pip install -r requirements.txt
  python main.py --preprocess
  python main.py --train
  python main.py --detect-sim --limit 100
  python main.py --ablation        # Section 4.5 robustness experiment
  python main.py --zero-day        # Section 4.6 zero-day experiment
  streamlit run dashboard.py
  ```

---

## 6. Conclusion

Sentinels demonstrates that combining **log-scaled unsupervised clustering/anomaly detection** with a **supervised Random Forest classifier** delivers both near-perfect known-attack classification (`99.87%` accuracy on real CICIDS2017 flows) and explainable behavioral cluster/anomaly visibility in real time, while remaining lightweight enough to train and run on a standard laptop CPU. Cross-validation confirms the result is stable (`99.90% ± 0.03`), and the port ablation (Section 4.5) shows that the classifier still reaches `98.4%` accuracy from traffic behaviour alone, with the remaining errors concentrated in BruteForce flows that are indistinguishable from benign connections without the port. The leave-one-attack-out test (Section 4.6), however, shows that the zero-day component does not yet deliver: at the shipped threshold it detects under 5% of attacks it has never seen, so Sentinels should be presented as a strong *known-attack* classifier, with zero-day detection as the main direction for future work. Finally, the live and `.pcap` modes compute some features differently from CICIDS2017 (Section 4.7), so the reported accuracy applies to CICIDS2017-style flows; aligning the two feature pipelines is the second direction for future work.
