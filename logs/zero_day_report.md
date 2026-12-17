# Leave-One-Attack-Out Zero-Day Test

- Data source: CICIDS2017 files in data/raw/ (58,832 balanced flows)
- Stratified 5-fold CV, seed 42; values are mean ± std across folds
- Random Forest: 150 trees; Isolation Forest: trained on benign flows only, contamination 0.05; zero-day rule: RF says Benign and IF score < -0.02

Columns: *Detected when seen* = alert rate when the attack was in the training data; *Detected as zero-day* = alert rate when it was not; split into alerts raised by the Random Forest (predicting some other, known attack class) and by the Isolation Forest zero-day rule. *Benign false alarms* = alert rate on benign test flows for the model trained without that attack.

## Feature set: `all_features`

| Unseen attack | Detected when seen | Detected as zero-day | by RF (wrong class) | by IF rule | Missed | Benign false alarms | IF ROC-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DDoS | 99.8% ± 0.1 | **0.0% ± 0.0** | 0.0% ± 0.0 | 0.0% ± 0.0 | 100.0% ± 0.0 | 2.6% ± 0.7 | 0.850 ± 0.010 |
| PortScan | 100.0% ± 0.0 | **4.8% ± 1.6** | 1.8% ± 0.2 | 3.0% ± 1.8 | 95.2% ± 1.6 | 2.6% ± 0.7 | 0.928 ± 0.011 |
| BruteForce | 100.0% ± 0.0 | **4.5% ± 4.5** | 0.1% ± 0.1 | 4.3% ± 4.5 | 95.5% ± 4.5 | 2.5% ± 0.6 | 0.833 ± 0.007 |

Isolation Forest alone with looser thresholds (threshold = score quantile of *training* benign flows; cells show unseen-attack detection rate / false-alarm rate on benign test flows):

| Unseen attack | Target 5% benign flagged | Target 10% benign flagged | Target 20% benign flagged |
| :--- | ---: | ---: | ---: |
| DDoS | 0.1% ± 0.3 / 5.1% ± 0.5 | 13.1% ± 4.4 / 10.1% ± 0.6 | 92.2% ± 6.8 / 20.0% ± 0.8 |
| PortScan | 14.4% ± 9.0 / 5.1% ± 0.5 | 91.6% ± 7.6 / 10.1% ± 0.6 | 100.0% ± 0.0 / 20.0% ± 0.8 |
| BruteForce | 13.3% ± 8.6 / 5.1% ± 0.5 | 28.8% ± 0.9 / 10.1% ± 0.6 | 74.9% ± 8.6 / 20.0% ± 0.8 |

Random Forest predictions for the unseen attack's flows:

- DDoS: Benign 100.0%, PortScan 0.0%
- PortScan: Benign 98.2%, BruteForce 1.7%, DDoS 0.0%
- BruteForce: Benign 99.9%, PortScan 0.1%

## Feature set: `no_port_no_protocol`

| Unseen attack | Detected when seen | Detected as zero-day | by RF (wrong class) | by IF rule | Missed | Benign false alarms | IF ROC-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DDoS | 99.8% ± 0.1 | **0.0% ± 0.0** | 0.0% ± 0.0 | 0.0% ± 0.0 | 100.0% ± 0.0 | 7.7% ± 0.8 | 0.860 ± 0.003 |
| PortScan | 100.0% ± 0.0 | **2.3% ± 2.1** | 0.0% ± 0.0 | 2.3% ± 2.1 | 97.7% ± 2.1 | 7.7% ± 0.7 | 0.904 ± 0.020 |
| BruteForce | 98.6% ± 0.2 | **0.6% ± 0.4** | 0.1% ± 0.1 | 0.5% ± 0.4 | 99.4% ± 0.4 | 3.0% ± 0.6 | 0.752 ± 0.005 |

Isolation Forest alone with looser thresholds (threshold = score quantile of *training* benign flows; cells show unseen-attack detection rate / false-alarm rate on benign test flows):

| Unseen attack | Target 5% benign flagged | Target 10% benign flagged | Target 20% benign flagged |
| :--- | ---: | ---: | ---: |
| DDoS | 2.7% ± 4.1 / 4.9% ± 0.4 | 21.7% ± 2.1 / 10.2% ± 0.6 | 93.9% ± 4.5 / 20.0% ± 0.6 |
| PortScan | 7.4% ± 5.0 / 4.9% ± 0.4 | 50.4% ± 36.4 / 10.2% ± 0.6 | 100.0% ± 0.0 / 20.0% ± 0.6 |
| BruteForce | 3.1% ± 3.3 / 4.9% ± 0.4 | 21.9% ± 9.0 / 10.2% ± 0.6 | 65.4% ± 8.1 / 20.0% ± 0.6 |

Random Forest predictions for the unseen attack's flows:

- DDoS: Benign 100.0%, PortScan 0.0%
- PortScan: Benign 100.0%, DDoS 0.0%
- BruteForce: Benign 99.9%, PortScan 0.1%
