# Feature Ablation & Cross-Validation Results

- Data source: CICIDS2017 files in data/raw/
- Cross-validation: stratified 5-fold, shuffled, seed 42
- Model: Random Forest (150 trees, max_depth 20, class_weight=balanced) after log1p + StandardScaler fitted per fold
- Values are mean ± standard deviation across folds

## Dataset: original (58,832 flows; 13.7% exact duplicate rows)

| Feature set | Accuracy | Macro F1 | Benign F1 | DDoS F1 | PortScan F1 | BruteForce F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `all_features` | 99.90% ± 0.03 | 0.9991 ± 0.0003 | 0.9983 ± 0.0007 | 0.9990 ± 0.0004 | 0.9996 ± 0.0002 | 0.9993 ± 0.0001 |
| `no_port` | 98.39% ± 0.13 | 0.9836 ± 0.0014 | 0.9680 ± 0.0026 | 0.9985 ± 0.0004 | 0.9996 ± 0.0001 | 0.9681 ± 0.0025 |
| `no_port_no_protocol` | 98.40% ± 0.14 | 0.9837 ± 0.0014 | 0.9682 ± 0.0027 | 0.9986 ± 0.0003 | 0.9996 ± 0.0001 | 0.9682 ± 0.0026 |
| `port_only` | 96.03% ± 0.30 | 0.9603 ± 0.0030 | 0.9191 ± 0.0065 | 0.9475 ± 0.0044 | 0.9806 ± 0.0015 | 0.9941 ± 0.0008 |

Top features without port/protocol: `packet_length_mean` (0.182), `packet_length_std` (0.149), `total_fwd_packets` (0.126), `flow_duration` (0.106), `total_bwd_packets` (0.095)

## Dataset: deduplicated (52,406 flows; 0.0% exact duplicate rows)

| Feature set | Accuracy | Macro F1 | Benign F1 | DDoS F1 | PortScan F1 | BruteForce F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `all_features` | 99.90% ± 0.02 | 0.9990 ± 0.0002 | 0.9984 ± 0.0004 | 0.9991 ± 0.0005 | 0.9994 ± 0.0002 | 0.9991 ± 0.0006 |
| `no_port` | 99.51% ± 0.08 | 0.9940 ± 0.0009 | 0.9916 ± 0.0013 | 0.9986 ± 0.0005 | 0.9993 ± 0.0002 | 0.9865 ± 0.0019 |
| `no_port_no_protocol` | 99.51% ± 0.07 | 0.9939 ± 0.0009 | 0.9915 ± 0.0013 | 0.9986 ± 0.0005 | 0.9994 ± 0.0003 | 0.9863 ± 0.0019 |
| `port_only` | 95.46% ± 0.21 | 0.9584 ± 0.0020 | 0.9195 ± 0.0032 | 0.9472 ± 0.0016 | 0.9776 ± 0.0025 | 0.9891 ± 0.0014 |

Top features without port/protocol: `total_bwd_packets` (0.178), `packet_length_mean` (0.140), `total_fwd_packets` (0.132), `flow_duration` (0.127), `packet_length_std` (0.106)
