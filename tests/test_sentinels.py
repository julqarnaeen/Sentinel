"""
tests/test_sentinels.py — Automated Test Suite for Sentinels NIDS
=================================================================
Covers:
    1. CICIDS2017 schema normalization (leading-space headers, missing Protocol
       inference, Inf/NaN/negative cleaning, label mapping).
    2. Bidirectional sliding-window packet aggregation (`FlowAggregator`).
    3. Scapy packet parsing (`scapy_packet_to_record`) & offline `.pcap` replay
       (`extract_flows_from_pcap`).
    4. Trained hybrid engine (`SentinelDetector`) inference, zero-day fusion,
       and dry-run isolation (`log_alert=False`).
    5. CLI entry point (`main.py`).
    6. Port ablation + cross-validation experiment (on synthetic data, small settings).
    7. Leave-one-attack-out zero-day experiment (on synthetic data, small settings).

Run with:  python -m pytest tests/test_sentinels.py -v
Test 4 needs trained models and is skipped until `python main.py --preprocess`
and `python main.py --train` have been run.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Ensure Sentinel root is importable regardless of working directory
SENTINEL_ROOT = Path(__file__).resolve().parent.parent
if str(SENTINEL_ROOT) not in sys.path:
    sys.path.insert(0, str(SENTINEL_ROOT))

import config
from data_preprocessing import _normalize_dataframe
from feature_extractor import (
    FlowAggregator,
    PacketRecord,
    extract_flows_from_pcap,
    scapy_packet_to_record,
)
from main import main as cli_main
from realtime_detector import SentinelDetector


# ---------------------------------------------------------------------------
# 1. Data Preprocessing & CICIDS2017 Schema Normalization Tests
# ---------------------------------------------------------------------------
def test_cicids2017_column_and_label_normalization():
    """Verify messy CICIDS2017 headers, missing Protocol, Inf/NaN, and Patator labels."""
    # Six hand-made rows in the real CICIDS2017 format: leading spaces in the headers,
    # no Protocol column, one Infinity value (row 5) and raw attack labels.
    raw = pd.DataFrame(
        {
            " Destination Port": [80, 53, 22, 21, 80, 443],
            " Flow Duration": [12000, 500, 2400000, 1800000, -50, 1000],
            " Total Fwd Packets": [10, 2, 25, 22, 5, 100],
            " Total Backward Packets": [8, 2, 28, 24, 1, 0],
            " Packet Length Mean": [400.0, 68.0, 150.0, 130.0, 60.0, 90.0],
            " Packet Length Std": [210.0, 12.0, 110.0, 95.0, 5.0, 10.0],
            " Flow Bytes/s": [50000.0, 1200.0, 3200.0, 2900.0, np.inf, 900000.0],
            " Flow Packets/s": [150.0, 20.0, 22.0, 25.0, 50.0, 10000.0],
            " SYN Flag Count": [1, 0, 1, 1, 1, 80],
            " ACK Flag Count": [15, 0, 45, 40, 0, 0],
            " RST Flag Count": [0, 0, 0, 0, 1, 0],
            " FIN Flag Count": [2, 0, 2, 2, 0, 0],
            " PSH Flag Count": [6, 0, 24, 20, 0, 0],
            " Flow IAT Mean": [1200.0, 250.0, 45000.0, 39000.0, 10.0, 12.0],
            " Label": ["BENIGN", "BENIGN", "SSH-Patator", "FTP-Patator", "PortScan", "DDoS"],
        }
    )

    cleaned = _normalize_dataframe(raw)

    # Row with np.inf must be dropped -> 5 rows remain
    assert len(cleaned) == 5
    assert list(cleaned.columns) == config.FEATURE_COLUMNS + [config.LABEL_COLUMN]

    # Protocol inferred as UDP (17) for DNS port 53 with zero TCP flags, TCP (6) otherwise
    dns_row = cleaned[cleaned["destination_port"] == 53.0].iloc[0]
    http_row = cleaned[cleaned["destination_port"] == 80.0].iloc[0]
    assert dns_row["protocol"] == 17.0
    assert http_row["protocol"] == 6.0

    # Unified 4-class mapping verified
    labels = set(cleaned[config.LABEL_COLUMN])
    assert labels == {"Benign", "BruteForce", "DDoS"}


# ---------------------------------------------------------------------------
# 2. Bidirectional Packet-to-Flow Aggregation Tests
# ---------------------------------------------------------------------------
def test_flow_aggregator_bidirectional_window():
    """Verify forward + reverse packets aggregate into one flow and compute all 15 features."""
    agg = FlowAggregator(window_seconds=2.0)

    # A tiny TCP conversation: client 192.168.1.10 opens a connection to web server 10.0.0.80.
    # PacketRecord arguments: timestamp, src_ip, dst_ip, src_port, dst_port, protocol, length.
    # Forward SYN
    agg.add_packet(PacketRecord(1000.00, "192.168.1.10", "10.0.0.80", 51234, 80, 6, 60, syn=1))
    # Reverse SYN-ACK (matched via reverse key)
    agg.add_packet(PacketRecord(1000.05, "10.0.0.80", "192.168.1.10", 80, 51234, 6, 60, syn=1, ack=1))
    # Forward HTTP GET (PSH+ACK)
    agg.add_packet(PacketRecord(1000.10, "192.168.1.10", "10.0.0.80", 51234, 80, 6, 480, ack=1, psh=1))

    # The flow started at t=1000.0 with a 2 s window, so it is still open at t=1001.0
    assert agg.flush_expired(now=1001.0) == []

    # Window expires at t=1002.5
    flows = agg.flush_expired(now=1002.5)
    assert len(flows) == 1
    flow = flows[0]

    for col in config.FEATURE_COLUMNS:
        assert col in flow
        assert flow[col] >= 0.0

    assert flow["destination_port"] == 80.0
    assert flow["protocol"] == 6.0
    assert flow["total_fwd_packets"] == 2.0
    assert flow["total_bwd_packets"] == 1.0
    assert flow["syn_flag_count"] == 2.0
    assert flow["ack_flag_count"] == 2.0
    assert flow["psh_flag_count"] == 1.0
    assert pytest.approx(flow["flow_duration"], rel=1e-3) == 100_000.0  # 0.10s in microseconds
    assert pytest.approx(flow["packet_iat_mean"], rel=1e-3) == 50_000.0  # 0.05s mean IAT


# ---------------------------------------------------------------------------
# 3. Scapy Packet Conversion & PCAP Extraction Tests
# ---------------------------------------------------------------------------
def test_scapy_packet_parsing_and_pcap_replay(tmp_path: Path):
    """Craft real TCP/UDP IP packets with Scapy, write a .pcap, and extract flows."""
    # Skip (rather than fail) on machines where Scapy is not installed
    scapy_all = pytest.importorskip("scapy.all")
    IP = scapy_all.IP
    TCP = scapy_all.TCP
    UDP = scapy_all.UDP
    Raw = scapy_all.Raw
    wrpcap = scapy_all.wrpcap

    pkt_tcp = IP(src="192.168.1.50", dst="10.0.0.22") / TCP(sport=44110, dport=22, flags="SA") / Raw(b"SSH-2.0")
    pkt_tcp.time = 2000.0
    rec_tcp = scapy_packet_to_record(pkt_tcp)
    assert rec_tcp is not None
    assert rec_tcp.protocol == 6
    assert rec_tcp.dst_port == 22
    assert rec_tcp.syn == 1 and rec_tcp.ack == 1 and rec_tcp.rst == 0

    pkt_udp = IP(src="192.168.1.50", dst="10.0.0.53") / UDP(sport=55001, dport=53) / Raw(b"dns-query")
    pkt_udp.time = 2000.2
    rec_udp = scapy_packet_to_record(pkt_udp)
    assert rec_udp is not None
    assert rec_udp.protocol == 17
    assert rec_udp.dst_port == 53

    # Round trip: write both packets to a real .pcap file, then read it back into flows.
    # tmp_path is a temporary folder pytest creates (and deletes) for this test.
    pcap_file = tmp_path / "sample_test.pcap"
    wrpcap(str(pcap_file), [pkt_tcp, pkt_udp])

    extracted = extract_flows_from_pcap(pcap_file, window_seconds=2.0)
    assert len(extracted) == 2
    ports = {int(f["destination_port"]) for f in extracted}
    assert ports == {22, 53}


# ---------------------------------------------------------------------------
# 4. Trained Hybrid SentinelDetector Inference Tests
# ---------------------------------------------------------------------------
@pytest.mark.skipif(
    not (
        config.SCALER_PATH.exists()
        and config.KMEANS_MODEL_PATH.exists()
        and config.ISOLATION_FOREST_PATH.exists()
        and config.RF_CLASSIFIER_PATH.exists()
    ),
    reason="Trained model artifacts not found in models/",
)
def test_detector_real_inference_and_dry_run():
    """Run trained SentinelDetector on held-out simulation flows without polluting alerts.csv."""
    assert config.SIMULATION_DATA_PATH.exists()
    sim_df = pd.read_csv(config.SIMULATION_DATA_PATH)
    detector = SentinelDetector()

    alerts_before = (
        len(config.ALERTS_CSV_PATH.read_text(encoding="utf-8").splitlines())
        if config.ALERTS_CSV_PATH.exists()
        else 0
    )

    correct = 0
    sample_df = sim_df.head(40)
    for row in sample_df.to_dict(orient="records"):
        res = detector.analyze_flow(row, log_alert=False)
        assert res.predicted_class in config.TARGET_CLASSES
        assert 0.0 <= res.confidence <= 1.0
        assert res.severity in {"NORMAL", "MEDIUM", "HIGH", "CRITICAL"}
        if res.predicted_class == row[config.LABEL_COLUMN]:
            correct += 1

    # On held-out test flows, accuracy should comfortably exceed 90%
    assert (correct / len(sample_df)) >= 0.90

    # Verify dry-run (log_alert=False) did not append to alerts.csv
    alerts_after = (
        len(config.ALERTS_CSV_PATH.read_text(encoding="utf-8").splitlines())
        if config.ALERTS_CSV_PATH.exists()
        else 0
    )
    assert alerts_after == alerts_before


# ---------------------------------------------------------------------------
# 5. CLI Entry Point Test
# ---------------------------------------------------------------------------
def test_cli_no_args_exits_cleanly():
    """Running main.py without flags displays quick-start banner and exits 0."""
    assert cli_main([]) == 0


# ---------------------------------------------------------------------------
# 6. Port Ablation & Cross-Validation Experiment
# ---------------------------------------------------------------------------
def test_ablation_cv_runs_on_synthetic_data(tmp_path):
    """The ablation experiment runs every feature set under k-fold CV and writes its reports."""
    from experiment_ablation_cv import FEATURE_SETS, run_ablation_cv

    out_json = tmp_path / "ablation.json"
    out_md = tmp_path / "ablation.md"
    results = run_ablation_cv(
        force_synthetic=True,
        n_folds=2,
        n_estimators=10,
        output_json=out_json,
        output_md=out_md,
    )

    assert out_json.exists() and out_md.exists()
    assert set(results["variants"]) == {"original", "deduplicated"}
    for info in results["variants"].values():
        assert set(info["feature_sets"]) == set(FEATURE_SETS)
        for name, fs in info["feature_sets"].items():
            assert len(fs["folds"]) == 2
            assert 0.0 <= fs["macro_f1"]["mean"] <= 1.0
            # Removed features must not appear in the trained model
            if name.startswith("no_port"):
                assert "destination_port" not in fs["feature_importance"]
            if name == "no_port_no_protocol":
                assert "protocol" not in fs["feature_importance"]


# ---------------------------------------------------------------------------
# 7. Leave-One-Attack-Out Zero-Day Experiment
# ---------------------------------------------------------------------------
def test_zero_day_experiment_runs_on_synthetic_data(tmp_path):
    """Each attack is held out in turn; detection shares are consistent and reports are written."""
    from experiment_zero_day import ATTACK_CLASSES, run_zero_day_experiment

    results = run_zero_day_experiment(
        force_synthetic=True,
        n_folds=2,
        n_estimators=10,
        feature_sets=["all_features"],
        output_json=tmp_path / "zero_day.json",
        output_md=tmp_path / "zero_day.md",
    )

    assert (tmp_path / "zero_day.json").exists() and (tmp_path / "zero_day.md").exists()
    fs_result = results["feature_sets"]["all_features"]
    assert set(fs_result) == set(ATTACK_CLASSES)
    for attack, r in fs_result.items():
        # Every unseen-attack flow is caught by RF, caught by the IF rule, or missed
        total = r["rf_detect"]["mean"] + r["iso_detect"]["mean"] + r["missed"]["mean"]
        assert total == pytest.approx(1.0, abs=1e-9)
        # A model trained without the attack can never predict that class
        assert attack not in r["rf_predicted_as"]
        assert 0.0 <= r["benign_false_alarm"]["mean"] <= 1.0
