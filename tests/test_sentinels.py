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


# ---------------------------------------------------------------------------
# 8. Regression Tests for Fixed Bugs
# ---------------------------------------------------------------------------
def test_preprocessing_removes_models_built_on_old_scaler(tmp_path, monkeypatch):
    """A new scaler makes old models invalid, so invalidate_trained_models deletes them."""
    from data_preprocessing import invalidate_trained_models

    # Point every model path at a temporary folder so real models are never touched
    names = ("KMEANS_MODEL_PATH", "ISOLATION_FOREST_PATH", "RF_CLASSIFIER_PATH", "CLUSTER_PROFILES_PATH")
    for name in names:
        fake = tmp_path / getattr(config, name).name
        fake.write_text("old model")
        monkeypatch.setattr(config, name, fake)

    removed = invalidate_trained_models()
    assert len(removed) == 4
    assert not any(getattr(config, name).exists() for name in names)


def test_cp1252_web_attack_label_is_read(tmp_path):
    """The CICIDS2017 web-attack CSV contains byte 0x96 (not UTF-8); it must load and map to BruteForce."""
    from data_preprocessing import read_raw_dataset_file

    header = (
        " Destination Port, Flow Duration, Total Fwd Packets, Total Backward Packets,"
        " Packet Length Mean, Packet Length Std,Flow Bytes/s, Flow Packets/s, SYN Flag Count,"
        " ACK Flag Count, RST Flag Count, FIN Flag Count, PSH Flag Count, Flow IAT Mean, Label\n"
    )
    row = "80,5000,4,3,120.0,30.0,1000.0,10.0,1,3,0,1,1,800.0,Web Attack \u2013 Brute Force\n"  # en dash -> byte 0x96
    path = tmp_path / "Thursday-WebAttacks.csv"
    path.write_bytes((header + row).encode("cp1252"))

    cleaned = _normalize_dataframe(read_raw_dataset_file(path))
    assert list(cleaned[config.LABEL_COLUMN]) == ["BruteForce"]


def test_synthetic_file_does_not_count_as_real_data(tmp_path):
    """Experiment reports must not call synthetic results CICIDS2017 results."""
    from data_preprocessing import has_external_datasets

    (tmp_path / config.SYNTHETIC_DATASET_PATH.name).write_text("x")
    assert has_external_datasets(tmp_path) is False
    (tmp_path / "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv").write_text("x")
    assert has_external_datasets(tmp_path) is True


def test_zero_day_skips_attack_classes_missing_from_data(tmp_path):
    """With no BruteForce flows in the data, the zero-day test runs on the other attacks instead of crashing."""
    from data_preprocessing import generate_synthetic_dataset
    from experiment_zero_day import run_zero_day_experiment

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    df = generate_synthetic_dataset(output_path=tmp_path / "all.csv")
    df[df[config.LABEL_COLUMN] != "BruteForce"].to_csv(raw_dir / "no_bruteforce.csv", index=False)

    results = run_zero_day_experiment(
        raw_dir=raw_dir,
        n_folds=2,
        n_estimators=10,
        feature_sets=["all_features"],
        output_json=tmp_path / "z.json",
        output_md=tmp_path / "z.md",
    )
    assert set(results["feature_sets"]["all_features"]) == {"DDoS", "PortScan"}


def test_flow_handler_error_does_not_stop_capture():
    """If processing one flow fails, the sniffer reports it and keeps delivering later flows."""
    from feature_extractor import LivePacketSniffer

    delivered = []

    def handler(flow):
        if flow["n"] == 1:
            raise PermissionError("alerts.csv is locked")
        delivered.append(flow["n"])

    sniffer = LivePacketSniffer(on_flow=handler)
    sniffer._emit([{"n": 0}, {"n": 1}, {"n": 2}])
    assert delivered == [0, 2]
    assert sniffer.callback_errors == 1


def test_replay_csv_accepts_raw_cicids_headers_and_drops_bad_rows(tmp_path):
    """--csv with a raw CICIDS2017 export must map its columns instead of scoring all-zero flows."""
    from realtime_detector import load_replay_csv

    raw = pd.DataFrame(
        {
            " Destination Port": [80, 22],
            " Flow Duration": [12000, 2400000],
            " Total Fwd Packets": [10, 25],
            " Total Backward Packets": [8, 28],
            " Packet Length Mean": [400.0, 150.0],
            " Packet Length Std": [210.0, 110.0],
            "Flow Bytes/s": [50000.0, np.inf],
            " Flow Packets/s": [150.0, 22.0],
            " SYN Flag Count": [1, 1],
            " ACK Flag Count": [15, 45],
            " RST Flag Count": [0, 0],
            " FIN Flag Count": [2, 2],
            " PSH Flag Count": [6, 24],
            " Flow IAT Mean": [1200.0, 45000.0],
            " Label": ["BENIGN", "SSH-Patator"],
        }
    )
    path = tmp_path / "raw_cicids.csv"
    raw.to_csv(path, index=False)

    flows = load_replay_csv(path)
    assert len(flows) == 1  # the row with Infinity is dropped
    assert flows.loc[0, "destination_port"] == 80.0
    assert flows.loc[0, "total_fwd_packets"] == 10.0

    # Real captured traffic has no labels: an unlabelled raw export must replay too
    unlabelled = tmp_path / "unlabelled.csv"
    raw.drop(columns=[" Label"]).to_csv(unlabelled, index=False)
    flows_unlabelled = load_replay_csv(unlabelled)
    assert len(flows_unlabelled) == 1
    assert flows_unlabelled.loc[0, config.LABEL_COLUMN] == ""

    junk = tmp_path / "junk.csv"
    pd.DataFrame({"a": [1]}).to_csv(junk, index=False)
    with pytest.raises(ValueError):
        load_replay_csv(junk)


@pytest.mark.parametrize(
    "name, ok",
    [
        ("Friday.csv", True),
        ("data.parquet", True),
        ("../../logs/alerts.csv", True),   # folders are stripped -> saved as data/raw/alerts.csv
        ("..\\..\\evil.csv", True),        # Windows-style folders too
        ("notes.txt", False),
        ("..", False),
    ],
)
def test_upload_names_stay_inside_raw_dir(name, ok):
    """Uploaded files are always saved directly in data/raw/, whatever name the browser sends."""
    from data_preprocessing import safe_raw_upload_path

    if ok:
        dest = safe_raw_upload_path(name)
        assert dest.parent == config.RAW_DATA_DIR.resolve()
    else:
        with pytest.raises(ValueError):
            safe_raw_upload_path(name)


@pytest.mark.parametrize("dash", ["–", "�", "-"])
def test_web_attack_label_dash_variants(dash):
    """However the dash was stored (en dash, U+FFFD after a lossy conversion, hyphen), the label maps."""
    row = {
        " Destination Port": [80], " Flow Duration": [5000], " Total Fwd Packets": [4],
        " Total Backward Packets": [3], " Packet Length Mean": [120.0], " Packet Length Std": [30.0],
        "Flow Bytes/s": [1000.0], " Flow Packets/s": [10.0], " SYN Flag Count": [1],
        " ACK Flag Count": [3], " RST Flag Count": [0], " FIN Flag Count": [1],
        " PSH Flag Count": [1], " Flow IAT Mean": [800.0], " Label": [f"Web Attack {dash} Brute Force"],
    }
    cleaned = _normalize_dataframe(pd.DataFrame(row))
    assert list(cleaned[config.LABEL_COLUMN]) == ["BruteForce"]
