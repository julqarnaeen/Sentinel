"""
tests/test_sentinels.py — Automatic checks that Sentinels still works
=====================================================================
What this file does:
    Each test feeds the program a small, known input and checks the answer.
    If someone breaks something later, a test fails and shows where.

What is checked:
    1. Cleaning the CICIDS2017 data (column names with extra spaces, guessing
       the missing protocol, removing broken values, turning labels into our 4 classes).
    2. Grouping packets into flows, in both directions (`FlowAggregator`).
    3. Reading packets with Scapy (`scapy_packet_to_record`) and turning a saved
       `.pcap` file into flows (`extract_flows_from_pcap`).
    4. The trained detector (`SentinelDetector`): its answers, the new-attack rule,
       and that a test run (`log_alert=False`) writes nothing to the alert files.
    5. Running `main.py` from the command line.
    6. The "remove the port + test many times" experiment (on small made-up data).
    7. The "hide one attack type" experiment (on small made-up data).
    8. Checks for bugs we fixed, so they never come back.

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

# Let Python find the project files, whichever folder the tests are started from
SENTINEL_ROOT = Path(__file__).resolve().parent.parent
if str(SENTINEL_ROOT) not in sys.path:
    sys.path.insert(0, str(SENTINEL_ROOT))

from sentinels import config
from sentinels.data_preprocessing import _normalize_dataframe
from sentinels.feature_extractor import (
    FlowAggregator,
    PacketRecord,
    extract_flows_from_pcap,
    scapy_packet_to_record,
)
from main import main as cli_main
from sentinels.realtime_detector import SentinelDetector


# ---------------------------------------------------------------------------
# 1. Cleaning the data
# ---------------------------------------------------------------------------
def test_cicids2017_column_and_label_normalization():
    """Messy column names, a missing protocol, broken values and raw labels are all handled."""
    # Six hand-made rows in the real CICIDS2017 layout: spaces before column names,
    # no Protocol column, one "Infinity" value (row 5) and the original attack labels.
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

    # The row with Infinity must be thrown away -> 5 rows remain
    assert len(cleaned) == 5
    assert list(cleaned.columns) == config.FEATURE_COLUMNS + [config.LABEL_COLUMN]

    # Port 53 (DNS) with no TCP flags is guessed as UDP (17); the others as TCP (6)
    dns_row = cleaned[cleaned["destination_port"] == 53.0].iloc[0]
    http_row = cleaned[cleaned["destination_port"] == 80.0].iloc[0]
    assert dns_row["protocol"] == 17.0
    assert http_row["protocol"] == 6.0

    # The original labels became our 4 classes
    labels = set(cleaned[config.LABEL_COLUMN])
    assert labels == {"Benign", "BruteForce", "DDoS"}


# ---------------------------------------------------------------------------
# 2. Grouping packets into flows
# ---------------------------------------------------------------------------
def test_flow_aggregator_bidirectional_window():
    """Packets going both ways in one conversation become one flow with all 15 features."""
    agg = FlowAggregator(window_seconds=2.0)

    # A tiny TCP conversation: client 192.168.1.10 opens a connection to web server 10.0.0.80.
    # PacketRecord arguments: timestamp, src_ip, dst_ip, src_port, dst_port, protocol, length.
    # Client -> server: "can we talk?" (SYN)
    agg.add_packet(PacketRecord(1000.00, "192.168.1.10", "10.0.0.80", 51234, 80, 6, 60, syn=1))
    # Server -> client: "yes" (SYN-ACK); it must join the same flow even though it goes the other way
    agg.add_packet(PacketRecord(1000.05, "10.0.0.80", "192.168.1.10", 80, 51234, 6, 60, syn=1, ack=1))
    # Client -> server: asks for a web page (HTTP GET)
    agg.add_packet(PacketRecord(1000.10, "192.168.1.10", "10.0.0.80", 51234, 80, 6, 480, ack=1, psh=1))

    # The flow started at t=1000.0 and lasts at most 2 s, so at t=1001.0 it is still open
    assert agg.flush_expired(now=1001.0) == []

    # At t=1002.5 the 2 s are over, so the flow is finished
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
    assert pytest.approx(flow["flow_duration"], rel=1e-3) == 100_000.0  # 0.10 s, written in microseconds
    assert pytest.approx(flow["packet_iat_mean"], rel=1e-3) == 50_000.0  # on average 0.05 s between packets


# ---------------------------------------------------------------------------
# 3. Reading packets and .pcap files
# ---------------------------------------------------------------------------
def test_scapy_packet_parsing_and_pcap_replay(tmp_path: Path):
    """Build real TCP and UDP packets with Scapy, save them to a .pcap file, and read the flows back."""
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
# 4. The trained detector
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
def test_detector_real_inference_and_dry_run(tmp_path, monkeypatch):
    """The trained detector gets unseen test flows right, and a test run does not touch alerts.csv."""
    # Use a temporary alert file, so the test never writes into the real logs/ folder
    monkeypatch.setattr(config, "ALERTS_CSV_PATH", tmp_path / "alerts.csv")
    monkeypatch.setattr(config, "ALERTS_LOG_PATH", tmp_path / "alerts.log")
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

    # On flows it never saw in training, well over 90% should be right
    assert (correct / len(sample_df)) >= 0.90

    # A test run (log_alert=False) must not have added anything to alerts.csv
    alerts_after = (
        len(config.ALERTS_CSV_PATH.read_text(encoding="utf-8").splitlines())
        if config.ALERTS_CSV_PATH.exists()
        else 0
    )
    assert alerts_after == alerts_before


# ---------------------------------------------------------------------------
# 5. Running main.py
# ---------------------------------------------------------------------------
def test_cli_no_args_exits_cleanly():
    """Running main.py with no options shows the help banner and finishes without an error."""
    assert cli_main([]) == 0


# ---------------------------------------------------------------------------
# 6. The "remove the port + test many times" experiment
# ---------------------------------------------------------------------------
def test_ablation_cv_runs_on_synthetic_data(tmp_path, monkeypatch):
    """The experiment runs for every feature list and writes its result files."""
    # Save the made-up dataset in a temporary folder, not in the project's data/raw/
    monkeypatch.setattr(config, "SYNTHETIC_DATASET_PATH", tmp_path / "synthetic_network_flows.csv")
    from sentinels.ablation_cv import FEATURE_SETS, run_ablation_cv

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
            # Features we removed must really be gone from the trained model
            if name.startswith("no_port"):
                assert "destination_port" not in fs["feature_importance"]
            if name == "no_port_no_protocol":
                assert "protocol" not in fs["feature_importance"]


# ---------------------------------------------------------------------------
# 7. The "hide one attack type" experiment
# ---------------------------------------------------------------------------
def test_zero_day_experiment_runs_on_synthetic_data(tmp_path, monkeypatch):
    """Each attack type is hidden in turn; the numbers add up and the result files are written."""
    # Save the made-up dataset in a temporary folder, not in the project's data/raw/
    monkeypatch.setattr(config, "SYNTHETIC_DATASET_PATH", tmp_path / "synthetic_network_flows.csv")
    from sentinels.zero_day import ATTACK_CLASSES, run_zero_day_experiment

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
        # Each hidden-attack flow is caught by the Random Forest, caught by the Isolation Forest rule, or missed (adds up to 100%)
        total = r["rf_detect"]["mean"] + r["iso_detect"]["mean"] + r["missed"]["mean"]
        assert total == pytest.approx(1.0, abs=1e-9)
        # A model that never saw the attack can never name it
        assert attack not in r["rf_predicted_as"]
        assert 0.0 <= r["benign_false_alarm"]["mean"] <= 1.0


# ---------------------------------------------------------------------------
# 8. Checks for bugs we fixed (so they never come back)
# ---------------------------------------------------------------------------
def test_preprocessing_removes_models_built_on_old_scaler(tmp_path, monkeypatch):
    """After step 1 makes a new scaler, the old models no longer fit it, so they are deleted."""
    from sentinels.data_preprocessing import invalidate_trained_models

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
    """The web-attack file has an odd dash character (byte 0x96); it must still load and count as BruteForce."""
    from sentinels.data_preprocessing import read_raw_dataset_file

    header = (
        " Destination Port, Flow Duration, Total Fwd Packets, Total Backward Packets,"
        " Packet Length Mean, Packet Length Std,Flow Bytes/s, Flow Packets/s, SYN Flag Count,"
        " ACK Flag Count, RST Flag Count, FIN Flag Count, PSH Flag Count, Flow IAT Mean, Label\n"
    )
    row = "80,5000,4,3,120.0,30.0,1000.0,10.0,1,3,0,1,1,800.0,Web Attack \u2013 Brute Force\n"  # this dash is saved as byte 0x96
    path = tmp_path / "Thursday-WebAttacks.csv"
    path.write_bytes((header + row).encode("cp1252"))

    cleaned = _normalize_dataframe(read_raw_dataset_file(path))
    assert list(cleaned[config.LABEL_COLUMN]) == ["BruteForce"]


def test_synthetic_file_does_not_count_as_real_data(tmp_path):
    """Reports from made-up test data must not claim to be real CICIDS2017 results."""
    from sentinels.data_preprocessing import has_external_datasets

    (tmp_path / config.SYNTHETIC_DATASET_PATH.name).write_text("x")
    assert has_external_datasets(tmp_path) is False
    (tmp_path / "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv").write_text("x")
    assert has_external_datasets(tmp_path) is True


def test_zero_day_skips_attack_classes_missing_from_data(tmp_path):
    """If the data has no BruteForce flows, the "hide one attack" test uses the other attacks instead of crashing."""
    from sentinels.data_preprocessing import generate_synthetic_dataset
    from sentinels.zero_day import run_zero_day_experiment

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
    """If checking one flow fails, the live listener reports it and keeps going with the next flows."""
    from sentinels.feature_extractor import LivePacketSniffer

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
    """An original CICIDS2017 file given with --csv must have its columns matched (not read as all zeros)."""
    from sentinels.realtime_detector import load_replay_csv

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

    # Real captured traffic has no answers, so a file without labels must replay too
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
        ("../../logs/alerts.csv", True),   # folder part removed -> saved as data/raw/alerts.csv
        ("..\\..\\evil.csv", True),        # the same for Windows-style folder names
        ("notes.txt", False),
        ("..", False),
    ],
)
def test_upload_names_stay_inside_raw_dir(name, ok):
    """Uploaded files always land in data/raw/, whatever file name the browser sends."""
    from sentinels.data_preprocessing import safe_raw_upload_path

    if ok:
        dest = safe_raw_upload_path(name)
        assert dest.parent == config.RAW_DATA_DIR.resolve()
    else:
        with pytest.raises(ValueError):
            safe_raw_upload_path(name)


@pytest.mark.parametrize("dash", ["–", "�", "-"])
def test_web_attack_label_dash_variants(dash):
    """However the dash in the label was saved (long dash, broken character, normal hyphen), the label still maps."""
    row = {
        " Destination Port": [80], " Flow Duration": [5000], " Total Fwd Packets": [4],
        " Total Backward Packets": [3], " Packet Length Mean": [120.0], " Packet Length Std": [30.0],
        "Flow Bytes/s": [1000.0], " Flow Packets/s": [10.0], " SYN Flag Count": [1],
        " ACK Flag Count": [3], " RST Flag Count": [0], " FIN Flag Count": [1],
        " PSH Flag Count": [1], " Flow IAT Mean": [800.0], " Label": [f"Web Attack {dash} Brute Force"],
    }
    cleaned = _normalize_dataframe(pd.DataFrame(row))
    assert list(cleaned[config.LABEL_COLUMN]) == ["BruteForce"]


@pytest.mark.skipif(
    not (config.SCALER_PATH.exists() and config.RF_CLASSIFIER_PATH.exists()),
    reason="Trained model artifacts not found in models/",
)
def test_dashboard_page_loads_without_errors(tmp_path, monkeypatch):
    """The web dashboard opens with no error on the page (Streamlit's own test tool)."""
    monkeypatch.setattr(config, "ALERTS_CSV_PATH", tmp_path / "alerts.csv")
    monkeypatch.setattr(config, "ALERTS_LOG_PATH", tmp_path / "alerts.log")
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(SENTINEL_ROOT / "dashboard.py"), default_timeout=120).run()
    assert not app.exception
    assert any("Live Threat Monitor" in t.label for t in app.tabs)


def test_pcap_late_packet_starts_a_new_flow(tmp_path):
    """Two packets 50 s apart are two flows, not one 50-second flow (window is 3 s)."""
    scapy = pytest.importorskip("scapy.all")
    a = scapy.IP(src="10.0.0.1", dst="10.0.0.2") / scapy.UDP(sport=5000, dport=53) / b"x"
    b = a.copy()
    a.time, b.time = 100.0, 150.0
    pcap = tmp_path / "late.pcap"
    scapy.wrpcap(str(pcap), [a, b])

    flows = extract_flows_from_pcap(pcap, window_seconds=3.0)
    assert len(flows) == 2
    assert all(f["total_fwd_packets"] == 1 for f in flows)


def test_ipv6_packets_are_read():
    """IPv6 packets become records too (before, they were silently dropped)."""
    scapy = pytest.importorskip("scapy.all")
    pkt = scapy.IPv6(src="::1", dst="::1") / scapy.TCP(sport=40000, dport=80, flags="S")
    record = scapy_packet_to_record(pkt)
    assert record is not None and record.dst_port == 80 and record.protocol == 6


def test_mixed_header_spellings_and_uppercase_extension(tmp_path):
    """A CSV with spaced column names (and a .CSV ending) next to a clean file keeps all its rows."""
    from sentinels.data_preprocessing import _discover_raw_datasets, load_clean_raw_files

    base = {"Destination Port": [80, 80], "Flow Duration": [5000, 6000], "Total Fwd Packets": [4, 5],
            "Total Backward Packets": [3, 3], "Packet Length Mean": [120.0, 130.0],
            "Packet Length Std": [30.0, 31.0], "Flow Bytes/s": [1000.0, 900.0],
            "Flow Packets/s": [10.0, 9.0], "Flow IAT Mean": [1, 2], "SYN Flag Count": [1, 1],
            "ACK Flag Count": [3, 3], "RST Flag Count": [0, 0], "FIN Flag Count": [1, 1],
            "PSH Flag Count": [1, 1]}
    clean = pd.DataFrame({**base, "Label": ["BENIGN", "BENIGN"]})
    spaced = pd.DataFrame({**base, "Label": ["DDoS", "DDoS"]}).rename(columns=lambda c: " " + c)
    clean.to_csv(tmp_path / "a.csv", index=False)
    spaced.to_csv(tmp_path / "b.CSV", index=False)

    files = _discover_raw_datasets(tmp_path)
    assert [p.name for p in files] == ["a.csv", "b.CSV"]
    df = load_clean_raw_files(files)
    assert sorted(df[config.LABEL_COLUMN].tolist()) == ["Benign", "Benign", "DDoS", "DDoS"]


@pytest.mark.parametrize("bad", [["--detect-sim", "--limit", "0"], ["--detect-live", "--duration", "0"],
                                 ["--ablation", "--folds", "1"], ["--detect-sim", "--csv", "a.csv", "--pcap", "b.pcap"],
                                 ["--detect-sim", "--delay", "inf"], ["--detect-live", "--duration", "nan"],
                                 ["--detect-live", "--window", "nan"]])
def test_impossible_option_values_are_refused(bad):
    """Values that would make the program run forever or fail later are refused at the start."""
    with pytest.raises(SystemExit) as exc:
        cli_main(bad)
    assert exc.value.code == 2


def test_empty_label_and_empty_alert_file(tmp_path, monkeypatch):
    """A blank label is logged as empty text (not "nan"), and an empty alerts.csv gets its header."""
    import math
    from sentinels.realtime_detector import ALERT_CSV_HEADERS, _text

    assert _text(math.nan) == "" and _text(None) == "" and _text("DDoS") == "DDoS"

    empty = tmp_path / "alerts.csv"
    empty.write_text("")
    monkeypatch.setattr(config, "ALERTS_CSV_PATH", empty)
    SentinelDetector._ensure_alert_log_headers()
    assert empty.read_text().splitlines()[0] == ",".join(ALERT_CSV_HEADERS)


def _cicids_rows(labels):
    """A tiny table in the original CICIDS2017 format, one row per label."""
    n = len(labels)
    return pd.DataFrame({
        " Destination Port": [80] * n, " Flow Duration": [5000] * n, " Total Fwd Packets": [4] * n,
        " Total Backward Packets": [3] * n, " Packet Length Mean": [120.0] * n,
        " Packet Length Std": [30.0] * n, "Flow Bytes/s": [1000.0] * n, " Flow Packets/s": [10.0] * n,
        " Flow IAT Mean": [1.0] * n, " SYN Flag Count": [1] * n, " ACK Flag Count": [3] * n,
        " RST Flag Count": [0] * n, " FIN Flag Count": [1] * n, " PSH Flag Count": [1] * n,
        " Label": labels,
    })


def test_replay_keeps_attacks_the_models_never_saw(tmp_path):
    """Replaying a labelled file keeps flows like "Bot" (unknown attacks) instead of dropping them."""
    from sentinels.realtime_detector import load_replay_csv

    path = tmp_path / "mixed.csv"
    _cicids_rows(["BENIGN", "Bot", "Heartbleed", "SSH-Patator"]).to_csv(path, index=False)
    flows = load_replay_csv(path)
    assert flows[config.LABEL_COLUMN].tolist() == ["Benign", "Bot", "Heartbleed", "BruteForce"]


def test_empty_file_is_skipped_and_two_label_columns_work(tmp_path):
    """An empty file in the folder is skipped, and a file with two label columns still loads."""
    from sentinels.data_preprocessing import _discover_raw_datasets, load_clean_raw_files

    _cicids_rows(["BENIGN", "DDoS"]).to_csv(tmp_path / "a.csv", index=False)
    (tmp_path / "b.csv").write_text("")
    two_labels = _cicids_rows(["DDoS", "DDoS"]).rename(columns={" Label": "attack_cat"})
    two_labels["label"] = [1, 1]
    two_labels.to_csv(tmp_path / "c.csv", index=False)

    df = load_clean_raw_files(_discover_raw_datasets(tmp_path))
    assert sorted(df[config.LABEL_COLUMN].tolist()) == ["Benign", "DDoS", "DDoS", "DDoS"]


def test_tiny_dataset_gives_a_clear_message(tmp_path, monkeypatch):
    """Too few flows to split gives a clear RuntimeError, not a confusing scikit-learn error."""
    from sentinels import data_preprocessing

    for name in ("SCALER_PATH", "TRAIN_DATA_PATH", "TEST_DATA_PATH", "SIMULATION_DATA_PATH",
                 "KMEANS_MODEL_PATH", "ISOLATION_FOREST_PATH", "RF_CLASSIFIER_PATH", "CLUSTER_PROFILES_PATH"):
        monkeypatch.setattr(config, name, tmp_path / Path(getattr(config, name)).name)
    raw = tmp_path / "raw"
    raw.mkdir()
    _cicids_rows(["BENIGN", "BENIGN", "PortScan", "PortScan"]).to_csv(raw / "tiny.csv", index=False)
    with pytest.raises(RuntimeError, match="Too few flows"):
        data_preprocessing.run_preprocessing(raw_dir=raw)


def test_fragments_icmpv6_and_out_of_order_packets(tmp_path):
    """Later IP fragments are skipped, IPv6 ping counts as ICMP, and an early late-arriving packet
    still counts towards the flow length."""
    scapy = pytest.importorskip("scapy.all")
    from scapy.layers.inet6 import ICMPv6EchoRequest, IPv6

    pieces = scapy.fragment(scapy.IP(src="1.1.1.1", dst="2.2.2.2") / scapy.UDP(dport=9999) / (b"z" * 3000),
                            fragsize=1000)
    assert scapy_packet_to_record(pieces[0]) is not None
    assert all(scapy_packet_to_record(p) is None for p in pieces[1:])

    assert scapy_packet_to_record(IPv6() / ICMPv6EchoRequest()).protocol == config.PROTOCOL_MAP["ICMP"]

    packets = []
    for t in (10.0, 9.0, 10.5):
        pkt = scapy.IP(src="1.1.1.1", dst="2.2.2.2") / scapy.UDP(sport=1234, dport=53) / b"x"
        pkt.time = t
        packets.append(pkt)
    pcap = tmp_path / "order.pcap"
    scapy.wrpcap(str(pcap), packets)
    flows = extract_flows_from_pcap(pcap)
    assert len(flows) == 1 and flows[0]["flow_duration"] == pytest.approx(1.5e6)


def test_replay_refuses_header_only_file_and_impossible_ports(tmp_path):
    """A CSV with only column names gives a clear error, and impossible port/protocol rows are skipped."""
    from sentinels.realtime_detector import load_replay_csv

    rows = pd.DataFrame([{col: 1.0 for col in config.FEATURE_COLUMNS} for _ in range(3)])
    rows["destination_port"] = [80, 70000, 443]
    rows["protocol"] = [6, 6, 6.7]
    path = tmp_path / "ports.csv"
    rows.to_csv(path, index=False)
    flows = load_replay_csv(path)
    assert flows["destination_port"].tolist() == [80]

    header_only = tmp_path / "header.csv"
    rows.head(0).to_csv(header_only, index=False)
    with pytest.raises(ValueError, match="no usable flows"):
        load_replay_csv(header_only)
