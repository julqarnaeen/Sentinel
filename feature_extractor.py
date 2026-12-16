"""
feature_extractor.py — Stage 3A: Live Packet-to-Flow Feature Extractor
======================================================================
Role in Architecture:
    Bridges raw packet capture (Scapy live sniffing or offline `.pcap` files)
    and the ML models, which expect tabular *flow-level* statistics rather than
    individual packets.

How Sliding-Window Flow Aggregation Works:
    - Each captured IP packet is parsed into a lightweight `PacketRecord`.
    - Packets sharing `(src_ip, dst_ip, dst_port, protocol)` are grouped into a
      `_FlowBucket`. Reverse reply packets `(dst_ip, src_ip, src_port, protocol)`
      match the same bucket so both `total_fwd_packets` and `total_bwd_packets`
      are tracked accurately.
    - Once a flow's sliding window (`FLOW_WINDOW_SECONDS`, default 3s) elapses,
      the bucket is flushed and summarized into the exact 15 canonical features
      (durations & inter-arrival times in microseconds to match CICIDS2017).
    - Scapy is imported lazily so offline training and CSV simulation work even
      on machines without Npcap/libpcap installed.

Known differences from the CICIDS2017 training features (why live and .pcap
detection is weaker than replaying dataset flows):
    - Flows are cut after a few seconds; CICIDS2017 flows can last up to 120 s.
    - `packet_length_*` use the whole packet size (headers included); CICIDS2017
      measures payload bytes only, so an empty TCP packet is ~54 here but 0 there.
    - TCP flags are *counted* per flow here, while the CICIDS2017 flag columns are
      almost always 0 or 1.
"""

from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

import config

# A flow is identified by who talks to which service. The source port is left out, so
# repeated connections from one client to the same service within a window are merged.
FlowKey = Tuple[str, str, int, int]  # (src_ip, dst_ip, dst_port, protocol)


@dataclass
class PacketRecord:
    """Lightweight transport-neutral representation of a captured network packet.

    Only the fields the features need are kept. Each TCP flag field is 1 if that
    flag is set in this packet, else 0 (always 0 for UDP/ICMP).
    """

    timestamp: float
    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    protocol: int
    length: int
    syn: int = 0
    ack: int = 0
    rst: int = 0
    fin: int = 0
    psh: int = 0


@dataclass
class _FlowBucket:
    """Mutable accumulator for packets belonging to a single bidirectional flow window."""

    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    protocol: int
    start_time: float
    last_time: float
    fwd_packets: int = 0
    bwd_packets: int = 0
    lengths: List[int] = field(default_factory=list)
    timestamps: List[float] = field(default_factory=list)
    syn_count: int = 0
    ack_count: int = 0
    rst_count: int = 0
    fin_count: int = 0
    psh_count: int = 0

    def add_packet(self, pkt: PacketRecord, is_forward: bool) -> None:
        """Add one packet to this flow; `is_forward` is True when it goes client -> server."""
        if is_forward:
            self.fwd_packets += 1
        else:
            self.bwd_packets += 1

        self.lengths.append(pkt.length)
        self.timestamps.append(pkt.timestamp)
        self.last_time = max(self.last_time, pkt.timestamp)  # packets can arrive slightly out of order
        self.syn_count += pkt.syn
        self.ack_count += pkt.ack
        self.rst_count += pkt.rst
        self.fin_count += pkt.fin
        self.psh_count += pkt.psh

    def to_feature_dict(self) -> Dict[str, Any]:
        """Compute the 15 canonical Sentinels ML features plus flow metadata."""
        total_pkts = max(self.fwd_packets + self.bwd_packets, 1)
        # A one-packet flow has zero duration; a 10 µs floor avoids dividing by zero
        # in the per-second rates below.
        duration_sec = max(self.last_time - self.start_time, 1e-5)
        duration_us = duration_sec * 1e6  # CICIDS2017 stores durations in microseconds

        lengths_arr = np.asarray(self.lengths, dtype=float)
        pkt_len_mean = float(lengths_arr.mean()) if lengths_arr.size else 0.0
        pkt_len_std = float(lengths_arr.std()) if lengths_arr.size > 1 else 0.0
        total_bytes = float(lengths_arr.sum())

        flow_bytes_per_s = total_bytes / duration_sec
        flow_packets_per_s = total_pkts / duration_sec

        # Inter-arrival time (IAT): gaps between consecutive packets. With a single
        # packet there is no gap, so the whole duration is used instead.
        if len(self.timestamps) >= 2:
            sorted_ts = np.sort(np.asarray(self.timestamps, dtype=float))
            iats_us = np.diff(sorted_ts) * 1e6
            packet_iat_mean = float(iats_us.mean())
        else:
            packet_iat_mean = duration_us

        # The first four keys are metadata for display/logging; the other 15 are the
        # model features, as floats, named exactly like config.FEATURE_COLUMNS.
        return {
            "timestamp": datetime.fromtimestamp(self.last_time, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "src_ip": self.src_ip,
            "dst_ip": self.dst_ip,
            "src_port": self.src_port,
            "destination_port": float(self.dst_port),
            "protocol": float(self.protocol),
            "flow_duration": float(duration_us),
            "total_fwd_packets": float(self.fwd_packets),
            "total_bwd_packets": float(self.bwd_packets),
            "packet_length_mean": pkt_len_mean,
            "packet_length_std": pkt_len_std,
            "flow_bytes_per_s": float(flow_bytes_per_s),
            "flow_packets_per_s": float(flow_packets_per_s),
            "syn_flag_count": float(self.syn_count),
            "ack_flag_count": float(self.ack_count),
            "rst_flag_count": float(self.rst_count),
            "fin_flag_count": float(self.fin_count),
            "psh_flag_count": float(self.psh_count),
            "packet_iat_mean": float(packet_iat_mean),
        }


class FlowAggregator:
    """Thread-safe sliding-window packet-to-flow aggregator.

    "Thread-safe" because during live capture one thread adds packets while another
    periodically flushes finished flows; a lock stops them changing the flow table
    at the same time.
    """

    def __init__(self, window_seconds: float = config.FLOW_WINDOW_SECONDS) -> None:
        """Create an empty flow table; flows are flushed `window_seconds` after their first packet."""
        self.window_seconds = float(window_seconds)
        self._flows: Dict[FlowKey, _FlowBucket] = {}
        self._lock = threading.Lock()

    def add_packet(self, pkt: PacketRecord) -> None:
        """Ingest a packet into its matching forward or reverse flow bucket."""
        # The same packet viewed both ways: as client -> server (forward), or as a reply
        # from a server whose flow was opened by the other side (reverse).
        fwd_key: FlowKey = (pkt.src_ip, pkt.dst_ip, pkt.dst_port, pkt.protocol)
        rev_key: FlowKey = (pkt.dst_ip, pkt.src_ip, pkt.src_port, pkt.protocol)

        with self._lock:
            if fwd_key in self._flows:
                self._flows[fwd_key].add_packet(pkt, is_forward=True)
            elif rev_key in self._flows:
                self._flows[rev_key].add_packet(pkt, is_forward=False)
            else:
                # First packet of a new flow: its sender is treated as the client
                bucket = _FlowBucket(
                    src_ip=pkt.src_ip,
                    dst_ip=pkt.dst_ip,
                    src_port=pkt.src_port,
                    dst_port=pkt.dst_port,
                    protocol=pkt.protocol,
                    start_time=pkt.timestamp,
                    last_time=pkt.timestamp,
                )
                bucket.add_packet(pkt, is_forward=True)
                self._flows[fwd_key] = bucket

    def flush_expired(self, now: Optional[float] = None) -> List[Dict[str, Any]]:
        """Flush and return all flows whose sliding window has elapsed.

        `now` is the current time: the wall clock for live capture, or the timestamp
        of the latest packet when replaying a .pcap (so old captures replay correctly).
        """
        current_ts = time.time() if now is None else now
        completed: List[Dict[str, Any]] = []

        with self._lock:
            expired_keys = [
                key
                for key, bucket in self._flows.items()
                if (current_ts - bucket.start_time) >= self.window_seconds
            ]
            for key in expired_keys:
                bucket = self._flows.pop(key)
                completed.append(bucket.to_feature_dict())

        return completed

    def flush_all(self) -> List[Dict[str, Any]]:
        """Flush and return every currently active flow (used on shutdown or end of PCAP)."""
        with self._lock:
            completed = [bucket.to_feature_dict() for bucket in self._flows.values()]
            self._flows.clear()
        return completed


def _import_scapy():
    """Lazy-import Scapy so offline training & CSV simulation work even without Npcap/Scapy."""
    try:
        from scapy.all import ICMP, IP, TCP, UDP, rdpcap, sniff  # type: ignore

        return IP, TCP, UDP, ICMP, sniff, rdpcap
    except ImportError as exc:
        raise RuntimeError(
            "Scapy is required for live packet sniffing or PCAP replay. "
            "Install it with `pip install scapy` (and install Npcap on Windows or libpcap on Linux)."
        ) from exc


def scapy_packet_to_record(packet: Any) -> Optional[PacketRecord]:
    """Extract a PacketRecord from a raw Scapy packet; returns None for non-IP frames."""
    IP, TCP, UDP, ICMP, _, _ = _import_scapy()
    if not packet.haslayer(IP):
        return None

    ip_layer = packet[IP]
    src_ip = str(ip_layer.src)
    dst_ip = str(ip_layer.dst)
    pkt_len = int(len(packet))  # whole frame incl. headers (CICIDS2017 uses payload bytes)
    ts = float(getattr(packet, "time", time.time()))  # capture time (seconds since 1970)

    src_port = 0
    dst_port = 0
    protocol = config.PROTOCOL_MAP["OTHER"]
    syn = ack = rst = fin = psh = 0

    if packet.haslayer(TCP):
        tcp = packet[TCP]
        protocol = config.PROTOCOL_MAP["TCP"]
        src_port = int(tcp.sport)
        dst_port = int(tcp.dport)
        # Decode standard RFC 793 TCP control flag bitmask (each flag is one bit):
        # FIN=0x01, SYN=0x02, RST=0x04, PSH=0x08, ACK=0x10
        flags = int(tcp.flags)
        fin = 1 if (flags & 0x01) else 0
        syn = 1 if (flags & 0x02) else 0
        rst = 1 if (flags & 0x04) else 0
        psh = 1 if (flags & 0x08) else 0
        ack = 1 if (flags & 0x10) else 0
    elif packet.haslayer(UDP):
        udp = packet[UDP]
        protocol = config.PROTOCOL_MAP["UDP"]
        src_port = int(udp.sport)
        dst_port = int(udp.dport)
    elif packet.haslayer(ICMP):
        protocol = config.PROTOCOL_MAP["ICMP"]
    else:
        # Any other IP protocol (e.g. GRE): keep its raw protocol number, no ports
        protocol = int(getattr(ip_layer, "proto", 0))

    return PacketRecord(
        timestamp=ts,
        src_ip=src_ip,
        dst_ip=dst_ip,
        src_port=src_port,
        dst_port=dst_port,
        protocol=protocol,
        length=pkt_len,
        syn=syn,
        ack=ack,
        rst=rst,
        fin=fin,
        psh=psh,
    )


def extract_flows_from_pcap(
    pcap_path: Path,
    window_seconds: float = config.FLOW_WINDOW_SECONDS,
) -> List[Dict[str, Any]]:
    """Read a PCAP/PCAPNG file and convert its packets into windowed flow feature dicts.

    Packets are fed in capture order, using their recorded timestamps as the clock,
    so the file produces the same flows a live capture would have. Flows still open
    at the end of the file are flushed as well.
    """
    _, _, _, _, _, rdpcap = _import_scapy()
    packets = rdpcap(str(pcap_path))
    aggregator = FlowAggregator(window_seconds=window_seconds)
    flows: List[Dict[str, Any]] = []

    for pkt in packets:
        record = scapy_packet_to_record(pkt)
        if record is None:
            continue
        aggregator.add_packet(record)
        flows.extend(aggregator.flush_expired(now=record.timestamp))

    flows.extend(aggregator.flush_all())
    return flows


class LivePacketSniffer:
    """Captures live network packets via Scapy and emits aggregated flow windows via callback.

    Two threads work together: Scapy's `sniff()` calls `_handle_packet` for every
    packet, and a background "flusher" thread checks twice a second for finished
    flows and passes each one to `on_flow` (the detector).
    """

    def __init__(
        self,
        on_flow: Callable[[Dict[str, Any]], None],
        interface: Optional[str] = config.NETWORK_INTERFACE,
        window_seconds: float = config.FLOW_WINDOW_SECONDS,
    ) -> None:
        """Store the callback and capture settings; nothing is captured until start()."""
        self.on_flow = on_flow
        self.interface = interface
        self.aggregator = FlowAggregator(window_seconds=window_seconds)
        self._stop_event = threading.Event()
        self._flush_thread: Optional[threading.Thread] = None
        # Ensures on_flow never runs in two threads at once (flusher thread vs. stop())
        self._callback_lock = threading.Lock()
        self.callback_errors = 0  # number of flows whose handler raised an exception

    def _handle_packet(self, packet: Any) -> None:
        """Scapy callback: parse one packet and add it to its flow (non-IP frames are ignored)."""
        record = scapy_packet_to_record(packet)
        if record is not None:
            self.aggregator.add_packet(record)

    def _emit(self, flows: List[Dict[str, Any]]) -> None:
        """Pass finished flows to `on_flow`, one at a time.

        An error in the handler (e.g. alerts.csv locked by another program) is reported
        and skipped, so one bad flow cannot stop detection for the rest of the capture.
        """
        with self._callback_lock:
            for flow in flows:
                try:
                    self.on_flow(flow)
                except Exception as exc:  # keep capturing whatever the handler does
                    self.callback_errors += 1
                    print(f"[Sentinels] Could not process a flow: {exc!r}", file=sys.stderr)

    def _flusher_loop(self) -> None:
        """Background thread: every 0.5 s, send flows whose window has ended to `on_flow`."""
        while not self._stop_event.is_set():
            time.sleep(0.5)
            self._emit(self.aggregator.flush_expired())

    def start(self, duration: Optional[float] = None) -> None:
        """Start sniffing packets until KeyboardInterrupt or optional duration elapses."""
        _, _, _, _, sniff, _ = _import_scapy()
        self._stop_event.clear()
        # daemon=True: the thread never keeps Python running after the main program exits
        self._flush_thread = threading.Thread(target=self._flusher_loop, daemon=True)
        self._flush_thread.start()

        try:
            # prn = per-packet callback; store=False keeps packets out of memory;
            # stop_filter lets stop() end the capture from another thread
            sniff_kwargs: Dict[str, Any] = {
                "prn": self._handle_packet,
                "store": False,
                "stop_filter": lambda _: self._stop_event.is_set(),
            }
            if self.interface:
                sniff_kwargs["iface"] = self.interface
            if duration is not None and duration > 0:
                sniff_kwargs["timeout"] = duration

            sniff(**sniff_kwargs)
        finally:
            # Runs on timeout, Ctrl+C or error, so buffered flows are never lost
            self.stop()

    def stop(self) -> None:
        """Stop capturing and flush any remaining buffered flows."""
        self._stop_event.set()
        if self._flush_thread is not None and self._flush_thread.is_alive():
            self._flush_thread.join(timeout=2.0)
        # _emit takes the callback lock, so this cannot overlap a flush still in progress
        self._emit(self.aggregator.flush_all())
