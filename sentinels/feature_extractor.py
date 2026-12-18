"""
feature_extractor.py — Step 3A: turn raw network packets into flows
====================================================================
What this file does:
    The models do not look at single packets. They look at a "flow": a short
    summary of one conversation between two computers (how many packets, how
    big, how fast, which flags). This file reads packets, either live from the
    network card or from a saved .pcap capture file, and builds those summaries.

How it works:
    - Each packet is turned into a small `PacketRecord` with only the fields we need.
    - Packets from the same sender to the same receiver and service are collected
      in one `_FlowBucket`. Replies going the other way go into the same bucket,
      so we can count packets in both directions.
    - Every few seconds (`FLOW_WINDOW_SECONDS`, 3 by default) a bucket is closed
      and summarised into the 15 features. Times are in microseconds, like in CICIDS2017.
    - Scapy (the packet-reading library) is only loaded when it is needed, so
      training and replay still work on computers without packet-capture drivers.

How these flows differ from the training data (this is why live and .pcap
detection works worse than replaying dataset flows):
    - Here a flow is cut after a few seconds; in CICIDS2017 a flow can last up to 120 seconds.
    - Here packet size includes the packet's address labels (headers); CICIDS2017
      counts only the data inside, so an empty packet is about 54 bytes here but 0 there.
    - Here we count how many packets carry each TCP flag; in CICIDS2017 the flag
      columns are almost always just 0 or 1.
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

from sentinels import config

# A flow is identified by: who sends, who receives, which service, which protocol.
# The sender's own port is left out, so several quick connections from one computer
# to the same service within a few seconds count as one flow.
FlowKey = Tuple[str, str, int, int]  # (sender IP, receiver IP, receiver port, protocol)


@dataclass
class PacketRecord:
    """The few facts we keep about one captured packet.

    Only what the 15 features need is kept. Each TCP flag field is 1 if this packet
    carries that flag, otherwise 0 (always 0 for UDP and ICMP, which have no flags).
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
    """Collects the packets of one conversation (both directions) for a few seconds."""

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
        """Add one packet; `is_forward` is True if it goes from the starter to the other side."""
        if is_forward:
            self.fwd_packets += 1
        else:
            self.bwd_packets += 1

        self.lengths.append(pkt.length)
        self.timestamps.append(pkt.timestamp)
        # Packets can arrive a little out of order, so keep the earliest and latest times
        self.start_time = min(self.start_time, pkt.timestamp)
        self.last_time = max(self.last_time, pkt.timestamp)
        self.syn_count += pkt.syn
        self.ack_count += pkt.ack
        self.rst_count += pkt.rst
        self.fin_count += pkt.fin
        self.psh_count += pkt.psh

    def to_feature_dict(self) -> Dict[str, Any]:
        """Work out the 15 features for this flow, plus its addresses for display."""
        total_pkts = max(self.fwd_packets + self.bwd_packets, 1)
        # A flow with one packet lasts 0 seconds. We use at least 10 microseconds so
        # the "per second" numbers below never divide by zero.
        duration_sec = max(self.last_time - self.start_time, 1e-5)
        duration_us = duration_sec * 1e6  # seconds -> microseconds, like CICIDS2017

        lengths_arr = np.asarray(self.lengths, dtype=float)
        pkt_len_mean = float(lengths_arr.mean()) if lengths_arr.size else 0.0
        pkt_len_std = float(lengths_arr.std()) if lengths_arr.size > 1 else 0.0
        total_bytes = float(lengths_arr.sum())

        flow_bytes_per_s = total_bytes / duration_sec
        flow_packets_per_s = total_pkts / duration_sec

        # Gap between one packet and the next. With only one packet there is no gap,
        # so the whole duration is used instead.
        if len(self.timestamps) >= 2:
            sorted_ts = np.sort(np.asarray(self.timestamps, dtype=float))
            iats_us = np.diff(sorted_ts) * 1e6
            packet_iat_mean = float(iats_us.mean())
        else:
            packet_iat_mean = duration_us

        # The first four values are just for display and logs; the other 15 are the
        # features the models use, named exactly as in config.FEATURE_COLUMNS.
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
    """Groups packets into flows and hands out each flow once its few seconds are up.

    During live capture two things happen at the same time: one part of the program
    adds packets while another regularly takes out finished flows. A lock makes them
    take turns, so they never change the list of flows at the same moment.
    """

    def __init__(self, window_seconds: float = config.FLOW_WINDOW_SECONDS) -> None:
        """Start with no flows; each flow is closed `window_seconds` after its first packet."""
        self.window_seconds = float(window_seconds)
        self._flows: Dict[FlowKey, _FlowBucket] = {}
        self._lock = threading.Lock()

    def add_packet(self, pkt: PacketRecord) -> None:
        """Put a packet into the right flow, whichever direction it is going."""
        # Look the packet up both ways: as a message from the starter (forward), or as a
        # reply in a conversation the other side started (backward).
        fwd_key: FlowKey = (pkt.src_ip, pkt.dst_ip, pkt.dst_port, pkt.protocol)
        rev_key: FlowKey = (pkt.dst_ip, pkt.src_ip, pkt.src_port, pkt.protocol)

        with self._lock:
            if fwd_key in self._flows:
                self._flows[fwd_key].add_packet(pkt, is_forward=True)
            elif rev_key in self._flows:
                self._flows[rev_key].add_packet(pkt, is_forward=False)
            else:
                # First packet of a new conversation: its sender counts as the starter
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
        """Take out and return every flow whose few seconds are up.

        `now` is the current time: the real clock during live capture, or the time
        of the latest packet when replaying a .pcap file (so old recordings still work).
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
        """Take out and return every open flow (used when stopping, or at the end of a .pcap file)."""
        with self._lock:
            completed = [bucket.to_feature_dict() for bucket in self._flows.values()]
            self._flows.clear()
        return completed


def _import_scapy():
    """Load Scapy only when needed, so training and replay work without packet-capture drivers."""
    try:
        from scapy.all import ICMP, IP, TCP, UDP, rdpcap, sniff  # type: ignore

        return IP, TCP, UDP, ICMP, sniff, rdpcap
    except ImportError as exc:
        raise RuntimeError(
            "Scapy is required for live packet sniffing or PCAP replay. "
            "Install it with `pip install scapy` (and install Npcap on Windows or libpcap on Linux)."
        ) from exc


def scapy_packet_to_record(packet: Any) -> Optional[PacketRecord]:
    """Turn one Scapy packet into a PacketRecord; returns None if it is not an internet (IP) packet.

    Both IPv4 and the newer IPv6 addresses are read.
    """
    IP, TCP, UDP, ICMP, _, _ = _import_scapy()
    from scapy.layers.inet6 import IPv6  # type: ignore

    if packet.haslayer(IP):
        ip_layer = packet[IP]
        # A big packet can be cut into pieces (fragments). Only the first piece has the
        # TCP/UDP header with the ports, so later pieces would wrongly look like a
        # separate flow with port 0. We skip them.
        if int(ip_layer.frag) > 0:
            return None
    elif packet.haslayer(IPv6):
        ip_layer = packet[IPv6]
    else:
        return None
    src_ip = str(ip_layer.src)
    dst_ip = str(ip_layer.dst)
    pkt_len = int(len(packet))  # whole packet size, headers included (CICIDS2017 counts only the data)
    ts = float(getattr(packet, "time", time.time()))  # when it was captured (seconds since 1970)

    src_port = 0
    dst_port = 0
    protocol = config.PROTOCOL_MAP["OTHER"]
    syn = ack = rst = fin = psh = 0

    if packet.haslayer(TCP):
        tcp = packet[TCP]
        protocol = config.PROTOCOL_MAP["TCP"]
        src_port = int(tcp.sport)
        dst_port = int(tcp.dport)
        # TCP stores its flags as on/off switches packed into one number; we read each one:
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
    elif packet.haslayer(ICMP) or any(layer.__name__.startswith("ICMPv6") for layer in packet.layers()):
        # Ping and other ICMP messages, for IPv4 and IPv6 (where it is called ICMPv6)
        protocol = config.PROTOCOL_MAP["ICMP"]
    else:
        # Any other kind of packet: keep its protocol number; it has no ports
        protocol = int(getattr(ip_layer, "proto", getattr(ip_layer, "nh", 0)))  # IPv4 calls it "proto", IPv6 "nh"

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
    """Read a saved capture file (.pcap / .pcapng) and turn its packets into flows.

    Packets are read in the order they were captured, and their saved times are used
    as the clock, so we get the same flows a live capture would have produced.
    Flows still open at the end of the file are included too.
    """
    _, _, _, _, _, rdpcap = _import_scapy()
    try:
        packets = rdpcap(str(pcap_path))
    except Exception as exc:  # Scapy raises its own error type for files it cannot read
        raise ValueError(f"Cannot read {pcap_path} as a capture file (.pcap / .pcapng): {exc}") from exc
    aggregator = FlowAggregator(window_seconds=window_seconds)
    flows: List[Dict[str, Any]] = []

    for pkt in packets:
        record = scapy_packet_to_record(pkt)
        if record is None:
            continue
        # First close the flows whose time is up, THEN add the packet. The other way
        # round, a late packet would be glued onto a flow that had already ended.
        flows.extend(aggregator.flush_expired(now=record.timestamp))
        aggregator.add_packet(record)

    flows.extend(aggregator.flush_all())
    return flows


class LivePacketSniffer:
    """Listens to the network card and passes each finished flow to the detector.

    Two parts run at the same time: Scapy's `sniff()` calls `_handle_packet` for every
    packet, and a helper running in the background checks twice a second for
    finished flows and hands each one to `on_flow` (the detector).
    """

    def __init__(
        self,
        on_flow: Callable[[Dict[str, Any]], None],
        interface: Optional[str] = config.NETWORK_INTERFACE,
        window_seconds: float = config.FLOW_WINDOW_SECONDS,
    ) -> None:
        """Remember the settings; nothing is captured until start() is called."""
        self.on_flow = on_flow
        self.interface = interface
        self.aggregator = FlowAggregator(window_seconds=window_seconds)
        self._stop_event = threading.Event()
        self._flush_thread: Optional[threading.Thread] = None
        # Makes sure on_flow is never running twice at the same moment
        self._callback_lock = threading.Lock()
        self._last_loopback: Optional[Tuple[bytes, float]] = None  # last packet seen on lo (to skip its twin)
        self.callback_errors = 0  # how many flows caused an error in the detector

    def _handle_packet(self, packet: Any) -> None:
        """Called by Scapy for each packet: read it and add it to its flow (non-IP packets are ignored)."""
        # On the Linux loopback card (lo) every packet is seen twice: once going out
        # and once coming in, as two identical copies right after each other. Skip
        # the second copy, so each packet is counted once. Real cards are not affected.
        if str(getattr(packet, "sniffed_on", "")) in {"lo", "lo0"}:
            raw = bytes(packet)
            ts = float(getattr(packet, "time", 0.0))
            last = self._last_loopback
            self._last_loopback = (raw, ts)
            if last is not None and last[0] == raw and abs(ts - last[1]) < 0.001:
                return
        record = scapy_packet_to_record(packet)
        if record is not None:
            self.aggregator.add_packet(record)

    def _emit(self, flows: List[Dict[str, Any]]) -> None:
        """Hand finished flows to `on_flow`, one at a time.

        If handling one flow fails (e.g. alerts.csv is open in Excel and locked), we
        report it and move on, so one bad flow cannot stop the whole capture.
        """
        with self._callback_lock:
            for flow in flows:
                try:
                    self.on_flow(flow)
                except Exception as exc:  # whatever went wrong, keep capturing
                    self.callback_errors += 1
                    print(f"[Sentinels] Could not process a flow: {exc!r}", file=sys.stderr)

    def _flusher_loop(self) -> None:
        """Runs in the background: every half second, hand finished flows to `on_flow`."""
        while not self._stop_event.is_set():
            time.sleep(0.5)
            self._emit(self.aggregator.flush_expired())

    def start(self, duration: Optional[float] = None) -> None:
        """Capture packets until Ctrl+C is pressed or the optional time limit runs out."""
        _, _, _, _, sniff, _ = _import_scapy()
        self._stop_event.clear()
        # daemon=True: this helper stops automatically when the program ends
        self._flush_thread = threading.Thread(target=self._flusher_loop, daemon=True)
        self._flush_thread.start()

        try:
            # prn = what to call for each packet; store=False means packets are not kept
            # in memory; stop_filter lets stop() end the capture
            sniff_kwargs: Dict[str, Any] = {
                "prn": self._handle_packet,
                "store": False,
                "stop_filter": lambda _: self._stop_event.is_set(),
            }
            if self.interface:
                sniff_kwargs["iface"] = self.interface
            if duration is not None and duration > 0:
                sniff_kwargs["timeout"] = duration

            started = time.monotonic()
            sniff(**sniff_kwargs)
            # Scapy catches Ctrl+C itself and just returns. If capture ended early
            # (before the time limit, and not through stop()), it was Ctrl+C, so we
            # pass it on: the caller then knows the user stopped it.
            ended_early = duration is None or time.monotonic() - started < duration
            if ended_early and not self._stop_event.is_set():
                raise KeyboardInterrupt
        finally:
            # This always runs (time up, Ctrl+C or error), so no collected flow is lost
            self.stop()

    def stop(self) -> None:
        """Stop capturing and hand over any flows still being collected."""
        self._stop_event.set()
        if self._flush_thread is not None and self._flush_thread.is_alive():
            self._flush_thread.join(timeout=2.0)
        # _emit waits its turn, so this cannot clash with the background helper
        self._emit(self.aggregator.flush_all())
