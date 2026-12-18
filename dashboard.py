"""
dashboard.py — The optional web page for Sentinels
==================================================
What this file does:
    Shows Sentinels as a dark-themed web page, like the screens a security
    team watches all day. It uses exactly the same detector, cleaning and
    training code as the command-line version; it is just a nicer way to use it.
    Start it with:

        streamlit run dashboard.py

The four tabs:
    1. Live Threat Monitor        — plays saved traffic as if live, with totals and charts.
    2. Model Analytics & Plots    — the Random Forest scores, the K-Means groups and the saved pictures.
    3. Interactive Flow Inspector — change a flow's numbers yourself and see the verdict change.
    4. Alert Logs & Export        — search and download `logs/alerts.csv` and `logs/alerts.log`.

How Streamlit runs this file (important for reading the code):
    - Streamlit runs this whole file again, from top to bottom, every time the
      user clicks a button or moves a slider. Each control (st.button,
      st.slider, ...) gives back its value at that moment.
    - Anything that must be remembered between runs (the list of flows shown,
      how far the replay got, the chosen example) is kept in `st.session_state`
      (Streamlit's memory for one browser tab).
    - `@st.cache_resource` / `@st.cache_data` keep the loaded models and the
      replay file in memory, so they are not loaded again on every click.
"""

from __future__ import annotations

import html
import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import altair as alt
import pandas as pd
import streamlit as st

from sentinels import config
from sentinels.data_preprocessing import (
    _normalize_dataframe,
    read_raw_dataset_file,
    run_preprocessing,
    safe_raw_upload_path,
)
from sentinels.realtime_detector import DetectionResult, SentinelDetector
from sentinels.train_classifier import run_classifier_training
from sentinels.train_clustering import run_clustering_training

# ---------------------------------------------------------------------------
# Page setup and the dark colour theme
# ---------------------------------------------------------------------------
# This must come before any other Streamlit call: use the full page width, and set the tab title and icon
st.set_page_config(
    page_title="Sentinels NIDS — Security Operations Center",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    /* Global dark SOC canvas */
    .stApp {
        background: radial-gradient(circle at 12% 0%, #10203a 0%, #0B1120 45%, #070B14 100%);
        color: #F1F5F9;
    }

    /* Hide noisy default Streamlit chrome */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header[data-testid="stHeader"] {
        background: rgba(11, 17, 32, 0.72);
        backdrop-filter: blur(10px);
    }

    /* Sidebar polish */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0F172A 0%, #090E1A 100%);
        border-right: 1px solid rgba(56, 189, 248, 0.14);
    }

    /* Hero Banner */
    .soc-hero {
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.92) 0%, rgba(17, 34, 64, 0.86) 60%, rgba(14, 116, 144, 0.22) 100%);
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 16px;
        padding: 1.35rem 1.75rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 12px 32px rgba(2, 6, 23, 0.45);
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 1rem;
    }
    .soc-hero-title {
        font-size: 1.7rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #F8FAFC;
        margin: 0;
        line-height: 1.2;
    }
    .soc-hero-sub {
        color: #94A3B8;
        font-size: 0.92rem;
        margin-top: 0.35rem;
    }
    .soc-status-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.55rem;
        padding: 0.45rem 0.95rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        background: rgba(16, 185, 129, 0.14);
        border: 1px solid rgba(16, 185, 129, 0.45);
        color: #34D399;
    }
    .soc-status-pill.warn {
        background: rgba(245, 158, 11, 0.14);
        border-color: rgba(245, 158, 11, 0.45);
        color: #FBBF24;
    }
    .pulse-dot {
        width: 9px;
        height: 9px;
        border-radius: 50%;
        background: #10B981;
        box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.7);
        animation: pulse-ring 1.8s infinite;
    }
    @keyframes pulse-ring {
        0%   { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.7); }
        70%  { box-shadow: 0 0 0 8px rgba(16, 185, 129, 0); }
        100% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }
    }

    /* Custom KPI Cards */
    .kpi-card {
        background: rgba(17, 24, 39, 0.82);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-top: 3px solid var(--accent, #38BDF8);
        border-radius: 14px;
        padding: 1.05rem 1.15rem;
        box-shadow: 0 6px 20px rgba(2, 6, 23, 0.35);
        transition: transform 0.18s ease, border-color 0.18s ease;
    }
    .kpi-card:hover {
        transform: translateY(-2px);
        border-color: rgba(56, 189, 248, 0.4);
    }
    .kpi-label {
        font-size: 0.74rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #94A3B8;
        margin-bottom: 0.35rem;
    }
    .kpi-value {
        font-size: 1.75rem;
        font-weight: 700;
        color: #F8FAFC;
        font-variant-numeric: tabular-nums;
        line-height: 1.15;
    }
    .kpi-delta {
        font-size: 0.78rem;
        color: #CBD5E1;
        margin-top: 0.3rem;
        opacity: 0.85;
    }

    /* Section Card Wrapper */
    .soc-card {
        background: rgba(17, 24, 39, 0.74);
        border: 1px solid rgba(148, 163, 184, 0.15);
        border-radius: 14px;
        padding: 1.1rem 1.25rem;
        margin-bottom: 1rem;
    }
    .soc-card-title {
        font-size: 0.96rem;
        font-weight: 600;
        color: #E2E8F0;
        margin-bottom: 0.55rem;
        display: flex;
        align-items: center;
        gap: 0.45rem;
    }

    /* Verdict Banner for Flow Inspector */
    .verdict-box {
        border-radius: 14px;
        padding: 1.2rem 1.4rem;
        border: 1px solid;
        margin-bottom: 1rem;
    }
    .verdict-normal {
        background: rgba(16, 185, 129, 0.12);
        border-color: rgba(16, 185, 129, 0.45);
    }
    .verdict-medium {
        background: rgba(245, 158, 11, 0.12);
        border-color: rgba(245, 158, 11, 0.45);
    }
    .verdict-high, .verdict-critical {
        background: rgba(239, 68, 68, 0.14);
        border-color: rgba(239, 68, 68, 0.55);
    }

    /* Tabs polish */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
        background: rgba(15, 23, 42, 0.7);
        padding: 0.35rem;
        border-radius: 12px;
        border: 1px solid rgba(148, 163, 184, 0.14);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 9px;
        padding: 0.5rem 1.1rem;
        font-weight: 600;
        color: #94A3B8;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, rgba(56, 189, 248, 0.22), rgba(14, 165, 233, 0.12));
        color: #F8FAFC !important;
        border: 1px solid rgba(56, 189, 248, 0.35);
    }

    /* Sidebar Brand Box */
    .sidebar-brand {
        padding: 0.75rem 0.9rem;
        border-radius: 12px;
        background: linear-gradient(135deg, rgba(56, 189, 248, 0.14), rgba(15, 23, 42, 0.9));
        border: 1px solid rgba(56, 189, 248, 0.25);
        margin-bottom: 1rem;
    }
    .sidebar-brand h3 {
        margin: 0;
        font-size: 1.12rem;
        color: #F8FAFC;
    }
    .sidebar-brand p {
        margin: 0.2rem 0 0 0;
        font-size: 0.78rem;
        color: #94A3B8;
    }

    /* Terminal log box */
    .log-terminal {
        background: #050811;
        border: 1px solid rgba(56, 189, 248, 0.18);
        border-radius: 12px;
        padding: 1rem;
        font-family: "Cascadia Code", "Fira Code", Consolas, monospace;
        font-size: 0.78rem;
        line-height: 1.55;
        color: #CBD5E1;
        max-height: 360px;
        overflow-y: auto;
        white-space: pre-wrap;
    }
</style>
"""

# Add our own styling (CSS) for the dark look (unsafe_allow_html lets the style code through)
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# One fixed colour for each traffic class, so every chart uses the same colours
CLASS_COLORS = {
    "Benign": "#10B981",
    "DDoS": "#EF4444",
    "PortScan": "#F59E0B",
    "BruteForce": "#A855F7",
}

# One colour for each alert level (used for the verdict box and to colour table cells)
SEVERITY_COLORS = {
    "CRITICAL": "#EF4444",
    "HIGH": "#F97316",
    "MEDIUM": "#F59E0B",
    "NORMAL": "#10B981",
}

# Ready-made examples for the Flow Inspector tab. The four normal/attack examples are
# real, typical flows copied from the CICIDS2017 files the models learned from, so the
# Random Forest recognises them. Two surprises in this dataset: packet length counts only
# the data inside the packet (often 0-6 bytes for scans and floods), and its DDoS attack
# shows up as many small, slow flows, not one huge burst. The zero-day example is made up
# by hand: the Random Forest should call it normal, but the Isolation Forest should flag it.
FLOW_PRESETS: Dict[str, Dict[str, Any]] = {
    "Normal HTTPS Browsing": {
        "destination_port": 443,
        "protocol": 6,
        "flow_duration": 579883.0,
        "total_fwd_packets": 6,
        "total_bwd_packets": 4,
        "packet_length_mean": 66.91,
        "packet_length_std": 155.04,
        "flow_bytes_per_s": 1269.22,
        "flow_packets_per_s": 17.24,
        "syn_flag_count": 0,
        "ack_flag_count": 0,
        "rst_flag_count": 0,
        "fin_flag_count": 0,
        "psh_flag_count": 1,
        "packet_iat_mean": 64431.44,
    },
    "DDoS HTTP Flood (LOIC)": {
        "destination_port": 80,
        "protocol": 6,
        "flow_duration": 6545968.0,
        "total_fwd_packets": 5,
        "total_bwd_packets": 0,
        "packet_length_mean": 6.0,
        "packet_length_std": 0.0,
        "flow_bytes_per_s": 4.58,
        "flow_packets_per_s": 0.76,
        "syn_flag_count": 0,
        "ack_flag_count": 1,
        "rst_flag_count": 0,
        "fin_flag_count": 0,
        "psh_flag_count": 0,
        "packet_iat_mean": 1636492.0,
    },
    "Nmap Port Scan": {
        "destination_port": 3659,
        "protocol": 6,
        "flow_duration": 47.0,
        "total_fwd_packets": 1,
        "total_bwd_packets": 1,
        "packet_length_mean": 2.0,
        "packet_length_std": 3.46,
        "flow_bytes_per_s": 127659.57,
        "flow_packets_per_s": 42553.19,
        "syn_flag_count": 0,
        "ack_flag_count": 0,
        "rst_flag_count": 0,
        "fin_flag_count": 0,
        "psh_flag_count": 1,
        "packet_iat_mean": 47.0,
    },
    "SSH Brute-Force Attack": {
        "destination_port": 22,
        "protocol": 6,
        "flow_duration": 2495438.0,
        "total_fwd_packets": 14,
        "total_bwd_packets": 12,
        "packet_length_mean": 116.19,
        "packet_length_std": 264.61,
        "flow_bytes_per_s": 1257.09,
        "flow_packets_per_s": 10.42,
        "syn_flag_count": 0,
        "ack_flag_count": 0,
        "rst_flag_count": 0,
        "fin_flag_count": 0,
        "psh_flag_count": 1,
        "packet_iat_mean": 99817.52,
    },
    "Suspicious Zero-Day Exfiltration": {
        "destination_port": 4444,
        "protocol": 6,
        "flow_duration": 9500000.0,
        "total_fwd_packets": 180,
        "total_bwd_packets": 165,
        "packet_length_mean": 1380.0,
        "packet_length_std": 620.0,
        "flow_bytes_per_s": 50000.0,
        "flow_packets_per_s": 36.0,
        "syn_flag_count": 2,
        "ack_flag_count": 330,
        "rst_flag_count": 1,
        "fin_flag_count": 2,
        "psh_flag_count": 140,
        "packet_iat_mean": 27600.0,
    },
}


# ---------------------------------------------------------------------------
# Loading things once, and small drawing helpers
# ---------------------------------------------------------------------------
def models_ready() -> bool:
    """True if all four trained model files are in models/."""
    required = [
        config.SCALER_PATH,
        config.KMEANS_MODEL_PATH,
        config.ISOLATION_FOREST_PATH,
        config.RF_CLASSIFIER_PATH,
    ]
    return all(p.exists() for p in required)


@st.cache_resource(show_spinner=False)
def get_detector() -> Optional[SentinelDetector]:
    """Load the detector once and keep reusing it (gives None if the models are missing).

    cache_resource keeps it in memory between runs. After retraining, this memory is
    cleared so the new models are loaded.
    """
    if not models_ready():
        return None
    return SentinelDetector()


@st.cache_data(show_spinner=False)
def load_simulation_flows() -> List[Dict[str, Any]]:
    """Load the test flows to replay (data/processed/simulation_traffic.csv), once."""
    if not config.SIMULATION_DATA_PATH.exists():
        return []
    df = pd.read_csv(config.SIMULATION_DATA_PATH)
    return df.to_dict(orient="records")


def load_json_safe(path: Path) -> Dict[str, Any]:
    """Read a results file (JSON), or give back {} if it does not exist yet."""
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def render_kpi_card(label: str, value: str, delta: str, accent: str = "#38BDF8") -> None:
    """Draw one small box with a name, a big number and a short note under it."""
    st.markdown(
        f"""
        <div class="kpi-card" style="--accent: {accent};">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-delta">{delta}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def init_session_state() -> None:
    """Set up the values that must be remembered between runs (only on the very first run).

    feed_records = the rows in the live table; sim_cursor = how far into the replay
    file we are; preset_name = the example chosen in the Flow Inspector.
    """
    if "feed_records" not in st.session_state:
        st.session_state.feed_records = []
    if "sim_cursor" not in st.session_state:
        st.session_state.sim_cursor = 0
    if "preset_name" not in st.session_state:
        st.session_state.preset_name = "Normal HTTPS Browsing"


def _result_to_row(idx: int, res: DetectionResult) -> Dict[str, Any]:
    """Turn one detection result into one row of the live table."""
    return {
        "Flow #": idx,
        "Time": res.timestamp,
        "Source IP": res.src_ip,
        "Destination": f"{res.dst_ip}:{res.destination_port}",
        "Proto": res.protocol,
        "Class": res.predicted_class,
        "Confidence": round(res.confidence * 100.0, 1),
        "Cluster": res.cluster_id,
        "Anomaly": "YES" if res.is_anomaly else "No",
        "Iso Score": round(res.anomaly_score, 4),
        "Severity": res.severity,
        "Verdict": res.verdict,
    }


def _style_severity(val: str) -> str:
    """Give back the colour style for a table cell, based on its alert level."""
    palette = {
        "CRITICAL": "background-color: rgba(239, 68, 68, 0.25); color: #FCA5A5; font-weight: 700;",
        "HIGH": "background-color: rgba(249, 115, 22, 0.22); color: #FDBA74; font-weight: 700;",
        "MEDIUM": "background-color: rgba(245, 158, 11, 0.20); color: #FCD34D; font-weight: 700;",
        "NORMAL": "background-color: rgba(16, 185, 129, 0.16); color: #6EE7B7; font-weight: 600;",
    }
    return palette.get(str(val), "")


def _render_live_dashboard_content(
    records: List[Dict[str, Any]],
    severity_filter: List[str],
    class_filter: List[str],
) -> None:
    """Draw the total boxes, the two charts and the coloured table of flows."""
    total = len(records)
    counts = Counter(r["Class"] for r in records)
    alerts = sum(1 for r in records if r["Severity"] != "NORMAL")
    zero_days = sum(1 for r in records if str(r["Verdict"]).startswith("Zero-Day"))
    threats = counts["DDoS"] + counts["PortScan"] + counts["BruteForce"]  # flows the Random Forest called an attack

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Flows Analyzed", f"{total:,}", "Real-time windowed feed", "#38BDF8")
    with k2:
        render_kpi_card(
            "Benign Traffic",
            f"{counts['Benign']:,}",
            f"{(counts['Benign'] / total * 100.0):.1f}% normal" if total else "Waiting for traffic",
            "#10B981",
        )
    with k3:
        render_kpi_card(
            "Classified Attacks",
            f"{threats:,}",
            f"DDoS {counts['DDoS']} · Scan {counts['PortScan']} · Brute {counts['BruteForce']}",
            "#EF4444",
        )
    with k4:
        render_kpi_card(
            "Zero-Day Anomalies",
            f"{zero_days:,}",
            "RF Benign + IF outlier",
            "#F59E0B",
        )
    with k5:
        render_kpi_card(
            "Alerts Triggered",
            f"{alerts:,}",
            f"{alerts / total * 100:.1f}% of flows" if total else "0 active alerts",
            "#A855F7",
        )

    st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

    if not records:
        st.info(
            "Click **Start Live Stream** or **Step +15 Flows** above to replay network traffic "
            "through the hybrid Unsupervised + Supervised NIDS engine."
        )
        return

    df_feed = pd.DataFrame(records)

    # Two charts side by side
    c_left, c_right = st.columns([1.0, 1.55])

    with c_left:
        st.markdown('<div class="soc-card-title">🎯 Traffic Class Breakdown</div>', unsafe_allow_html=True)
        dist_df = pd.DataFrame(
            [
                {"Class": cls, "Count": int(counts.get(cls, 0))}
                for cls in config.TARGET_CLASSES
            ]
        )
        donut = (
            alt.Chart(dist_df)
            .mark_arc(innerRadius=54, outerRadius=96, cornerRadius=5)
            .encode(
                theta=alt.Theta(field="Count", type="quantitative"),
                color=alt.Color(
                    field="Class",
                    type="nominal",
                    scale=alt.Scale(
                        domain=list(CLASS_COLORS.keys()),
                        range=list(CLASS_COLORS.values()),
                    ),
                    legend=alt.Legend(orient="bottom", labelColor="#CBD5E1", titleColor="#94A3B8"),
                ),
                tooltip=["Class", "Count"],
            )
            .properties(height=255)
            .configure(background="transparent")
            .configure_view(strokeWidth=0)
        )
        st.altair_chart(donut, width="stretch")

    with c_right:
        st.markdown(
            '<div class="soc-card-title">📈 Real-Time Isolation Forest Anomaly Score Stream</div>',
            unsafe_allow_html=True,
        )
        # Only the latest 80 flows, so the chart stays readable. The red dashed line at 0
        # is the Isolation Forest's border (below 0 = unusual)
        tail_df = df_feed.tail(80)
        base = alt.Chart(tail_df).encode(
            x=alt.X("Flow #:Q", title="Flow Sequence #", axis=alt.Axis(labelColor="#94A3B8", titleColor="#94A3B8", gridColor="#1E293B")),
            y=alt.Y("Iso Score:Q", title="Anomaly Score (< 0 = Outlier)", axis=alt.Axis(labelColor="#94A3B8", titleColor="#94A3B8", gridColor="#1E293B")),
        )
        line = base.mark_line(color="#38BDF8", opacity=0.45, strokeWidth=1.8)
        points = base.mark_circle(size=65).encode(
            color=alt.Color(
                "Class:N",
                scale=alt.Scale(
                    domain=list(CLASS_COLORS.keys()),
                    range=list(CLASS_COLORS.values()),
                ),
                legend=alt.Legend(orient="top", labelColor="#CBD5E1", title=None),
            ),
            tooltip=["Flow #", "Source IP", "Destination", "Class", "Iso Score", "Verdict"],
        )
        threshold = (
            alt.Chart(pd.DataFrame({"y": [0.0]}))
            .mark_rule(color="#EF4444", strokeDash=[5, 4], strokeWidth=1.5)
            .encode(y="y:Q")
        )
        timeline = (
            (line + points + threshold)
            .properties(height=255)
            .configure(background="transparent")
            .configure_view(strokeWidth=0)
        )
        st.altair_chart(timeline, width="stretch")

    # The live table, with filters
    st.markdown('<div class="soc-card-title">🚨 Live Intrusion Detection Feed</div>', unsafe_allow_html=True)
    # Apply the two filters and show the newest first ([::-1] flips the order)
    filtered = df_feed[
        df_feed["Severity"].isin(severity_filter) & df_feed["Class"].isin(class_filter)
    ].iloc[::-1]

    if filtered.empty:
        st.caption("No flows match the active severity/class filters.")
    else:
        styled = (
            filtered.head(50)
            .style.map(_style_severity, subset=["Severity"])
            .format({"Confidence": "{:.1f}%", "Iso Score": "{:.4f}"})
        )
        st.dataframe(styled, width="stretch", height=340, hide_index=True)


# ---------------------------------------------------------------------------
# The page layout
# ---------------------------------------------------------------------------
def main() -> None:
    """Build the whole page: the side panel, the title bar and the four tabs."""
    config.ensure_directories()
    init_session_state()

    ready = models_ready()
    detector = get_detector() if ready else None

    # ---- Side panel with the main buttons ----
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <h3>🛡️ Sentinels NIDS</h3>
                <p>Hybrid ML Intrusion Detection<br/>Green University • CSE ML Lab</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("#### ⚙️ Engine Status")
        if ready:
            st.success("All 4 ML Artifacts Loaded", icon="✅")
        else:
            st.warning("Models Not Trained Yet", icon="⚠️")

        raw_files = sorted(
            list(config.RAW_DATA_DIR.glob("*.csv")) + list(config.RAW_DATA_DIR.glob("*.parquet"))
        )
        external_files = [p for p in raw_files if p.name != config.SYNTHETIC_DATASET_PATH.name]
        dataset_label = (
            f"External CICIDS2017 ({len(external_files)} file(s))"
            if external_files
            else ("Synthetic Lab Dataset" if config.SYNTHETIC_DATASET_PATH.exists() else "No Dataset Yet")
        )
        st.caption(f"**Active Dataset:** {dataset_label}")

        st.divider()
        st.markdown("#### 🚀 Pipeline Controls")
        if st.button("🔄 Run Preprocessing", width="stretch"):
            with st.spinner("Cleaning dataset, splitting 80/20 & fitting StandardScaler..."):
                try:
                    run_preprocessing()
                except (OSError, ValueError, RuntimeError) as exc:
                    # Show the problem as a short message instead of a long Python error
                    st.error(f"Preprocessing failed: {exc}")
                    st.stop()
            # Step 1 just wrote new replay data and a new scaler, and deleted the models that
            # matched the old scaler. So forget everything kept in memory (including the
            # loaded detector); the page then asks for retraining instead of using old models.
            st.cache_data.clear()
            st.cache_resource.clear()
            st.toast("Preprocessing complete! Now click Train All ML Models.", icon="✅")
            st.rerun()

        if st.button("🧠 Train All ML Models", width="stretch", type="primary"):
            with st.spinner("Training K-Means, Isolation Forest & Random Forest..."):
                # Step 1 must have run, and its scaler must still exist (it can be
                # missing if models/ was emptied while the cleaned data was kept)
                try:
                    if not config.TRAIN_DATA_PATH.exists() or not config.SCALER_PATH.exists():
                        run_preprocessing()
                    run_clustering_training()
                    run_classifier_training()
                except (OSError, ValueError, RuntimeError) as exc:
                    st.error(f"Training failed: {exc}")
                    st.stop()
            # Forget what was kept in memory, so the new models and scores are loaded
            st.cache_resource.clear()
            st.cache_data.clear()
            st.toast("Training complete! Plots & models updated.", icon="🎯")
            st.rerun()

        st.divider()
        st.markdown("#### 📂 Upload CICIDS2017 Dataset File")
        uploaded = st.file_uploader(
            "Drop a raw network flow CSV or Parquet file into data/raw/",
            type=["csv", "parquet"],
            label_visibility="collapsed",
        )
        # The uploaded file is only saved; the user then runs steps 1 and 2 on it.
        # The file name comes from the browser and cannot be trusted, so we keep only the
        # plain name and save it in data/raw/ (a name like "../../x.csv" must not escape).
        if uploaded is not None:
            try:
                dest = safe_raw_upload_path(uploaded.name)
            except ValueError as exc:
                st.error(str(exc))
            else:
                dest.write_bytes(uploaded.getvalue())
                # Check the file straight away. A file that cannot be used (empty, or
                # without the needed columns) is deleted again, so it cannot break
                # every later preprocessing run.
                try:
                    _normalize_dataframe(read_raw_dataset_file(dest))
                except Exception as exc:  # any reading problem means the file is not usable
                    dest.unlink(missing_ok=True)
                    st.error(f"`{dest.name}` cannot be used and was not kept: {exc}")
                else:
                    st.success(f"Saved `{dest.name}` to `data/raw/`. Click **Run Preprocessing** then **Train**.")

        st.divider()
        st.caption("Tip: For live interface capture with Npcap, run `python main.py --detect-live` as Administrator.")

    # ---- Big title bar at the top ----
    status_cls = "" if ready else "warn"
    status_txt = "NIDS Engine Active" if ready else "Setup Required — Click Train"
    st.markdown(
        f"""
        <div class="soc-hero">
            <div>
                <div class="soc-hero-title">🛡️ Sentinels — Real-Time Network Intrusion Detection System</div>
                <div class="soc-hero-sub">
                    Hybrid Unsupervised Anomaly Clustering (K-Means + Isolation Forest) &amp;
                    Supervised Attack Classification (Random Forest)
                </div>
            </div>
            <div class="soc-status-pill {status_cls}">
                <span class="pulse-dot"></span>
                <span>{status_txt}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Without trained models the tabs cannot work, so show what to do and stop here
    if not ready or detector is None:
        st.warning(
            "Trained models were not found in `models/`. Click **Train All ML Models** in the sidebar "
            "(or run `python main.py --preprocess` and `python main.py --train`) to initialize the SOC dashboard."
        )
        return

    # ---- The four tabs ----
    tab_live, tab_analytics, tab_simulator, tab_logs = st.tabs(
        [
            "⚡ Live Threat Monitor",
            "📊 Model Analytics & Plots",
            "🔬 Interactive Flow Inspector",
            "🗂️ Alert Logs & Export",
        ]
    )

    # =====================================================================
    # TAB 1: LIVE THREAT MONITOR
    # =====================================================================
    with tab_live:
        sim_flows = load_simulation_flows()

        ctrl1, ctrl2, ctrl3, ctrl4, ctrl5 = st.columns([1.2, 1.0, 0.9, 1.3, 1.3])
        with ctrl1:
            stream_btn = st.button("▶ Start Live Stream", type="primary", width="stretch")
        with ctrl2:
            step_btn = st.button("⏭ Step +15 Flows", width="stretch")
        with ctrl3:
            reset_btn = st.button("↺ Reset", width="stretch")
        with ctrl4:
            stream_count = st.slider("Flows per Stream", min_value=10, max_value=120, value=40, step=10)
        with ctrl5:
            stream_delay = st.slider("Stream Interval (s)", min_value=0.02, max_value=0.50, value=0.08, step=0.02)

        f1, f2 = st.columns([1.2, 1.2])
        with f1:
            sev_filter = st.multiselect(
                "Filter Severity",
                options=["CRITICAL", "HIGH", "MEDIUM", "NORMAL"],
                default=["CRITICAL", "HIGH", "MEDIUM", "NORMAL"],
            )
        with f2:
            cls_filter = st.multiselect(
                "Filter Traffic Class",
                options=config.TARGET_CLASSES,
                default=config.TARGET_CLASSES,
            )

        # What the buttons do. st.button is True only in the run caused by clicking it.
        if reset_btn:
            st.session_state.feed_records = []
            st.session_state.sim_cursor = 0
            st.rerun()

        # An empty space that is redrawn after every flow, so the table looks like it is moving
        live_placeholder = st.empty()

        # Without the replay file the buttons have nothing to send, so say why
        if (step_btn or stream_btn) and not sim_flows:
            st.warning("No replay data found. Click **Run Preprocessing** in the sidebar first.")

        if step_btn and sim_flows:
            for _ in range(15):
                # When the replay file runs out, start again from the beginning (% does this)
                idx = st.session_state.sim_cursor % len(sim_flows)
                flow = dict(sim_flows[idx])
                flow["timestamp"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
                res = detector.analyze_flow(flow, log_alert=True)
                st.session_state.sim_cursor += 1
                st.session_state.feed_records.append(_result_to_row(st.session_state.sim_cursor, res))

        if stream_btn and sim_flows:
            progress = st.progress(0, text="Streaming network flows through Sentinels NIDS...")
            for step_i in range(stream_count):
                idx = st.session_state.sim_cursor % len(sim_flows)
                flow = dict(sim_flows[idx])
                flow["timestamp"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
                res = detector.analyze_flow(flow, log_alert=True)
                st.session_state.sim_cursor += 1
                st.session_state.feed_records.append(_result_to_row(st.session_state.sim_cursor, res))

                with live_placeholder.container():
                    _render_live_dashboard_content(
                        st.session_state.feed_records,
                        severity_filter=sev_filter,
                        class_filter=cls_filter,
                    )
                progress.progress(
                    (step_i + 1) / stream_count,
                    text=f"Analyzing flow #{st.session_state.sim_cursor} ({step_i + 1}/{stream_count})...",
                )
                time.sleep(stream_delay)  # short pause so people can follow the flows
            progress.empty()
        else:
            # Not playing right now: just draw the table as it is
            with live_placeholder.container():
                _render_live_dashboard_content(
                    st.session_state.feed_records,
                    severity_filter=sev_filter,
                    class_filter=cls_filter,
                )

    # =====================================================================
    # TAB 2: MODEL ANALYTICS & PLOTS
    # =====================================================================
    with tab_analytics:
        # Everything here is read from files saved during training; nothing is calculated again
        eval_metrics = load_json_safe(config.EVALUATION_METRICS_PATH)
        clust_metrics = load_json_safe(config.CLUSTERING_METRICS_PATH)
        cluster_profiles = load_json_safe(config.CLUSTER_PROFILES_PATH)

        acc_str = f"{eval_metrics.get('accuracy', 0.0) * 100:.2f}%" if eval_metrics else "N/A"
        f1_str = f"{eval_metrics.get('macro_f1', 0.0):.4f}" if eval_metrics else "N/A"
        sil_str = (
            f"{clust_metrics.get('silhouette_score', 0.0):.4f}"
            if clust_metrics
            else "Run Train"
        )
        iso_rec = (
            f"{clust_metrics.get('isolation_forest_attack_recall', 0.0) * 100:.1f}%"
            if clust_metrics
            else "Run Train"
        )

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_kpi_card("RF Test Accuracy", acc_str, "Supervised 4-class classifier", "#10B981")
        with m2:
            render_kpi_card("Macro F1-Score", f1_str, "Balanced precision & recall", "#38BDF8")
        with m3:
            render_kpi_card("K-Means Silhouette", sil_str, f"k = {config.KMEANS_N_CLUSTERS} traffic clusters", "#A855F7")
        with m4:
            render_kpi_card("IsoForest Recall", iso_rec, "Unsupervised attack detection", "#F59E0B")

        st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

        # Scores for each class, and the K-Means groups, side by side
        col_cls, col_clst = st.columns([1.15, 1.0])
        with col_cls:
            st.markdown('<div class="soc-card-title">📋 Per-Class Random Forest Report</div>', unsafe_allow_html=True)
            per_class = eval_metrics.get("per_class", {})
            if per_class:
                cls_rows = [
                    {
                        "Traffic Class": cls_name,
                        "Precision": f"{vals['precision']:.4f}",
                        "Recall": f"{vals['recall']:.4f}",
                        "F1-Score": f"{vals['f1_score']:.4f}",
                        "Support": vals["support"],
                    }
                    for cls_name, vals in per_class.items()
                ]
                st.dataframe(pd.DataFrame(cls_rows), width="stretch", hide_index=True)
            else:
                st.info("Evaluation metrics JSON not found yet. Click **Train All ML Models**.")

        with col_clst:
            st.markdown('<div class="soc-card-title">🧩 K-Means Unsupervised Cluster Profiles</div>', unsafe_allow_html=True)
            if cluster_profiles:
                cp_rows = [
                    {
                        "Cluster": int(cid),
                        "Samples": info["size"],
                        "Dominant Traffic": info["dominant_label"],
                        "Attack Share": f"{info['attack_ratio'] * 100:.1f}%",
                        "Risk Tier": info["risk_level"],
                    }
                    for cid, info in sorted(cluster_profiles.items(), key=lambda x: int(x[0]))
                ]
                st.dataframe(pd.DataFrame(cp_rows), width="stretch", hide_index=True)
            else:
                st.info("Cluster profiles not found yet. Click **Train All ML Models**.")

        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
        st.markdown('<div class="soc-card-title">🖼️ Visual Evaluation Reports</div>', unsafe_allow_html=True)

        if config.PCA_PLOT_PATH.exists():
            st.image(
                str(config.PCA_PLOT_PATH),
                caption="2D PCA Visualization — K-Means Clusters vs Isolation Forest Anomalies",
                width="stretch",
            )

        p1, p2 = st.columns(2)
        with p1:
            if config.CONFUSION_MATRIX_PATH.exists():
                st.image(
                    str(config.CONFUSION_MATRIX_PATH),
                    caption="Random Forest Confusion Matrix",
                    width="stretch",
                )
        with p2:
            if config.FEATURE_IMPORTANCE_PATH.exists():
                st.image(
                    str(config.FEATURE_IMPORTANCE_PATH),
                    caption="Top Discriminative Network Flow Features",
                    width="stretch",
                )

    # =====================================================================
    # TAB 3: INTERACTIVE FLOW INSPECTOR (try what-if changes live)
    # =====================================================================
    with tab_simulator:
        st.markdown(
            "Test how Sentinels' **Supervised Random Forest**, **K-Means**, and **Isolation Forest** "
            "respond to custom network traffic profiles in real time."
        )

        p_col1, p_col2 = st.columns([1.6, 1.0])
        with p_col1:
            # Linked to Streamlit's memory through `key`, so every choice works on the first
            # click (the old way made Streamlit ignore every second choice).
            selected_preset = st.selectbox(
                "Load Attack / Traffic Scenario Preset",
                options=list(FLOW_PRESETS.keys()),
                key="preset_name",
            )
        with p_col2:
            # A button, not an on/off switch: this code runs again on every click anywhere on
            # the page, so a switch left on would save the same flow again and again.
            # st.button is True only in the one run caused by clicking it.
            log_clicked = st.button("📝 Log this flow to alerts.csv", width="stretch")

        preset = FLOW_PRESETS[selected_preset]

        # Each input's `key` includes the chosen example's name, so picking another
        # example gives every input a fresh start with that example's values (without
        # it, a value you edited could survive the switch and give a wrong verdict).
        in1, in2, in3 = st.columns(3)
        with in1:
            dst_port = st.number_input("Destination Port", min_value=1, max_value=65535, value=int(preset["destination_port"]), key=f"inspector_1_{selected_preset}")
            proto_name = st.selectbox(
                "Protocol",
                options=["TCP", "UDP", "ICMP"],
                index=0 if preset["protocol"] == 6 else (1 if preset["protocol"] == 17 else 2),
                key=f"inspector_protocol_{selected_preset}",
            )
            flow_duration = st.number_input("Flow Duration (µs)", min_value=1.0, max_value=2e7, value=float(preset["flow_duration"]), key=f"inspector_2_{selected_preset}")
            fwd_pkts = st.number_input("Total Fwd Packets", min_value=1, max_value=5000, value=int(preset["total_fwd_packets"]), key=f"inspector_3_{selected_preset}")
            bwd_pkts = st.number_input("Total Bwd Packets", min_value=0, max_value=5000, value=int(preset["total_bwd_packets"]), key=f"inspector_4_{selected_preset}")

        with in2:
            pkt_len_mean = st.slider("Packet Length Mean (bytes)", 0.0, 1500.0, float(preset["packet_length_mean"]), key=f"inspector_5_{selected_preset}")
            pkt_len_std = st.slider("Packet Length Std (bytes)", 0.0, 700.0, float(preset["packet_length_std"]), key=f"inspector_6_{selected_preset}")
            bytes_per_s = st.number_input("Flow Bytes/s", min_value=0.0, max_value=5e7, value=float(preset["flow_bytes_per_s"]), key=f"inspector_7_{selected_preset}")
            pkts_per_s = st.number_input("Flow Packets/s", min_value=0.0, max_value=2e5, value=float(preset["flow_packets_per_s"]), key=f"inspector_8_{selected_preset}")
            iat_mean = st.number_input("Packet IAT Mean (µs)", min_value=1.0, max_value=5e6, value=float(preset["packet_iat_mean"]), key=f"inspector_9_{selected_preset}")

        with in3:
            syn_cnt = st.number_input("SYN Flag Count", min_value=0, max_value=3000, value=int(preset["syn_flag_count"]), key=f"inspector_10_{selected_preset}")
            ack_cnt = st.number_input("ACK Flag Count", min_value=0, max_value=3000, value=int(preset["ack_flag_count"]), key=f"inspector_11_{selected_preset}")
            rst_cnt = st.number_input("RST Flag Count", min_value=0, max_value=100, value=int(preset["rst_flag_count"]), key=f"inspector_12_{selected_preset}")
            fin_cnt = st.number_input("FIN Flag Count", min_value=0, max_value=100, value=int(preset["fin_flag_count"]), key=f"inspector_13_{selected_preset}")
            psh_cnt = st.number_input("PSH Flag Count", min_value=0, max_value=1000, value=int(preset["psh_flag_count"]), key=f"inspector_14_{selected_preset}")

        # Every change to a slider or box runs the file again, so the flow below is
        # rebuilt and checked again straight away: the verdict changes as you edit.
        # The IP addresses are only for show; the models use only the 15 features.
        custom_flow = {
            "src_ip": "203.0.113.42" if selected_preset != "Normal HTTPS Browsing" else "192.168.1.25",
            "dst_ip": "10.0.0.10",
            "destination_port": float(dst_port),
            "protocol": float(config.PROTOCOL_MAP[proto_name]),
            "flow_duration": float(flow_duration),
            "total_fwd_packets": float(fwd_pkts),
            "total_bwd_packets": float(bwd_pkts),
            "packet_length_mean": float(pkt_len_mean),
            "packet_length_std": float(pkt_len_std),
            "flow_bytes_per_s": float(bytes_per_s),
            "flow_packets_per_s": float(pkts_per_s),
            "syn_flag_count": float(syn_cnt),
            "ack_flag_count": float(ack_cnt),
            "rst_flag_count": float(rst_cnt),
            "fin_flag_count": float(fin_cnt),
            "psh_flag_count": float(psh_cnt),
            "packet_iat_mean": float(iat_mean),
        }

        # Saved to the logs only right after the button click, and only if it is not NORMAL
        res = detector.analyze_flow(custom_flow, log_alert=log_clicked)
        if log_clicked:
            if res.severity == "NORMAL":
                st.toast("Verdict is NORMAL, so nothing was logged.", icon="ℹ️")
            else:
                st.toast(f"Logged {res.severity} alert: {res.verdict}", icon="📝")

        # For the bar chart we want the vote share of EVERY class. analyze_flow only gives
        # the winning class, so here we call the scaler and the Random Forest directly.
        raw_df = pd.DataFrame(
            [{col: float(custom_flow[col]) for col in config.FEATURE_COLUMNS}],
            columns=config.FEATURE_COLUMNS,
        )
        scaled_df = pd.DataFrame(detector.scaler.transform(raw_df), columns=config.FEATURE_COLUMNS)
        probs = detector.rf_classifier.predict_proba(scaled_df)[0]
        prob_df = pd.DataFrame(
            {
                "Class": [str(c) for c in detector.rf_classifier.classes_],
                "Probability": [round(float(p) * 100.0, 2) for p in probs],
            }
        )

        verdict_css = f"verdict-{res.severity.lower()}"
        sev_color = SEVERITY_COLORS.get(res.severity, "#38BDF8")
        st.markdown(
            f"""
            <div class="verdict-box {verdict_css}">
                <div style="font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.08em; color: {sev_color}; font-weight: 700;">
                    Hybrid NIDS Verdict • Severity: {res.severity}
                </div>
                <div style="font-size: 1.45rem; font-weight: 700; color: #F8FAFC; margin-top: 0.25rem;">
                    {res.verdict}
                </div>
                <div style="font-size: 0.88rem; color: #CBD5E1; margin-top: 0.35rem;">
                    Supervised RF: <b>{res.predicted_class}</b> ({res.confidence * 100:.1f}%) &nbsp;|&nbsp;
                    K-Means Cluster: <b>#{res.cluster_id}</b> ({res.cluster_risk} risk) &nbsp;|&nbsp;
                    Isolation Forest: <b>{'ANOMALY' if res.is_anomaly else 'NORMAL'}</b> (score {res.anomaly_score:.4f})
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        prob_chart = (
            alt.Chart(prob_df)
            .mark_bar(cornerRadiusEnd=6, size=28)
            .encode(
                x=alt.X(
                    "Probability:Q",
                    scale=alt.Scale(domain=[0, 100]),
                    title="Random Forest Confidence (%)",
                    axis=alt.Axis(labelColor="#94A3B8", titleColor="#94A3B8", gridColor="#1E293B"),
                ),
                y=alt.Y(
                    "Class:N",
                    sort="-x",
                    title=None,
                    axis=alt.Axis(labelColor="#E2E8F0", labelFontSize=12),
                ),
                color=alt.Color(
                    "Class:N",
                    scale=alt.Scale(domain=list(CLASS_COLORS.keys()), range=list(CLASS_COLORS.values())),
                    legend=None,
                ),
                tooltip=["Class", "Probability"],
            )
            .properties(height=180)
            .configure(background="transparent")
            .configure_view(strokeWidth=0)
        )
        st.altair_chart(prob_chart, width="stretch")

    # =====================================================================
    # TAB 4: ALERT LOGS & EXPORT
    # =====================================================================
    with tab_logs:
        l_head1, l_head2, l_head3 = st.columns([2.2, 1.0, 0.9])
        with l_head1:
            search_ip = st.text_input("Search alerts by IP, class, or verdict", placeholder="e.g. 185.220 or DDoS")
        with l_head2:
            if config.ALERTS_CSV_PATH.exists():
                st.download_button(
                    "⬇ Download alerts.csv",
                    data=config.ALERTS_CSV_PATH.read_bytes(),
                    file_name="sentinels_alerts.csv",
                    mime="text/csv",
                    width="stretch",
                )
        with l_head3:
            # Deletes both log files and makes a new, empty CSV with just the column names
            if st.button("🗑 Clear Logs", width="stretch"):
                if config.ALERTS_CSV_PATH.exists():
                    config.ALERTS_CSV_PATH.unlink()
                if config.ALERTS_LOG_PATH.exists():
                    config.ALERTS_LOG_PATH.unlink()
                detector._ensure_alert_log_headers()
                st.toast("Cleared alerts.csv and alerts.log", icon="🧹")
                st.rerun()

        if config.ALERTS_CSV_PATH.exists():
            alerts_df = pd.read_csv(config.ALERTS_CSV_PATH)
            # Search for the typed text in every column of every alert (capitals do not matter)
            if search_ip.strip():
                mask = alerts_df.astype(str).apply(
                    lambda col: col.str.contains(search_ip.strip(), case=False, na=False, regex=False)
                ).any(axis=1)
                alerts_df = alerts_df[mask]

            st.caption(f"Showing **{len(alerts_df):,}** logged alert(s) from `logs/alerts.csv`")
            if not alerts_df.empty:
                st.dataframe(
                    alerts_df.iloc[::-1].style.map(_style_severity, subset=["severity"]),
                    width="stretch",
                    height=320,
                    hide_index=True,
                )
        else:
            st.info("No alerts logged yet.")

        st.markdown('<div class="soc-card-title">🖥️ Raw Security Log (`logs/alerts.log`)</div>', unsafe_allow_html=True)
        if config.ALERTS_LOG_PATH.exists():
            log_lines = config.ALERTS_LOG_PATH.read_text(encoding="utf-8").splitlines()[-60:]  # only the last 60 lines
            log_text = "\n".join(reversed(log_lines)) if log_lines else "Log file is empty."
            # Make the text safe first: log lines contain text from replayed files, which must
            # be shown as plain text and never run by the browser as web-page code.
            log_text = html.escape(log_text)
            st.markdown(f'<div class="log-terminal">{log_text}</div>', unsafe_allow_html=True)
        else:
            st.caption("`logs/alerts.log` has not been created yet.")


if __name__ == "__main__":
    main()
