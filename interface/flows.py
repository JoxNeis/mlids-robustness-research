"""Capture traffic with the python CICFlowMeter and turn flows into model features.

CICFlowMeter (python port, `pip install cicflowmeter`) groups packets sniffed by
scapy into bidirectional flows and computes ~80 statistics per flow. The
CSE-CIC-IDS2018 dataset was made with the Java CICFlowMeter, so a few things are
aligned here before the model sees a flow (see `to_model_features`).
"""

from __future__ import annotations

import os
import threading
import time
from collections import deque

import numpy as np
import pandas as pd
from cicflowmeter.flow_session import FlowSession
from cicflowmeter.sniffer import _start_periodic_gc
from scapy.layers.inet import IP, UDP
from scapy.layers.inet import TCP as TCP_LAYER
from scapy.sendrecv import AsyncSniffer

# the python port measures time in seconds, the Java CICFlowMeter (the dataset) in microseconds
TIME_FEATURE_PREFIXES = ("flow_duration", "flow_iat_", "fwd_iat_", "bwd_iat_", "active_", "idle_")
TCP = 6


class _QueueWriter:
    """Replaces CICFlowMeter's CSV writer: finished flows go to memory, nothing is stored."""

    def __init__(self, monitor: "FlowMonitor"):
        self.monitor = monitor

    def write(self, data: dict) -> None:
        self.monitor._add_finished(data)


class FlowMonitor:
    def __init__(self, interface: str | None = None, pcap: str | None = None, keep: int = 2000):
        self.interface = interface
        self.pcap = pcap
        self.finished: deque[dict] = deque(maxlen=keep)
        self.total_finished = 0
        self._lock = threading.Lock()

        self.session = FlowSession(output_mode="csv", output=os.devnull)
        self.session.output_writer = _QueueWriter(self)
        self.sniffer = AsyncSniffer(
            iface=None if pcap else interface,
            offline=pcap,
            # a python filter instead of a BPF one, so libpcap / tcpdump need not be installed
            lfilter=lambda packet: IP in packet and (TCP_LAYER in packet or UDP in packet),
            prn=self.session.process,
            store=False,
        )
        self.started_at = time.time()

    @property
    def source(self) -> str:
        return f"pcap {self.pcap}" if self.pcap else f"interface {self.interface or 'default'}"

    def start(self) -> None:
        _start_periodic_gc(self.session)  # expires idle flows (CICFlowMeter's own timeouts)
        self.sniffer.start()

    def stop(self) -> None:
        try:
            self.sniffer.stop()
        except Exception:
            pass
        if hasattr(self.session, "_gc_stop"):
            self.session._gc_stop.set()

    def _add_finished(self, data: dict) -> None:
        data["_status"] = "done"
        with self._lock:
            self.finished.append(data)
            self.total_finished += 1

    @property
    def packets(self) -> int:
        return self.session.packets_count

    def snapshot(self) -> list[dict]:
        """Finished flows plus the features of the flows that are still open right now."""
        with self._lock:
            rows = list(self.finished)
        with self.session._lock:
            open_flows = list(self.session.flows.values())
        for flow in open_flows:
            try:
                data = flow.get_data()
            except Exception:  # the sniffer thread may be adding a packet to it
                continue
            data["_status"] = "open"
            rows.append(data)
        return rows


def to_model_features(rows: list[dict], feature_names: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """The same cleaning as research-mlids.ipynb, for flows from the python CICFlowMeter.

    Returns the feature table in the model's column order and the model features
    CICFlowMeter did not give (filled with 0).
    """
    frame = pd.DataFrame(rows)
    frame = frame.rename(columns={"cwr_flag_count": "cwe_flag_count"})  # a typo in the python port

    for column in frame.columns:
        if column.startswith(TIME_FEATURE_PREFIXES):
            frame[column] = pd.to_numeric(frame[column], errors="coerce") * 1e6

    # Java CICFlowMeter writes -1 when a direction never sent a TCP packet; the python port writes 0
    is_tcp = frame["protocol"] == TCP
    frame.loc[~is_tcp, "init_fwd_win_byts"] = -1
    frame.loc[~is_tcp | (frame["tot_bwd_pkts"] == 0), "init_bwd_win_byts"] = -1
    for column in ("init_fwd_win_byts", "init_bwd_win_byts"):
        frame[f"{column}_is_minus_one"] = (frame[column] == -1).astype(np.float32)

    missing = [name for name in feature_names if name not in frame.columns]
    features = frame.reindex(columns=feature_names).apply(pd.to_numeric, errors="coerce")
    features = features.replace([np.inf, -np.inf], np.nan).fillna(0).astype(np.float32)
    return features, missing
