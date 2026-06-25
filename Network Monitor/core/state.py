"""
core/state.py
─────────────────────────────────────────────────────────────────────────────
Central shared state for the network traffic analyzer.

[... unchanged module docstring sections from the original file omitted
here for brevity in this diff-context comment — paste this file in whole,
it is the complete, working file ...]
─────────────────────────────────────────────────────────────────────────────
"""

import time
import threading

from dataclasses import dataclass, field
from enum         import Enum
from typing       import Dict, Optional, Tuple


FLOW_TIMEOUT_SECONDS = 300
DNS_GRACE_PERIOD_SECONDS = 60
CLEANUP_INTERVAL_SECONDS = 60


class AttributionConfidence(Enum):
    HIGH   = "HIGH"
    MEDIUM = "MEDIUM"
    LOW    = "LOW"
    NONE   = "NONE"


class DNSEntryState(Enum):
    FRESH   = "FRESH"
    STALE   = "STALE"
    EXPIRED = "EXPIRED"


@dataclass
class InterfaceStats:
    download_speed_mbps: float = 0.0
    upload_speed_mbps:   float = 0.0
    total_recv_mb:       float = 0.0
    total_sent_mb:       float = 0.0


@dataclass
class DNSRecord:
    domain:     str
    expires_at: float
    ttl:        int
    state:      DNSEntryState = DNSEntryState.FRESH
    grace_deadline: Optional[float] = None


@dataclass
class FlowRecord:
    src_ip:     str
    src_port:   int
    dst_ip:     str
    dst_port:   int
    protocol:   str

    domain:     str                   = ""
    confidence: AttributionConfidence = AttributionConfidence.NONE

    process:    str                   = ""
    pid:        Optional[int]         = None

    bytes_recv: int                   = 0
    bytes_sent: int                   = 0

    first_seen: float                 = field(default_factory=time.time)
    last_seen:  float                 = field(default_factory=time.time)


@dataclass
class HistoryRecord:
    """
    Permanent byte accumulator. Originally per-domain only; now also used,
    unchanged, as the value type for the new per-(process, domain) history
    map below — no new fields needed, this dataclass already had exactly
    the two numbers we need.
    """
    total_recv_mb: float = 0.0
    total_sent_mb: float = 0.0


FlowKey = Tuple[str, int, str, int, str]

def make_flow_key(
    src_ip: str, src_port: int, dst_ip: str, dst_port: int, protocol: str,
) -> FlowKey:
    return (src_ip, src_port, dst_ip, dst_port, protocol.upper())


# Key for the new process+domain history map — see NetworkState.__init__
ProcessDomainKey = Tuple[str, str]   # (process_name, domain_or_ip)


class NetworkState:
    """
    Single shared-state object. One instance is created at startup and
    imported by every module.
    """

    def __init__(self) -> None:
        self.interfaces: Dict[str, InterfaceStats] = {}
        self.interfaces_lock = threading.RLock()

        self.dns_map: Dict[str, DNSRecord] = {}
        self.dns_lock = threading.RLock()

        self.flows: Dict[FlowKey, FlowRecord] = {}
        self.flows_lock = threading.RLock()

        # Existing domain-only permanent ledger — unchanged, still the
        # source for get_domain_totals() and all existing readers.
        self.history: Dict[str, HistoryRecord] = {}

        # NEW — permanent ledger keyed by (process, domain), so expired
        # flows keep their app attribution forever, not just their domain.
        # Reuses the existing HistoryRecord dataclass (no new fields).
        # Shares history_lock with self.history — same write path
        # (_merge_flow_to_history), same low contention profile, no need
        # for a second lock.
        self.process_domain_history: Dict[ProcessDomainKey, HistoryRecord] = {}

        self.history_lock = threading.RLock()

        self.session_start: float = time.time()

        self._start_cleanup_thread()


    def resolve_domain(self, dst_ip: str) -> Tuple[str, AttributionConfidence]:
        with self.dns_lock:
            record = self.dns_map.get(dst_ip)
            if record and record.state != DNSEntryState.EXPIRED:
                return record.domain, AttributionConfidence.MEDIUM
        return dst_ip, AttributionConfidence.NONE


    def get_domain_totals(self) -> Dict[str, dict]:
        """Unchanged — still reads self.history (domain-only) + live flows."""
        totals: Dict[str, dict] = {}

        with self.history_lock:
            for domain, rec in self.history.items():
                totals[domain] = {
                    "recv_mb":    rec.total_recv_mb,
                    "sent_mb":    rec.total_sent_mb,
                    "confidence": AttributionConfidence.NONE,
                    "processes":  set(),
                }

        with self.flows_lock:
            for flow in self.flows.values():
                key = flow.domain or flow.dst_ip
                if key not in totals:
                    totals[key] = {
                        "recv_mb":    0.0,
                        "sent_mb":    0.0,
                        "confidence": AttributionConfidence.NONE,
                        "processes":  set(),
                    }
                totals[key]["recv_mb"] += flow.bytes_recv / (1024 * 1024)
                totals[key]["sent_mb"] += flow.bytes_sent / (1024 * 1024)
                totals[key]["processes"].add(flow.process or "unknown")

                current = totals[key]["confidence"]
                if flow.confidence.value == "HIGH":
                    totals[key]["confidence"] = AttributionConfidence.HIGH
                elif flow.confidence.value == "MEDIUM" and current.value != "HIGH":
                    totals[key]["confidence"] = AttributionConfidence.MEDIUM
                elif flow.confidence.value == "LOW" and current.value == "NONE":
                    totals[key]["confidence"] = AttributionConfidence.LOW

        return totals


    def get_process_domain_totals(self) -> Dict[Tuple[str, str], dict]:
        """
        NEW — cumulative (live + historical) totals keyed by (process, domain).
        This is the read path the dashboard now uses so named traffic never
        disappears from view once a flow expires.

        Returns:
          {
            ("chrome.exe", "github.com"): {"recv_mb": float, "sent_mb": float},
            ...
          }
        """
        totals: Dict[Tuple[str, str], dict] = {}

        with self.history_lock:
            for key, rec in self.process_domain_history.items():
                totals[key] = {
                    "recv_mb": rec.total_recv_mb,
                    "sent_mb": rec.total_sent_mb,
                }

        with self.flows_lock:
            for flow in self.flows.values():
                proc_key = flow.process or "unknown"
                domain   = flow.domain or flow.dst_ip
                key = (proc_key, domain)

                if key not in totals:
                    totals[key] = {"recv_mb": 0.0, "sent_mb": 0.0}

                totals[key]["recv_mb"] += flow.bytes_recv / (1024 * 1024)
                totals[key]["sent_mb"] += flow.bytes_sent / (1024 * 1024)

        return totals


    def get_process_totals(self) -> Dict[str, dict]:
        totals: Dict[str, dict] = {}
        with self.flows_lock:
            for flow in self.flows.values():
                proc = flow.process or "unknown"
                if proc not in totals:
                    totals[proc] = {"recv_mb": 0.0, "sent_mb": 0.0, "domains": set()}
                totals[proc]["recv_mb"] += flow.bytes_recv / (1024 * 1024)
                totals[proc]["sent_mb"] += flow.bytes_sent / (1024 * 1024)
                totals[proc]["domains"].add(flow.domain or flow.dst_ip)
        return totals


    def get_protocol_totals(self) -> Dict[str, dict]:
        totals: Dict[str, dict] = {}
        with self.flows_lock:
            for flow in self.flows.values():
                proto = flow.protocol
                if proto not in totals:
                    totals[proto] = {"recv_mb": 0.0, "sent_mb": 0.0}
                totals[proto]["recv_mb"] += flow.bytes_recv / (1024 * 1024)
                totals[proto]["sent_mb"] += flow.bytes_sent / (1024 * 1024)
        return totals


    def get_session_uptime(self) -> str:
        elapsed = int(time.time() - self.session_start)
        h, rem  = divmod(elapsed, 3600)
        m, s    = divmod(rem, 60)
        return f"{h:02d}:{m:02d}:{s:02d}"


    def _start_cleanup_thread(self) -> None:
        t = threading.Thread(target=self._cleanup_loop, daemon=True, name="state-cleanup")
        t.start()


    def _cleanup_loop(self) -> None:
        while True:
            time.sleep(CLEANUP_INTERVAL_SECONDS)
            self._expire_dns()
            self._expire_flows()


    def _expire_dns(self) -> None:
        now = time.time()
        to_delete = []
        with self.dns_lock:
            for ip, record in self.dns_map.items():
                if record.state == DNSEntryState.FRESH and now > record.expires_at:
                    record.state = DNSEntryState.STALE
                    record.grace_deadline = now + DNS_GRACE_PERIOD_SECONDS
                elif record.state == DNSEntryState.STALE:
                    if record.grace_deadline and now > record.grace_deadline:
                        record.state = DNSEntryState.EXPIRED
                        to_delete.append(ip)
            for ip in to_delete:
                del self.dns_map[ip]


    def _expire_flows(self) -> None:
        now        = time.time()
        to_delete  = []
        with self.flows_lock:
            for key, flow in self.flows.items():
                if now - flow.last_seen > FLOW_TIMEOUT_SECONDS:
                    to_delete.append(key)
            for key in to_delete:
                flow = self.flows.pop(key)
                self._merge_flow_to_history(flow)


    def _merge_flow_to_history(self, flow: FlowRecord) -> None:
        """
        Merge an expiring flow's bytes into the permanent history ledgers.

        UPDATED: now writes to BOTH:
          - self.history[domain]                        (existing, unchanged)
          - self.process_domain_history[(process, domain)]  (NEW)

        Both writes happen under the same history_lock acquisition, so an
        expiring flow's bytes land in both ledgers atomically — no window
        where one is updated and the other isn't.
        """
        domain   = flow.domain or flow.dst_ip
        proc_key = flow.process or "unknown"

        with self.history_lock:
            if domain not in self.history:
                self.history[domain] = HistoryRecord()
            self.history[domain].total_recv_mb += flow.bytes_recv / (1024 * 1024)
            self.history[domain].total_sent_mb += flow.bytes_sent / (1024 * 1024)

            pd_key = (proc_key, domain)
            if pd_key not in self.process_domain_history:
                self.process_domain_history[pd_key] = HistoryRecord()
            self.process_domain_history[pd_key].total_recv_mb += flow.bytes_recv / (1024 * 1024)
            self.process_domain_history[pd_key].total_sent_mb += flow.bytes_sent / (1024 * 1024)


state = NetworkState()