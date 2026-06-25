"""
capture/flow_sniffer.py
─────────────────────────────────────────────────────────────────────────────
Background sniffer that feeds TCP/UDP packets into FlowTracker and mirrors
FlowTracker's per-conversation records into core/state.py's shared state.

Follows project-standard lifecycle (threading.Event + daemon=True), same
pattern as capture/dns_sniffer.py. Runs its own independent sniff() session
(Option A — no shared capture loop needed for DNS vs flow tracking).

SNI EXTRACTION — folded into this existing loop, not a third session:
  SNI lives inside the TLS ClientHello, which is a TCP payload — i.e. data
  this loop already captures for every flow. Rather than open a third
  independent sniff() session (the literal trigger condition in the
  Option A note), SNI parsing is called inline, here, on packets this
  loop already has in hand. Net sniff() session count stays at 2
  (DNS + Flow) — no shared-capture-loop refactor was needed because
  there was nothing new to consolidate.

BRIDGING DECISIONS (documented so they're not re-derived later):

  KEY MAPPING — local→src, remote→dst:
    FlowTracker's canonical key always stores local_ip/local_port in the
    same slot regardless of packet direction. We preserve that by mapping
    local_ip->src_ip and remote_ip->dst_ip when calling state.make_flow_key().
    Since local_ip never changes mid-session, this produces the exact same
    canonical tuple FlowTracker already computed — no duplicate-flow bug is
    reintroduced at the state layer.

  ATTRIBUTION — SNI first, DNS fallback, set once and frozen:
    flow.domain is None only on a freshly created FlowTracker.FlowRecord.
    At that moment we try SNI first (HIGH confidence, per-flow only —
    never written to the shared state.dns_map, since CDN shared-IP hosts
    mean the same remote IP can carry different hostnames on different
    flows). If no SNI is found on this packet, we fall back to
    state.resolve_domain(remote_ip) (DNS map -> MEDIUM, else NONE). Either
    way, this only runs once per flow — matching state.py's "frozen after
    creation" design note.

  DUAL EXPIRY — intentionally independent:
    FlowTracker.ttl_seconds (120s) and state.FLOW_TIMEOUT_SECONDS (300s)
    are NOT synchronized. state's own cleanup thread already expires
    state.flows and merges into state.history — untouched here. We
    separately call tracker.expire_stale_flows() on our own interval
    purely to bound FlowTracker's *internal* _flows dict (it has no
    self-cleanup thread of its own). tracker._history is not consulted
    by anything and is not synced — it exists only as FlowTracker's own
    bookkeeping.
─────────────────────────────────────────────────────────────────────────────
"""

import logging
import threading

from scapy.all import sniff, IP, TCP, UDP, Raw

from capture.packet_capture import get_scapy_iface, get_capture_interface
from capture.sni_extractor  import extract_sni
from core.flow_tracker      import FlowTracker
from core.state             import (
    state,
    FlowRecord as StateFlowRecord,
    AttributionConfidence,
    make_flow_key,
)

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

FLOW_BPF_FILTER = "tcp or udp"   # flows are TCP/UDP only — matches FlowRecord.protocol
SCAPY_STORE     = False

TRACKER_TTL_SECONDS      = 120.0   # FlowTracker's own internal expiry (unrelated to state's)
TRACKER_CLEANUP_INTERVAL = 30.0    # how often we call tracker.expire_stale_flows()


# ─────────────────────────────────────────────────────────────────────────────
# Packet -> protocol helper
# ─────────────────────────────────────────────────────────────────────────────

def _protocol_name(packet) -> str | None:
    """Returns 'TCP', 'UDP', or None for anything else (e.g. ICMP)."""
    if packet.haslayer(TCP):
        return "TCP"
    if packet.haslayer(UDP):
        return "UDP"
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Bridge: FlowTracker.FlowRecord -> state.flows
# ─────────────────────────────────────────────────────────────────────────────

def _sync_flow_to_state(flow) -> None:
    """
    Push one FlowTracker.FlowRecord into state.flows.

    See module docstring "KEY MAPPING" — local->src, remote->dst keeps
    this key identical to FlowTracker's own canonical key.
    """
    key = make_flow_key(
        flow.local_ip, flow.local_port,
        flow.remote_ip, flow.remote_port,
        flow.protocol,
    )

    with state.flows_lock:
        record = state.flows.get(key)

        if record is None:
            record = StateFlowRecord(
                src_ip     = flow.local_ip,
                src_port   = flow.local_port,
                dst_ip     = flow.remote_ip,
                dst_port   = flow.remote_port,
                protocol   = flow.protocol,
                domain     = flow.domain or "",
                confidence = AttributionConfidence(flow.confidence),
            )
            state.flows[key] = record
            logger.debug(f"New state flow created: {key}")

        record.bytes_sent = flow.bytes_sent
        record.bytes_recv = flow.bytes_recv
        record.last_seen  = flow.last_seen


# ─────────────────────────────────────────────────────────────────────────────
# Monitor class
# ─────────────────────────────────────────────────────────────────────────────

class FlowSniffer:
    """
    Background thread that captures TCP/UDP packets, feeds them to a
    FlowTracker instance, attributes domain via SNI-then-DNS, and mirrors
    the results into core.state.state.

    Usage:
      flow_sniffer = FlowSniffer()
      flow_sniffer.start()   # launch background threads
      flow_sniffer.stop()    # clean shutdown + reset for restart
    """

    def __init__(self) -> None:
        local_ip = get_capture_interface().info.ip
        self._tracker = FlowTracker(local_ip=local_ip, ttl_seconds=TRACKER_TTL_SECONDS)

        self._stop_event     = threading.Event()
        self._thread          = None
        self._cleanup_thread  = None

    # ── Lifecycle ─────────────────────────────────────────────────────────

    def start(self) -> None:
        """Start the sniff thread and the tracker-cleanup thread. Double-start is a no-op."""
        if self._thread and self._thread.is_alive():
            return

        self._stop_event.clear()

        self._thread = threading.Thread(
            target=self._run, daemon=True, name="flow-sniffer",
        )
        self._thread.start()

        self._cleanup_thread = threading.Thread(
            target=self._cleanup_loop, daemon=True, name="flow-tracker-cleanup",
        )
        self._cleanup_thread.start()

    def stop(self) -> None:
        """Signal both threads to stop, wait up to 5s each, reset for clean restart."""
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5)
        if self._cleanup_thread:
            self._cleanup_thread.join(timeout=5)
        self._thread = None
        self._cleanup_thread = None

    # ── Internal: packet handler ─────────────────────────────────────────

    def _handle_packet(self, packet) -> None:
        """
        Scapy packet callback. Extracts 4-tuple + protocol + size,
        feeds FlowTracker, attributes domain once on first sight
        (SNI first, DNS fallback), then mirrors into state.flows.

        Malformed/unexpected packets are silently dropped — same
        defensive pattern as dns_sniffer._handle_packet.
        """
        try:
            if not packet.haslayer(IP):
                return

            protocol = _protocol_name(packet)
            if protocol is None:
                return

            ip_layer = packet[IP]
            l4       = packet[TCP] if protocol == "TCP" else packet[UDP]

            flow = self._tracker.add_packet(
                src_ip     = ip_layer.src,
                src_port   = int(l4.sport),
                dst_ip     = ip_layer.dst,
                dst_port   = int(l4.dport),
                protocol   = protocol,
                size_bytes = len(packet),
            )

            # Attribution — set initially at creation, then retried until resolved.
            # SNI has priority over DNS (per approved architecture decision).
            # If domain is currently None (new) or a raw IP (unresolved), we retry.
            current_domain = getattr(flow, "domain", None)
            is_unresolved  = current_domain is None or not any(c.isalpha() for c in current_domain)

            if is_unresolved:
                sni_hostname = None

                if protocol == "TCP" and packet.haslayer(Raw):
                    sni_hostname = extract_sni(bytes(packet[Raw].load))

                if sni_hostname:
                    flow.domain     = sni_hostname
                    flow.confidence = "HIGH"
                else:
                    domain, confidence = state.resolve_domain(flow.remote_ip)
                    flow.domain     = domain
                    flow.confidence = confidence.value

            _sync_flow_to_state(flow)

        except Exception:
            pass

    # ── Internal: sniff loop ─────────────────────────────────────────────

    def _run(self) -> None:
        """
        Runs Scapy's sniff() in a stop_filter loop, identical pattern to
        DNSSniffer._run(). Requires Administrator privileges on Windows.
        """
        print("[FlowSniffer] Starting — tracking TCP/UDP flows")

        try:
            sniff(
                iface       = get_scapy_iface(),
                filter      = FLOW_BPF_FILTER,
                prn         = self._handle_packet,
                store       = SCAPY_STORE,
                stop_filter = lambda _: self._stop_event.is_set(),
            )
        except PermissionError:
            print(
                "[FlowSniffer] ERROR: Permission denied.\n"
                "  Run your terminal / VS Code as Administrator (Windows)."
            )
        except Exception as exc:
            print(f"[FlowSniffer] ERROR: {exc}")

        print("[FlowSniffer] Stopped.")

    # ── Internal: bound FlowTracker's own memory ─────────────────────────

    def _cleanup_loop(self) -> None:
        """
        Periodically calls tracker.expire_stale_flows() so FlowTracker's
        internal _flows dict doesn't grow unbounded. Does NOT touch
        state.flows/state.history — state expires/merges those itself.
        """
        while not self._stop_event.is_set():
            self._stop_event.wait(TRACKER_CLEANUP_INTERVAL)
            if self._stop_event.is_set():
                break
            self._tracker.expire_stale_flows()