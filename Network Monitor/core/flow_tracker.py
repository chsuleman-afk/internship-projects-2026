# core/flow_tracker.py

import time
import logging
import threading
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────
# Custom Exceptions
# ─────────────────────────────────────────

class LocalIPNotSetError(Exception):
    """FlowTracker used before local_ip was configured"""


# ─────────────────────────────────────────
# Flow Record
# ─────────────────────────────────────────

@dataclass
class FlowRecord:
    """
    One bidirectional conversation between
    local machine and a single remote endpoint:port.
    """
    local_ip    : str
    local_port  : int
    remote_ip   : str
    remote_port : int
    protocol    : str

    bytes_sent  : int = 0
    bytes_recv  : int = 0
    packets_sent: int = 0
    packets_recv: int = 0

    first_seen  : float = field(default_factory=time.time)
    last_seen   : float = field(default_factory=time.time)

    domain      : str | None = None
    confidence  : str = "NONE"  # HIGH|MEDIUM|LOW|NONE

    @property
    def total_bytes(self) -> int:
        return self.bytes_sent + self.bytes_recv

    @property
    def is_expired(self, ttl_seconds: float = 120.0) -> bool:
        return (time.time() - self.last_seen) > ttl_seconds


# ─────────────────────────────────────────
# Flow Tracker
# ─────────────────────────────────────────

class FlowTracker:
    """
    Tracks per-conversation byte/packet counts.

    Responsibilities:
        → Resolve local_ip once
        → Compute remote_ip/remote_port per packet
        → Build canonical flow key (direction-independent)
        → Accumulate bytes_sent / bytes_recv correctly
        → Expire stale flows, preserving history

    Does NOT:
        → Capture packets itself
        → Resolve DNS / SNI (caller attaches domain)
        → Display anything
    """

    def __init__(self, local_ip: str, ttl_seconds: float = 120.0):
        """
        Args:
            local_ip: This machine's IP, from InterfaceInfo.
                       Required up front — no auto-detection
                       here, to avoid duplicating discovery logic.
            ttl_seconds: Flow inactivity timeout before expiry.
        """
        if not local_ip:
            raise LocalIPNotSetError(
                "FlowTracker requires a non-empty local_ip"
            )

        self._local_ip    = local_ip
        self._ttl_seconds = ttl_seconds
        self._flows: dict[tuple, FlowRecord] = {}
        self._history: list[FlowRecord] = []
        self._lock = threading.Lock()

        logger.info(f"FlowTracker initialized, local_ip={local_ip}")

    # ─────────────────────────────────────
    # Internal: direction + canonical key
    # ─────────────────────────────────────

    def _resolve_direction(
        self, src_ip, src_port, dst_ip, dst_port
    ) -> tuple[str, int, int, bool]:
        """
        Determines remote endpoint and direction.

        Returns:
            (remote_ip, remote_port, local_port, is_outbound)

        Raises nothing — if neither src nor dst matches
        local_ip (shouldn't happen on a correctly-filtered
        capture), we treat dst as remote and log a warning,
        rather than silently mis-attributing.
        """
        if src_ip == self._local_ip:
            return dst_ip, dst_port, src_port, True   # outbound

        if dst_ip == self._local_ip:
            return src_ip, src_port, dst_port, False  # inbound

        logger.warning(
            f"Packet matches neither local_ip as src nor dst "
            f"(src={src_ip}, dst={dst_ip}, local={self._local_ip}). "
            f"Defaulting to dst as remote."
        )
        return dst_ip, dst_port, src_port, True

    def _make_key(
        self, local_port, remote_ip, remote_port, protocol
    ) -> tuple:
        """
        Canonical key — identical for both directions
        of the same conversation, because local_ip is
        constant and we always store it in the same slot.
        """
        return (self._local_ip, local_port, remote_ip, remote_port, protocol)

    # ─────────────────────────────────────
    # Public: ingest a packet
    # ─────────────────────────────────────

    def add_packet(
        self,
        src_ip: str,
        src_port: int,
        dst_ip: str,
        dst_port: int,
        protocol: str,
        size_bytes: int,
    ) -> FlowRecord:
        """
        Records one packet against its flow.
        Creates the flow if it doesn't exist yet.

        Returns:
            The updated FlowRecord (for attribution, e.g.
            attaching a domain right after creation).
        """
        remote_ip, remote_port, local_port, is_outbound = (
            self._resolve_direction(src_ip, src_port, dst_ip, dst_port)
        )

        key = self._make_key(local_port, remote_ip, remote_port, protocol)

        with self._lock:
            flow = self._flows.get(key)

            if flow is None:
                flow = FlowRecord(
                    local_ip    = self._local_ip,
                    local_port  = local_port,
                    remote_ip   = remote_ip,
                    remote_port = remote_port,
                    protocol    = protocol,
                )
                self._flows[key] = flow
                logger.debug(f"New flow created: {key}")

            if is_outbound:
                flow.bytes_sent   += size_bytes
                flow.packets_sent += 1
            else:
                flow.bytes_recv   += size_bytes
                flow.packets_recv += 1

            flow.last_seen = time.time()

        return flow

    # ─────────────────────────────────────
    # Public: expiry
    # ─────────────────────────────────────

    def expire_stale_flows(self) -> list[FlowRecord]:
        """
        Moves flows inactive longer than ttl_seconds
        into history. Returns the expired flows.
        """
        now = time.time()
        expired = []

        with self._lock:
            stale_keys = [
                k for k, f in self._flows.items()
                if (now - f.last_seen) > self._ttl_seconds
            ]
            for k in stale_keys:
                flow = self._flows.pop(k)
                self._history.append(flow)
                expired.append(flow)

        if expired:
            logger.info(f"Expired {len(expired)} stale flow(s)")

        return expired

    # ─────────────────────────────────────
    # Public: read access
    # ─────────────────────────────────────

    def get_active_flows(self) -> list[FlowRecord]:
        with self._lock:
            return list(self._flows.values())

    def get_history(self) -> list[FlowRecord]:
        with self._lock:
            return list(self._history)