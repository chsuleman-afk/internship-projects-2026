"""
capture/process_mapper.py
─────────────────────────────────────────────────────────────────────────────
Background poller that maps local TCP/UDP ports to the owning process,
using psutil.net_connections(), and writes process/pid onto matching
state.flows entries.

NOT a packet sniffer — no sniff() session, no scapy. This is the first
state-populating module that reads the OS connection table instead of
the wire. Kept as its own independent lifecycle (own thread, own timer),
same start()/stop() pattern as BandwidthMonitor/DNSSniffer/FlowSniffer,
because its data source and update cadence are unrelated to packet
capture entirely.

Writes to:
  state.flows[*].process, state.flows[*].pid
  (fields already existed on FlowRecord — no schema change)

DESIGN NOTE — not frozen like domain/confidence:
  state.py's "set once, frozen after creation" rule applies to
  domain/confidence (attribution sources that are expensive/ambiguous to
  re-derive). process/pid are cheap to re-derive and the OS ground truth
  can legitimately change full lifecycle. We update them on every poll
  rather than freezing on first match, so a flow self-heals if an early
  poll matched the wrong/stale process.

KNOWN LIMITATIONS:
  - Port reuse race: a local port can close and be reassigned to a
    different process between polls. At POLL_INTERVAL_SECONDS this is a
    narrow window; flagged, not fixed, same spirit as DNS's documented
    LAST_WRITE_WINS limitation.
  - UDP mapping is less reliable than TCP on Windows depending on OS
    version/psutil version — some UDP flows (including most QUIC) may
    simply never get a process match. Acceptable; not a blocker.
  - psutil.Process(pid).name() can raise AccessDenied for some
    protected/system processes even when running as Administrator —
    caught per-process so it never kills the polling loop.
─────────────────────────────────────────────────────────────────────────────
"""

import logging
import socket
import threading

import psutil

from core.state import state

logger = logging.getLogger(__name__)

POLL_INTERVAL_SECONDS = 2.0

_SOCK_TYPE_TO_PROTOCOL = {
    socket.SOCK_STREAM: "TCP",
    socket.SOCK_DGRAM:  "UDP",
}


def _build_port_to_process_map() -> dict:
    """
    Returns { (protocol, local_port): (process_name, pid) } built from the
    current OS connection table.

    Filters applied, and why:
      - pid is None or pid == 0: pid 0 resolves to "System Idle Process"
        on Windows and never legitimately owns a real traffic-generating
        flow. Skipping pid is None alone was insufficient — pid can be
        the literal integer 0, which passes that check.
      - Keyed by (protocol, port), not bare port: TCP and UDP can reuse
        the same port number independently. A bare-port key let an
        unrelated UDP/TCP entry silently overwrite the correct match.
      - TCP entries must be ESTABLISHED: stale TIME_WAIT/CLOSE_WAIT/LISTEN
        sockets are still returned by net_connections() and could win the
        dict-insertion race against the real, active connection on the
        same port. UDP has no equivalent connected state in psutil
        (always CONN_NONE), so this filter only applies to TCP.

    Entries whose process name can't be resolved (AccessDenied /
    NoSuchProcess — process exited mid-poll) are skipped.
    """
    port_map: dict = {}

    try:
        connections = psutil.net_connections(kind="inet")
    except (psutil.AccessDenied, OSError) as exc:
        logger.warning("Could not read connection table: %s", exc)
        return port_map

    for conn in connections:
        if not conn.laddr or conn.pid is None or conn.pid == 0:
            continue

        protocol = _SOCK_TYPE_TO_PROTOCOL.get(conn.type)
        if protocol is None:
            continue

        if protocol == "TCP" and conn.status != psutil.CONN_ESTABLISHED:
            continue

        try:
            process_name = psutil.Process(conn.pid).name()
        except (psutil.AccessDenied, psutil.NoSuchProcess):
            continue

        key = (protocol, conn.laddr.port)
        port_map[key] = (process_name, conn.pid)

    return port_map


def _apply_port_map_to_flows(port_map: dict) -> None:
    """
    Walks state.flows and fills process/pid for any flow whose
    (protocol, src_port) matches an entry in port_map. Updated every
    poll (not frozen) — see module docstring "DESIGN NOTE".
    """
    with state.flows_lock:
        for flow in state.flows.values():
            match = port_map.get((flow.protocol, flow.src_port))
            if match is not None:
                flow.process, flow.pid = match


class ProcessMapper:
    """
    Background thread that periodically maps local ports to owning
    processes and writes the result onto state.flows.

    Usage:
      mapper = ProcessMapper()
      mapper.start()
      mapper.stop()
    """

    def __init__(self) -> None:
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    # ── Lifecycle ─────────────────────────────────────────────────────────

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return

        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run, daemon=True, name="process-mapper",
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5)
        self._thread = None

    # ── Internal loop ─────────────────────────────────────────────────────

    def _run(self) -> None:
        print("[ProcessMapper] Starting — mapping ports to processes")

        while not self._stop_event.is_set():
            try:
                port_map = _build_port_to_process_map()
                _apply_port_map_to_flows(port_map)
            except Exception as exc:
                logger.warning("ProcessMapper poll failed: %s", exc)

            self._stop_event.wait(POLL_INTERVAL_SECONDS)

        print("[ProcessMapper] Stopped.")