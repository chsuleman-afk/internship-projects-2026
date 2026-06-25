"""
capture/bandwidth.py
─────────────────────────────────────────────────────────────────────────────
Monitors per-interface bandwidth and writes live stats into shared state.

Lifecycle:
  monitor = BandwidthMonitor()
  monitor.start()    # launches background thread
  monitor.stop()     # signals clean shutdown, joins thread, resets for restart

Threading model:
  threading.Event + daemon=True (project standard — see core/state.py docs)
  _stop_event.wait(timeout) replaces time.sleep() so the thread wakes
  immediately on stop signal rather than waiting out the full poll interval.

Writes to:
  state.interfaces{}  — InterfaceStats per active adapter
─────────────────────────────────────────────────────────────────────────────
"""

import threading
import psutil

from core.state import state, InterfaceStats

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

POLL_INTERVAL = 1.0     # seconds between bandwidth samples

# Adapter name substrings we never want to monitor.
# Matched case-insensitively against the interface name.
EXCLUDED_KEYWORDS = [
    "loopback",
    "lo",
    "veth",
    "docker",
    "wsl",
    "bluetooth",
    "virtual",
    "vmware",
    "hyperv",
    "local area connection*",
]


# ─────────────────────────────────────────────────────────────────────────────
# Interface detection
# ─────────────────────────────────────────────────────────────────────────────

def get_active_interfaces() -> list:
    """
    Auto-detect real active network interfaces.

    Rules:
      - Interface must be marked UP by the OS
      - Must have at least one real IPv4 address
        (169.254.x.x link-local addresses are excluded)
      - Name must not match any EXCLUDED_KEYWORDS

    Returns a list of interface name strings.
    Raises RuntimeError if no active interfaces are found.
    """
    active   = []
    io_stats = psutil.net_io_counters(pernic=True)
    addrs    = psutil.net_if_addrs()
    if_stats = psutil.net_if_stats()

    for iface in io_stats:
        # Must be UP
        if iface in if_stats and not if_stats[iface].isup:
            continue

        # Must not match exclusion list
        iface_lower = iface.lower()
        if any(kw in iface_lower for kw in EXCLUDED_KEYWORDS):
            continue

        # Must have a real IPv4 address
        has_ipv4 = any(
            addr.family.name == "AF_INET"
            and not addr.address.startswith("169.254")
            for addr in addrs.get(iface, [])
        )
        if not has_ipv4:
            continue

        active.append(iface)

    if not active:
        raise RuntimeError(
            "No active network interfaces found. "
            "Check your connection and run as Administrator."
        )

    return active


# ─────────────────────────────────────────────────────────────────────────────
# Monitor class
# ─────────────────────────────────────────────────────────────────────────────

class BandwidthMonitor:
    """
    Background thread that polls psutil every POLL_INTERVAL seconds and
    writes per-interface bandwidth statistics into shared state.

    Usage:
        monitor = BandwidthMonitor()
        monitor.start()
        # ... main loop reads from state.interfaces ...
        monitor.stop()
    """

    def __init__(self) -> None:
        self._stop_event = threading.Event()
        self._thread = None

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def start(self) -> None:
        """
        Start the background polling thread.
        Double-start is silently ignored — no ghost threads.
        """
        if self._thread and self._thread.is_alive():
            return

        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            daemon=True,
            name="bandwidth-monitor",
        )
        self._thread.start()

    def stop(self) -> None:
        """
        Signal the thread to stop and wait for it to exit (up to 5 seconds).
        Resets internal thread reference so the monitor can be restarted cleanly.
        """
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5)
        self._thread = None

    # ── Internal loop ─────────────────────────────────────────────────────────

    def _run(self) -> None:
        """
        Main polling loop.
        Uses _stop_event.wait(timeout) instead of time.sleep() so the thread
        wakes immediately when stop() is called.
        """
        try:
            interfaces = get_active_interfaces()
        except RuntimeError as exc:
            print(f"[BandwidthMonitor] {exc}")
            return

        print(f"[BandwidthMonitor] Active interfaces: {interfaces}")

        # Seed baseline (for session totals) and first sample (for speed deltas)
        baseline_stats = psutil.net_io_counters(pernic=True)
        prev_stats     = baseline_stats

        # Wait one full interval before first calculation
        if self._stop_event.wait(timeout=POLL_INTERVAL):
            return

        while not self._stop_event.is_set():
            curr_stats = psutil.net_io_counters(pernic=True)

            with state.interfaces_lock:
                for iface in interfaces:
                    if iface not in prev_stats or iface not in curr_stats or iface not in baseline_stats:
                        continue

                    prev = prev_stats[iface]
                    curr = curr_stats[iface]
                    base = baseline_stats[iface]

                    bytes_recv_delta = max(0, curr.bytes_recv - prev.bytes_recv)
                    bytes_sent_delta = max(0, curr.bytes_sent - prev.bytes_sent)

                    state.interfaces[iface] = InterfaceStats(
                        download_speed_mbps = (bytes_recv_delta / POLL_INTERVAL) / (1024 * 1024),
                        upload_speed_mbps   = (bytes_sent_delta / POLL_INTERVAL) / (1024 * 1024),
                        total_recv_mb       =  max(0, curr.bytes_recv - base.bytes_recv) / (1024 * 1024),
                        total_sent_mb       =  max(0, curr.bytes_sent - base.bytes_sent) / (1024 * 1024),
                    )

            prev_stats = curr_stats
            self._stop_event.wait(timeout=POLL_INTERVAL)