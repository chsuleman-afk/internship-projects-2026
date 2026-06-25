"""
capture/dns_sniffer.py
─────────────────────────────────────────────────────────────────────────────
Sniffs DNS response packets (UDP/TCP port 53) and writes IP→domain mappings
into shared state (state.dns_map).

Lifecycle:
  Follows project-standard threading pattern (threading.Event + daemon=True).
  See capture/bandwidth.py for pattern documentation.

Writes to:
  state.dns_map{}  — DNSRecord per resolved IP address

Known limitations (documented per design review):
  LAST_WRITE_WINS:
    When two domains resolve to the same IP (CDN shared-IP case), the most
    recently observed DNS response overwrites the previous mapping. This is
    acceptable because SNI extraction (Step 2b) is the authoritative source
    for shared-IP attribution. DNS is a fallback hint only.

  MIN_DNS_TTL:
    Some DNS responses carry TTL=0 ("do not cache"). We floor the effective
    TTL to MIN_DNS_TTL seconds so the entry survives long enough for
    flow_tracker to consume it. This value is a configuration point —
    raise it if entries expire before flows are created on slow networks.

  DoH BLIND SPOT:
    DNS queries sent via DNS-over-HTTPS (Chrome, Firefox defaults) are
    encrypted and invisible to this sniffer. Mitigation: SNI extraction
    (Step 2b) covers the majority of HTTPS traffic regardless of DoH.
─────────────────────────────────────────────────────────────────────────────
"""

import time
import threading

from scapy.all import sniff, DNS, DNSRR, DNSQR
from capture.packet_capture import get_scapy_iface

from core.state import (
    state,
    DNSRecord,
    DNSEntryState,
)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

# CONFIGURATION POINT — minimum TTL floor in seconds.
# DNS responses with TTL < MIN_DNS_TTL are stored with this value instead.
# Prevents TTL=0 records from expiring before flow_tracker consumes them.
MIN_DNS_TTL: int = 10

# BPF filter — capture only DNS traffic (port 53, UDP and TCP)
DNS_BPF_FILTER: str = "port 53"

# Scapy store=False avoids accumulating packets in memory
SCAPY_STORE: bool = False


# ─────────────────────────────────────────────────────────────────────────────
# DNS record writer
# ─────────────────────────────────────────────────────────────────────────────

def _write_dns_record(ip: str, domain: str, ttl: int) -> None:
    """
    Write a single IP→domain mapping into state.dns_map.

    Args:
        ip:     Resolved IP address string (IPv4 or IPv6).
        domain: Fully-qualified domain name, trailing dot stripped.
        ttl:    TTL from DNS answer record (seconds). Floored to MIN_DNS_TTL.

    Thread-safe — acquires state.dns_lock internally.

    KNOWN LIMITATION — LAST_WRITE_WINS:
        If a second domain resolves to the same IP after this write, that
        later write will overwrite this entry. SNI extraction resolves
        shared-IP ambiguity at flow creation time.
    """
    effective_ttl = max(ttl, MIN_DNS_TTL)
    now           = time.time()

    record = DNSRecord(
        domain        = domain,
        ttl           = effective_ttl,
        expires_at    = now + effective_ttl,
        state         = DNSEntryState.FRESH,
        grace_deadline= None,
    )

    with state.dns_lock:
        state.dns_map[ip] = record


# ─────────────────────────────────────────────────────────────────────────────
# Packet handler
# ─────────────────────────────────────────────────────────────────────────────

def _handle_packet(packet) -> None:
    """
    Scapy packet callback — called for every captured DNS packet.

    Processes only DNS responses (QR=1) that contain answer records.
    Extracts A (IPv4) and AAAA (IPv6) records and writes them to dns_map.
    CNAME records are skipped — only terminal address records are stored.

    Malformed or unexpected packets are silently dropped to keep the
    sniffer thread alive under all traffic conditions.
    """
    try:
        # Must have a DNS layer
        if not packet.haslayer(DNS):
            return

        dns = packet[DNS]

        # QR=1 means response; QR=0 is a query — we only want responses
        if dns.qr != 1:
            return

        # Must have at least one answer record
        if dns.ancount == 0 or dns.an is None:
            return

        # Extract the queried domain name from the question section
        if dns.qd is None:
            return

        domain_raw = dns.qd.qname
        if isinstance(domain_raw, bytes):
            domain_raw = domain_raw.decode("utf-8", errors="replace")

        # Strip trailing dot from FQDN  (e.g. "youtube.com." → "youtube.com")
        domain = domain_raw.rstrip(".")

        if not domain:
            return

        # Walk all answer records
        record = dns.an
        while record is not None:
            rtype = record.type

            # A record — IPv4
            if rtype == 1:
                ip  = record.rdata
                ttl = record.ttl
                if isinstance(ip, bytes):
                    ip = ip.decode("utf-8", errors="replace")
                _write_dns_record(str(ip), domain, int(ttl))

            # AAAA record — IPv6
            elif rtype == 28:
                ip  = record.rdata
                ttl = record.ttl
                if isinstance(ip, bytes):
                    ip = ip.decode("utf-8", errors="replace")
                _write_dns_record(str(ip), domain, int(ttl))

            # CNAME — skip, not an address record
            # Other record types (MX, TXT, NS, SOA) — skip

            # Advance to next record in the chain
            record = record.payload if hasattr(record, "payload") else None
            if record is not None and not isinstance(record, DNSRR):
                break

    except Exception:
        # Never let a malformed packet crash the sniffer thread
        pass


# ─────────────────────────────────────────────────────────────────────────────
# Monitor class
# ─────────────────────────────────────────────────────────────────────────────

class DNSSniffer:
    """
    Background thread that captures DNS response packets and populates
    state.dns_map with IP→domain mappings.

    Follows project-standard lifecycle:
      sniffer = DNSSniffer()
      sniffer.start()   # launch background thread
      sniffer.stop()    # clean shutdown + thread reset for restart
    """

    def __init__(self) -> None:
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def start(self) -> None:
        """
        Start DNS sniffing thread.
        Double-start is silently ignored — no ghost threads.
        """
        if self._thread and self._thread.is_alive():
            return

        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            daemon=True,
            name="dns-sniffer",
        )
        self._thread.start()

    def stop(self) -> None:
        """
        Signal thread to stop, wait up to 5 seconds, reset for clean restart.
        """
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5)
        self._thread = None

    # ── Internal loop ─────────────────────────────────────────────────────────

    def _run(self) -> None:
        """
        Runs Scapy's sniff() in a stop_filter loop.
        sniff() is blocking — stop_filter is checked after each packet
        so the thread exits promptly when stop() is called.

        Note: Requires Administrator / root privileges for raw socket access.
        On Windows: run VS Code / terminal as Administrator.
        On Linux:   run with sudo or set CAP_NET_RAW capability.
        """
        print("[DNSSniffer] Starting — capturing DNS traffic on port 53")

        try:
            sniff(
              iface      = get_scapy_iface(),
              filter     = DNS_BPF_FILTER,
              prn        = _handle_packet,
              store      = SCAPY_STORE,
              stop_filter= lambda _: self._stop_event.is_set(),
           )
        except PermissionError:
            print(
                "[DNSSniffer] ERROR: Permission denied.\n"
                "  Run your terminal / VS Code as Administrator (Windows)\n"
                "  or with sudo (Linux) to capture raw packets."
            )
        except Exception as exc:
            print(f"[DNSSniffer] ERROR: {exc}")

        print("[DNSSniffer] Stopped.")