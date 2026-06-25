"""
capture/interface_discovery.py
─────────────────────────────────────────────────────────────────────────────
Discovers the active default-route network interface on Windows.

Algorithm:
  1. Run `route print -4` via subprocess
  2. Find all 0.0.0.0/0.0.0.0 default routes
  3. Sort by metric ascending — lowest metric = preferred route
  4. Match interface IP to psutil interface name
  5. Tie-break: prefer Ethernet over Wi-Fi

Returns:
  InterfaceInfo(name, ip, metric, mac, npf_device)

Raises:
  RouteParseError       — route print output unreadable
  NoInterfaceFoundError — no default route or no psutil match
─────────────────────────────────────────────────────────────────────────────
"""

import re
import subprocess
import logging

from dataclasses import dataclass
from typing      import Optional

import psutil

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Exceptions
# ─────────────────────────────────────────────────────────────────────────────

class NoInterfaceFoundError(RuntimeError):
    """No usable default-route interface could be found."""

class RouteParseError(RuntimeError):
    """Failed to parse `route print -4` output."""


# ─────────────────────────────────────────────────────────────────────────────
# Result type
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class InterfaceInfo:
    """
    Describes the discovered active network interface.

    Attributes:
        name:       psutil/OS interface name  (e.g. "Wi-Fi", "Ethernet")
        ip:         IPv4 address              (e.g. "192.168.0.102")
        metric:     Route metric — lower = more preferred
        mac:        MAC address string        (e.g. "7c:2a:31:d3:d1:d2")
        npf_device: Filled by packet_capture.py — empty string until resolved
    """
    name:       str
    ip:         str
    metric:     int
    mac:        str         = ""
    npf_device: str         = ""

    def __str__(self) -> str:
        return (
            f"{self.name} | IP: {self.ip} | "
            f"MAC: {self.mac} | Metric: {self.metric}"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

ETHERNET_KEYWORDS = ["ethernet", "eth", "lan"]

# Virtual/non-physical adapters to skip even if they have an IP
EXCLUDED_KEYWORDS = [
    "loopback", "virtual", "bluetooth", "wi-fi direct",
    "wsl", "vmware", "docker", "hyperv", "vethernet",
]


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _run_route_print() -> str:
    """Run `route print -4` and return stdout. Raises RouteParseError on failure."""
    try:
        result = subprocess.run(
            ["route", "print", "-4"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode != 0:
            raise RouteParseError(
                f"`route print -4` failed (code {result.returncode}): "
                f"{result.stderr.strip()}"
            )
        return result.stdout
    except FileNotFoundError:
        raise RouteParseError("`route` command not found — Windows only.")
    except subprocess.TimeoutExpired:
        raise RouteParseError("`route print -4` timed out after 5 seconds.")


def _parse_default_routes(output: str) -> list:
    """
    Extract all 0.0.0.0/0.0.0.0 default routes from route print output.

    Returns list of dicts sorted by metric ascending:
      [{"interface_ip": str, "metric": int}, ...]
    """
    routes = []

    # Windows route table row:
    # Network Destination  Netmask      Gateway        Interface    Metric
    # 0.0.0.0              0.0.0.0      192.168.0.1    192.168.0.102  50
    pattern = re.compile(
        r"^\s*0\.0\.0\.0\s+"           # destination = 0.0.0.0
        r"0\.0\.0\.0\s+"               # netmask     = 0.0.0.0
        r"\d+\.\d+\.\d+\.\d+\s+"      # gateway     (captured but unused)
        r"(\d+\.\d+\.\d+\.\d+)\s+"    # interface IP → group 1
        r"(\d+)"                       # metric       → group 2
    )

    for line in output.splitlines():
        m = pattern.match(line)
        if m:
            routes.append({
                "interface_ip": m.group(1),
                "metric":       int(m.group(2)),
            })
            logger.debug(
                "Default route found: iface_ip=%s metric=%s",
                m.group(1), m.group(2)
            )

    routes.sort(key=lambda r: r["metric"])
    return routes


def _build_ip_to_iface_map() -> dict:
    """
    Map every IPv4 address → (psutil_name, mac) using psutil.

    Skips loopback and excluded adapter names.
    Returns: {"192.168.0.102": ("Wi-Fi", "7c:2a:31:d3:d1:d2"), ...}
    """
    ip_map = {}
    addrs  = psutil.net_if_addrs()

    for name, addr_list in addrs.items():
        name_lower = name.lower()

        # Skip excluded adapter types
        if any(kw in name_lower for kw in EXCLUDED_KEYWORDS):
            logger.debug("Skipping excluded interface: %s", name)
            continue

        mac = ""
        ipv4_addresses = []

        for addr in addr_list:
            if addr.family.name == "AF_LINK":
                mac = addr.address
            elif (
                addr.family.name == "AF_INET"
                and not addr.address.startswith("169.254")
                and not addr.address.startswith("127.")
            ):
                ipv4_addresses.append(addr.address)

        for ip in ipv4_addresses:
            ip_map[ip] = (name, mac)
            logger.debug("Mapped IP %s → %s (MAC: %s)", ip, name, mac)

    return ip_map


def _is_ethernet(name: str) -> bool:
    """Return True if the interface name looks like a physical Ethernet adapter."""
    lower = name.lower()
    return any(kw in lower for kw in ETHERNET_KEYWORDS)


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def find_active_interface(preferred: Optional[str] = None) -> InterfaceInfo:
    """
    Discover the active default-route network interface.

    Args:
        preferred: Optional interface name to prefer if it appears in the
                   candidate list (e.g. "Ethernet"). If None, lowest metric
                   wins with Ethernet tie-break.

    Returns:
        InterfaceInfo with name, ip, metric, mac populated.
        npf_device is left empty — filled by packet_capture.py.

    Raises:
        RouteParseError       — could not run or parse `route print -4`
        NoInterfaceFoundError — no default route or no psutil match found
    """
    logger.info("Running interface discovery via route print -4")

    output = _run_route_print()
    routes = _parse_default_routes(output)

    if not routes:
        raise NoInterfaceFoundError(
            "No default route (0.0.0.0/0.0.0.0) found in `route print -4`.\n"
            "Check your network connection."
        )

    ip_map = _build_ip_to_iface_map()

    # Build candidate list from routes that match a known psutil interface
    candidates = []
    for route in routes:
        iface_ip = route["interface_ip"]
        if iface_ip in ip_map:
            name, mac = ip_map[iface_ip]
            candidates.append(InterfaceInfo(
                name   = name,
                ip     = iface_ip,
                metric = route["metric"],
                mac    = mac,
            ))

    if not candidates:
        raise NoInterfaceFoundError(
            f"Default route(s) found but no matching psutil interface.\n"
            f"Route IPs: {[r['interface_ip'] for r in routes]}\n"
            f"Known IPs: {list(ip_map.keys())}"
        )

    # If caller expressed a preference, honour it
    if preferred:
        for c in candidates:
            if c.name.lower() == preferred.lower():
                logger.info("Using preferred interface: %s", c)
                return c

    # Sort: primary = metric (ascending), secondary = Ethernet before Wi-Fi
    candidates.sort(key=lambda c: (c.metric, 0 if _is_ethernet(c.name) else 1))

    selected = candidates[0]
    logger.info("Selected interface: %s", selected)
    return selected


def find_all_active_interfaces() -> list:
    """
    Return all interfaces that have a default route, sorted by metric.
    Useful for diagnostics and multi-interface scenarios.

    Returns:
        List of InterfaceInfo, sorted by metric ascending.
        Empty list if no default routes found (does not raise).
    """
    try:
        output = _run_route_print()
        routes = _parse_default_routes(output)
        ip_map = _build_ip_to_iface_map()
    except RouteParseError as exc:
        logger.warning("find_all_active_interfaces: %s", exc)
        return []

    results = []
    for route in routes:
        iface_ip = route["interface_ip"]
        if iface_ip in ip_map:
            name, mac = ip_map[iface_ip]
            results.append(InterfaceInfo(
                name   = name,
                ip     = iface_ip,
                metric = route["metric"],
                mac    = mac,
            ))

    return results