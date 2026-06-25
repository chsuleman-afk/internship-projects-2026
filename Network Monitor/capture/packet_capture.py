"""
capture/packet_capture.py
─────────────────────────────────────────────────────────────────────────────
Resolves the active interface to a Scapy/NPF device name and provides
a single source of truth for all sniffers (dns_sniffer, sni_extractor,
quic_parser).

Separation of concerns:
  interface_discovery.py — finds the interface (route table + psutil)
  packet_capture.py      — resolves NPF device + exposes capture interface

Exceptions:
  NPFMatchError          — interface found but no NPF device matched
  CapturePermissionError — Npcap/Scapy raised a permission error
  CaptureStartError      — any other Scapy startup failure
─────────────────────────────────────────────────────────────────────────────
"""

import logging
from dataclasses import dataclass
from typing      import Optional

from capture.interface_discovery import (
    InterfaceInfo,
    find_active_interface,
    NoInterfaceFoundError,
    RouteParseError,
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Exceptions
# ─────────────────────────────────────────────────────────────────────────────

class NPFMatchError(RuntimeError):
    """Interface discovered but could not be matched to an NPF device."""

class CapturePermissionError(RuntimeError):
    """Npcap/Scapy refused access — run as Administrator."""

class CaptureStartError(RuntimeError):
    """Scapy failed to start capture for an unexpected reason."""


# ─────────────────────────────────────────────────────────────────────────────
# Result type
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class CaptureInterface:
    """
    Fully resolved capture interface.

    Attributes:
        info:       InterfaceInfo from discovery (name, ip, metric, mac)
        scapy_name: NPF device string for Scapy iface= parameter
                    e.g. r'\\Device\\NPF_{GUID}'
    """
    info:       InterfaceInfo
    scapy_name: str

    def __str__(self) -> str:
        return f"{self.info.name} ({self.info.ip}) -> {self.scapy_name}"


# ─────────────────────────────────────────────────────────────────────────────
# NPF resolution
# ─────────────────────────────────────────────────────────────────────────────

def _get_npf_interfaces() -> list:
    """
    Fetch all NPF device names using get_if_list().
    Returns list of NPF device name strings.
    """
    try:
        from scapy.all import get_if_list
        return get_if_list()
    except Exception as exc:
        logger.warning("Could not fetch NPF interface list: %s", exc)
        return []


def _match_npf_by_ip(target_ip: str, npf_list: list) -> Optional[str]:
    """
    Match NPF device by checking which device has the target IP assigned.
    Uses Scapy's get_if_addr() to query each device.
    Returns NPF device name string or None.
    """
    try:
        from scapy.all import get_if_addr
        for npf_name in npf_list:
            try:
                addr = get_if_addr(npf_name)
                if addr == target_ip:
                    logger.debug("NPF match by IP: %s -> %s", target_ip, npf_name)
                    return npf_name
            except Exception:
                continue
    except Exception as exc:
        logger.warning("get_if_addr failed: %s", exc)
    return None


def _match_npf_by_mac(target_mac: str, npf_list: list) -> Optional[str]:
    """
    Fallback: match NPF device by MAC address.
    Normalises MAC format before comparison (handles : vs - separators).
    Returns NPF device name string or None.
    """
    if not target_mac:
        return None

    # Normalise to lowercase colon-separated
    normalised = target_mac.lower().replace("-", ":")

    for iface in npf_list:
        iface_mac = iface.get("mac", "").lower().replace("-", ":")
        if iface_mac and iface_mac == normalised:
            logger.debug(
                "NPF match by MAC: %s -> %s", target_mac, iface.get("name")
            )
            return iface.get("name")
    return None


def _match_npf_by_description(iface_name: str, npf_list: list) -> Optional[str]:
    """
    Last resort: match by description substring (case-insensitive).
    Less reliable — description strings vary across Windows/Npcap versions.
    Returns NPF device name string or None.
    """
    lower = iface_name.lower()
    for iface in npf_list:
        desc = iface.get("description", "").lower()
        if lower in desc:
            logger.debug(
                "NPF match by description: %s -> %s",
                iface_name, iface.get("name")
            )
            return iface.get("name")
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Module-level singleton
# ─────────────────────────────────────────────────────────────────────────────

_capture_interface: Optional[CaptureInterface] = None


def get_capture_interface(preferred: Optional[str] = None) -> CaptureInterface:
    """
    Discover the active interface and resolve it to a Scapy NPF device.
    Result is cached — subsequent calls are free (no route table re-parse).

    Resolution order:
      1. Match NPF device by IP  (most reliable)
      2. Match NPF device by MAC (reliable fallback)
      3. Match NPF device by description substring (last resort)
      4. Use psutil interface name directly (works on some Npcap configs)

    Args:
        preferred: passed through to find_active_interface()

    Returns:
        CaptureInterface(info, scapy_name)

    Raises:
        RouteParseError       — from interface_discovery
        NoInterfaceFoundError — from interface_discovery
        NPFMatchError         — interface found but NPF resolution failed entirely
    """
    global _capture_interface

    if _capture_interface is not None:
        return _capture_interface

    # Step 1 — discover active interface
    info = find_active_interface(preferred=preferred)
    logger.info("Interface discovered: %s", info)

    # Step 2 — resolve NPF device
    npf_list   = _get_npf_interfaces()
    scapy_name: Optional[str] = None

    if npf_list:
        scapy_name = (
            _match_npf_by_ip(info.ip, npf_list)
            or _match_npf_by_mac(info.mac, npf_list)
            or _match_npf_by_description(info.name, npf_list)
        )

    if not scapy_name:
        # Use psutil name directly — works on some Npcap setups
        logger.warning(
            "NPF device not matched for %s — using psutil name as fallback. "
            "Packet capture may fail if Npcap requires an NPF device string.",
            info.name
        )
        scapy_name = info.name

    # Populate npf_device on the InterfaceInfo for downstream consumers
    info.npf_device = scapy_name

    _capture_interface = CaptureInterface(info=info, scapy_name=scapy_name)
    logger.info("Capture interface resolved: %s", _capture_interface)

    return _capture_interface


def get_scapy_iface() -> str:
    """
    Convenience function — returns the Scapy NPF device string.
    Used by dns_sniffer, sni_extractor, quic_parser as iface= parameter.
    Resolves once and caches — subsequent calls are free.
    """
    return get_capture_interface().scapy_name