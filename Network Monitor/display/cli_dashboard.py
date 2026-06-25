"""
display/cli_dashboard.py
─────────────────────────────────────────────────────────────────────────────
Live terminal dashboard, formatted as a flat Application / Website / Bytes
table for a non-technical viewer to read in one glance.

Design choices, and why:
  - One row per (process, domain) pair, not nested — a flat table is
    faster to scan than an indented tree for someone glancing at it once.
  - Raw, unresolved IP addresses are never shown by name — they convey
    nothing to a non-technical viewer. Their bytes are folded into a
    "General internet activity" row for that app instead of being dropped
    silently, so totals stay honest.
  - The "unknown" process bucket (flows with no process match yet — see
    process_mapper.py's documented timing-window limitation) is NOT
    excluded. It is shown as its own "Unidentified traffic" row, kept
    separate from "General internet activity" (known process, unresolved
    domain) because "don't know the app" and "don't know the site" are
    different facts and collapsing them would hide which one is true.
    This keeps the table's total reconciling with the header's total —
    every byte counted in the header has a row it belongs to here.
  - Near-zero rows are hidden; the list is capped and summarized with
    "+N more" so the table can't grow unbounded on a busy machine.
  - Bytes auto-scale to GB once they cross 1024 MB, matching how a
    consumer-facing app (not a technical tool) would present totals.
  - Device MAC address is shown in the header, sourced from the already-
    cached CaptureInterface (interface_discovery.py + packet_capture.py).
    No new discovery logic — just surfacing data that already existed.

Called once per tick from main.py's existing loop. Owns no thread of its
own. Reads only from existing core.state structures — nothing new added
to state.py.
─────────────────────────────────────────────────────────────────────────────
"""

from core.state import state
from capture.packet_capture import get_capture_interface

# ANSI: move cursor home + clear screen. Refreshes in place instead of
# scrolling. Works in modern Windows Terminal / PowerShell.
_CLEAR_SCREEN = "\033[H\033[J"

SEPARATOR_WIDTH = 88

MIN_VISIBLE_MB   = 0.05   # rows below this total are hidden, not listed
MAX_TABLE_ROWS   = 10

COL_APP  = 22
COL_SITE = 32
COL_DOWN = 16

_UNNAMED_TRAFFIC_LABEL  = "General internet activity"
_UNKNOWN_PROCESS_LABEL  = "Unidentified traffic"

_FRIENDLY_PROCESS_NAMES = {
    "chrome.exe":               "Google Chrome",
    "msedge.exe":               "Microsoft Edge",
    "msedgewebview2.exe":       "Microsoft Edge (background)",
    "firefox.exe":              "Mozilla Firefox",
    "svchost.exe":              "Windows System Service",
    "anydesk.exe":              "AnyDesk",
    "code.exe":                 "VS Code",
    "grammarly.desktop.exe":    "Grammarly",
    "superhuman.webui.exe":     "Superhuman Mail",
    "mobioffice.notifier.exe":  "MobiOffice",
    "mobipdf.notifier.exe":     "MobiPDF",
    "teams.exe":                "Microsoft Teams",
    "outlook.exe":              "Microsoft Outlook",
    "spotify.exe":              "Spotify",
    "discord.exe":              "Discord",
}


def _friendly_process_name(raw_name: str) -> str:
    """Translate a raw process name to something a non-technical viewer recognizes."""
    key = raw_name.lower()
    if key in _FRIENDLY_PROCESS_NAMES:
        return _FRIENDLY_PROCESS_NAMES[key]
    name = raw_name[:-4] if key.endswith(".exe") else raw_name
    return name.replace("_", " ").replace("-", " ").title()


def _is_real_domain(name: str) -> bool:
    """Heuristic: a resolved hostname has at least one letter; raw IPs are digits/dots only."""
    return any(c.isalpha() for c in name)


def _format_bytes_mb(mb: float) -> str:
    """Auto-scale to GB once it crosses 1024 MB, matching consumer-app conventions."""
    if mb >= 1024:
        return f"{mb / 1024:.1f} GB"
    return f"{mb:.0f} MB"


# ─────────────────────────────────────────────────────────────────────────────
# Header block
# ─────────────────────────────────────────────────────────────────────────────

def _format_summary_header(interfaces: dict, active_flow_count: int) -> list[str]:
    """
    Sums across all interfaces (usually just one) so the header shows a
    single, simple set of numbers rather than per-interface breakdowns.
    """
    total_down_speed = sum(s.download_speed_mbps for s in interfaces.values())
    total_up_speed   = sum(s.upload_speed_mbps for s in interfaces.values())
    total_down_mb    = sum(s.total_recv_mb for s in interfaces.values())
    total_up_mb      = sum(s.total_sent_mb for s in interfaces.values())

    mac_address = get_capture_interface().info.mac or "Unavailable"

    return [
        "Network Traffic Analyzer",
        f"Device MAC Address     : {mac_address}",
        f"Current Download Speed : {total_down_speed:.1f} MB/s",
        f"Current Upload Speed   : {total_up_speed:.1f} MB/s",
        f"Total Downloaded       : {_format_bytes_mb(total_down_mb)}",
        f"Total Uploaded         : {_format_bytes_mb(total_up_mb)}",
        f"Active Connections     : {active_flow_count}",
    ]


# ─────────────────────────────────────────────────────────────────────────────
# Application / Website table
# ─────────────────────────────────────────────────────────────────────────────

def _format_app_website_table() -> list[str]:
    """
    Builds the flat Application / Website / Downloaded / Uploaded table.

    Every flow from get_process_domain_totals() lands in exactly one row:
      - known process + resolved domain   -> row labeled with that domain
      - known process + unresolved domain -> folded into that app's
                                              "General internet activity" row
      - unknown process (any domain state) -> folded into the single
                                              "Unidentified traffic" row

    No flow is dropped. This is what makes the table's total reconcile
    with the header's Total Downloaded / Total Uploaded figures.

    Uses state.get_process_domain_totals() — live flows + expired-flow
    history combined — so a domain that finished and rolled off
    state.flows doesn't disappear from the table. See state.py's
    process_domain_history / _merge_flow_to_history for the write side.
    """
    combined = state.get_process_domain_totals()

    pair_totals: dict          = {}   # (process, site_label) -> {"recv_mb", "sent_mb"}
    app_has_named_domain: dict = {}   # process -> True if it has >=1 resolved domain

    for (proc_key, domain), data in combined.items():

        if proc_key == "unknown":
            # Process never identified — see process_mapper.py's timing-
            # window limitation. Shown explicitly, not dropped, so this
            # traffic still counts toward the visible total.
            label = _UNKNOWN_PROCESS_LABEL
        elif _is_real_domain(domain):
            label = domain
            app_has_named_domain[proc_key] = True
        else:
            label = _UNNAMED_TRAFFIC_LABEL

        key = (proc_key, label)
        entry = pair_totals.setdefault(key, {"recv_mb": 0.0, "sent_mb": 0.0})
        entry["recv_mb"] += data["recv_mb"]
        entry["sent_mb"] += data["sent_mb"]

    rows = []
    for (proc_key, label), data in pair_totals.items():
        total = data["recv_mb"] + data["sent_mb"]

        # If an app already has named domains, don't clutter the table with
        # a near-empty catch-all row for its small unnamed remainder.
        if label == _UNNAMED_TRAFFIC_LABEL and app_has_named_domain.get(proc_key) and total < MIN_VISIBLE_MB:
            continue
        if total < MIN_VISIBLE_MB:
            continue

        rows.append((proc_key, label, data["recv_mb"], data["sent_mb"], total))

    rows.sort(key=lambda r: r[4], reverse=True)

    shown        = rows[:MAX_TABLE_ROWS]
    hidden_count = max(0, len(rows) - MAX_TABLE_ROWS)

    lines = [
        f"{'Application':<{COL_APP}}{'Website / Service':<{COL_SITE}}"
        f"{'Downloaded':<{COL_DOWN}}{'Uploaded'}"
    ]

    if not shown:
        lines.append("No significant activity yet.")
        return lines

    for proc_key, label, recv_mb, sent_mb, _total in shown:
        friendly = (
            _UNKNOWN_PROCESS_LABEL if proc_key == "unknown"
            else _friendly_process_name(proc_key)
        )
        lines.append(
            f"{friendly:<{COL_APP}}{label:<{COL_SITE}}"
            f"{_format_bytes_mb(recv_mb):<{COL_DOWN}}{_format_bytes_mb(sent_mb)}"
        )

    if hidden_count:
        lines.append(f"+ {hidden_count} more")

    return lines


# ─────────────────────────────────────────────────────────────────────────────
# Public entry point
# ─────────────────────────────────────────────────────────────────────────────

def render_dashboard() -> None:
    """
    Render one full dashboard frame, clearing the previous frame first
    so the display refreshes in place rather than flooding the terminal.

    Call once per tick from main.py's existing loop.
    """
    with state.interfaces_lock:
        interfaces = dict(state.interfaces)

    with state.flows_lock:
        active_flow_count = len(state.flows)

    separator = "=" * SEPARATOR_WIDTH

    lines: list[str] = []

    if not interfaces:
        lines.append("Network Traffic Analyzer")
        lines.append("Waiting for interface data...")
    else:
        lines.extend(_format_summary_header(interfaces, active_flow_count))

    lines.append(separator)
    lines.extend(_format_app_website_table())
    lines.append(separator)

    print(_CLEAR_SCREEN, end="")
    print("\n".join(lines))