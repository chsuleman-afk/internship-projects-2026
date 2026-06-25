"""
display/excel_export.py
─────────────────────────────────────────────────────────────────────────────
One-shot Excel report generator, called once at shutdown from main.py.
Reads only from existing core.state structures — no changes to capture
logic, flow tracking, or attribution.

Sheet layout
────────────
  Sheet 1 — "Traffic Report"
    Header block: capture date, duration, interface, MAC, one-line summary
    Two visual sections in one sheet:

    ┌─────────────────────────────────────────────────────────────────┐
    │  Section header:  USER WEBSITES                                 │
    │  Columns: Application | Website | Sent (MB) | Recv (MB) | Total │
    │  Rows:    one per (app, eTLD+1) pair, sorted by total ↓         │
    │  Subtotal row with SUM formulas                                  │
    │  (blank separator row)                                           │
    │  Section header:  INFRASTRUCTURE & ADS                          │
    │  Columns: Application | Domain | Category | Provider | Sent ... │
    │  Rows:    one per (app, infra-domain) pair, sorted by total ↓   │
    │  Subtotal row with SUM formulas                                  │
    │  (blank separator row)                                           │
    │  Grand total row spanning all data                               │
    └─────────────────────────────────────────────────────────────────┘

  Sheet 2 — "Connection Details"
    Raw live-flow snapshot with Source/Destination IP and MAC.

Architecture notes
──────────────────
  - domain_grouper.classify() is called at render time only.  No state
    mutations, no changes to capture pipeline.
  - User-site rows show eTLD+1 (e.g. "github.com") — subdomain detail
    is always available on Connection Details.
  - Infrastructure rows show the matched suffix ("gstatic.com") and a
    Provider label ("Google CDN").  No guessing which site caused the
    request.
  - Both section subtotals + grand total use Excel SUM formulas so the
    sheet remains correct if opened and rows are filtered/sorted manually.

  - VISIBILITY THRESHOLDS — fixed after a real bug was found:
    User-visited sites are NEVER hidden, no matter how small their
    traffic (MIN_VISIBLE_MB_USER = 0.0). A previous version applied the
    same 0.05 MB cutoff to both sections, which silently hid genuinely
    visited low-traffic sites (e.g. a Calendly widget load) — defeating
    the report's actual purpose. The cutoff still applies to
    Infrastructure & Ads (MIN_VISIBLE_MB_INFRA = 0.05), where it's
    legitimately reducing ad/CDN noise, not hiding real activity.

  - CAPTURE START TIME — fixed after a real bug was found:
    capture_start is now passed in explicitly by main.py (recorded when
    capture actually begins), not guessed via
    getattr(state, "capture_start_time", None). That attribute never
    existed anywhere, so the old code silently fell back to
    datetime.now() for BOTH "start" and "end", producing identical
    timestamps and a 0-second duration on every report. state.py is not
    touched by this fix — capture_start is a plain parameter, not new
    shared state.
─────────────────────────────────────────────────────────────────────────────
"""

import re
import subprocess
from datetime import datetime
from typing import Dict, Tuple, Optional

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

from core.state import state
from capture.packet_capture import get_capture_interface
from display.domain_grouper import classify, DomainCategory


# ── Colour palette ────────────────────────────────────────────────────────
_CLR_USER_HEADER  = "1F4E79"
_CLR_USER_COL_HDR = "2E75B6"
_CLR_USER_ROW     = "DEEAF1"
_CLR_USER_SUB     = "BDD7EE"

_CLR_INFRA_HEADER = "375623"
_CLR_INFRA_COL_HDR= "538135"
_CLR_INFRA_ROW    = "E2EFDA"
_CLR_INFRA_SUB    = "C6E0B4"

_CLR_GRAND_BG     = "F2F2F2"
_CLR_WHITE        = "FFFFFF"
_CLR_FONT_LIGHT   = "FFFFFF"
_CLR_FONT_DARK    = "000000"

_CLR_REPORT_HEADER_BG = "0B2942"
_CLR_REPORT_HEADER_FG = "FFFFFF"

_FONT_FACE = "Arial"

# Separate thresholds — see "VISIBILITY THRESHOLDS" note in module docstring.
MIN_VISIBLE_MB_USER  = 0.0    # never hide a user-visited site
MIN_VISIBLE_MB_INFRA = 0.05   # still reduce ad/CDN noise


def _fill(hex_color: str) -> PatternFill:
    return PatternFill("solid", start_color=hex_color, fgColor=hex_color)


def _font(bold=False, color=_CLR_FONT_DARK, size=10) -> Font:
    return Font(name=_FONT_FACE, bold=bold, color=color, size=size)


def _center() -> Alignment:
    return Alignment(horizontal="center", vertical="center")


def _left() -> Alignment:
    return Alignment(horizontal="left", vertical="center")


def _thin_border() -> Border:
    s = Side(style="thin", color="BFBFBF")
    return Border(left=s, right=s, top=s, bottom=s)


def _autosize(ws, widths: dict) -> None:
    for col, width in widths.items():
        ws.column_dimensions[col].width = width


def _get_default_gateway_mac() -> str:
    try:
        route_out = subprocess.run(
            ["route", "print", "-4"], capture_output=True, text=True, timeout=5
        ).stdout
        m = re.search(r"0\.0\.0\.0\s+0\.0\.0\.0\s+(\d+\.\d+\.\d+\.\d+)", route_out)
        if not m:
            return "Unavailable"
        gateway_ip = m.group(1)
        arp_out = subprocess.run(
            ["arp", "-a"], capture_output=True, text=True, timeout=5
        ).stdout
        mac_pattern = re.compile(
            r"^[0-9a-fA-F]{2}-[0-9a-fA-F]{2}-[0-9a-fA-F]{2}-"
            r"[0-9a-fA-F]{2}-[0-9a-fA-F]{2}-[0-9a-fA-F]{2}$"
        )
        for line in arp_out.splitlines():
            if gateway_ip in line:
                for token in line.split():
                    if mac_pattern.match(token):
                        return token
        return "Unavailable"
    except Exception:
        return "Unavailable"


def _is_real_domain(name: str) -> bool:
    return any(c.isalpha() for c in (name or ""))


# ── Sheet 1 helpers ───────────────────────────────────────────────────────

def _write_section_title(ws, row: int, title: str, bg: str, n_cols: int) -> None:
    cell = ws.cell(row=row, column=1, value=title)
    cell.font      = _font(bold=True, color=_CLR_FONT_LIGHT, size=11)
    cell.fill      = _fill(bg)
    cell.alignment = _left()
    end_col = get_column_letter(n_cols)
    ws.merge_cells(f"A{row}:{end_col}{row}")
    ws.row_dimensions[row].height = 18


def _write_col_headers(ws, row: int, headers: list[str], bg: str) -> None:
    for c, h in enumerate(headers, start=1):
        cell = ws.cell(row=row, column=c, value=h)
        cell.font      = _font(bold=True, color=_CLR_FONT_LIGHT)
        cell.fill      = _fill(bg)
        cell.alignment = _center()
        cell.border    = _thin_border()
    ws.row_dimensions[row].height = 16


def _write_data_row(ws, row: int, values: list, bg: str) -> None:
    for c, v in enumerate(values, start=1):
        cell = ws.cell(row=row, column=c, value=v)
        cell.fill      = _fill(bg)
        cell.alignment = _left() if c <= 2 else _center()
        cell.border    = _thin_border()
        cell.font      = _font()


def _write_subtotal(ws, row: int, label: str, data_start: int,
                    data_end: int, bg: str, total_col: int,
                    sent_col: int, recv_col: int) -> None:
    sc = get_column_letter(sent_col)
    rc = get_column_letter(recv_col)
    tc = get_column_letter(total_col)

    ws.cell(row=row, column=1, value=label).font = _font(bold=True)
    ws.cell(row=row, column=1).fill      = _fill(bg)
    ws.cell(row=row, column=1).alignment = _left()

    for c in range(2, total_col + 1):
        ws.cell(row=row, column=c).fill   = _fill(bg)
        ws.cell(row=row, column=c).border = _thin_border()

    ws.cell(row=row, column=sent_col,
            value=f"=SUM({sc}{data_start}:{sc}{data_end})")
    ws.cell(row=row, column=recv_col,
            value=f"=SUM({rc}{data_start}:{rc}{data_end})")
    ws.cell(row=row, column=total_col,
            value=f"=SUM({tc}{data_start}:{tc}{data_end})")

    for c in [sent_col, recv_col, total_col]:
        ws.cell(row=row, column=c).font      = _font(bold=True)
        ws.cell(row=row, column=c).alignment = _center()
        ws.cell(row=row, column=c).fill      = _fill(bg)
        ws.cell(row=row, column=c).border    = _thin_border()


def _write_grand_total(ws, row: int,
                       user_sub_row: Optional[int], infra_sub_row: Optional[int],
                       sent_col: int, recv_col: int, total_col: int) -> None:
    sc = get_column_letter(sent_col)
    rc = get_column_letter(recv_col)
    tc = get_column_letter(total_col)

    ws.cell(row=row, column=1, value="GRAND TOTAL")

    def _ref(col_letter: str) -> str:
        parts = []
        if user_sub_row is not None:
            parts.append(f"{col_letter}{user_sub_row}")
        if infra_sub_row is not None:
            parts.append(f"{col_letter}{infra_sub_row}")
        return "+".join(parts) if parts else "0"

    ws.cell(row=row, column=sent_col,  value=f"={_ref(sc)}")
    ws.cell(row=row, column=recv_col,  value=f"={_ref(rc)}")
    ws.cell(row=row, column=total_col, value=f"={_ref(tc)}")

    for c in range(1, total_col + 1):
        cell = ws.cell(row=row, column=c)
        cell.fill      = _fill(_CLR_GRAND_BG)
        cell.font      = _font(bold=True)
        cell.alignment = _center() if c > 1 else _left()
        cell.border    = _thin_border()


# ── Report header block ───────────────────────────────────────────────────

def _format_duration(seconds: float) -> str:
    seconds = int(round(seconds))
    hrs, rem = divmod(seconds, 3600)
    mins, secs = divmod(rem, 60)
    if hrs:
        return f"{hrs}h {mins}m {secs}s"
    if mins:
        return f"{mins}m {secs}s"
    return f"{secs}s"


def _write_report_header(ws, capture_start, capture_end,
                          interface_name: str, mac_address: str,
                          n_cols: int) -> int:
    end_col = get_column_letter(n_cols)
    row = 1

    cell = ws.cell(row=row, column=1, value="  NETWORK TRAFFIC REPORT")
    cell.font      = _font(bold=True, color=_CLR_REPORT_HEADER_FG, size=13)
    cell.fill      = _fill(_CLR_REPORT_HEADER_BG)
    cell.alignment = _left()
    ws.merge_cells(f"A{row}:{end_col}{row}")
    ws.row_dimensions[row].height = 22
    row += 1

    duration_seconds = max(0.0, (capture_end - capture_start).total_seconds())

    info_lines = [
        ("Capture Date:",      capture_start.strftime("%d-%b-%Y")),
        ("Capture Time:",      f"{capture_start.strftime('%H:%M:%S')} - {capture_end.strftime('%H:%M:%S')}"),
        ("Duration:",          _format_duration(duration_seconds)),
        ("Network Interface:", interface_name or "Unavailable"),
        ("MAC Address:",       mac_address or "Unavailable"),
    ]

    for label, value in info_lines:
        lcell = ws.cell(row=row, column=1, value=f"  {label}")
        lcell.font      = _font(bold=True, size=10)
        lcell.fill      = _fill(_CLR_WHITE)
        lcell.alignment = _left()

        vcell = ws.cell(row=row, column=2, value=value)
        vcell.font      = _font(bold=False, size=10)
        vcell.fill      = _fill(_CLR_WHITE)
        vcell.alignment = _left()
        ws.merge_cells(f"B{row}:{end_col}{row}")

        row += 1

    row += 1
    return row


def _write_summary_line(ws, row: int, total_mb: float,
                         user_total_mb: float, infra_total_mb: float,
                         n_cols: int) -> int:
    end_col = get_column_letter(n_cols)

    if total_mb > 0:
        user_pct  = round(100 * user_total_mb / total_mb)
        infra_pct = round(100 * infra_total_mb / total_mb)
    else:
        user_pct = infra_pct = 0

    summary_text = (
        f"  Total traffic: {total_mb:.1f} MB   |   "
        f"User Sites: {user_total_mb:.1f} MB ({user_pct}%)   |   "
        f"Infrastructure & Unknown: {infra_total_mb:.1f} MB ({infra_pct}%)"
    )

    cell = ws.cell(row=row, column=1, value=summary_text)
    cell.font      = _font(bold=True, size=10)
    cell.fill      = _fill(_CLR_WHITE)
    cell.alignment = _left()
    ws.merge_cells(f"A{row}:{end_col}{row}")
    ws.row_dimensions[row].height = 18

    return row + 2


# ── Data aggregation ──────────────────────────────────────────────────────

def _build_sections(combined: dict):
    user: Dict[Tuple[str, str], dict] = {}
    infra: Dict[Tuple[str, str], dict] = {}

    for (proc_key, domain), data in combined.items():
        proc  = "Unidentified traffic" if proc_key == "unknown" else proc_key
        label = domain if _is_real_domain(domain) else "General internet activity"

        info = classify(label)

        if info.category == DomainCategory.USER_SITE:
            key = (proc, info.display_name)
            e   = user.setdefault(key, {"sent_mb": 0.0, "recv_mb": 0.0})
            e["sent_mb"] += data["sent_mb"]
            e["recv_mb"] += data["recv_mb"]
        else:
            key = (proc, info.display_name)
            e   = infra.setdefault(key, {
                "sent_mb":  0.0,
                "recv_mb":  0.0,
                "category": info.category.value,
                "provider": info.provider or "",
            })
            e["sent_mb"] += data["sent_mb"]
            e["recv_mb"] += data["recv_mb"]

    return user, infra


# ── Main export function ───────────────────────────────────────────────────


def _safe_save(wb, filepath: str) -> str:
    import os, tempfile

    try:
        wb.save(filepath)
        return filepath
    except PermissionError:
        pass

    dirpath = os.path.dirname(os.path.abspath(filepath))
    try:
        fd, tmp_path = tempfile.mkstemp(suffix=".xlsx", dir=dirpath)
        os.close(fd)
        wb.save(tmp_path)
        try:
            os.replace(tmp_path, filepath)
            return filepath
        except PermissionError:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            base, ext = os.path.splitext(filepath)
            fallback = f"{base}_{ts}{ext}"
            os.rename(tmp_path, fallback)
            print(
                "[excel_export] WARNING: " + os.path.basename(filepath) + " is open in "
                "another program.\n"
                "  Report saved as: " + fallback + "\n"
                "  Close the file and rename it manually if needed."
            )
            return fallback
    except Exception as exc:
        try:
            os.unlink(tmp_path)
        except Exception:
            pass
        raise RuntimeError(
            f"Could not save report to '{filepath}': {exc}"
        ) from exc


def export_report(filepath: str, capture_start: datetime) -> str:
    """
    Build the Excel report and save to filepath. Returns filepath.

    Args:
        filepath:      where to save the .xlsx
        capture_start: the datetime capture actually began (recorded by
                       main.py when it starts the background components —
                       NOT read from state, since state never tracked this).
    """
    capture_iface  = get_capture_interface()
    local_mac      = capture_iface.info.mac or "Unavailable"
    interface_name = capture_iface.info.name or "Unavailable"
    gateway_mac    = _get_default_gateway_mac()

    capture_end = datetime.now()

    wb = Workbook()

    ws = wb.active
    ws.title = "Traffic Report"

    combined  = state.get_process_domain_totals()
    user_rows, infra_rows = _build_sections(combined)

    user_sorted  = sorted(
        user_rows.items(),
        key=lambda x: x[1]["sent_mb"] + x[1]["recv_mb"],
        reverse=True,
    )
    infra_sorted = sorted(
        infra_rows.items(),
        key=lambda x: x[1]["sent_mb"] + x[1]["recv_mb"],
        reverse=True,
    )

    N_COLS     = 7
    COL_SENT   = 5
    COL_RECV   = 6
    COL_TOTAL  = 7

    current_row = _write_report_header(
        ws, capture_start, capture_end, interface_name, local_mac, N_COLS
    )

    user_total_mb  = sum(d["sent_mb"] + d["recv_mb"] for _, d in user_sorted)
    infra_total_mb = sum(d["sent_mb"] + d["recv_mb"] for _, d in infra_sorted)
    grand_total_mb = user_total_mb + infra_total_mb

    current_row = _write_summary_line(
        ws, current_row, grand_total_mb, user_total_mb, infra_total_mb, N_COLS
    )

    _write_section_title(ws, current_row,
                         "  USER WEBSITES", _CLR_USER_HEADER, N_COLS)
    current_row += 1

    user_col_headers = [
        "Application", "Website",
        "", "",
        "Sent (MB)", "Received (MB)", "Total (MB)",
    ]
    _write_col_headers(ws, current_row, user_col_headers, _CLR_USER_COL_HDR)
    current_row += 1

    user_data_start = current_row
    user_hidden_count = 0

    for (proc, display_name), data in user_sorted:
        total = round(data["sent_mb"] + data["recv_mb"], 3)

        if total < MIN_VISIBLE_MB_USER:
            user_hidden_count += 1
            continue

        _write_data_row(ws, current_row, [
            proc,
            display_name,
            "",
            "",
            round(data["sent_mb"], 3),
            round(data["recv_mb"], 3),
            total,
        ], _CLR_USER_ROW)
        current_row += 1

    if user_hidden_count:
        note_cell = ws.cell(
            row=current_row, column=1,
            value=f"  + {user_hidden_count} near-zero entries hidden "
                  f"(< {MIN_VISIBLE_MB_USER} MB each, included in totals)"
        )
        note_cell.font = _font(size=9, color="7F7F7F")
        current_row += 1

    user_data_end  = current_row - 1
    user_sub_row   = None

    if user_sorted:
        user_sub_row = current_row
        _write_subtotal(ws, current_row,
                        "  User Sites Total",
                        user_data_start, user_data_end,
                        _CLR_USER_SUB,
                        COL_TOTAL, COL_SENT, COL_RECV)
        current_row += 1
    else:
        ws.cell(row=current_row, column=1,
                value="  No user-site traffic recorded").fill = _fill(_CLR_USER_SUB)
        current_row += 1

    current_row += 1

    _write_section_title(ws, current_row,
                         "  INFRASTRUCTURE & UNKNOWN", _CLR_INFRA_HEADER, N_COLS)
    current_row += 1

    infra_col_headers = [
        "Application", "Domain",
        "Category", "Provider",
        "Sent (MB)", "Received (MB)", "Total (MB)",
    ]
    _write_col_headers(ws, current_row, infra_col_headers, _CLR_INFRA_COL_HDR)
    current_row += 1

    infra_data_start = current_row
    infra_hidden_count = 0

    for (proc, display_name), data in infra_sorted:
        total = round(data["sent_mb"] + data["recv_mb"], 3)

        if total < MIN_VISIBLE_MB_INFRA:
            infra_hidden_count += 1
            continue

        _write_data_row(ws, current_row, [
            proc,
            display_name,
            data["category"],
            data["provider"],
            round(data["sent_mb"], 3),
            round(data["recv_mb"], 3),
            total,
        ], _CLR_INFRA_ROW)
        current_row += 1

    if infra_hidden_count:
        note_cell = ws.cell(
            row=current_row, column=1,
            value=f"  + {infra_hidden_count} near-zero entries hidden "
                  f"(< {MIN_VISIBLE_MB_INFRA} MB each, included in totals)"
        )
        note_cell.font = _font(size=9, color="7F7F7F")
        current_row += 1

    infra_data_end = current_row - 1
    infra_sub_row  = None

    if infra_sorted:
        infra_sub_row = current_row
        _write_subtotal(ws, current_row,
                        "  Infrastructure Total",
                        infra_data_start, infra_data_end,
                        _CLR_INFRA_SUB,
                        COL_TOTAL, COL_SENT, COL_RECV)
        current_row += 1
    else:
        ws.cell(row=current_row, column=1,
                value="  No infrastructure traffic recorded").fill = _fill(_CLR_INFRA_SUB)
        current_row += 1

    current_row += 1

    if user_sub_row is not None or infra_sub_row is not None:
        _write_grand_total(ws, current_row,
                           user_sub_row, infra_sub_row,
                           COL_SENT, COL_RECV, COL_TOTAL)

    _autosize(ws, {
        "A": 26, "B": 32, "C": 18, "D": 30,
        "E": 14, "F": 14, "G": 14,
    })

    ws.freeze_panes = f"A{user_data_start}"

    details_ws = wb.create_sheet("Connection Details")

    note_cell = details_ws.cell(
        row=1, column=1,
        value=(
            f"Local Device MAC: {local_mac}    |    "
            f"Gateway (Router) MAC: {gateway_mac}"
        ),
    )
    note_cell.font = Font(bold=True, name=_FONT_FACE, size=9)
    details_ws.merge_cells("A1:F1")

    det_headers = [
        "Application", "Website / Service",
        "Source IP", "Destination IP",
        "Downloaded (MB)", "Uploaded (MB)",
    ]
    for c, h in enumerate(det_headers, start=1):
        details_ws.cell(row=2, column=c, value=h)
    for cell in details_ws[2]:
        cell.font = Font(bold=True, name=_FONT_FACE)

    with state.flows_lock:
        flows_snapshot = list(state.flows.values())

    flows_snapshot.sort(key=lambda f: f.bytes_recv + f.bytes_sent, reverse=True)

    for flow in flows_snapshot:
        proc  = flow.process or "Unidentified traffic"
        label = flow.domain if _is_real_domain(flow.domain) else "General internet activity"
        details_ws.append([
            proc, label,
            flow.src_ip, flow.dst_ip,
            round(flow.bytes_recv / (1024 * 1024), 3),
            round(flow.bytes_sent / (1024 * 1024), 3),
        ])

    m = len(flows_snapshot)
    note_row = m + 4
    details_ws.cell(
        row=note_row, column=1,
        value=(
            "Note: This sheet lists connections still active at capture end "
            "only. Finished connections are summarised (with full byte totals) "
            "on the Traffic Report sheet, but their specific IP pairs are "
            "not retained after the connection closes."
        ),
    )
    details_ws.cell(
        row=note_row + 1, column=1,
        value=(
            "Note: Gateway MAC (above) reflects the local router (next network "
            "hop), not the remote server — MAC addresses do not travel beyond "
            "one hop on any network."
        ),
    )

    _autosize(details_ws, {
        "A": 24, "B": 34, "C": 16, "D": 16,
        "E": 16, "F": 16,
    })

    return _safe_save(wb, filepath)