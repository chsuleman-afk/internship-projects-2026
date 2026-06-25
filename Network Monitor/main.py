"""
main.py
─────────────────────────────────────────────────────────────────────────────
Entry point for the network traffic analyzer.

Current phase: Phase 2 (flow tracking + SNI + process attribution +
dashboard + Excel export on shutdown)
  - BandwidthMonitor, DNSSniffer, FlowSniffer, ProcessMapper run in
    background threads, as before.
  - main loop calls render_dashboard() every tick.
  - On Ctrl+C: all four background components stop, THEN an Excel report
    is generated from final state and saved to disk.

FIX — capture_start is now recorded HERE, the moment capture actually
begins, and passed explicitly into export_report(). The previous version
guessed at a `state.capture_start_time` attribute that never existed,
silently producing identical start/end timestamps and "Duration: 0s" on
every report. state.py is not touched by this fix.
─────────────────────────────────────────────────────────────────────────────
"""
from capture.dns_sniffer     import DNSSniffer
from capture.flow_sniffer    import FlowSniffer
from capture.process_mapper  import ProcessMapper
from display.cli_dashboard   import render_dashboard
from display.excel_export    import export_report

import time
from datetime import datetime

from capture.bandwidth import BandwidthMonitor

DISPLAY_INTERVAL = 1.0
REPORT_FILENAME  = "traffic_report.xlsx"


def main() -> None:
    monitor = BandwidthMonitor()

    try:
        monitor.start()

        dns = DNSSniffer()
        dns.start()

        flows = FlowSniffer()
        flows.start()

        process_mapper = ProcessMapper()
        process_mapper.start()

        # Capture has now actually begun — record the real start time.
        capture_start = datetime.now()

        while True:
            time.sleep(DISPLAY_INTERVAL)
            render_dashboard()

    except KeyboardInterrupt:
        print("\nShutting down...")
        monitor.stop()
        dns.stop()
        flows.stop()
        process_mapper.stop()

        report_path = export_report(REPORT_FILENAME, capture_start)
        print(f"Excel report saved: {report_path}")

        print("Stopped cleanly.")


if __name__ == "__main__":
    main()