"""
capture/sni_extractor.py
─────────────────────────────────────────────────────────────────────────────
Pure parsing function — extracts the SNI hostname from a raw TLS
ClientHello payload, if present.

Deliberately has NO capture loop, NO threads, NO state access. It is
called inline from capture/flow_sniffer.py's existing per-packet callback,
reusing that loop's already-running TCP capture rather than opening a
third independent sniff() session. See flow_sniffer.py's module docstring
for the architecture rationale (this is why no shared-capture-loop
refactor was needed despite SNI being the "third consumer").

ATTRIBUTION SCOPE — important:
  The hostname returned here must be applied to ONE flow only (the flow
  whose ClientHello it came from). It must never be cached at the IP
  level the way state.dns_map is, because CDN shared-IP hosts mean two
  different flows to the same remote IP can carry two different real
  hostnames. SNI is authoritative per-connection, not per-IP — that's
  why this module has no state-writing side effects at all; the caller
  sets FlowRecord.domain directly.

KNOWN LIMITATION:
  Only handles a ClientHello fully contained in a single TCP segment.
  Fragmented ClientHellos (rare — large session tickets / many
  extensions) won't parse here and simply fall back to DNS attribution
  for that flow. Same category of documented limitation as DoH/ECH in
  dns_sniffer.py — flagged for a later phase if it proves common.
─────────────────────────────────────────────────────────────────────────────
"""

from typing import Optional

_TLS_HANDSHAKE_RECORD_TYPE  = 0x16
_TLS_HANDSHAKE_CLIENT_HELLO = 0x01
_TLS_EXTENSION_SERVER_NAME  = 0x0000
_SNI_HOST_NAME_TYPE         = 0x00


def extract_sni(payload: bytes) -> Optional[str]:
    """
    Attempt to extract the SNI hostname from a raw TCP payload.

    Returns the hostname string, or None if this isn't a TLS ClientHello,
    no SNI extension is present, or parsing fails for any reason.

    Never raises — callers can call this on every TCP payload without
    guarding; malformed/truncated/non-TLS input just returns None.
    """
    try:
        if len(payload) < 5 or payload[0] != _TLS_HANDSHAKE_RECORD_TYPE:
            return None

        # TLS record header: type(1) + version(2) + length(2)
        pos = 5

        if pos >= len(payload) or payload[pos] != _TLS_HANDSHAKE_CLIENT_HELLO:
            return None

        # Handshake header: type(1) + length(3)
        pos += 4

        # ClientHello body: client_version(2) + random(32)
        pos += 2 + 32
        if pos >= len(payload):
            return None

        # session_id
        session_id_len = payload[pos]
        pos += 1 + session_id_len
        if pos + 2 > len(payload):
            return None

        # cipher_suites
        cipher_suites_len = int.from_bytes(payload[pos:pos + 2], "big")
        pos += 2 + cipher_suites_len
        if pos + 1 > len(payload):
            return None

        # compression_methods
        compression_len = payload[pos]
        pos += 1 + compression_len
        if pos + 2 > len(payload):
            return None

        # extensions block
        extensions_len = int.from_bytes(payload[pos:pos + 2], "big")
        pos += 2
        extensions_end = pos + extensions_len
        if extensions_end > len(payload):
            return None

        while pos + 4 <= extensions_end:
            ext_type  = int.from_bytes(payload[pos:pos + 2], "big")
            ext_len   = int.from_bytes(payload[pos + 2:pos + 4], "big")
            ext_start = pos + 4

            if ext_type == _TLS_EXTENSION_SERVER_NAME:
                return _parse_server_name_extension(
                    payload[ext_start:ext_start + ext_len]
                )

            pos = ext_start + ext_len

        return None

    except Exception:
        return None


def _parse_server_name_extension(ext_body: bytes) -> Optional[str]:
    """Parses the server_name extension body, returns the host_name entry."""
    if len(ext_body) < 5:
        return None

    pos = 2  # skip server_name_list length(2)

    while pos + 3 <= len(ext_body):
        name_type  = ext_body[pos]
        name_len   = int.from_bytes(ext_body[pos + 1:pos + 3], "big")
        name_start = pos + 3

        if name_type == _SNI_HOST_NAME_TYPE:
            raw = ext_body[name_start:name_start + name_len]
            try:
                return raw.decode("ascii")
            except UnicodeDecodeError:
                return None

        pos = name_start + name_len

    return None