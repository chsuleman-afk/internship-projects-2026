"""
display/domain_grouper.py
─────────────────────────────────────────────────────────────────────────────
Stateless domain classifier. Given a raw domain string, determines whether
it is a user-visited site or a known third-party infrastructure domain
(CDN, analytics, advertising, telemetry, etc.).

Design rules:
  - Conservative by default: unknown domains → USER_SITE, never suppressed.
  - Classification is based on domain suffix matching only — no behavioral
    inference, no guessing which site "caused" an infrastructure request.
  - Provider labels describe what the domain IS ("Google CDN"), never which
    site the user visited.
  - eTLD+1 consolidation applied to user sites only (subdomains stripped for
    display). Infrastructure entries use their canonical registered domain.
  - Shared-hosting / PaaS suffixes (workers.dev, github.io, vercel.app, etc.)
    are NOT collapsed the same way as ordinary two-label domains — one
    suffix there is shared by many unrelated users/projects, so naive
    eTLD+1 would strip the actual site identity (e.g. "samuelcolvin.workers.dev"
    -> "workers.dev"). One extra label is kept for these. (Fix added after
    this exact bug was found hiding real user-visited sites in a report.)
  - No external dependencies, no network calls, fully auditable.
─────────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from typing import Optional


class DomainCategory(Enum):
    USER_SITE      = "User Site"
    CDN            = "CDN"
    ANALYTICS      = "Analytics"
    ADVERTISING    = "Advertising"
    INFRASTRUCTURE = "Infrastructure"
    TELEMETRY      = "Telemetry"
    UNKNOWN        = "Unattributed Traffic"


@dataclass(frozen=True)
class DomainInfo:
    category:     DomainCategory
    display_name: str          # eTLD+1 for user sites; canonical name for infra
    provider:     Optional[str]  # Human label for infra; None for user sites


# ── Infrastructure registry ────────────────────────────────────────────────
# Each entry: (suffix_to_match, category, provider_label)
# Matching is suffix-based: "gstatic.com" matches "fonts.gstatic.com",
# "ssl.gstatic.com", "gstatic.com" itself, etc.
# Entries are checked longest-first to ensure most-specific match wins.

_INFRA: list[tuple[str, DomainCategory, str]] = [

    # ── Google CDN / Serving Infrastructure ───────────────────────────────
    ("gstatic.com",              DomainCategory.CDN,            "Google CDN"),
    ("googlevideo.com",          DomainCategory.CDN,            "Google Video CDN"),
    ("googleusercontent.com",    DomainCategory.CDN,            "Google User Content CDN"),
    ("ggpht.com",                DomainCategory.CDN,            "Google CDN"),
    ("gvt1.com",                 DomainCategory.CDN,            "Google CDN"),
    ("gvt2.com",                 DomainCategory.CDN,            "Google CDN"),
    ("google-analytics.com",     DomainCategory.ANALYTICS,      "Google Analytics"),
    ("googletagmanager.com",     DomainCategory.ANALYTICS,      "Google Tag Manager"),
    ("googletagservices.com",    DomainCategory.ADVERTISING,    "Google Tag Services"),
    ("googlesyndication.com",    DomainCategory.ADVERTISING,    "Google AdSense"),
    ("doubleclick.net",          DomainCategory.ADVERTISING,    "Google Advertising (DoubleClick)"),
    ("googleadservices.com",     DomainCategory.ADVERTISING,    "Google Ad Services"),
    ("google.ad",                DomainCategory.ADVERTISING,    "Google Advertising"),
    ("adservice.google.com",     DomainCategory.ADVERTISING,    "Google Ad Service"),

    # ── Facebook / Meta ────────────────────────────────────────────────────
    ("facebook.net",             DomainCategory.ANALYTICS,      "Meta / Facebook Analytics"),
    ("fbcdn.net",                DomainCategory.CDN,            "Meta / Facebook CDN"),
    ("fbsbx.com",                DomainCategory.CDN,            "Meta / Facebook CDN"),
    ("atdmt.com",                DomainCategory.ADVERTISING,    "Microsoft / Facebook Ads"),

    # ── Amazon / AWS CDN ──────────────────────────────────────────────────
    ("cloudfront.net",           DomainCategory.CDN,            "Amazon CloudFront CDN"),
    ("amazonaws.com",            DomainCategory.CDN,            "Amazon AWS"),
    ("amazontrust.com",          DomainCategory.INFRASTRUCTURE, "Amazon Trust Services"),

    # ── Cloudflare ────────────────────────────────────────────────────────
    ("cloudflareinsights.com",   DomainCategory.ANALYTICS,      "Cloudflare Analytics"),
    ("cloudflarestatus.com",     DomainCategory.INFRASTRUCTURE, "Cloudflare Status"),
    ("cloudflare-dns.com",       DomainCategory.INFRASTRUCTURE, "Cloudflare DNS"),

    # ── Akamai ────────────────────────────────────────────────────────────
    ("akamaihd.net",             DomainCategory.CDN,            "Akamai CDN"),
    ("akamaized.net",            DomainCategory.CDN,            "Akamai CDN"),
    ("akamaitechnologies.com",   DomainCategory.CDN,            "Akamai CDN"),
    ("edgesuite.net",            DomainCategory.CDN,            "Akamai CDN"),
    ("edgekey.net",              DomainCategory.CDN,            "Akamai CDN"),

    # ── Fastly ────────────────────────────────────────────────────────────
    ("fastly.net",               DomainCategory.CDN,            "Fastly CDN"),
    ("fastlylb.net",             DomainCategory.CDN,            "Fastly CDN"),

    # ── Microsoft CDN / Telemetry ─────────────────────────────────────────
    ("azureedge.net",            DomainCategory.CDN,            "Microsoft Azure CDN"),
    ("vo.msecnd.net",            DomainCategory.CDN,            "Microsoft CDN"),
    ("msecnd.net",               DomainCategory.CDN,            "Microsoft CDN"),
    ("footprintdns.com",         DomainCategory.CDN,            "Microsoft CDN"),
    ("microsoft.com.akadns.net", DomainCategory.CDN,            "Microsoft / Akamai CDN"),
    ("telemetry.microsoft.com",  DomainCategory.TELEMETRY,      "Microsoft Telemetry"),
    ("vortex.data.microsoft.com",DomainCategory.TELEMETRY,      "Microsoft Telemetry"),
    ("settings-win.data.microsoft.com", DomainCategory.TELEMETRY, "Microsoft Telemetry"),
    ("watson.telemetry.microsoft.com",  DomainCategory.TELEMETRY, "Microsoft Telemetry"),

    # ── Apple CDN / Telemetry ─────────────────────────────────────────────
    ("aaplimg.com",              DomainCategory.CDN,            "Apple CDN"),
    ("apple-dns.net",            DomainCategory.INFRASTRUCTURE, "Apple DNS"),
    ("devicecheck.apple.com",    DomainCategory.TELEMETRY,      "Apple Telemetry"),

    # ── Advertising networks ──────────────────────────────────────────────
    ("scorecardresearch.com",    DomainCategory.ANALYTICS,      "Comscore Analytics"),
    ("quantserve.com",           DomainCategory.ANALYTICS,      "Quantcast Analytics"),
    ("advertising.com",          DomainCategory.ADVERTISING,    "Verizon / Oath Advertising"),
    ("moatads.com",              DomainCategory.ADVERTISING,    "Oracle Moat Advertising"),
    ("criteo.com",               DomainCategory.ADVERTISING,    "Criteo Advertising"),
    ("rubiconproject.com",       DomainCategory.ADVERTISING,    "Rubicon Advertising"),
    ("pubmatic.com",             DomainCategory.ADVERTISING,    "PubMatic Advertising"),
    ("openx.net",                DomainCategory.ADVERTISING,    "OpenX Advertising"),
    ("openx.com",                DomainCategory.ADVERTISING,    "OpenX Advertising"),
    ("adsrvr.org",               DomainCategory.ADVERTISING,    "The Trade Desk"),
    ("casalemedia.com",          DomainCategory.ADVERTISING,    "Index Exchange Advertising"),
    ("indexww.com",              DomainCategory.ADVERTISING,    "Index Exchange Advertising"),
    ("bidswitch.net",            DomainCategory.ADVERTISING,    "Bid Switch Advertising"),
    ("sharethrough.com",         DomainCategory.ADVERTISING,    "Sharethrough Advertising"),
    ("outbrain.com",             DomainCategory.ADVERTISING,    "Outbrain Advertising"),
    ("taboola.com",              DomainCategory.ADVERTISING,    "Taboola Advertising"),
    ("adnxs.com",                DomainCategory.ADVERTISING,    "Microsoft / Xandr Advertising"),
    ("adsymptotic.com",          DomainCategory.ADVERTISING,    "Advertising Network"),
    ("amazon-adsystem.com",      DomainCategory.ADVERTISING,    "Amazon Advertising"),
    ("media.net",                DomainCategory.ADVERTISING,    "Media.net Advertising"),
    ("33across.com",             DomainCategory.ADVERTISING,    "33Across Advertising"),

    # ── Analytics ─────────────────────────────────────────────────────────
    ("hotjar.com",               DomainCategory.ANALYTICS,      "Hotjar Analytics"),
    ("mixpanel.com",             DomainCategory.ANALYTICS,      "Mixpanel Analytics"),
    ("segment.io",               DomainCategory.ANALYTICS,      "Segment Analytics"),
    ("segment.com",              DomainCategory.ANALYTICS,      "Segment Analytics"),
    ("amplitude.com",            DomainCategory.ANALYTICS,      "Amplitude Analytics"),
    ("heap.io",                  DomainCategory.ANALYTICS,      "Heap Analytics"),
    ("fullstory.com",            DomainCategory.ANALYTICS,      "FullStory Analytics"),
    ("logrocket.com",            DomainCategory.ANALYTICS,      "LogRocket Analytics"),
    ("clarity.ms",               DomainCategory.ANALYTICS,      "Microsoft Clarity Analytics"),
    ("nr-data.net",              DomainCategory.ANALYTICS,      "New Relic Analytics"),
    ("newrelic.com",             DomainCategory.ANALYTICS,      "New Relic Analytics"),
    ("datadoghq.com",            DomainCategory.ANALYTICS,      "Datadog Analytics"),
    ("sentry.io",                DomainCategory.ANALYTICS,      "Sentry Error Tracking"),
    ("sentry-cdn.com",           DomainCategory.ANALYTICS,      "Sentry Error Tracking"),
    ("visualwebsiteoptimizer.com",DomainCategory.ANALYTICS,     "VWO A/B Testing"),
    ("siteimproveanalytics.com", DomainCategory.ANALYTICS,      "Siteimprove Analytics"),

    # ── Font / Asset CDNs ─────────────────────────────────────────────────
    ("googleapis.com",           DomainCategory.CDN,            "Google APIs / CDN"),
    ("fonts.googleapis.com",     DomainCategory.CDN,            "Google Fonts CDN"),
    ("ajax.googleapis.com",      DomainCategory.CDN,            "Google AJAX CDN"),
    ("maps.googleapis.com",      DomainCategory.CDN,            "Google Maps CDN"),

    # ── Google internal / serving infra ───────────────────────────────────
    ("googlezip.net",            DomainCategory.CDN,            "Google Compression Proxy"),
    ("ytimg.com",                DomainCategory.CDN,            "YouTube Image CDN"),
    ("adtrafficquality.google",  DomainCategory.ADVERTISING,    "Google Ad Traffic Quality"),
    ("search.google",            DomainCategory.INFRASTRUCTURE, "Google Internal Search"),

    # ── Privacy / Consent platforms ───────────────────────────────────────
    ("cookielaw.org",             DomainCategory.INFRASTRUCTURE, "OneTrust Cookie Consent"),

    # ── Mobile attribution / cross-device tracking ────────────────────────
    ("branch.io",                 DomainCategory.ADVERTISING,    "Branch Mobile Attribution"),
    ("app.link",                  DomainCategory.ADVERTISING,    "Branch Mobile Attribution"),

    # ── Ad networks & exchanges (long-tail) ───────────────────────────────
    ("btloader.com",             DomainCategory.ADVERTISING,    "BT Loader Advertising"),
    ("fastcmp.com",              DomainCategory.ADVERTISING,    "FastCMP Ad Tech"),
    ("html-load.com",            DomainCategory.ADVERTISING,    "HTML Load Ad Tech"),
    ("onetag-sys.com",           DomainCategory.ADVERTISING,    "OneTag Advertising"),
    ("ad-delivery.net",          DomainCategory.ADVERTISING,    "Ad Delivery Network"),
    ("richaudience.com",         DomainCategory.ADVERTISING,    "Rich Audience Advertising"),
    ("id5-sync.com",             DomainCategory.ADVERTISING,    "ID5 Ad Identity"),
    ("eu-1-id5-sync.com",        DomainCategory.ADVERTISING,    "ID5 Ad Identity (EU)"),
    ("smilewanted.com",          DomainCategory.ADVERTISING,    "SmileWanted Advertising"),
    ("e-planning.net",           DomainCategory.ADVERTISING,    "E-Planning Advertising"),
    ("admatic.de",               DomainCategory.ADVERTISING,    "Admatic Advertising"),
    ("admanmedia.com",           DomainCategory.ADVERTISING,    "Adman Media Advertising"),
    ("gumgum.com",               DomainCategory.ADVERTISING,    "GumGum Advertising"),
    ("bidr.io",                  DomainCategory.ADVERTISING,    "Beeswax / Bidr Advertising"),
    ("creativecdn.com",          DomainCategory.CDN,            "RTB House Creative CDN"),
    ("connectad.io",             DomainCategory.ADVERTISING,    "ConnectAd Advertising"),
    ("simpli.fi",                DomainCategory.ADVERTISING,    "Simpli.fi Advertising"),
    ("crwdcntrl.net",            DomainCategory.ANALYTICS,      "Lotame Data Platform"),
    ("tribalfusion.com",         DomainCategory.ADVERTISING,    "Conversant / TribalFusion Advertising"),
    ("servenobid.com",           DomainCategory.ADVERTISING,    "ServeNoBid Advertising"),
    ("ladsp.com",                DomainCategory.ADVERTISING,    "LA DSP Advertising"),
    ("yellowblue.io",            DomainCategory.ADVERTISING,    "YellowBlue Advertising"),
    ("ctnsnet.com",              DomainCategory.ADVERTISING,    "CTNS Advertising"),
    ("blismedia.com",            DomainCategory.ADVERTISING,    "Blis Media Advertising"),
    ("adkernel.com",             DomainCategory.ADVERTISING,    "AdKernel Advertising"),
    ("eskimi.com",               DomainCategory.ADVERTISING,    "Eskimi Advertising"),
    ("shb-sync.com",             DomainCategory.ADVERTISING,    "ShareBrain Ad Sync"),
    ("rlcdn.com",                DomainCategory.ANALYTICS,      "LiveRamp / Ramp ID"),
    ("smaato.net",               DomainCategory.ADVERTISING,    "Smaato Advertising"),
    ("buysellads.com",           DomainCategory.ADVERTISING,    "BuySellAds Advertising"),
    ("4dex.io",                  DomainCategory.ADVERTISING,    "4Dex Ad Tech"),
    ("sitescout.com",            DomainCategory.ADVERTISING,    "Centro / SiteScout Advertising"),
    ("adotmob.com",              DomainCategory.ADVERTISING,    "Adot Mob Advertising"),
    ("fullres.net",              DomainCategory.ADVERTISING,    "FullRes Ad Tech"),
    ("p-n.io",                   DomainCategory.ADVERTISING,    "P-N Ad Tech"),
    ("openxcdn.net",             DomainCategory.CDN,            "OpenX Ad CDN"),
    ("semasio.net",              DomainCategory.ANALYTICS,      "Semasio Data / Targeting"),
    ("pippio.com",               DomainCategory.ANALYTICS,      "LiveRamp Pippio"),
    ("tapad.com",                DomainCategory.ADVERTISING,    "Tapad Cross-Device Advertising"),
    ("gammaplatform.com",        DomainCategory.ADVERTISING,    "Gamma Platform Advertising"),
    ("stackadapt.com",           DomainCategory.ADVERTISING,    "StackAdapt Advertising"),
    ("colossusssp.com",          DomainCategory.ADVERTISING,    "Colossus SSP Advertising"),
    ("sparteo.com",              DomainCategory.ADVERTISING,    "Sparteo Advertising"),
    ("uncn.jp",                  DomainCategory.ADVERTISING,    "Unified Communications Advertising (JP)"),
    ("mgaru.dev",                DomainCategory.ADVERTISING,    "Ad Tech"),
    ("bricks-co.com",            DomainCategory.ADVERTISING,    "Bricks Ad Tech"),
    ("impactcdn.com",            DomainCategory.CDN,            "Impact Affiliate/Ad CDN"),
    ("i384100.net",              DomainCategory.ADVERTISING,    "Ad Tracking Pixel"),
    ("sc-static.net",            DomainCategory.ADVERTISING,    "Snapchat Ad Pixel"),
    ("kargo.com",                DomainCategory.ADVERTISING,    "Kargo Advertising"),
    ("ojrq.net",                 DomainCategory.ADVERTISING,    "Ad Tracking"),

    # ── Generic infrastructure ────────────────────────────────────────────
    ("ocsp.digicert.com",        DomainCategory.INFRASTRUCTURE, "DigiCert OCSP"),
    ("crl.digicert.com",         DomainCategory.INFRASTRUCTURE, "DigiCert CRL"),
    ("ocsp.comodoca.com",        DomainCategory.INFRASTRUCTURE, "Comodo OCSP"),
    ("ocsp.usertrust.com",       DomainCategory.INFRASTRUCTURE, "Comodo OCSP"),
    ("ocsp.sectigo.com",         DomainCategory.INFRASTRUCTURE, "Sectigo OCSP"),
    ("ocsp.pki.goog",            DomainCategory.INFRASTRUCTURE, "Google PKI OCSP"),
    ("pki.goog",                 DomainCategory.INFRASTRUCTURE, "Google PKI"),
    ("ctldl.windowsupdate.com",  DomainCategory.INFRASTRUCTURE, "Windows Certificate Update"),
]

# Sort by suffix length descending so longer (more specific) entries match first
_INFRA_SORTED = sorted(_INFRA, key=lambda x: len(x[0]), reverse=True)


_TWO_PART_TLDS = {
    "co.uk", "co.nz", "co.za", "co.jp", "co.in", "com.au", "com.br",
    "com.mx", "com.ar", "net.au", "org.uk", "me.uk", "gov.uk",
    "edu.pk", "com.pk", "org.pk", "net.pk", "gov.pk",
}

# Shared-hosting / PaaS suffixes: one suffix shared by many unrelated users
# or projects. Naive eTLD+1 (last two labels) would collapse
# "samuelcolvin.workers.dev" down to just "workers.dev", stripping the
# actual site identity and making many different real sites look like one
# generic platform domain. For these, keep one extra label.
_SHARED_HOSTING_SUFFIXES = {
    "github.io", "gitlab.io", "netlify.app", "vercel.app", "pages.dev",
    "workers.dev", "herokuapp.com", "repl.co", "glitch.me",
    "firebaseapp.com", "web.app", "render.com", "fly.dev",
    "ngrok.io", "ngrok-free.app", "surge.sh", "deno.dev",
    "azurewebsites.net", "azurestaticapps.net",
}


def _etld1(domain: str) -> str:
    """
    Naive eTLD+1 extractor — strips subdomains, keeps registered domain.
    Handles common two-part TLDs (co.uk, com.au, etc.) AND shared-hosting
    suffixes (workers.dev, github.io, etc.) by keeping one extra label
    for the latter, so individual sites on shared platforms aren't all
    collapsed into one generic platform-domain row.
    Good enough for display purposes; no full public suffix list dependency.
    """
    if not domain:
        return domain
    parts = domain.lower().rstrip(".").split(".")
    if len(parts) <= 2:
        return domain.lower()

    last_two = ".".join(parts[-2:])

    if last_two in _SHARED_HOSTING_SUFFIXES or last_two in _TWO_PART_TLDS:
        return ".".join(parts[-3:]) if len(parts) >= 3 else domain.lower()

    return last_two


def classify(domain: str) -> DomainInfo:
    """
    Classify a raw domain string.

    Returns a DomainInfo with:
      - category: DomainCategory enum value
      - display_name: eTLD+1 for user sites; canonical form for infra
      - provider: human-readable label for infra; None for user sites
    """
    if not domain:
        return DomainInfo(DomainCategory.USER_SITE, domain, None)

    if domain == "General internet activity":
        return DomainInfo(DomainCategory.UNKNOWN, domain, "Unattributed Traffic")

    d = domain.lower().rstrip(".")

    for suffix, category, provider in _INFRA_SORTED:
        if d == suffix or d.endswith("." + suffix):
            # Use the matched suffix as display name (e.g. "gstatic.com"
            # rather than "fonts.gstatic.com") — more readable in reports
            return DomainInfo(category, suffix, provider)

    # Not in infrastructure list → user site, consolidate to eTLD+1
    return DomainInfo(DomainCategory.USER_SITE, _etld1(d), None)