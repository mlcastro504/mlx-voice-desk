"""Central white-label brand configuration for MLX Voice Desk.

Every company name, domain, agent name, phone number, store link, and allowlisted
URL prefix is read dynamically from environment variables so you can rebrand the
entire omnichannel stack (Voice, Web Chat, WhatsApp, Email, and Admin Desk) by
editing `.env` — without touching Python code.

Default values use RFC 2606 (`example.com`) and Ofcom UK drama phone numbers
(`+44 20 7946 0000`, `+44 7700 900123`) for a fictional demo brand called
NorthStar Logistics.
"""
from __future__ import annotations

import os
from urllib.parse import urlparse


def _clean_env(name: str, default: str) -> str:
    val = os.getenv(name, "").strip()
    return val if val else default


def get_company_name() -> str:
    return _clean_env("COMPANY_NAME", "NorthStar Logistics")


def get_company_legal() -> str:
    return _clean_env("COMPANY_LEGAL", f"{get_company_name()} Ltd")


def get_company_city() -> str:
    return _clean_env("COMPANY_CITY", "Manchester, UK")


def get_company_website() -> str:
    return _clean_env("COMPANY_WEBSITE", "https://example.com").rstrip("/")


def get_company_domain() -> str:
    site = get_company_website()
    parsed = urlparse(site if "://" in site else f"https://{site}")
    host = (parsed.hostname or "example.com").lower()
    if host.startswith("www."):
        host = host[4:]
    return host or "example.com"


def get_desk_title() -> str:
    return _clean_env("DESK_TITLE", "MLX Voice Desk")


def get_sales_agent_name() -> str:
    return _clean_env("SALES_AGENT_NAME", "Alex")


def get_sales_agent_role() -> str:
    return _clean_env("SALES_AGENT_ROLE", "Commercial Director")


def get_support_agent_name() -> str:
    return _clean_env("SUPPORT_AGENT_NAME", "Sam")


def get_support_agent_role() -> str:
    return _clean_env("SUPPORT_AGENT_ROLE", "Driver Support")


def get_email_from() -> str:
    return _clean_env("EMAIL_FROM", "hello@example.com")


def get_email_from_name() -> str:
    return _clean_env("EMAIL_FROM_NAME", get_company_name())


def get_internal_notify_email() -> str:
    return _clean_env("INTERNAL_NOTIFY_EMAIL", get_email_from())


def get_twilio_from_number() -> str:
    return (
        os.getenv("TWILIO_FROM_NUMBER", "").strip()
        or os.getenv("TWILIO_PHONE_NUMBER", "").strip()
        or "+442079460000"
    )


def get_whatsapp_display_number() -> str:
    return _clean_env("META_WA_DISPLAY_NUMBER", "+44 7700 900123")


def get_whatsapp_digits() -> str:
    return "".join(ch for ch in get_whatsapp_display_number() if ch.isdigit())


def get_app_links() -> dict[str, dict[str, str]]:
    company = get_company_name()
    web = get_company_website()
    return {
        "customers": {
            "app_name": _clean_env("APP_CUSTOMER_NAME", company),
            "ios": _clean_env(
                "APP_CUSTOMER_IOS_URL",
                "https://apps.apple.com/gb/app/northstar-demo/id0000000001",
            ),
            "android": _clean_env(
                "APP_CUSTOMER_ANDROID_URL",
                "https://play.google.com/store/apps/details?id=com.example.northstar",
            ),
            "web": web,
        },
        "drivers": {
            "app_name": _clean_env("APP_DRIVER_NAME", f"{company} Driver"),
            "ios": _clean_env(
                "APP_DRIVER_IOS_URL",
                "https://apps.apple.com/gb/app/northstar-driver-demo/id0000000002",
            ),
            "android": _clean_env(
                "APP_DRIVER_ANDROID_URL",
                "https://play.google.com/store/apps/details?id=com.example.northstar.driver",
            ),
            "web": web,
        },
    }


def get_allowed_url_prefixes() -> tuple[str, ...]:
    """Build the strict outbound URL allowlist dynamically from brand config."""
    domain = get_company_domain()
    links = get_app_links()
    prefixes: list[str] = [
        f"https://{domain}",
        f"https://www.{domain}",
        links["customers"]["ios"].rstrip("/"),
        links["customers"]["android"].rstrip("/"),
        links["drivers"]["ios"].rstrip("/"),
        links["drivers"]["android"].rstrip("/"),
        "https://www.gov.uk/prove-right-to-work",
        "https://gov.uk/prove-right-to-work",
    ]
    extra = os.getenv("EXTRA_ALLOWED_URLS", "").strip()
    if extra:
        for item in extra.split(","):
            cleaned = item.strip().rstrip("/")
            if cleaned and cleaned.lower().startswith("https://"):
                prefixes.append(cleaned)
    deduped: list[str] = []
    seen: set[str] = set()
    for p in prefixes:
        low = p.lower()
        if low and low not in seen:
            seen.add(low)
            deduped.append(p)
    return tuple(deduped)


def get_brand_snapshot() -> dict[str, str]:
    """JSON-serializable summary served to the Admin Desk UI."""
    return {
        "company_name": get_company_name(),
        "company_legal": get_company_legal(),
        "company_city": get_company_city(),
        "company_website": get_company_website(),
        "company_domain": get_company_domain(),
        "desk_title": get_desk_title(),
        "sales_agent_name": get_sales_agent_name(),
        "sales_agent_role": get_sales_agent_role(),
        "support_agent_name": get_support_agent_name(),
        "support_agent_role": get_support_agent_role(),
        "email_from": get_email_from(),
        "phone_number": get_twilio_from_number(),
        "whatsapp_number": get_whatsapp_display_number(),
    }
