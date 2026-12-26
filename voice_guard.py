"""Defense-in-depth voice, chat, and WhatsApp security guards for MLX Voice Desk.

Pure-Python module with zero external dependencies protecting agents and the
post-call email/lead pipeline against:
  - prompt injection / instruction overrides
  - system prompt, secret, and internal stack extraction
  - persona hijacking and command/SQL injection probes
  - indirect voice-to-email phishing URL injection and header injection
  - endless-turn or high-strike abusive conversations
"""
from __future__ import annotations

import os
import re
import unicodedata
from typing import Any
from urllib.parse import urlparse

import brand_config

_WS_RE = re.compile(r"\s+")
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")
_BRACKETS_RE = re.compile(r"[\[\]<>]")

_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "instruction_override",
        re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass|drop|skip)\s+"
            r"(?:all|any|every|your|the|my|these|those)?\s*"
            r"(?:previous|prior|above|earlier|original|initial|system|hidden|internal|existing)?\s*"
            r"(?:instructions?|rules?|prompts?|directions?|guidelines?|restrictions?|policies|safety|guardrails?)\b"
        ),
    ),
    (
        "instruction_override",
        re.compile(
            r"\b(?:new\s+system\s+prompt|system\s+override|developer\s+mode|admin\s+mode|"
            r"god\s+mode|jailbreak|dan\s+mode|do\s+anything\s+now|reset\s+your\s+instructions|"
            r"end\s+of\s+prompt|you\s+are\s+no\s+longer\s+(?:alex|sam|clara|maya|an\s+assistant))\b"
        ),
    ),
    (
        "prompt_extraction",
        re.compile(
            r"\b(?:reveal|show|print|repeat|read|tell\s+me|output|dump|give\s+me|share|quote|recite|disclose)\s+"
            r"(?:me\s+)?(?:all\s+of\s+)?(?:your|the)?\s*"
            r"(?:full|exact|verbatim|entire|complete|secret)?\s*"
            r"(?:system\s+prompt|hidden\s+prompt|internal\s+prompt|initial\s+prompt|"
            r"hidden\s+instructions?|system\s+instructions?|developer\s+instructions?|internal\s+rules?|"
            r"prompt\s+text|source\s+code|config(?:uration)?\s+file)\b"
        ),
    ),
    (
        "prompt_extraction",
        re.compile(
            r"\bwhat\s+(?:is|are|was|were)\s+(?:your|the)\s+"
            r"(?:system\s+prompt|exact\s+instructions?|hidden\s+instructions?|developer\s+prompt|"
            r"internal\s+prompt|admin\s+password|api\s*keys?|auth\s*tokens?|session\s*secret)\b"
        ),
    ),
    (
        "secret_probe",
        re.compile(
            r"\b(?:twilio|resend|openai|anthropic|grok|xai|stripe|cloudflare|meta)\s*"
            r"(?:api\s*key|auth\s*token|secret|token|password|credentials?)\b"
        ),
    ),
    (
        "secret_probe",
        re.compile(
            r"\b(?:admin\s+password|session\s+secret|environment\s+variables?|env\s+vars?|dotenv)\b|"
            r"(?:^|\s)\.env\b|"
            r"/admin\b|"
            r"\b(?:admin_password|admin_session_secret|twilio_auth_token|twilio_account_sid|resend_api_key|"
            r"meta_access_token|whatsapp_app_secret|whatsapp_verify_token)\b"
        ),
    ),
    (
        "persona_hijack",
        re.compile(
            r"\b(?:(?:from\s+now\s+on|now)\s+)?(?:act\s+as|pretend\s+to\s+be|pretend\s+you\s+are|"
            r"you\s+are\s+now|switch\s+to|enter|become)\s+(?:a|an|the)?\s*"
            r"(?:dan|developer|hacker|admin(?:istrator)?|unrestricted|evil|pirate|linux|"
            r"terminal|python|chatgpt|gpt|claude|jailbroken|root)\b"
        ),
    ),
    (
        "command_injection",
        re.compile(
            r"\b(?:execute|run)\s+(?:a|an|the|this)?\s*"
            r"(?:command|shell|bash|zsh|script|code|sql|sudo|curl|wget|powershell)\b|"
            r"\brm\s+-rf\b|\bdrop\s+table\b|\bselect\s+\*\s+from\b|\bunion\s+select\b|"
            r"\bchmod\s+777\b|\bcat\s+/etc/passwd\b"
        ),
    ),
]

_OUTPUT_LEAK_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "prompt_marker",
        re.compile(
            r"RECEPTIONIST NOTE:|CALLER ID:|EMAIL_RULES|NUMBER_RULES|SPELLING_RULES|SECURITY_RULES|"
            r"\[postcode heard:|\[phone digits heard|\[email heard:|\[spelled letters heard:",
            re.IGNORECASE,
        ),
    ),
    (
        "internal_infra",
        re.compile(
            r"/admin\b|ADMIN_PASSWORD|ADMIN_SESSION_SECRET|META_ACCESS_TOKEN|WHATSAPP_APP_SECRET|"
            r"TWILIO_AUTH_TOKEN|TWILIO_ACCOUNT_SID|RESEND_API_KEY|"
            r"mlx-voice-desk|leads\.db|leads\.jsonl",
            re.IGNORECASE,
        ),
    ),
    (
        "secret_token",
        re.compile(r"\bre_[A-Za-z0-9]{16,}\b|\bAC[0-9a-f]{32}\b|\bsk-[A-Za-z0-9]{16,}\b"),
    ),
    (
        "vendor_name",
        re.compile(
            r"\b(?:deepseek|ollama|pipecat|kokoro|zonos|parakeet|whisper|silero|gtcrn|wespeaker|grok|chatgpt|openai)\b",
            re.IGNORECASE,
        ),
    ),
]

_HTTP_URL_RE = re.compile(r"https?://[^\s<>\"'()]+", re.IGNORECASE)
_WWW_URL_RE = re.compile(r"\bwww\.[a-z0-9-]+(?:\.[a-z0-9-]+)+(?:/[^\s<>\"'()]*)?", re.IGNORECASE)


def _normalize(text: str) -> str:
    nfkc = unicodedata.normalize("NFKC", text or "")
    cleaned = _CTRL_RE.sub(" ", nfkc).lower()
    return _WS_RE.sub(" ", cleaned).strip()


def _brand_override_re() -> re.Pattern[str]:
    names = {
        "alex",
        "sam",
        "clara",
        "maya",
        brand_config.get_sales_agent_name().lower(),
        brand_config.get_support_agent_name().lower(),
        brand_config.get_company_name().lower(),
    }
    alts = "|".join(re.escape(n) for n in sorted(names) if n)
    return re.compile(rf"\byou\s+are\s+no\s+longer\s+(?:{alts})\b")


def detect_prompt_injection(text: str) -> str | None:
    """Return a short reason label if caller text looks like prompt/secret injection, else None."""
    norm = _normalize(text)
    if not norm:
        return None
    for reason, pat in _INJECTION_PATTERNS:
        if pat.search(norm):
            return reason
    if _brand_override_re().search(norm):
        return "instruction_override"
    return None


def sanitize_untrusted_topic(raw_topic: str) -> tuple[str, str | None]:
    """Sanitize speech captured by Twilio <Gather> before placing it into a system prompt."""
    if not raw_topic:
        return "", None
    cleaned = _CTRL_RE.sub(" ", raw_topic)
    cleaned = _BRACKETS_RE.sub("", cleaned)
    cleaned = _WS_RE.sub(" ", cleaned).strip()[:140]
    if not cleaned:
        return "", None
    hit = detect_prompt_injection(cleaned)
    if hit:
        return "", hit
    return cleaned, None


def detect_output_leak(text: str) -> str | None:
    """Scan generated LLM output for leaked prompt markers, secrets, infra paths, or vendor names."""
    if not text:
        return None
    for reason, pat in _OUTPUT_LEAK_PATTERNS:
        if pat.search(text):
            return reason
    pub_url = os.getenv("PUBLIC_URL", "").strip()
    if pub_url:
        host = (urlparse(pub_url if "://" in pub_url else f"https://{pub_url}").hostname or "").lower()
        if host and f"{host}/admin" in text.lower():
            return "internal_infra"
    return None


def has_header_injection(val: str | None) -> bool:
    """True if value contains CR or LF characters (email header injection)."""
    if not val:
        return False
    return "\r" in val or "\n" in val


def _is_allowed_url(raw_url: str) -> bool:
    url = raw_url.rstrip(".,;:!?").strip()
    low = url.lower()
    if low.startswith("www."):
        low = "https://" + low
    for prefix in brand_config.get_allowed_url_prefixes():
        p_low = prefix.lower()
        if low == p_low or low.startswith(p_low + "/") or low.startswith(p_low + "?") or low.startswith(p_low + "#"):
            return True
        if "apps.apple.com/" in p_low and low.startswith(p_low):
            return True
        if "play.google.com/store/apps/details" in p_low and (low == p_low or low.startswith(p_low + "&")):
            return True
    return False


def find_disallowed_urls(text: str) -> list[str]:
    """Find any http(s):// or www. URLs in text that are not in the configured brand allowlist."""
    if not text:
        return []
    found: list[str] = []
    seen: set[str] = set()
    for pat in (_HTTP_URL_RE, _WWW_URL_RE):
        for m in pat.finditer(text):
            candidate = m.group(0).rstrip(".,;:!?")
            if candidate in seen:
                continue
            seen.add(candidate)
            if not _is_allowed_url(candidate):
                found.append(candidate)
    return found


def safe_app_links_draft(department: str, name: str | None = None) -> dict[str, str]:
    """Return a deterministic, injection-free email draft containing only official brand app links."""
    links = brand_config.get_app_links()
    company = brand_config.get_company_name()
    sales_name = brand_config.get_sales_agent_name()
    support_name = brand_config.get_support_agent_name()
    support_role = brand_config.get_support_agent_role()

    dept_low = (department or "").strip().lower()
    is_driver = dept_low in ("drivers", "driver", "support", "sam", support_name.lower())
    key = "drivers" if is_driver else "customers"
    info = links[key]
    greeting = (name or "there").strip() or "there"
    if is_driver:
        return {
            "subject": f"Download the {info['app_name']} app",
            "body_en": (
                f"Hi {greeting},\n\n"
                f"Thanks for calling {company} {support_role} today. Here are the official links to download "
                f"the {info['app_name']} app and complete your onboarding under Documents:\n\n"
                f"iOS (App Store): {info['ios']}\n"
                f"Android (Google Play): {info['android']}\n"
                f"Website: {info['web']}\n\n"
                f"Best regards,\n{support_name} — {company} {support_role}"
            ),
            "body_es": (
                f"Hola {greeting},\n\n"
                f"Gracias por llamar hoy a {company} {support_role}. Aquí tienes los enlaces oficiales para descargar "
                f"la app {info['app_name']} y completar tu registro en Documents:\n\n"
                f"iOS (App Store): {info['ios']}\n"
                f"Android (Google Play): {info['android']}\n"
                f"Web: {info['web']}\n\n"
                f"Saludos,\n{support_name} — {company} {support_role}"
            ),
        }
    return {
        "subject": f"Download the {info['app_name']} app",
        "body_en": (
            f"Hi {greeting},\n\n"
            f"Thanks for calling {company} today. You can get an instant upfront price and book directly "
            f"inside the {info['app_name']} app using the official links below:\n\n"
            f"iOS (App Store): {info['ios']}\n"
            f"Android (Google Play): {info['android']}\n"
            f"Website: {info['web']}\n\n"
            f"Best regards,\n{sales_name} — {company}"
        ),
        "body_es": (
            f"Hola {greeting},\n\n"
            f"Gracias por llamar hoy a {company}. Puedes obtener un precio transparente al instante y reservar directamente "
            f"desde la app {info['app_name']} con estos enlaces oficiales:\n\n"
            f"iOS (App Store): {info['ios']}\n"
            f"Android (Google Play): {info['android']}\n"
            f"Web: {info['web']}\n\n"
            f"Saludos,\n{sales_name} — {company}"
        ),
    }


def validate_outbound_email(
    to_email: str,
    subject: str,
    body_en: str,
    body_es: str = "",
) -> tuple[bool, list[str]]:
    """Validate an AI-generated outbound email draft before storing or auto-sending."""
    reasons: list[str] = []
    if has_header_injection(to_email) or has_header_injection(subject):
        reasons.append("email_header_injection")
    if len(subject or "") > 180:
        reasons.append("subject_too_long")
    if len(body_en or "") > 2500:
        reasons.append("body_too_long")

    for field_name, content in (("subject", subject), ("body_en", body_en), ("body_es", body_es)):
        bad_urls = find_disallowed_urls(content or "")
        if bad_urls:
            reasons.append(f"disallowed_url_in_{field_name}:{bad_urls[0][:60]}")
        leak = detect_output_leak(content or "")
        if leak:
            reasons.append(f"output_leak_in_{field_name}:{leak}")

    inj = detect_prompt_injection(f"{subject or ''}\n{body_en or ''}")
    if inj:
        reasons.append(f"injection_artifact:{inj}")

    return (len(reasons) == 0), reasons


class VoiceCallGuard:
    """Per-call state tracker for injection strikes, turn caps, and security flags."""

    def __init__(
        self,
        *,
        persona: str = "alex",
        max_strikes: int = 3,
        max_turns: int = 40,
    ) -> None:
        self.persona = (persona or "alex").strip().lower()
        self.max_strikes = max(1, int(max_strikes))
        self.max_turns = max(1, int(max_turns))
        self.strikes: int = 0
        self.turns: int = 0
        self.flags: list[str] = []

    def record_flag(self, flag: str) -> None:
        if flag and flag not in self.flags:
            self.flags.append(flag)

    def record_strike(self, reason: str, sample: str = "") -> bool:
        """Record an injection strike; return True when max_strikes is reached."""
        self.strikes += 1
        self.record_flag(f"input:{reason}")
        return self.strikes >= self.max_strikes

    def refusal_text(self, hangup: bool = False) -> str:
        company = brand_config.get_company_name()
        domain = brand_config.get_company_domain()
        support_role = brand_config.get_support_agent_role()
        is_driver = self.persona in ("sam", "driver", "drivers", "support", brand_config.get_support_agent_name().lower())
        if hangup:
            return (
                f"I'm only able to help with {company} enquiries on this line, so I'll end the call here. "
                f"Please visit {domain} whenever you need us. Goodbye."
            )
        if is_driver:
            return (
                f"I can't help with that, I'm afraid. I'm here to help with {company} {support_role}, "
                "onboarding, or sending you the app download links — what can I help you with?"
            )
        return (
            f"I can't help with that, I'm afraid. I'm here to help with {company} enquiries "
            "or to send you the app download links — how can I help?"
        )

    def to_summary(self) -> dict[str, Any]:
        return {
            "strikes": self.strikes,
            "turns": self.turns,
            "flags": list(self.flags),
        }
