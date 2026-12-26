"""Resend email sender and Spanish -> British English reply composer for MLX Voice Desk."""
from __future__ import annotations

import html
import json
import os
import re
from typing import Any

import httpx
from loguru import logger

import brand_config

RESEND_ENDPOINT = "https://api.resend.com/emails"
_URL_RE = re.compile(r"https?://[^\s<>\"']+")


def format_app_links_block(department: str) -> str:
    """Return plain-text official download links for the given department."""
    support_name = brand_config.get_support_agent_name().lower()
    is_driver = (department or "").strip().lower() in ("drivers", "driver", "support", "sam", support_name)
    key = "drivers" if is_driver else "customers"
    info = brand_config.get_app_links()[key]
    return (
        f"{info['app_name']} App Download Links:\n"
        f"- iOS (App Store): {info['ios']}\n"
        f"- Android (Google Play): {info['android']}\n"
        f"- Website: {info['web']}"
    )


def _linkify_escaped(escaped_text: str) -> str:
    def _repl(match: re.Match[str]) -> str:
        raw = match.group(0)
        for marker in ("&lt;", "&gt;", "&quot;"):
            idx = raw.find(marker)
            if idx != -1:
                raw = raw[:idx]
        url = raw.rstrip(".,);!?")
        trail = match.group(0)[len(url):]
        if not url:
            return match.group(0)
        return f'<a href="{url}" style="color:#059669;text-decoration:underline;">{url}</a>{trail}'

    return _URL_RE.sub(_repl, escaped_text)


def has_resend_config() -> bool:
    return bool(os.getenv("RESEND_API_KEY", "").strip() and os.getenv("EMAIL_FROM", "").strip())


def _render_html_card(body_text: str, heading: str | None = None) -> str:
    company = brand_config.get_company_name()
    legal = brand_config.get_company_legal()
    city = brand_config.get_company_city()
    website = brand_config.get_company_website()
    domain = brand_config.get_company_domain()

    paragraphs = []
    for block in (body_text or "").strip().split("\n\n"):
        lines = [_linkify_escaped(html.escape(line)) for line in block.splitlines()]
        if lines:
            paragraphs.append(
                f'<p style="margin:0 0 14px;line-height:1.55;color:#1e293b;font-size:15px;">{"<br>".join(lines)}</p>'
            )
    inner = "".join(paragraphs)
    safe_heading = html.escape(heading or company)
    safe_footer = html.escape(f"{company} · {legal}, {city} · ")
    safe_website = html.escape(website, quote=True)
    safe_domain = html.escape(domain)
    return (
        '<!doctype html><html><body style="margin:0;padding:24px;background:#f1f5f9;'
        'font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Roboto,Helvetica,Arial,sans-serif;">'
        '<table role="presentation" width="100%" cellspacing="0" cellpadding="0" '
        'style="max-width:580px;margin:0 auto;background:#ffffff;border-radius:12px;'
        'border:1px solid #e2e8f0;overflow:hidden;">'
        f'<tr><td style="background:#0f172a;padding:18px 24px;color:#ffffff;font-size:18px;font-weight:700;">'
        f'{safe_heading}</td></tr>'
        f'<tr><td style="padding:24px;">{inner}'
        '<hr style="border:none;border-top:1px solid #e2e8f0;margin:20px 0 14px;">'
        '<p style="margin:0;font-size:12px;color:#64748b;">'
        f'{safe_footer}'
        f'<a href="{safe_website}" style="color:#059669;text-decoration:none;">{safe_domain}</a>'
        '</p></td></tr></table></body></html>'
    )


async def send_email_resend(
    to_email: str,
    subject: str,
    body_text: str,
    *,
    reply_to: str | None = None,
    from_name: str | None = None,
    heading: str | None = None,
) -> dict[str, Any]:
    """Send a branded email through Resend without ever logging the API key."""
    api_key = os.getenv("RESEND_API_KEY", "").strip()
    email_from = brand_config.get_email_from()
    sender_name = (from_name or brand_config.get_email_from_name()).strip()

    if not api_key:
        return {"ok": False, "error": "Missing RESEND_API_KEY"}
    if not to_email or "@" not in to_email:
        return {"ok": False, "error": f"Invalid recipient email: {to_email!r}"}
    if "\r" in to_email or "\n" in to_email or "\r" in (subject or "") or "\n" in (subject or ""):
        logger.warning("[SECURITY] Rejected email with header injection characters")
        return {"ok": False, "error": "Header injection rejected"}

    payload: dict[str, Any] = {
        "from": f"{sender_name} <{email_from}>",
        "to": [to_email.strip()],
        "subject": subject.strip(),
        "text": body_text.strip(),
        "html": _render_html_card(body_text, heading=heading),
    }
    if reply_to:
        payload["reply_to"] = reply_to.strip()

    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(15.0, connect=5.0)) as client:
            resp = await client.post(
                RESEND_ENDPOINT,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json=payload,
            )
        if 200 <= resp.status_code < 300:
            data = resp.json() if resp.content else {}
            rid = data.get("id")
            logger.info(f"[MAIL] sent via Resend to={to_email} id={rid}")
            return {"ok": True, "resend_id": rid}
        err_msg = f"Resend HTTP {resp.status_code}: {resp.text[:240]}"
        logger.warning(f"[MAIL] failed to={to_email}: {err_msg}")
        return {"ok": False, "error": err_msg}
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        logger.warning(f"[MAIL] exception to={to_email}: {err_msg}")
        return {"ok": False, "error": err_msg}


async def compose_bilingual_reply(
    call_record: dict[str, Any],
    spanish_instruction: str,
    ollama_url: str,
    ollama_model: str,
) -> dict[str, str]:
    """Turn the operator's Spanish instruction + call context into a British English email + Spanish preview."""
    company = brand_config.get_company_name()
    domain = brand_config.get_company_domain()
    sales_name = brand_config.get_sales_agent_name()
    support_name = brand_config.get_support_agent_name()
    support_role = brand_config.get_support_agent_role()

    persona = (call_record.get("persona") or "alex").lower()
    is_driver = persona in ("sam", "driver", "drivers", "support", support_name.lower()) or (
        call_record.get("department") == "drivers"
    )
    signature = f"{support_name} — {company} {support_role}" if is_driver else f"{sales_name} — {company}"

    dept_key = "drivers" if is_driver else "customers"
    links_block = format_app_links_block(dept_key)
    system_prompt = (
        f"You are a bilingual commercial assistant for {company} ({domain}), a UK delivery and logistics platform. "
        "The operator writes instructions in Spanish. Convert them into a warm, concise, natural British English "
        f"email signed by '{signature}', plus an accurate Spanish translation so the operator can review it. "
        "Return ONLY valid JSON with exactly these three string keys: subject, body_en, body_es. "
        "Never invent prices, policies, links, or dates not stated in the call context or operator instruction. "
        "When mentioning or sending the app download links, copy these exact official URLs verbatim:\n"
        f"{links_block}\n"
        "Use plain text paragraphs (no markdown)."
    )

    context_summary = (
        f"Department: {support_role if is_driver else 'Customer Sales'}\n"
        f"Caller name: {call_record.get('name') or 'there'}\n"
        f"Email: {call_record.get('email') or ''}\n"
        f"Phone: {call_record.get('phone') or call_record.get('caller') or ''}\n"
        f"Service: {call_record.get('service') or ''}\n"
        f"Item: {call_record.get('item_summary') or ''}\n"
        f"Route: {call_record.get('pickup') or ''} -> {call_record.get('delivery') or ''}\n"
        f"Date: {call_record.get('date') or ''}\n"
        f"Call notes: {call_record.get('notes_en') or ''}\n"
        f"Operator instruction (Spanish): {spanish_instruction.strip()}"
    )

    payload = {
        "model": ollama_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": context_summary},
        ],
        "stream": False,
        "think": False,
        "format": "json",
        "options": {"temperature": 0.3, "num_predict": 600},
    }

    async with httpx.AsyncClient(timeout=httpx.Timeout(25.0, connect=5.0)) as client:
        resp = await client.post(f"{ollama_url.rstrip('/')}/api/chat", json=payload)
        resp.raise_for_status()
        body = resp.json()

    raw = ((body.get("message") or {}).get("content") or "").strip()
    parsed = json.loads(raw)
    return {
        "subject": str(parsed.get("subject") or f"Follow-up from {company}").strip(),
        "body_en": str(parsed.get("body_en") or "").strip(),
        "body_es": str(parsed.get("body_es") or "").strip(),
    }
