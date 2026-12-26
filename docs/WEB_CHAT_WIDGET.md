# Website Chat Widget Integration

`mlx-voice-desk` exposes a public, CORS-protected endpoint (`POST /api/chat`) that shares the exact same live knowledge bases, personas, and security guards as Phone and WhatsApp — without touching `MLX_LOCK`.

## 1. Configure Allowed Origins in `.env`
```env
COMPANY_WEBSITE=https://example.com
CHAT_ALLOWED_ORIGINS=https://example.com,https://www.example.com
CHAT_IP_LIMIT=20
CHAT_SESSION_LIMIT=20
CHAT_RATE_WINDOW_S=300
```
`https://<domain>` and `https://www.<domain>` derived from `COMPANY_WEBSITE` are automatically allowlisted.

## 2. API Contract
**Request:** `POST https://YOUR_PUBLIC_HOST/api/chat`
```json
{
  "sessionId": "web-visitor-uuid-123",
  "message": "Do you cover all of the UK?",
  "persona": "customer",
  "page": "https://example.com/pricing"
}
```
- `persona`: `"customer"` (maps to Sales / `alex`) or `"driver"` (maps to Support / `sam`).
- `page`: optional URL/path context (sanitized against `COMPANY_WEBSITE` or relative `/`).

**Response (`200 OK`):**
```json
{
  "reply": "Yes, we cover the entire United Kingdom...",
  "handoff": true
}
```
(`handoff` is included only when the user requests a human/support escalation or an output guard triggers.)

## 3. Minimal JavaScript Example
```javascript
async function sendChat(sessionId, message, persona = "customer") {
  const res = await fetch("https://YOUR_PUBLIC_HOST/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      sessionId,
      message,
      persona,
      page: window.location.pathname
    })
  });
  if (!res.ok) throw new Error(`Chat HTTP ${res.status}`);
  return res.json();
}
```

## 4. Admin Desk Behavior
- Every non-flagged chat thread is stored in `/admin` under the **Chat** tab.
- To prevent inbox noise, internal email alerts are sent **only once** when a visitor provides contact details (email or UK phone number) or triggers a security flag.
- Automatic customer email sending is intentionally disabled for web chat and WhatsApp so an operator always reviews before emailing.
