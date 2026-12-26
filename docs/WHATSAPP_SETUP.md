# WhatsApp Business Cloud API Setup

Connect a WhatsApp Business number so your Sales persona (`Alex`) answers first and seamlessly hands driver/support enquiries over to your Support persona (`Sam`).

## 1. Meta Developer Setup
1. Open [Meta for Developers](https://developers.facebook.com/apps/) and create (or open) a **Business** app.
2. Add the **WhatsApp** product to your app.
3. Under **WhatsApp → API Setup**, note your **Phone Number ID** (`META_WA_PHONE_ID`).
4. In **Business Settings → System Users**, generate a permanent System User access token with `whatsapp_business_messaging` and `whatsapp_business_management` permissions.
5. Note your **App Secret** under **App Settings → Basic**.

## 2. Configure `.env`
```env
META_ACCESS_TOKEN=your_permanent_system_user_token
META_WA_PHONE_ID=123456789012345
META_WA_DISPLAY_NUMBER=+44 7700 900123
WHATSAPP_VERIFY_TOKEN=generate-a-random-verify-string
WHATSAPP_APP_SECRET=your_meta_app_secret
WHATSAPP_VALIDATE_SIGNATURE=1
```

## 3. Configure the Webhook
1. In **WhatsApp → Configuration**, set:
   - **Callback URL:** `https://YOUR_PUBLIC_HOST/whatsapp/webhook`
   - **Verify token:** exact value of `WHATSAPP_VERIFY_TOKEN`
2. Click **Verify and save**.
3. Subscribe to the **`messages`** webhook field.

## 4. How Handoff & Replies Work
- Incoming messages are verified against `X-Hub-Signature-256` using `WHATSAPP_APP_SECRET`.
- Sales (`alex`) answers first; if the message contains driver/support keywords or the model outputs `[TRANSFER_SAM]`, the thread switches cleanly to Support (`sam`).
- Non-text attachments (images, documents, voice notes) are never downloaded; the bot politely asks drivers to upload documents inside the app.
- Every thread appears under the **WhatsApp** tab in `/admin`, where operators can also reply directly using **Enviar por WhatsApp**.
