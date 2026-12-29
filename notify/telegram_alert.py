import os
import requests


def send_telegram_alert(message: str) -> bool:
    token = (os.getenv("TELEGRAM_BOT_TOKEN") or "").strip()
    chat_id = (os.getenv("TELEGRAM_ID") or "").strip()
    if not token or not chat_id:
        print("[telegram] Skipped: TELEGRAM_BOT_TOKEN or TELEGRAM_ID not set.")
        return False

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": message[:4000],
        "disable_web_page_preview": True,
    }
    try:
        resp = requests.post(url, json=payload, timeout=15)
        if not resp.ok:
            print(f"[telegram] {resp.status_code}: {resp.text}")
            return False
        return True
    except Exception as exc:
        print(f"[telegram] Alert failed: {exc}")
        return False
