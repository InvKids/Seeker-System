"""
Kirim notifikasi teks ke Telegram lewat Bot API -- dipakai dashboard.py
untuk mengabari URL Cloudflare Tunnel begitu tunnel siap, supaya kamu
tidak perlu buka dashboard/SSH cuma untuk tahu link terbaru.

Sengaja pakai `urllib.request` bawaan Python (bukan package `requests`)
supaya tidak nambah dependency baru -- Telegram Bot API cuma butuh satu
HTTP POST sederhana, tidak perlu SDK apa pun.

=========================================
Setup (sekali saja):
=========================================
1. Chat dengan @BotFather di Telegram -> kirim /newbot -> ikuti instruksi
   (kasih nama bot) -> BotFather membalas dengan token, bentuknya seperti
   "123456789:AAFxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx".
2. Kirim pesan apa saja (mis. "halo") ke bot barumu supaya chat_id-nya
   tercatat, lalu buka di browser:
       https://api.telegram.org/bot<TOKEN>/getUpdates
   Cari angka "id" di dalam blok "chat" pada hasil JSON -- itu chat_id-mu.
3. Set kedua env var ini sebelum menjalankan dashboard.py:
       export SEEKER_TG_BOT_TOKEN="123456789:AAFxxxx..."
       export SEEKER_TG_CHAT_ID="987654321"

Kalau salah satu/keduanya kosong (default), send_message() langsung
return False tanpa melakukan apa pun -- notifikasi ini opt-in, bukan wajib.
Gagal kirim (token salah, tidak ada internet, dst) TIDAK PERNAH
menghentikan dashboard -- cuma dicatat ke log.
"""
import json
import urllib.error
import urllib.request

from core import config


def send_message(text):
    """Return True kalau notifikasi berhasil terkirim, False kalau
    notifikasi dimatikan (env var kosong) atau gagal kirim."""
    if not config.TELEGRAM_BOT_TOKEN or not config.TELEGRAM_CHAT_ID:
        return False

    url = f"https://api.telegram.org/bot{config.TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = json.dumps({
        "chat_id": config.TELEGRAM_CHAT_ID,
        "text": text,
    }).encode("utf-8")

    req = urllib.request.Request(
        url, data=payload, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            resp.read()
        return True
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        print(f"[TELEGRAM] Gagal kirim notifikasi (HTTP {e.code}): {body[:200]}. "
              f"Cek SEEKER_TG_BOT_TOKEN/SEEKER_TG_CHAT_ID sudah benar.")
        return False
    except Exception as e:
        print(f"[TELEGRAM] Gagal kirim notifikasi: {e}")
        return False
