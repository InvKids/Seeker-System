#!/bin/bash
# ==========================================================================
# Cloudflare Quick Tunnel -- akses dashboard dari internet tanpa perlu
# 1 jaringan/IP yang sama dengan Pi, GRATIS, tanpa akun/domain.
#
# Cara pasang cloudflared di Raspberry Pi (arm64), lihat juga README:
#   curl -L https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-arm64.deb -o cloudflared.deb
#   sudo dpkg -i cloudflared.deb
#
# Catatan penting: URL trycloudflare.com yang dihasilkan Quick Tunnel
# BERUBAH setiap kali proses ini di-restart (bukan link permanen). Kalau
# butuh URL tetap selamanya, perlu domain sendiri di Cloudflare lalu
# pakai named tunnel (`cloudflared tunnel create` + `route dns`) --
# di luar cakupan skrip ini. Selama proses ini jalan terus (systemd
# Restart=always menjaga itu), URL yang tercatat di outputs/tunnel_url.txt
# akan tetap valid. Dashboard (dashboard.py) menampilkan URL ini otomatis
# di halaman utama & endpoint /status, jadi kamu tidak perlu SSH ke Pi
# untuk tahu link terkini.
# ==========================================================================
set -u

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="$BASE_DIR/outputs"
LOGFILE="$OUT_DIR/tunnel.log"
URLFILE="$OUT_DIR/tunnel_url.txt"
DASH_PORT="${SEEKER_DASH_PORT:-5000}"

mkdir -p "$OUT_DIR"
: > "$LOGFILE"
: > "$URLFILE"

if ! command -v cloudflared >/dev/null 2>&1; then
    echo "[TUNNEL] 'cloudflared' belum terinstall. Lihat komentar di atas skrip ini." >&2
    exit 1
fi

cloudflared tunnel --url "http://localhost:${DASH_PORT}" --logfile "$LOGFILE" &
CF_PID=$!

# cloudflared mencetak URL trycloudflare.com ke logfile begitu tunnel siap.
for i in $(seq 1 30); do
    URL=$(grep -oE 'https://[a-zA-Z0-9.-]+\.trycloudflare\.com' "$LOGFILE" | head -n1 || true)
    if [ -n "$URL" ]; then
        echo "$URL" > "$URLFILE"
        echo "[TUNNEL] Public URL: $URL"
        break
    fi
    sleep 1
done

wait $CF_PID
