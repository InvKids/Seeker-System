#!/usr/bin/env bash
#
# install_mediamtx.sh -- pasang MediaMTX (WebRTC/RTSP/HLS server) di
# Raspberry Pi 5 (Debian bookworm, arm64).
#
# MediaMTX = satu binary statis, tanpa dependency. Skrip ini:
#   1. Deteksi arsitektur (Pi 5 = aarch64 -> aset linux_arm64v8).
#   2. Ambil rilis terbaru dari GitHub (bisa di-override: MEDIAMTX_VERSION=v1.x.y).
#   3. Pasang binary ke /usr/local/bin/mediamtx.
#   4. Salin mediamtx.yml repo ini ke /usr/local/etc/mediamtx.yml.
#   5. Pasang systemd unit seeker-mediamtx.service (kalau ada di repo).
#
# Jalankan dari root repo:  sudo bash scripts/install_mediamtx.sh
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN_DIR="/usr/local/bin"
CFG_DST="/usr/local/etc/mediamtx.yml"

if [[ "${EUID}" -ne 0 ]]; then
  echo "Jalankan dengan sudo: sudo bash scripts/install_mediamtx.sh" >&2
  exit 1
fi

# ---- 1. arsitektur ----
ARCH="$(uname -m)"
case "${ARCH}" in
  aarch64|arm64) ASSET_ARCH="linux_arm64v8" ;;   # Pi 5 64-bit
  armv7l)        ASSET_ARCH="linux_armv7"   ;;   # Pi lama 32-bit
  x86_64|amd64)  ASSET_ARCH="linux_amd64"   ;;   # PC uji
  *) echo "Arsitektur ${ARCH} tidak dikenal." >&2; exit 1 ;;
esac
echo "[*] Arsitektur: ${ARCH} -> aset ${ASSET_ARCH}"

# ---- 2. versi ----
if [[ -n "${MEDIAMTX_VERSION:-}" ]]; then
  TAG="${MEDIAMTX_VERSION}"
else
  echo "[*] Mengambil tag rilis terbaru dari GitHub..."
  TAG="$(curl -fsSL https://api.github.com/repos/bluenviron/mediamtx/releases/latest \
        | grep -oE '"tag_name": *"[^"]+"' | head -1 | cut -d'"' -f4)"
fi
if [[ -z "${TAG}" ]]; then
  echo "Gagal menentukan versi MediaMTX. Set manual: MEDIAMTX_VERSION=v1.9.3 sudo -E bash scripts/install_mediamtx.sh" >&2
  exit 1
fi
echo "[*] Versi: ${TAG}"

URL="https://github.com/bluenviron/mediamtx/releases/download/${TAG}/mediamtx_${TAG}_${ASSET_ARCH}.tar.gz"
TMP="$(mktemp -d)"
trap 'rm -rf "${TMP}"' EXIT

echo "[*] Unduh: ${URL}"
curl -fsSL "${URL}" -o "${TMP}/mediamtx.tar.gz"
tar -xzf "${TMP}/mediamtx.tar.gz" -C "${TMP}"

# ---- 3. pasang binary ----
install -m 0755 "${TMP}/mediamtx" "${BIN_DIR}/mediamtx"
echo "[*] Binary terpasang: ${BIN_DIR}/mediamtx"

# ---- 4. config ----
if [[ -f "${REPO_DIR}/mediamtx.yml" ]]; then
  install -D -m 0644 "${REPO_DIR}/mediamtx.yml" "${CFG_DST}"
  echo "[*] Config terpasang: ${CFG_DST}"
else
  echo "[!] mediamtx.yml tidak ditemukan di repo; pakai default bawaan MediaMTX."
fi

# ---- 5. systemd unit ----
if [[ -f "${REPO_DIR}/seeker-mediamtx.service" ]]; then
  install -m 0644 "${REPO_DIR}/seeker-mediamtx.service" /etc/systemd/system/seeker-mediamtx.service
  systemctl daemon-reload
  systemctl enable seeker-mediamtx.service
  systemctl restart seeker-mediamtx.service
  echo "[*] Service seeker-mediamtx aktif. Status: systemctl status seeker-mediamtx"
else
  echo "[i] Jalankan manual:  mediamtx ${CFG_DST}"
fi

echo "[OK] Selesai. WebRTC: http://<ip-pi>:8889/seeker  |  LL-HLS: http://<ip-pi>:8888/seeker"
