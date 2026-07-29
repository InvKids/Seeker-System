"""
Konfigurasi terpusat untuk seluruh Seeker System.

Sebelumnya realtime_seeker.py dan test_footage.py masing-masing punya
konstanta sendiri (FRAME_WIDTH, path model, dsb) yang gampang beda-beda
tanpa sengaja. Sekarang semua modul (realtime_seeker.py, test_footage.py,
dashboard.py, core/detector_*.py, mavlink.py) baca dari satu tempat ini.

Semua nilai bisa di-override lewat environment variable tanpa ubah kode
-- berguna supaya systemd unit (seeker.service) bisa set resolusi/backend
berbeda dari saat kamu test manual di terminal.
"""
import os


def _env_bool(name, default):
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


# =========================================
# VIDEO / KAMERA
# =========================================
# Resolusi stream utama (dipakai untuk overlay HUD, recording, dan preview
# dashboard). Dinaikkan dari 640x360 -> 1280x720 karena beban AI sekarang
# ditangani Hailo (NPU terpisah), bukan CPU, jadi resolusi lebih tinggi
# tidak lagi jadi bottleneck utama.
FRAME_WIDTH  = int(os.getenv("SEEKER_WIDTH", 1280))
FRAME_HEIGHT = int(os.getenv("SEEKER_HEIGHT", 720))

# FPS target untuk Picamera2 (lihat catatan di realtime_seeker.py -- Pi
# akan coba capture sedekat mungkin ke nilai ini, tergantung mode sensor
# kamera Arducam yang dipakai).
CAMERA_FPS = int(os.getenv("SEEKER_FPS", 30))

# Ukuran input model deteksi (persegi). 640 = default umum ekspor
# YOLOv8n ke Hailo. Frame utama akan di-letterbox ke ukuran ini sebelum
# masuk ke detector, jadi FRAME_WIDTH/HEIGHT di atas bebas rasio berapa
# pun tanpa distorsi.
AI_INPUT_SIZE = int(os.getenv("SEEKER_AI_SIZE", 640))

# Autofocus Arducam IMX519 (dukungan AF bawaan sensor lewat libcamera):
#   "continuous" -> AF terus menyesuaikan, gambar paling tajam tapi bisa
#                   sedikit "hunting" (fokus goyang) saat target kecil/cepat
#   "auto"       -> AF dipicu sekali saat start lalu dikunci (stabil,
#                   cocok kalau jarak target relatif konsisten)
#   "manual"     -> fokus tetap di CAMERA_LENS_POSITION, paling stabil/
#                   prediktif untuk tracking tapi harus di-tune manual
CAMERA_AF_MODE = os.getenv("SEEKER_AF_MODE", "continuous").strip().lower()
# Dipakai kalau CAMERA_AF_MODE="manual". Satuan dioptri (1/meter jarak
# fokus) -- makin besar = fokus makin dekat. 0 = infinity/jauh.
CAMERA_LENS_POSITION = float(os.getenv("SEEKER_LENS_POSITION", 0.0))

# =========================================
# TRACKING / RE-ID (lihat core/target_manager.py)
# =========================================
# Jumlah frame deteksi berturut-turut sebelum ACQUIRE -> LOCK (anti nge-lock
# noise 1 frame).
ACQUIRE_FRAMES = int(os.getenv("SEEKER_ACQUIRE_FRAMES", 3))
# Berapa lama (detik) posisi target ditahan saat hilang/terhalang sebelum
# benar-benar lepas ke SEARCH. Ini juga jendela waktu re-ID untuk mengenali
# target yang muncul lagi setelah occlusion (DJI-style look-back). Naikkan
# kalau target sering terhalang lama; turunkan kalau mau cepat lepas.
TARGET_TIMEOUT = float(os.getenv("SEEKER_TARGET_TIMEOUT", 5.0))

# =========================================
# BACKEND DETEKSI
# =========================================
# "hailo" -> AI HAT+ (Hailo-8L, 13 TOPS), pakai file .hef di HEF_MODELS
# "torch" -> fallback CPU/PyTorch (ultralytics .pt), dipakai kalau HAT
#            belum terpasang / untuk banding-banding akurasi & FPS
DETECTION_BACKEND = os.getenv("SEEKER_BACKEND", "hailo").strip().lower()

# label -> path .hef. Label ini yang dipakai sebagai nama kelas hasil
# deteksi (jadi ditulis "CAR" / "MILITARY" di HUD & telemetry), karena
# model per-kelas hasil compile Hailo biasanya tidak menyertakan nama
# kelas yang deskriptif di HEF-nya.
HEF_MODELS = {
    "car":      os.getenv("SEEKER_HEF_CAR", "models/hailo/yolov8n_car.hef"),
    "military": os.getenv("SEEKER_HEF_MILITARY", "models/hailo/yolov8n_military.hef"),
}

# Model fallback untuk backend "torch" / test_footage.py
TORCH_MODEL_PATH = os.getenv("SEEKER_TORCH_MODEL", "models/best_test.pt")
TORCH_IMGSZ       = int(os.getenv("SEEKER_TORCH_IMGSZ", 416))

CONF_THRESHOLD = float(os.getenv("SEEKER_CONF", 0.25))
IOU_THRESHOLD  = float(os.getenv("SEEKER_IOU", 0.45))

# =========================================
# MAVLINK / PIXHAWK
# =========================================
# Dibiarkan enabled by default meski Pixhawk belum kamu pasang -- aman,
# MavlinkLink cuma retry di background thread dan tidak memblokir apa pun
# (lihat mavlink.py). Set 0 kalau mau mematikan total percobaan koneksi
# (misal saat uji di meja tanpa serial device sama sekali). Begitu
# Pixhawk terpasang di /dev/ttyAMA0, tidak perlu ubah apa-apa lagi --
# link akan otomatis connect di percobaan retry berikutnya.
ENABLE_MAVLINK = _env_bool("SEEKER_MAVLINK", True)
MAVLINK_PORT   = os.getenv("SEEKER_MAV_PORT", "/dev/ttyAMA0")
MAVLINK_BAUD   = int(os.getenv("SEEKER_MAV_BAUD", 57600))
# Hanya kirim yaw command saat state == LOCK, dan dibatasi rate-nya biar
# tidak membanjiri link serial Pixhawk tiap frame.
MAVLINK_SEND_HZ = float(os.getenv("SEEKER_MAV_HZ", 10))
# Retry connect pakai exponential backoff (mulai MAVLINK_RETRY_MIN,
# dobel tiap gagal sampai MAVLINK_RETRY_MAX) -- supaya kalau Pixhawk
# belum dipasang, log tidak dibanjiri percobaan connect tiap 3 detik
# terus-terusan.
MAVLINK_RETRY_MIN = float(os.getenv("SEEKER_MAV_RETRY_MIN", 2))
MAVLINK_RETRY_MAX = float(os.getenv("SEEKER_MAV_RETRY_MAX", 30))

# =========================================
# GUIDANCE (visual servoing -> yaw/pitch/roll/throttle)
# =========================================
# Terjemahan error piksel target -> perintah 4-axis untuk flight controller
# (lihat core/guidance.py). Desain FOLLOW + STANDOFF: drone mengikuti &
# menjaga target terkunci sambil JAGA JARAK (tidak menabrak). SEMUA gain
# WAJIB di-tune di ArduPilot SITL dulu sebelum ke wahana asli. Default pelan.
GUID_YAW_KP   = float(os.getenv("SEEKER_GUID_YAW_KP", 0.9))
GUID_YAW_KI   = float(os.getenv("SEEKER_GUID_YAW_KI", 0.0))
GUID_YAW_KD   = float(os.getenv("SEEKER_GUID_YAW_KD", 0.05))
GUID_ROLL_KP  = float(os.getenv("SEEKER_GUID_ROLL_KP", 0.5))
GUID_ROLL_KI  = float(os.getenv("SEEKER_GUID_ROLL_KI", 0.0))
GUID_ROLL_KD  = float(os.getenv("SEEKER_GUID_ROLL_KD", 0.03))
GUID_THR_KP   = float(os.getenv("SEEKER_GUID_THR_KP", 0.8))
GUID_THR_KI   = float(os.getenv("SEEKER_GUID_THR_KI", 0.0))
GUID_THR_KD   = float(os.getenv("SEEKER_GUID_THR_KD", 0.05))
GUID_PITCH_KP = float(os.getenv("SEEKER_GUID_PITCH_KP", 1.2))
GUID_PITCH_KI = float(os.getenv("SEEKER_GUID_PITCH_KI", 0.0))
GUID_PITCH_KD = float(os.getenv("SEEKER_GUID_PITCH_KD", 0.08))
# Area mati di tengah frame (fraksi 0..1) -- di dalam ini target dianggap
# sudah center, perintah = 0 (anti jitter).
GUID_DEADZONE = float(os.getenv("SEEKER_GUID_DEADZONE", 0.04))
# Ukuran target yang diinginkan = tinggi box / tinggi frame. Ini yang
# menentukan JARAK STANDOFF: makin besar -> drone jaga jarak makin dekat.
# 0.5 = target mengisi setengah tinggi frame.
GUID_SIZE_SETPOINT = float(os.getenv("SEEKER_GUID_SIZE_SETPOINT", 0.5))
# Batas |perintah| tiap axis (ternormalisasi). 1.0 = full authority.
GUID_MAX_CMD    = float(os.getenv("SEEKER_GUID_MAX_CMD", 1.0))
GUID_ROLL_ENABLE = _env_bool("SEEKER_GUID_ROLL", True)

# =========================================
# RECORDING / DASHBOARD PREVIEW
# =========================================
RECORD_VIDEO     = _env_bool("SEEKER_RECORD", True)
# FPS penulisan outputs/realtime.jpg untuk dashboard -- sengaja dibatasi
# supaya encode+write JPEG tiap frame AI tidak jadi bottleneck. Loop
# deteksi & PID/MAVLink tetap jalan secepat Hailo, tidak ikut dibatasi.
JPEG_PUBLISH_FPS = int(os.getenv("SEEKER_JPEG_FPS", 20))
JPEG_QUALITY     = int(os.getenv("SEEKER_JPEG_QUALITY", 78))

OUTPUT_DIR    = os.getenv("SEEKER_OUTPUT_DIR", "outputs")
VIDEO_OUTPUT  = os.path.join(OUTPUT_DIR, "realtime_out.mp4")
PREVIEW_JPEG  = os.path.join(OUTPUT_DIR, "realtime.jpg")
TELEMETRY_JSON = os.path.join(OUTPUT_DIR, "telemetry.json")
TELEMETRY_CSV  = os.path.join(OUTPUT_DIR, "telemetry_log.csv")
TUNNEL_URL_FILE = os.path.join(OUTPUT_DIR, "tunnel_url.txt")
TUNNEL_LOG_FILE = os.path.join(OUTPUT_DIR, "tunnel.log")

# =========================================
# LIVE STREAM WEBRTC (H.264 -> RTSP -> MediaMTX -> WebRTC)
# =========================================
# Ganti feed MJPEG lama (frame-by-frame JPEG yang menumpuk delay saat wifi
# jelek) dengan H.264 via WebRTC yang tetap realtime. Frame ber-anotasi
# di-encode libx264 (Pi 5 tidak punya encoder HW) lalu di-publish ke
# MediaMTX. Lihat core/video_streamer.py, mediamtx.yml, dan dashboard.py.
STREAM_ENABLE  = _env_bool("SEEKER_STREAM", True)
# URL RTSP tempat kita PUBLISH (MediaMTX mendengarkan di sini secara default).
STREAM_RTSP_URL = os.getenv("SEEKER_STREAM_RTSP", "rtsp://127.0.0.1:8554/seeker")
# Bitrate target (kbps). 2500 pas untuk 720p30 di jaringan lokal/wifi;
# turunkan (mis. 1200) kalau uplink drone ke ground station terbatas.
STREAM_BITRATE = int(os.getenv("SEEKER_STREAM_BITRATE", 2500))
# libx264 (default, software -- satu-satunya pilihan di Pi 5) atau
# h264_v4l2m2m (kalau pindah ke Pi 4 / punya encoder HW V4L2).
STREAM_ENCODER = os.getenv("SEEKER_STREAM_ENCODER", "libx264").strip()
# Base URL WebRTC (WHEP) MediaMTX yang dibaca player di dashboard. Port
# default WebRTC MediaMTX = 8889. Path stream = "seeker".
STREAM_WEBRTC_URL = os.getenv("SEEKER_STREAM_WEBRTC", "")  # kosong = auto (hostname browser :8889)

# =========================================
# DASHBOARD WEB
# =========================================
DASHBOARD_HOST = os.getenv("SEEKER_DASH_HOST", "0.0.0.0")
DASHBOARD_PORT = int(os.getenv("SEEKER_DASH_PORT", 5000))
# Kalau diisi, dashboard akan minta HTTP Basic Auth. Kosongkan kalau
# masih uji coba di jaringan lokal saja. WAJIB diisi kalau dashboard
# akan diexpose ke internet lewat tunnel (lihat README bagian keamanan).
DASHBOARD_USER = os.getenv("SEEKER_DASH_USER", "")
DASHBOARD_PASS = os.getenv("SEEKER_DASH_PASS", "")

# Kalau True, dashboard.py otomatis menjalankan Cloudflare Quick Tunnel
# sendiri saat start (tidak perlu lagi jalankan scripts/start_tunnel.sh
# manual di terminal terpisah). Set 0 kalau mau tetap kontrol manual lewat
# start_tunnel.sh (misal supaya tidak dobel proses cloudflared kalau
# keduanya dijalankan bersamaan).
AUTO_TUNNEL = _env_bool("SEEKER_AUTO_TUNNEL", True)

# =========================================
# NOTIFIKASI TELEGRAM (opsional)
# =========================================
# Kirim URL Cloudflare Tunnel otomatis ke Telegram begitu tunnel siap --
# lihat core/telegram_notify.py. Cara dapat kedua nilai ini:
#   1. Chat dengan @BotFather di Telegram -> /newbot -> ikuti instruksi ->
#      dapat token seperti "123456789:AAF...".
#   2. Kirim pesan apa saja ke bot barumu, lalu buka di browser:
#      https://api.telegram.org/bot<TOKEN>/getUpdates
#      cari angka "id" di dalam blok "chat" -- itu chat_id kamu.
# Kosongkan salah satu/keduanya untuk mematikan notifikasi ini (default).
TELEGRAM_BOT_TOKEN = os.getenv("SEEKER_TG_BOT_TOKEN", "")
TELEGRAM_CHAT_ID   = os.getenv("SEEKER_TG_CHAT_ID", "")
