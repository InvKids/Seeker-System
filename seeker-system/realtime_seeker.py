"""
Seeker System -- mode kamera realtime (Picamera2 + AI HAT+ / Hailo-8L).

Perubahan besar dari versi sebelumnya (lihat README untuk detail):
  1. PID yaw/pitch sekarang benar-benar terkirim ke Pixhawk lewat
     MavlinkLink (sebelumnya dihitung tapi tidak pernah dipakai).
  2. Backend deteksi bisa Hailo (AI HAT+, default) atau Torch/CPU,
     dipilih lewat core/config.py -- lihat core/detector.py.
  3. Capture kamera & loop AI event-driven (bukan busy loop), sehingga
     tidak memproses ulang frame yang sama dan tidak makan CPU sia-sia.
  4. Picamera2 diminta "RGB888" dan dipakai langsung -- di Picamera2 format
     ini menghasilkan array ber-urutan BGR (siap OpenCV) TANPA cvtColor.
     Menambah cvtColor akan menukar channel R<->B. AWB + Saturation dipaksa
     nyala supaya warna tidak jatuh ke abu-abu.
  5. Video recording & JPEG preview dashboard ditulis di thread terpisah
     (OutputWriter) supaya I/O disk tidak memblokir loop deteksi.

Perubahan lock/tracking (surveillance-style):
  6. Selama ada deteksi mobil/military vehicle, bounding box + crosshair
     SELALU mengikuti objek (TargetManager re-acquire via IoU/jarak,
     fallback deteksi terdekat -- tidak pernah "diam" selama objek terlihat).
  7. State machine: SEARCH -> ACQUIRE -> LOCK -> LOST (state COAST DIHAPUS).
     ACQUIRE  = deteksi baru dikonfirmasi ACQUIRE_FRAMES frame berturut-turut
                dulu sebelum LOCK (tidak nge-lock noise 1 frame).
     LOST     = deteksi kedip sesaat (< TARGET_TIMEOUT); posisi terakhir
                ditahan di layar TANPA extrapolasi. Objek muncul lagi ->
                langsung LOCK; lewat timeout -> SEARCH, Kalman & PID
                di-reset supaya lock berikutnya snap ke target baru.
  8. Kalman filter diperbaiki (kovarians diinisialisasi benar + tanpa
     prediksi dobel) -- crosshair sekarang menempel di objek, tidak lagi
     tertinggal/overshoot. Lihat core/kalman_tracker.py.

Perubahan revisi ini (performa & robustness):
  9. `raw_frame = process_frame.copy()` DIHAPUS. Copy penuh 1280x720x3
     (~2.6 MB) per frame = ~78 MB/s memcpy sia-sia di 30 fps. Frame bersih
     hanya benar-benar dibutuhkan di dua tempat:
       - TargetManager.select_target()  -> dipanggil SEBELUM ada gambar
                                           apa pun di process_frame, jadi
                                           process_frame sendiri masih bersih.
       - SEEKER VIEW (PiP)              -> cuma butuh crop kecil, diambil
                                           sekali via extract_seeker_crop()
                                           sebelum overlay digambar.
 10. Frame sequence counter: loop AI tidak pernah memproses ulang frame yang
     sama, dan tidak pernah memproses frame basi kalau event ter-clear di
     waktu yang salah (race set()/clear() versi lama).
 11. Kapabilitas `conf_threshold` detector dicek SEKALI di startup pakai
     inspect.signature. Versi lama pakai try/except TypeError tiap frame --
     kalau TypeError-nya justru muncul DARI DALAM detector, inferensi
     dijalankan dua kali diam-diam.
 12. Reset saat SEARCH (clear_points/guidance.reset/kalman_reset/
     manager.release) hanya dijalankan saat TRANSISI ke SEARCH, bukan
     berulang tiap frame selama tidak ada target.
 13. [AI ERROR] sekarang mencetak traceback (throttled) -- exception di
     tengah loop tidak lagi jadi satu baris tanpa nomor baris.
 14. Shutdown lebih rapi: frame_ready di-set supaya ai_loop tidak menunggu
     timeout, join pakai batas waktu, MAVLink & detector ditutup.
"""
from core import config
from core.detector import build_detector
from core.pid import PID
from core.seeker_state import SeekerState
from core.kalman_tracker import update as kalman_update, reset as kalman_reset
from core.trajectory import add_point, get_points, clear_points
from core.target_manager import TargetManager
from core.performance import calculate_fps
from core.guidance import Guidance
from core.output_writer import OutputWriter
from core.video_streamer import H264Streamer
from mavlink import MavlinkLink
from picamera2 import Picamera2
from libcamera import controls as libcamera_controls

import cv2
import threading
import time
import os
import json
import csv
import inspect
import traceback
import psutil
import datetime
import numpy as np

# =========================
# GLOBAL
# =========================
frame       = None
frame_seq   = 0            # dinaikkan tiap frame baru dari kamera
frame_lock  = threading.Lock()
frame_ready = threading.Event()
running     = True

seeker_state   = SeekerState.SEARCH
last_seen_time = time.time()
acquire_count  = 0

# Jumlah frame deteksi berturut-turut sebelum ACQUIRE -> LOCK.
ACQUIRE_FRAMES = int(getattr(config, "ACQUIRE_FRAMES", 3))

# Berapa lama posisi terakhir ditahan di layar (state LOST) saat deteksi
# kedip / target terhalang sebelum benar-benar SEARCH. Dinaikkan 2->5s
# supaya re-ID (appearance look-back) punya waktu mengenali target yang
# muncul lagi setelah occlusion, tanpa kadung reset ke SEARCH & ID baru.
TARGET_TIMEOUT = getattr(config, "TARGET_TIMEOUT", 5.0)

# lost_timeout TargetManager dibuat SAMA dengan TARGET_TIMEOUT supaya HUD
# (yang berhenti hold di TARGET_TIMEOUT) dan lock internal manager lepas
# bersamaan -- kalau manager lepas lebih dulu, ID target hilang percuma.
manager = TargetManager(lost_timeout=TARGET_TIMEOUT)

os.makedirs(config.OUTPUT_DIR, exist_ok=True)

# =========================
# DETECTOR (Hailo AI HAT+ atau Torch, lihat core/config.py)
# =========================
detector = build_detector()

# Cek SEKALI apakah detector.infer() menerima conf_threshold. Versi lama
# membungkus pemanggilan dengan try/except TypeError setiap frame -- kalau
# TypeError-nya berasal dari dalam detector (bukan dari signature), frame
# akan di-inferensi DUA KALI tanpa ada tanda apa pun di log.
try:
    _infer_params = inspect.signature(detector.infer).parameters
    _DET_ACCEPTS_CONF = (
        "conf_threshold" in _infer_params
        or any(p.kind is inspect.Parameter.VAR_KEYWORD
               for p in _infer_params.values())
    )
except (TypeError, ValueError):
    _DET_ACCEPTS_CONF = False

if not _DET_ACCEPTS_CONF:
    print("[WARN] detector.infer() tidak menerima conf_threshold -- "
          "hysteresis confidence LOCK/SEARCH tidak aktif.")

# =========================
# MAVLINK (non-blocking, connect di background -- lihat mavlink.py)
# =========================
mav_link = MavlinkLink()

# =========================
# GUIDANCE (piksel 2D -> yaw/pitch/roll/throttle, follow + standoff)
# =========================
# Menerjemahkan error piksel target jadi perintah 4-axis untuk flight
# controller. Gain/setpoint dari core/config.py (GUID_*). Lihat
# core/guidance.py. WAJIB tune di ArduPilot SITL sebelum wahana asli.
guidance = Guidance(
    yaw=(config.GUID_YAW_KP, config.GUID_YAW_KI, config.GUID_YAW_KD),
    roll=(config.GUID_ROLL_KP, config.GUID_ROLL_KI, config.GUID_ROLL_KD),
    throttle=(config.GUID_THR_KP, config.GUID_THR_KI, config.GUID_THR_KD),
    pitch=(config.GUID_PITCH_KP, config.GUID_PITCH_KI, config.GUID_PITCH_KD),
    deadzone=config.GUID_DEADZONE,
    size_setpoint=config.GUID_SIZE_SETPOINT,
    max_cmd=config.GUID_MAX_CMD,
    roll_enable=config.GUID_ROLL_ENABLE,
)

# =========================
# COLORS & FONT
# =========================
GREEN     = (0, 255, 80)
GREEN_DIM = (0, 140, 40)
WHITE     = (220, 220, 220)
RED       = (0, 60, 255)
CYAN      = (0, 220, 220)
ORANGE    = (0, 165, 255)
FONT      = cv2.FONT_HERSHEY_SIMPLEX

# Ukuran picture-in-picture SEEKER VIEW.
PIP_W, PIP_H = 170, 120


def get_cpu_temp():
    try:
        with open("/sys/class/thermal/thermal_zone0/temp", "r") as f:
            temp = int(f.read().strip()) / 1000.0
        return round(temp, 1)
    except Exception:
        return 0.0


# =========================
# RESOURCE SAMPLER (CPU/suhu) -- thread sendiri
# =========================
# psutil.cpu_percent() yang dipanggil tiap frame (interval ~mikro) tidak
# akurat DAN menambah overhead. Sampler ini mengukur CPU sistem over jendela
# 0.5 detik di thread terpisah, jadi angka di HUD/telemetry stabil & realtime,
# dan loop AI tidak lagi baca /sys tiap frame.
# Catatan penting: di Pi 5 sebagian besar beban DETEKSI ada di Hailo (NPU, di
# luar CPU). Jadi CPU sistem terbaca ~40% itu MEMANG WAJAR -- bukan bug, bukan
# angka yang "kurang". Ini menampilkannya dengan benar. Kalau ingin lihat inti
# CPU yang paling sibuk (indikator bottleneck loop), lihat catatan di README.
_cpu_percent = 0.0
_cpu_temp    = 0.0


def _resource_sampler():
    global _cpu_percent, _cpu_temp
    while running:
        try:
            _cpu_percent = psutil.cpu_percent(interval=0.5)  # blocking 0.5s window
        except Exception:
            time.sleep(0.5)
        _cpu_temp = get_cpu_temp()


# =========================
# TELEMETRY WRITER (throttled)
# =========================
# telemetry.json ditulis ke disk tiap frame + os.replace = 30 tulis/detik ke
# SD card, padahal dashboard cuma baca ~7-12Hz. Dibatasi ke TELEMETRY_WRITE_HZ
# (data sama, cuma lebih jarang ditulis) -> kurangi I/O, naikkan FPS.
TELEMETRY_WRITE_INTERVAL = 1.0 / float(getattr(config, "TELEMETRY_WRITE_HZ", 12))
_last_json_write = 0.0


def _write_telemetry(telemetry, force=False):
    global _last_json_write
    now_t = time.time()
    if not force and (now_t - _last_json_write) < TELEMETRY_WRITE_INTERVAL:
        return
    _last_json_write = now_t
    tmp_json = config.TELEMETRY_JSON + ".tmp"
    with open(tmp_json, "w") as f:
        json.dump(telemetry, f)
    os.replace(tmp_json, config.TELEMETRY_JSON)


def draw_text(img, text, x, y, color=GREEN, scale=0.45, thick=1):
    cv2.putText(img, text, (x, y), FONT, scale, color, thick, cv2.LINE_AA)


def draw_panel(img, x, y, w, h, alpha=0.50):
    # OPTIMASI: hanya olah ROI panel, bukan copy+blend SELURUH frame seperti
    # versi lama (overlay = img.copy() -> 1280x720 per panel, 2-3x/frame).
    # Hasil visual identik (panel = area gelap semi-transparan) tapi ~100x
    # lebih murah -> naikkan FPS tanpa mengubah tampilan.
    H_, W_ = img.shape[:2]
    x1 = max(0, x); y1 = max(0, y)
    x2 = min(W_, x + w); y2 = min(H_, y + h)
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    cv2.addWeighted(roi, 1.0 - alpha, roi, 0.0, 0.0, dst=roi)  # roi *= (1-alpha)


def draw_tracking_crosshair(img, tx, ty, W, H, color=GREEN):
    cx, cy = int(tx), int(ty)
    cv2.line(img, (0, cy), (W, cy), color, 1, cv2.LINE_AA)
    cv2.line(img, (cx, 0), (cx, H), color, 1, cv2.LINE_AA)
    for x in range(0, W, 80):
        cv2.line(img, (x, cy - 4), (x, cy + 4), color, 1)
    for y in range(0, H, 80):
        cv2.line(img, (cx - 4, y), (cx + 4, y), color, 1)
    sq = 12
    cv2.rectangle(img, (cx - sq, cy - sq), (cx + sq, cy + sq), color, 1, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), 2, color, -1)


def draw_static_crosshair(img, W, H):
    cx, cy = W // 2, H // 2
    cv2.line(img, (0, cy), (W, cy), GREEN_DIM, 1, cv2.LINE_AA)
    cv2.line(img, (cx, 0), (cx, H), GREEN_DIM, 1, cv2.LINE_AA)
    sq = 12
    cv2.rectangle(img, (cx - sq, cy - sq), (cx + sq, cy + sq), GREEN_DIM, 1)


# =========================
# SEEKER VIEW (PiP) -- dipisah jadi ambil-crop & gambar
# =========================
def extract_seeker_crop(src, tx, ty, bw, bh, W, H):
    """Ambil crop kecil di sekitar target DARI FRAME BERSIH, langsung
    di-resize ke ukuran PiP. Harus dipanggil SEBELUM overlay (trajectory,
    crosshair, bbox, label) digambar ke frame -- itulah alasan versi lama
    perlu raw_frame = process_frame.copy() sebesar 2.6 MB per frame.
    cv2.resize() sudah mengembalikan array baru, jadi crop ini aman dipakai
    setelah frame sumber dicoret-coret."""
    pad = 50
    cx_, cy_ = int(tx), int(ty)
    half_w = max(bw // 2 + pad, 70)
    half_h = max(bh // 2 + pad, 70)

    x1c = max(cx_ - half_w, 0)
    y1c = max(cy_ - half_h, 0)
    x2c = min(cx_ + half_w, W)
    y2c = min(cy_ + half_h, H)

    if x2c <= x1c or y2c <= y1c:
        return None

    crop = src[y1c:y2c, x1c:x2c]
    if crop.size == 0:
        return None
    return cv2.resize(crop, (PIP_W, PIP_H))


def draw_seeker_view(img, crop_resized, W, H):
    if crop_resized is None:
        return

    margin = 14
    px = W - PIP_W - margin
    py = H - PIP_H - margin - 6

    draw_panel(img, px - 2, py - 20, PIP_W + 4, PIP_H + 22, alpha=0.6)
    cv2.rectangle(img, (px - 2, py - 20), (px + PIP_W + 2, py - 2), (0, 80, 30), -1)
    draw_text(img, "SEEKER VIEW", px + 4, py - 6, GREEN, 0.40)
    img[py:py + PIP_H, px:px + PIP_W] = crop_resized
    cv2.rectangle(img, (px, py), (px + PIP_W, py + PIP_H), GREEN, 1)
    mx, my = px + PIP_W // 2, py + PIP_H // 2
    cv2.line(img, (px, my), (px + PIP_W, my), GREEN_DIM, 1)
    cv2.line(img, (mx, py), (mx, py + PIP_H), GREEN_DIM, 1)
    sq = 6
    cv2.rectangle(img, (mx - sq, my - sq), (mx + sq, my + sq), GREEN, 1)


# =========================
# AUTOFOCUS (Arducam IMX519)
# =========================
def _apply_autofocus(picam2):
    """Set mode AF sesuai core/config.py CAMERA_AF_MODE. IMX519 mendukung
    AF lewat libcamera controls (AfMode/LensPosition/AfTrigger) -- dipisah
    dari create_video_configuration() karena beberapa control ini cuma
    bisa diset lewat set_controls() setelah kamera start."""
    mode = config.CAMERA_AF_MODE
    try:
        if mode == "manual":
            picam2.set_controls({
                "AfMode": libcamera_controls.AfModeEnum.Manual,
                "LensPosition": config.CAMERA_LENS_POSITION,
            })
        elif mode == "auto":
            picam2.set_controls({"AfMode": libcamera_controls.AfModeEnum.Auto})
            picam2.set_controls({"AfTrigger": libcamera_controls.AfTriggerEnum.Start})
        else:
            if mode != "continuous":
                print(f"[WARN] SEEKER_AF_MODE='{mode}' tidak dikenal, pakai 'continuous'.")
            picam2.set_controls({"AfMode": libcamera_controls.AfModeEnum.Continuous})
        print(f"[INFO] Autofocus IMX519: mode={mode}"
              + (f" lens_position={config.CAMERA_LENS_POSITION}" if mode == "manual" else ""))
    except Exception as e:
        # Jangan matikan seluruh kamera cuma karena AF gagal di-set (mis.
        # sensor bukan IMX519, atau versi libcamera lama tidak punya
        # control ini) -- capture tetap jalan, cuma tanpa kontrol AF eksplisit.
        print(f"[WARN] Gagal set autofocus ({e}). Capture tetap lanjut tanpa kontrol AF eksplisit.")


# =========================
# WARNA / WHITE BALANCE (anti abu-abu)
# =========================
def _apply_color_controls(picam2):
    """Paksa AWB nyala + saturation normal. Kalau salah satu control tidak
    didukung versi libcamera, jangan bikin kamera gagal -- coba satu-satu."""
    for ctrl in ({"AwbEnable": True}, {"Saturation": 1.0}):
        try:
            picam2.set_controls(ctrl)
        except Exception as e:
            print(f"[WARN] Gagal set {list(ctrl.keys())[0]} ({e}).")


# =========================
# CAMERA READER THREAD (Picamera2)
# =========================
def video_loop():
    global frame, frame_seq, running

    try:
        picam2 = Picamera2()
        video_config = picam2.create_video_configuration(
            # RGB888 dipakai LANGSUNG (tanpa cvtColor) = urutan BGR benar.
            # Saturation/AwbEnable dipaksa supaya tidak jatuh ke abu-abu.
            main={"size": (config.FRAME_WIDTH, config.FRAME_HEIGHT), "format": "RGB888"},
            controls={
                "FrameRate":  config.CAMERA_FPS,
                "Saturation": 1.0,   # 0.0 = grayscale, 1.0 = normal
                "AwbEnable":  True,  # auto white balance nyala
            },
            buffer_count=4,  # sedikit lebih besar dari sebelumnya (2) untuk
                             # redam jitter di FPS/resolusi yang lebih tinggi,
                             # masih kecil supaya latency tetap rendah.
        )
        picam2.configure(video_config)
        picam2.start()
        _apply_autofocus(picam2)
        _apply_color_controls(picam2)
        time.sleep(1)  # warmup kamera
        print(f"[INFO] Picamera2 started: {config.FRAME_WIDTH}x{config.FRAME_HEIGHT} "
              f"@ {config.CAMERA_FPS}fps target")
    except Exception as e:
        print(f"[ERROR] Gagal inisialisasi Picamera2: {e}")
        running = False
        frame_ready.set()   # bangunkan ai_loop supaya tidak menggantung
        return

    while running:
        try:
            # Picamera2 "RGB888" memberi array yang SUDAH ber-urutan BGR di
            # numpy (kuirk penamaan Picamera2) -> langsung siap OpenCV, TANPA
            # cvtColor. Menambah cvtColor di sini justru bikin R<->B tertukar.
            img = picam2.capture_array()
            with frame_lock:
                frame = img
                frame_seq += 1
            frame_ready.set()
        except Exception as e:
            print(f"[WARN] Gagal baca frame: {e}")
            time.sleep(0.01)

    picam2.stop()
    print("[INFO] Picamera2 stopped.")


# =========================
# AI + RECORDING THREAD
# =========================
def ai_loop():
    global frame, running, seeker_state, last_seen_time, acquire_count

    output_writer = OutputWriter()
    output_writer.start()

    # Streamer WebRTC (H.264 -> RTSP -> MediaMTX). Non-blocking: frame yang
    # sama dengan preview/recording juga dikirim ke encoder di thread sendiri.
    # Kalau MediaMTX belum jalan, streamer auto-retry -- loop AI tidak
    # terganggu. Set SEEKER_STREAM=0 untuk mematikan.
    streamer = None
    if getattr(config, "STREAM_ENABLE", False):
        streamer = H264Streamer(
            width=config.FRAME_WIDTH,
            height=config.FRAME_HEIGHT,
            fps=config.CAMERA_FPS,
            rtsp_url=getattr(config, "STREAM_RTSP_URL",
                             "rtsp://127.0.0.1:8554/seeker"),
            bitrate_kbps=getattr(config, "STREAM_BITRATE", 2500),
            encoder=getattr(config, "STREAM_ENCODER", "libx264"),
        )
        streamer.start()

    log_file = open(config.TELEMETRY_CSV, "w", newline="")
    log_writer = csv.writer(log_file)
    log_writer.writerow([
        "t", "state", "target_id", "target_x", "target_y",
        "yaw_error", "pitch_error", "roll_error", "throttle_error",
        "yaw_output", "pitch_output", "roll_output", "throttle_output",
        "confidence", "fps", "cpu", "cpu_temp"
    ])
    t0 = time.time()
    last_flush = t0   # throttle flush CSV (jangan fsync tiap frame ke SD card)

    W = config.FRAME_WIDTH
    H = config.FRAME_HEIGHT

    # Posisi & box terakhir saat LOCK -- dipakai state LOST untuk menahan
    # tampilan sesaat kalau deteksi kedip 1-2 frame (pengganti COAST,
    # tanpa extrapolasi).
    last_bbox      = None   # (x1, y1, x2, y2)
    last_target_xy = None   # (target_x, target_y)

    last_seq       = -1     # frame terakhir yang sudah diproses
    last_err_print = 0.0    # throttle traceback [AI ERROR]

    while running:

        # Tunggu frame baru (event-driven) -- tidak busy-loop.
        if not frame_ready.wait(timeout=0.5):
            continue

        try:
            with frame_lock:
                # clear() DULU, baru cek/copy. Kalau kamera menaruh frame baru
                # di sela-sela ini, set() berikutnya membuat kita langsung
                # bangun lagi dan seq-nya beda -> tidak ada frame yang basi
                # maupun diproses dua kali (versi lama copy dulu baru clear,
                # sehingga frame baru bisa hilang).
                frame_ready.clear()
                if frame is None or frame_seq == last_seq:
                    continue
                last_seq = frame_seq
                process_frame = frame.copy()

            # CATATAN: sampai baris draw pertama, process_frame masih BERSIH
            # (tanpa overlay). Itulah kenapa raw_frame terpisah tidak lagi
            # diperlukan -- lihat butir 9 di docstring atas.

            # =========================
            # DETEKSI (Hailo AI HAT+ atau Torch, tergantung config)
            # Hysteresis: sekali LOCK/LOST, terima deteksi lebih lemah
            # supaya tidak gampang kedip; saat SEARCH/ACQUIRE lebih ketat
            # biar tidak asal nge-lock noise.
            # =========================
            conf_th = (0.30 if seeker_state in (SeekerState.LOCK, SeekerState.LOST)
                       else 0.45)
            if _DET_ACCEPTS_CONF:
                detections = detector.infer(process_frame, conf_threshold=conf_th)
            else:
                detections = detector.infer(process_frame)

            # =========================
            # TARGET PRIORITY (surveillance-style: selama ada deteksi,
            # selalu ada target yang diikuti -- tidak pernah None kalau
            # ada kendaraan terlihat)
            # =========================
            boxes_only = [d[0] for d in detections]
            # process_frame masih bersih di titik ini, jadi signature warna
            # target (re-ID / anti loncat ID) dihitung dari piksel asli --
            # sama persis dengan perilaku raw_frame sebelumnya, tanpa copy.
            selected       = manager.select_target(boxes_only, frame=process_frame,
                                                   allow_new=True)
            selected_class = "TARGET"

            if selected is not None:
                for box, cname in detections:
                    if box is selected:
                        selected_class = cname.upper()
                        break

            fps         = calculate_fps()
            cpu         = _cpu_percent    # dari _resource_sampler (0.5s window, akurat)
            cpu_temp    = _cpu_temp
            # Jam lokal Pi (bukan UTC) -- utcnow() sebelumnya kelihatan
            # "tidak realtime" karena beda ~7 jam dari WIB.
            now_local   = datetime.datetime.now().strftime("%H:%M:%S")
            num_targets = len(detections)

            # =========================
            # TARGET TERDETEKSI -> ACQUIRE / LOCK
            # =========================
            if selected is not None:

                last_seen_time = time.time()

                # ---- transisi state ----
                if seeker_state == SeekerState.SEARCH:
                    seeker_state  = SeekerState.ACQUIRE
                    acquire_count = 1
                elif seeker_state == SeekerState.ACQUIRE:
                    acquire_count += 1
                    if acquire_count >= ACQUIRE_FRAMES:
                        seeker_state = SeekerState.LOCK
                elif seeker_state == SeekerState.LOST:
                    # objek terlihat lagi -> langsung LOCK (bukan re-acquire
                    # dari nol; TargetManager sudah memastikan ini objek yang
                    # sama / terdekat).
                    seeker_state = SeekerState.LOCK

                x1, y1, x2, y2 = selected.xyxy[0]
                conf = float(selected.conf[0])

                # ID persisten dari TargetManager: tetap sama selama target
                # yang sama di-re-acquire (naik cuma saat lock target baru),
                # jadi HUD/telemetry tidak "ganti ID" tiap frame. Fallback ke
                # .id kalau backend kebetulan menyediakannya.
                track_id = manager.target_id or 1
                if selected.id is not None:
                    track_id = int(selected.id[0])

                bw = int(x2 - x1)
                bh = int(y2 - y1)

                measured_x = (x1 + x2) / 2
                measured_y = (y1 + y2) / 2

                # Posisi ter-smooth dari Kalman DIPAKAI LANGSUNG. Dulu output
                # ini masih ditambah ekstrapolasi linear (predictor.predict)
                # -> prediksi dobel -> crosshair mendahului/overshoot objek.
                # Surveillance-style: crosshair duduk di objek.
                target_x, target_y = kalman_update(measured_x, measured_y)

                # ---- AMBIL CROP PiP SELAGI FRAME MASIH BERSIH ----
                # Ini menggantikan raw_frame: yang disalin cuma 170x120 piksel
                # (~61 KB) alih-alih seluruh frame (~2.6 MB).
                seeker_crop = extract_seeker_crop(process_frame, target_x, target_y,
                                                  bw, bh, W, H)

                last_bbox      = (int(x1), int(y1), int(x2), int(y2))
                last_target_xy = (target_x, target_y)

                # Piksel 2D -> perintah 4-axis (yaw/pitch/roll/throttle) untuk
                # flight controller. Follow + standoff (lihat core/guidance.py):
                # pitch pakai ukuran box sebagai proxy jarak -> jaga jarak.
                guide           = guidance.compute(target_x, target_y, bw, bh, W, H)
                yaw_output      = guide["yaw"]
                pitch_output    = guide["pitch"]
                roll_output     = guide["roll"]
                throttle_output = guide["throttle"]

                # Error per channel (untuk analisis/plot capstone). Perhatikan:
                #   yaw & roll -> error HORIZONTAL (target kiri/kanan dari tengah)
                #                 -> keduanya pakai error yang SAMA (roll_error == yaw_error)
                #   throttle   -> error VERTIKAL   (target atas/bawah dari tengah)
                #   pitch      -> error STANDOFF/JARAK (ukuran box vs setpoint),
                #                 BUKAN error vertikal. + = target terlalu jauh (maju).
                yaw_error      = target_x - W / 2      # px, + = target di kanan
                roll_error     = yaw_error             # sama: roll koreksi offset horizontal
                throttle_error = target_y - H / 2      # px, + = target di bawah tengah
                pitch_error    = guide["range_err"]    # standoff: + = terlalu jauh

                # Kirim ke flight controller HANYA saat LOCK -- saat ACQUIRE
                # target belum terkonfirmasi, jangan gerakkan wahana dulu.
                # (Aman walau FC belum terpasang -> return False diam-diam.)
                if seeker_state == SeekerState.LOCK:
                    mav_link.send_manual_control(pitch_output, roll_output,
                                                 throttle_output, yaw_output)

                add_point(target_x, target_y)
                points = get_points()

                total = len(points)
                for i in range(1, total):
                    alpha = i / total
                    color = (
                        int(GREEN_DIM[0] + (GREEN[0] - GREEN_DIM[0]) * alpha),
                        int(GREEN_DIM[1] + (GREEN[1] - GREEN_DIM[1]) * alpha),
                        int(GREEN_DIM[2] + (GREEN[2] - GREEN_DIM[2]) * alpha),
                    )
                    thickness = 1 if i < total - 3 else 2
                    cv2.line(process_frame, points[i-1], points[i], color, thickness)

                # ACQUIRE = cyan (belum terkonfirmasi), LOCK = hijau.
                is_lock   = seeker_state == SeekerState.LOCK
                box_color = GREEN if is_lock else CYAN

                draw_tracking_crosshair(process_frame, target_x, target_y, W, H,
                                        color=box_color)

                cv2.rectangle(process_frame, (int(x1), int(y1)), (int(x2), int(y2)),
                              box_color, 2)

                clen = 14
                corners = [
                    ((int(x1), int(y1)), (+clen, 0), (0, +clen)),
                    ((int(x2), int(y1)), (-clen, 0), (0, +clen)),
                    ((int(x1), int(y2)), (+clen, 0), (0, -clen)),
                    ((int(x2), int(y2)), (-clen, 0), (0, -clen)),
                ]
                for (ox, oy), (dx1, dy1), (dx2, dy2) in corners:
                    cv2.line(process_frame, (ox, oy), (ox+dx1, oy+dy1), WHITE, 2)
                    cv2.line(process_frame, (ox, oy), (ox+dx2, oy+dy2), WHITE, 2)

                label = f"{selected_class}  {conf*100:.0f}%"
                lx = int(x1)
                ly = int(y1) - 8
                if ly < 16:
                    ly = int(y2) + 16
                draw_text(process_frame, label, lx, ly, box_color, 0.48, 1)
                draw_text(process_frame, "TRACKING" if is_lock else "ACQUIRING",
                          lx, int(y2) + 16, GREEN_DIM if is_lock else CYAN, 0.40, 1)

                draw_seeker_view(process_frame, seeker_crop, W, H)

                draw_panel(process_frame, 8, 8, 202, 143)
                tl = [
                    ("TARGET SELECTOR",                             GREEN, 0.42),
                    (f"Targets  : {num_targets:02d}",               WHITE, 0.44),
                    ("",                                            GREEN, 0.40),
                    ("TARGET TRACKING",                             GREEN, 0.42),
                    (f"ID       : {track_id:02d}",                  WHITE, 0.44),
                    (f"Conf     : {conf*100:.0f}%",                 WHITE, 0.44),
                    (f"Size     : {bw}x{bh}px",                     WHITE, 0.44),
                    (f"Pos XY   : {int(target_x)},{int(target_y)}", WHITE, 0.44),
                ]
                ty_ = 24
                for text, color, scale in tl:
                    draw_text(process_frame, text, 14, ty_, color, scale)
                    ty_ += 16

                draw_panel(process_frame, W - 210, 8, 202, 160)
                temp_color = ORANGE if cpu_temp >= 70 else WHITE
                mav_status = "LINK OK" if mav_link.connected else "NO LINK"
                tr = [
                    ("TRACK AUTOMATION",           GREEN,      0.42),
                    ("Source  : CAMERA",            WHITE,      0.44),
                    (f"Backend : {config.DETECTION_BACKEND.upper()}", WHITE, 0.44),
                    (f"MAVLink : {mav_status}",     WHITE,      0.44),
                    ("",                            GREEN,      0.40),
                    ("TRACKER DATA",                GREEN,      0.42),
                    (f"FPS     : {fps}",            WHITE,      0.44),
                    (f"CPU     : {cpu}%",           WHITE,      0.44),
                    (f"Temp    : {cpu_temp}C",  temp_color, 0.44),
                    (f"Time    : {now_local}",      WHITE,      0.44),
                ]
                ty_ = 24
                for text, color, scale in tr:
                    draw_text(process_frame, text, W - 206, ty_, color, scale)
                    ty_ += 16

                state_str = f"[ {seeker_state} ]"
                sw = cv2.getTextSize(state_str, FONT, 0.55, 1)[0][0]
                draw_text(process_frame, state_str, W // 2 - sw // 2, 22,
                          GREEN if is_lock else CYAN, 0.55, 1)

                telemetry = {
                    "state":        seeker_state,
                    "target_id":    track_id,
                    "target_class": selected_class,
                    "target_x":     float(target_x),
                    "target_y":     float(target_y),
                    "yaw_error":      float(yaw_error),
                    "pitch_error":    float(pitch_error),
                    "roll_error":     float(roll_error),
                    "throttle_error": float(throttle_error),
                    "yaw_output":   float(yaw_output),
                    "pitch_output": float(pitch_output),
                    "roll_output":  float(roll_output),
                    "throttle_output": float(throttle_output),
                    "confidence":   conf,
                    "fps":          fps,
                    "cpu":          cpu,
                    "cpu_temp":     cpu_temp,
                    "mavlink":      mav_link.connected,
                }

                _write_telemetry(telemetry)

                log_writer.writerow([
                    round(time.time() - t0, 3),
                    telemetry.get("state"), telemetry.get("target_id"),
                    telemetry.get("target_x"), telemetry.get("target_y"),
                    telemetry.get("yaw_error"), telemetry.get("pitch_error"),
                    telemetry.get("roll_error"), telemetry.get("throttle_error"),
                    telemetry.get("yaw_output"), telemetry.get("pitch_output"),
                    telemetry.get("roll_output"), telemetry.get("throttle_output"),
                    telemetry.get("confidence"), telemetry.get("fps"),
                    telemetry.get("cpu"), telemetry.get("cpu_temp"),
                ])
                if time.time() - last_flush > 1.0:
                    log_file.flush()
                    last_flush = time.time()

            # =========================
            # TIDAK ADA DETEKSI TARGET FRAME INI
            # =========================
            else:
                lost_for = time.time() - last_seen_time

                # ---------- LOST: deteksi kedip sesaat, TAHAN posisi terakhir ----------
                # Bukan COAST/extrapolasi -- posisi & box terakhir cuma ditahan
                # di layar supaya HUD tidak kedip. Begitu deteksi muncul lagi,
                # branch di atas langsung LOCK & mengikuti objek lagi.
                # Catatan: dari ACQUIRE (belum terkonfirmasi) langsung jatuh
                # ke SEARCH, tidak lewat LOST.
                if (seeker_state in (SeekerState.LOCK, SeekerState.LOST)
                        and lost_for < TARGET_TIMEOUT
                        and last_target_xy is not None):
                    seeker_state = SeekerState.LOST
                    target_x, target_y = last_target_xy

                    points = get_points()
                    total = len(points)
                    for i in range(1, total):
                        alpha = i / total
                        color = (
                            int(GREEN_DIM[0] + (GREEN[0] - GREEN_DIM[0]) * alpha),
                            int(GREEN_DIM[1] + (GREEN[1] - GREEN_DIM[1]) * alpha),
                            int(GREEN_DIM[2] + (GREEN[2] - GREEN_DIM[2]) * alpha),
                        )
                        cv2.line(process_frame, points[i-1], points[i], color, 1)

                    draw_tracking_crosshair(process_frame, target_x, target_y, W, H,
                                            color=ORANGE)
                    if last_bbox is not None:
                        bx1, by1, bx2, by2 = last_bbox
                        cv2.rectangle(process_frame, (bx1, by1), (bx2, by2), ORANGE, 1)
                        draw_text(process_frame, "LOST - HOLDING", bx1, by2 + 16,
                                  ORANGE, 0.40, 1)

                    state_str = "[ LOST ]"
                    sw = cv2.getTextSize(state_str, FONT, 0.55, 1)[0][0]
                    draw_text(process_frame, state_str, W // 2 - sw // 2, 22, ORANGE, 0.55, 1)

                    # Panel kanan tetap tampil supaya HUD tidak "kedip".
                    draw_panel(process_frame, W - 210, 8, 202, 110)
                    temp_color_c = ORANGE if cpu_temp >= 70 else WHITE
                    draw_text(process_frame, "TRACKER DATA",         W - 206, 24, GREEN, 0.42)
                    draw_text(process_frame, f"FPS  : {fps}",        W - 206, 42, WHITE, 0.44)
                    draw_text(process_frame, f"CPU  : {cpu}%",       W - 206, 58, WHITE, 0.44)
                    draw_text(process_frame, f"Temp : {cpu_temp}C",  W - 206, 74, temp_color_c, 0.44)
                    draw_text(process_frame, f"Time : {now_local}",  W - 206, 90, WHITE, 0.44)

                    telemetry = {
                        "state": "LOST", "confidence": 0, "fps": fps,
                        "target_x": float(target_x), "target_y": float(target_y),
                        "cpu": cpu, "cpu_temp": cpu_temp, "mavlink": mav_link.connected,
                    }
                    _write_telemetry(telemetry)

                    log_writer.writerow([
                        round(time.time() - t0, 3), "LOST", "", float(target_x), float(target_y),
                        "", "", "", "", "", "", "", "", 0, fps, cpu, cpu_temp,
                    ])
                    if time.time() - last_flush > 1.0:
                        log_file.flush()
                        last_flush = time.time()

                # ---------- Benar-benar hilang -> SEARCH ----------
                else:
                    # Reset hanya saat TRANSISI ke SEARCH. Versi lama memanggil
                    # clear_points/guidance.reset/kalman_reset/manager.release
                    # setiap frame selama tidak ada target -- pekerjaan sia-sia
                    # 30x/detik selama seeker mencari.
                    if seeker_state != SeekerState.SEARCH:
                        seeker_state   = SeekerState.SEARCH
                        acquire_count  = 0
                        last_bbox      = None
                        last_target_xy = None
                        clear_points()
                        guidance.reset()    # reset semua PID guidance (yaw/pitch/roll/throttle)
                        kalman_reset()      # supaya lock berikutnya snap ke target
                                            # baru, bukan "meluncur" dari target lama
                        manager.release()

                    draw_static_crosshair(process_frame, W, H)

                    draw_panel(process_frame, 8, 8, 202, 56)
                    draw_text(process_frame, "TARGET SELECTOR", 14, 24, GREEN, 0.42)
                    draw_text(process_frame, "Targets  : 00",   14, 42, WHITE, 0.44)

                    draw_panel(process_frame, W - 210, 8, 202, 96)
                    draw_text(process_frame, "TRACKER DATA",            W - 206, 24, GREEN, 0.42)
                    draw_text(process_frame, f"FPS  : {fps}",           W - 206, 42, WHITE, 0.44)
                    draw_text(process_frame, f"CPU  : {cpu}%",          W - 206, 58, WHITE, 0.44)
                    temp_color_s = ORANGE if cpu_temp >= 70 else WHITE
                    draw_text(process_frame, f"Temp : {cpu_temp}C", W - 206, 74, temp_color_s, 0.44)
                    draw_text(process_frame, f"Time : {now_local}",     W - 206, 90, WHITE, 0.44)

                    state_str = "[ SEARCHING ]"
                    sw = cv2.getTextSize(state_str, FONT, 0.55, 1)[0][0]
                    draw_text(process_frame, state_str, W // 2 - sw // 2, 22, CYAN, 0.55, 1)

                    telemetry = {
                        "state": "SEARCH", "confidence": 0, "fps": fps,
                        "cpu": cpu, "cpu_temp": cpu_temp, "mavlink": mav_link.connected,
                    }
                    _write_telemetry(telemetry)

            if cpu > 80:
                draw_text(process_frame, f"!! CPU HIGH: {cpu}% !!", 14, H - 14, RED, 0.50, 1)

            # Video recording & JPEG preview dikerjakan di thread lain,
            # loop ini tidak menunggu disk I/O selesai (low latency).
            output_writer.submit(process_frame)

            # Frame yang sama diumpankan ke encoder H.264 -> WebRTC. submit()
            # non-blocking & drop-old, jadi tidak pernah menahan loop AI.
            if streamer is not None:
                streamer.submit(process_frame)

        except Exception as e:
            # Traceback penuh (di-throttle 1x/2 detik) -- satu baris tanpa
            # nomor baris bikin exception di loop ini nyaris mustahil dilacak.
            now_e = time.time()
            if now_e - last_err_print > 2.0:
                last_err_print = now_e
                print(f"[AI ERROR] {type(e).__name__}: {e}")
                traceback.print_exc()

    output_writer.stop()
    if streamer is not None:
        streamer.stop()
    log_file.close()
    print("[INFO] Telemetry log tersimpan:", config.TELEMETRY_CSV)


# =========================
# THREADS
# =========================
video_thread   = threading.Thread(target=video_loop,        daemon=True)
ai_thread      = threading.Thread(target=ai_loop,           daemon=True)
sampler_thread = threading.Thread(target=_resource_sampler, daemon=True)

video_thread.start()
ai_thread.start()
sampler_thread.start()

print("REALTIME SEEKER STARTED")
print(f"Buka browser: http://<IP_RASPY>:{config.DASHBOARD_PORT}  "
      f"(atau lewat Cloudflare Tunnel -- lihat outputs/tunnel_url.txt)")

try:
    while True:
        time.sleep(1)
        if not video_thread.is_alive() and not ai_thread.is_alive():
            break
except KeyboardInterrupt:
    print("\n[INFO] Shutdown diminta (Ctrl+C)...")
finally:
    running = False
    frame_ready.set()          # bangunkan ai_loop, jangan tunggu timeout 0.5s

    video_thread.join(timeout=5.0)
    ai_thread.join(timeout=10.0)

    try:
        detector.close()
    except Exception as e:
        print(f"[WARN] detector.close(): {e}")
    try:
        if hasattr(mav_link, "close"):
            mav_link.close()
    except Exception as e:
        print(f"[WARN] mav_link.close(): {e}")

    print("[INFO] Seeker berhenti.")