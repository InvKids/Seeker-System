"""
Seeker System -- mode uji offline pakai file video (tanpa kamera/Pixhawk).

Dipakai untuk validasi backend deteksi (termasuk Hailo -- lihat
scripts/hailo_probe.py dulu) terhadap rekaman videos/*.mp4 sebelum
diterbangkan. Berbagi core/config.py, core/detector.py, dan
core/output_writer.py yang sama dengan realtime_seeker.py, sehingga
tidak ada lagi duplikasi ~500 baris seperti versi sebelumnya.

MAVLink otomatis nonaktif kalau tidak ada Pixhawk terpasang (lihat
mavlink.py -- connect di background, gagal dengan tenang & terus retry,
tidak menggantung proses ini).

Disamakan dengan realtime_seeker.py:
  - RE-ID appearance: raw_frame diteruskan ke TargetManager supaya ID
    target tetap sama & tidak loncat ke kendaraan lain (lihat
    core/target_manager.py). track_id dibaca dari manager.target_id.
  - Kalman DIPAKAI LANGSUNG (tanpa predictor.predict di atasnya) supaya
    crosshair tidak overshoot/mendahului objek -- bug prediksi-dobel yang
    dulu ada di sini sudah dibuang.
  - Streamer WebRTC (H.264) opsional: frame ber-anotasi juga di-encode &
    di-publish ke MediaMTX supaya bisa ditonton low-latency di dashboard,
    sama seperti mode realtime. Set SEEKER_STREAM=0 untuk mematikan.
  - Guidance 4-axis: piksel target -> yaw/pitch/roll/throttle (follow +
    standoff, core/guidance.py). Error per channel + output masuk telemetry
    & CSV. Aman walau FC belum terpasang.
"""
from core import config
from core.detector import build_detector
from core.kalman_tracker import update as kalman_update
from core.trajectory import add_point, get_points, clear_points
from core.target_manager import TargetManager
from core.performance import calculate_fps
from core.guidance import Guidance
from core.output_writer import OutputWriter
from core.video_streamer import H264Streamer
from mavlink import MavlinkLink

import cv2
import threading
import time
import os
import json
import csv
import psutil
import datetime

# ============================================
# KONFIGURASI
# ============================================
VIDEO_INPUT = os.getenv("SEEKER_VIDEO_INPUT", "videos/test4.mp4")

W = config.FRAME_WIDTH
H = config.FRAME_HEIGHT

# ============================================
# GLOBAL
# ============================================
frame       = None
frame_lock  = threading.Lock()
frame_ready = threading.Event()
running     = True

os.makedirs(config.OUTPUT_DIR, exist_ok=True)

detector = build_detector()
mav_link = MavlinkLink()  # aman: kalau tidak ada Pixhawk, cuma retry di background

# lost_timeout disamakan dengan realtime supaya perilaku re-ID konsisten.
manager  = TargetManager(lost_timeout=getattr(config, "TARGET_TIMEOUT", 5.0))
# Guidance 4-axis (piksel -> yaw/pitch/roll/throttle, follow + standoff),
# SAMA dengan realtime_seeker.py. Gain/setpoint dari core/config.py (GUID_*).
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

# ============================================
# COLORS & FONT
# ============================================
GREEN     = (0, 255, 80)
GREEN_DIM = (0, 140, 40)
WHITE     = (220, 220, 220)
RED       = (0, 60, 255)
CYAN      = (0, 220, 220)
ORANGE    = (0, 165, 255)
FONT      = cv2.FONT_HERSHEY_SIMPLEX


def get_cpu_temp():
    try:
        with open("/sys/class/thermal/thermal_zone0/temp", "r") as f:
            temp = int(f.read().strip()) / 1000.0
        return round(temp, 1)
    except Exception:
        return 0.0


def draw_text(img, text, x, y, color=GREEN, scale=0.45, thick=1):
    cv2.putText(img, text, (x, y), FONT, scale, color, thick, cv2.LINE_AA)


def draw_panel(img, x, y, w, h, alpha=0.50):
    overlay = img.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)


def draw_tracking_crosshair(img, tx, ty, W, H):
    cx, cy = int(tx), int(ty)
    cv2.line(img, (0, cy), (W, cy), GREEN, 1, cv2.LINE_AA)
    cv2.line(img, (cx, 0), (cx, H), GREEN, 1, cv2.LINE_AA)
    for x in range(0, W, 80):
        cv2.line(img, (x, cy - 4), (x, cy + 4), GREEN, 1)
    for y in range(0, H, 80):
        cv2.line(img, (cx - 4, y), (cx + 4, y), GREEN, 1)
    sq = 12
    cv2.rectangle(img, (cx - sq, cy - sq), (cx + sq, cy + sq), GREEN, 1, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), 2, GREEN, -1)


def draw_static_crosshair(img, W, H):
    cx, cy = W // 2, H // 2
    cv2.line(img, (0, cy), (W, cy), GREEN_DIM, 1, cv2.LINE_AA)
    cv2.line(img, (cx, 0), (cx, H), GREEN_DIM, 1, cv2.LINE_AA)
    sq = 12
    cv2.rectangle(img, (cx - sq, cy - sq), (cx + sq, cy + sq), GREEN_DIM, 1)


def draw_seeker_view(img, raw_frame, tx, ty, bw, bh, W, H):
    pip_w, pip_h = 170, 120
    margin = 14
    px = W - pip_w - margin
    py = H - pip_h - margin - 6

    pad = 50
    cx_, cy_ = int(tx), int(ty)
    half_w = max(bw // 2 + pad, 70)
    half_h = max(bh // 2 + pad, 70)

    x1c = max(cx_ - half_w, 0)
    y1c = max(cy_ - half_h, 0)
    x2c = min(cx_ + half_w, W)
    y2c = min(cy_ + half_h, H)

    crop = raw_frame[y1c:y2c, x1c:x2c]
    if crop.size == 0:
        return

    crop_resized = cv2.resize(crop, (pip_w, pip_h))
    draw_panel(img, px - 2, py - 20, pip_w + 4, pip_h + 22, alpha=0.6)
    cv2.rectangle(img, (px - 2, py - 20), (px + pip_w + 2, py - 2), (0, 80, 30), -1)
    draw_text(img, "SEEKER VIEW", px + 4, py - 6, GREEN, 0.40)
    img[py:py + pip_h, px:px + pip_w] = crop_resized
    cv2.rectangle(img, (px, py), (px + pip_w, py + pip_h), GREEN, 1)
    mx, my = px + pip_w // 2, py + pip_h // 2
    cv2.line(img, (px, my), (px + pip_w, my), GREEN_DIM, 1)
    cv2.line(img, (mx, py), (mx, py + pip_h), GREEN_DIM, 1)
    sq = 6
    cv2.rectangle(img, (mx - sq, my - sq), (mx + sq, my + sq), GREEN, 1)


# ============================================
# VIDEO READER THREAD
# ============================================
def video_loop():
    global frame, running

    cap = cv2.VideoCapture(VIDEO_INPUT, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        print(f"[ERROR] Tidak bisa buka video: {VIDEO_INPUT}")
        running = False
        return

    fps_src = cap.get(cv2.CAP_PROP_FPS)
    delay = 1.0 / fps_src if fps_src > 0 else 0.033
    print(f"Video: {VIDEO_INPUT}")
    print(f"FPS source: {fps_src:.1f}")

    while running:
        ret, img = cap.read()
        if not ret:
            print("[INFO] Video selesai.")
            running = False
            break

        img = cv2.resize(img, (W, H))
        with frame_lock:
            frame = img
        frame_ready.set()

        time.sleep(delay)  # playback sesuai FPS video sumber

    cap.release()


# ============================================
# AI + RECORDING THREAD
# ============================================
def ai_loop():
    global running

    video_out = os.path.join(
        config.OUTPUT_DIR,
        f"test_result_{os.path.splitext(os.path.basename(VIDEO_INPUT))[0]}.mp4",
    )
    output_writer = OutputWriter(video_path=video_out, fps=25)
    output_writer.start()

    # Streamer WebRTC (H.264 -> RTSP -> MediaMTX). Sama seperti realtime:
    # non-blocking, drop-old, auto-retry. Set SEEKER_STREAM=0 untuk mematikan.
    streamer = None
    if getattr(config, "STREAM_ENABLE", False):
        streamer = H264Streamer(
            width=config.FRAME_WIDTH,
            height=config.FRAME_HEIGHT,
            fps=config.CAMERA_FPS,
            rtsp_url=config.STREAM_RTSP_URL,
            bitrate_kbps=config.STREAM_BITRATE,
            encoder=config.STREAM_ENCODER,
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

    while running:
        if not frame_ready.wait(timeout=0.5):
            continue

        try:
            with frame_lock:
                if frame is None:
                    frame_ready.clear()
                    continue
                process_frame = frame.copy()
                frame_ready.clear()

            raw_frame = process_frame.copy()

            detections    = detector.infer(process_frame)
            boxes_only    = [d[0] for d in detections]
            # raw_frame (tanpa overlay) diteruskan supaya TargetManager bisa
            # hitung signature warna -> re-ID / anti loncat ID.
            selected      = manager.select_target(boxes_only, frame=raw_frame,
                                                   allow_new=True)
            selected_class = "TARGET"

            if selected is not None:
                for box, cname in detections:
                    if box is selected:
                        selected_class = cname.upper()
                        break

            fps         = calculate_fps()
            cpu         = psutil.cpu_percent()
            cpu_temp    = get_cpu_temp()
            # Jam lokal Pi (bukan UTC) -- sebelumnya pakai utcnow() yang
            # kelihatan "tidak realtime" karena beda ~7 jam dari WIB.
            now_local   = datetime.datetime.now().strftime("%H:%M:%S")
            num_targets = len(detections)

            if selected is not None:

                x1, y1, x2, y2 = selected.xyxy[0]
                conf = float(selected.conf[0])

                # ID persisten dari TargetManager (tetap sama saat re-acquire
                # target yang sama). Fallback ke .id kalau backend menyediakan.
                track_id = manager.target_id or 1
                if selected.id is not None:
                    track_id = int(selected.id[0])

                bw, bh = int(x2 - x1), int(y2 - y1)

                measured_x = (x1 + x2) / 2
                measured_y = (y1 + y2) / 2

                # Kalman DIPAKAI LANGSUNG (tanpa predictor.predict di atasnya)
                # -- kalau ditumpuk ekstrapolasi lagi -> prediksi dobel ->
                # crosshair overshoot. Sama dengan realtime_seeker.py.
                target_x, target_y = kalman_update(measured_x, measured_y)

                # Piksel 2D -> perintah 4-axis (yaw/pitch/roll/throttle).
                # Follow + standoff (lihat core/guidance.py).
                guide           = guidance.compute(target_x, target_y, bw, bh, W, H)
                yaw_output      = guide["yaw"]
                pitch_output    = guide["pitch"]
                roll_output     = guide["roll"]
                throttle_output = guide["throttle"]

                # Error per channel (yaw & roll pakai error horizontal yang SAMA;
                # throttle pakai error vertikal; pitch pakai error standoff/jarak).
                yaw_error      = target_x - W / 2      # px, + = target di kanan
                roll_error     = yaw_error             # sama: roll koreksi offset horizontal
                throttle_error = target_y - H / 2      # px, + = target di bawah tengah
                pitch_error    = guide["range_err"]    # standoff: + = terlalu jauh

                # Aman walau FC belum terpasang -> return False diam-diam.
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

                draw_tracking_crosshair(process_frame, target_x, target_y, W, H)
                cv2.rectangle(process_frame, (int(x1), int(y1)), (int(x2), int(y2)), GREEN, 2)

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
                draw_text(process_frame, label, lx, ly, GREEN, 0.48, 1)
                draw_text(process_frame, "TRACKING", lx, int(y2) + 16, GREEN_DIM, 0.40, 1)

                draw_seeker_view(process_frame, raw_frame, target_x, target_y, bw, bh, W, H)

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
                tr = [
                    ("TRACK AUTOMATION",           GREEN,      0.42),
                    ("Source  : VIDEO",             WHITE,      0.44),
                    ("Seeker  : TEST_FOOTAGE",      WHITE,      0.44),
                    (f"Backend : {config.DETECTION_BACKEND.upper()}", WHITE, 0.44),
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

                state_str = "[ LOCK ]"
                sw = cv2.getTextSize(state_str, FONT, 0.55, 1)[0][0]
                draw_text(process_frame, state_str, W // 2 - sw // 2, 22, GREEN, 0.55, 1)

                telemetry = {
                    "state": "LOCK", "target_id": track_id, "target_class": selected_class,
                    "target_x": float(target_x), "target_y": float(target_y),
                    "yaw_error": float(yaw_error), "pitch_error": float(pitch_error),
                    "roll_error": float(roll_error), "throttle_error": float(throttle_error),
                    "yaw_output": float(yaw_output), "pitch_output": float(pitch_output),
                    "roll_output": float(roll_output), "throttle_output": float(throttle_output),
                    "confidence": conf, "fps": fps, "cpu": cpu, "cpu_temp": cpu_temp,
                    "mavlink": mav_link.connected,
                }

            else:
                guidance.reset()   # reset PID guidance (yaw/pitch/roll/throttle)
                clear_points()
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
                    "cpu": cpu, "cpu_temp": cpu_temp,
                    "mavlink": mav_link.connected,
                }

            if cpu > 80:
                draw_text(process_frame, f"!! CPU HIGH: {cpu}% !!", 14, H - 14, RED, 0.50, 1)

            tmp_json = config.TELEMETRY_JSON + ".tmp"
            with open(tmp_json, "w") as f:
                json.dump(telemetry, f, indent=4)
            os.replace(tmp_json, config.TELEMETRY_JSON)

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
            log_file.flush()

            output_writer.submit(process_frame)

            # Frame yang sama diumpankan ke encoder H.264 -> WebRTC (kalau aktif).
            if streamer is not None:
                streamer.submit(process_frame)

        except Exception as e:
            print(f"[AI ERROR] {e}")

    output_writer.stop()
    if streamer is not None:
        streamer.stop()
    log_file.close()
    print("[INFO] Telemetry log tersimpan:", config.TELEMETRY_CSV)


# ============================================
# THREADS
# ============================================
video_thread = threading.Thread(target=video_loop, daemon=True)
ai_thread    = threading.Thread(target=ai_loop,    daemon=True)

video_thread.start()
ai_thread.start()

print("TEST FOOTAGE STARTED")
print(f"Buka browser: http://<IP_RASPY>:{config.DASHBOARD_PORT}")

try:
    while running:
        time.sleep(1)
except KeyboardInterrupt:
    running = False

video_thread.join()
ai_thread.join()
detector.close()

print("TEST FOOTAGE FINISHED")
