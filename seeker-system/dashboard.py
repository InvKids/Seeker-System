"""
Seeker System -- dashboard web monitoring.

Perubahan dari versi sebelumnya:
  1. `threaded=True` di app.run() -- sebelumnya tidak diset, artinya
     Flask dev server memproses satu koneksi pada satu waktu. Karena
     /video_feed adalah koneksi long-lived (MJPEG), request lain
     (termasuk /telemetry) bisa ter-block di baliknya. Ini juga wajib
     supaya endpoint SSE baru di bawah tidak saling mengunci.
  2. Telemetry sekarang bisa lewat Server-Sent Events (/telemetry_stream)
     -- push lebih rapat & tanpa overhead request/response HTTP baru
     tiap 300ms seperti sebelumnya. Endpoint /telemetry lama tetap ada
     untuk kompatibilitas.
  3. Menampilkan URL Cloudflare Tunnel yang sedang aktif (dibaca dari
     outputs/tunnel_url.txt, lihat scripts/start_tunnel.sh) supaya kamu
     tahu link publik terkini tanpa harus SSH ke Pi.
  4. HTTP Basic Auth opsional (SEEKER_DASH_USER/SEEKER_DASH_PASS) --
     PENTING diaktifkan begitu dashboard ini bisa diakses dari internet
     lewat tunnel, karena defaultnya siapa saja yang tahu URL bisa lihat
     feed kamera drone. Lihat README bagian keamanan.
  5. Auto-tunnel: dashboard.py sekarang otomatis menjalankan Cloudflare
     Quick Tunnel sendiri di background saat start (SEEKER_AUTO_TUNNEL=1,
     default aktif) -- tidak perlu lagi buka terminal ketiga untuk jalankan
     scripts/start_tunnel.sh manual. Logikanya sama persis dengan skrip
     itu (spawn `cloudflared tunnel --url`, grep logfile untuk URL
     trycloudflare.com, tulis ke outputs/tunnel_url.txt), cuma dipindah
     ke dalam proses dashboard supaya satu perintah `python3 dashboard.py`
     sudah cukup: buka dashboard -> link publik otomatis muncul di banner
     atas begitu tunnel siap (polling /status tiap 10 detik, lihat JS di
     bawah). Set SEEKER_AUTO_TUNNEL=0 kalau mau tetap kontrol manual lewat
     start_tunnel.sh (misal supaya tidak dobel proses cloudflared kalau
     start_tunnel.sh dijalankan bersamaan juga).
  6. Notifikasi Telegram opsional (SEEKER_TG_BOT_TOKEN/SEEKER_TG_CHAT_ID,
     lihat core/telegram_notify.py) -- begitu URL tunnel ketemu, otomatis
     dikirim ke Telegram juga, supaya tidak perlu buka dashboard lokal
     dulu untuk tahu link publik terbaru. Kosongkan env var itu untuk
     mematikan (default mati).

Live feed (revisi ini): IFRAME ke player MediaMTX
  7. Klien WebRTC/WHEP buatan sendiri DIGANTI dengan <iframe> yang menunjuk
     ke player bawaan MediaMTX (http://<host>:8889/seeker/). Player itulah
     yang mengurus negosiasi WHEP, ICE, dan reconnect -- semuanya sudah
     terbukti jalan saat diuji langsung di browser, jadi tidak ada gunanya
     menduplikasi logikanya di sini dan menambah permukaan bug.

     Versi WHEP sebelumnya punya bug: URL dibangun dari `location.protocol`,
     sehingga lewat Cloudflare Tunnel jadi
     `https://xxx.trycloudflare.com:8889/...` -- port yang tidak dilayani
     Cloudflare, jadi fetch() menggantung sampai TCP timeout browser dan
     label diam di "menyambung WebRTC..." selamanya. Pendekatan iframe
     menghindari seluruh kelas masalah itu.

  8. Lewat HTTPS (tunnel) otomatis memakai MJPEG, tanpa mencoba WebRTC.
     Alasannya struktural, bukan bug yang bisa ditambal: konten http://
     dari halaman https:// diblokir browser sebagai mixed content, DAN
     Cloudflare Tunnel tidak meneruskan UDP yang dibutuhkan ICE. Jadi
     lewat tunnel video memang selalu MJPEG -- pakai IP lokal kalau mau
     low-latency.

  KETERBATASAN yang perlu disadari: iframe berasal dari origin berbeda
  (port 8889), jadi halaman ini TIDAK BISA mendeteksi kalau isinya gagal
  memuat. Kalau realtime_seeker.py mati atau ffmpeg belum publish, yang
  tampil kotak hitam diam -- tidak ada fallback otomatis ke MJPEG. Tombol
  "PAKAI MJPEG" di bawah feed disediakan untuk pindah manual kalau itu
  terjadi saat demo.

Pencarian URL tunnel (revisi ini):
  9. Batas 30 detik DIHAPUS. Sebelumnya, kalau cloudflared butuh lebih
     lama menulis URL ke logfile, fungsi ini menyerah selamanya --
     tunnelnya jalan normal dan URL-nya ada di outputs/tunnel.log, tapi
     outputs/tunnel_url.txt tetap kosong sehingga banner dashboard terus
     menampilkan "tunnel belum aktif". Sekarang pemantauan berjalan terus
     (thread daemon, tidak menahan shutdown), dengan satu peringatan di
     detik ke-30 dan berhenti sendiri kalau proses cloudflared mati.
 10. Memakai findall()[-1], bukan search(), supaya kalau logfile berisi
     lebih dari satu URL (mis. cloudflared reconnect dan mendapat hostname
     baru), yang dipakai adalah yang TERBARU, bukan yang pertama.
"""
import atexit
import re
import shutil
import subprocess
import threading
from functools import wraps

from flask import Flask, render_template_string, Response, jsonify, request, stream_with_context

import json
import time
import os

from core import config
from core import telegram_notify

app = Flask(__name__)

_tunnel_process = None
_TUNNEL_URL_PATTERN = re.compile(r"https://[a-zA-Z0-9.-]+\.trycloudflare\.com")

# Port WebRTC/HTTP MediaMTX (webrtcAddress di /etc/mediamtx/mediamtx.yml).
STREAM_WEB_PORT = int(os.environ.get("SEEKER_MEDIAMTX_WEB_PORT", "8889"))
# Nama path RTSP tempat ffmpeg mem-publish (lihat config.STREAM_RTSP_URL).
STREAM_PATH = os.environ.get("SEEKER_STREAM_PATH", "seeker")


def _start_tunnel_background():
    """Jalankan `cloudflared tunnel --url` di background, tunggu URL-nya
    muncul di logfile, lalu tulis ke config.TUNNEL_URL_FILE -- endpoint
    /status & banner di HTML di bawah sudah otomatis membacanya, jadi
    tidak perlu ubah apa pun di sisi frontend. Logika ini sengaja sama
    persis dengan scripts/start_tunnel.sh, cuma port Python supaya bisa
    dipicu otomatis dari dalam proses dashboard."""
    global _tunnel_process

    if shutil.which("cloudflared") is None:
        print("[TUNNEL] 'cloudflared' tidak ditemukan -- dashboard tetap "
              "jalan lokal saja. Lihat README untuk cara install kalau "
              "mau akses jarak jauh tanpa jaringan yang sama.")
        return

    try:
        os.makedirs(config.OUTPUT_DIR, exist_ok=True)
        with open(config.TUNNEL_URL_FILE, "w") as f:
            f.write("")
        with open(config.TUNNEL_LOG_FILE, "w") as f:
            f.write("")
    except Exception:
        pass

    try:
        _tunnel_process = subprocess.Popen(
            [
                "cloudflared", "tunnel", "--url",
                f"http://localhost:{config.DASHBOARD_PORT}",
                "--logfile", config.TUNNEL_LOG_FILE,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception as e:
        print(f"[TUNNEL] Gagal menjalankan cloudflared: {e}")
        return

    print("[TUNNEL] Menunggu URL Cloudflare Quick Tunnel...")

    attempt = 0
    warned = False
    # TANPA batas waktu (lihat butir 9 di docstring). Thread ini daemon,
    # jadi tidak menahan proses saat dashboard ditutup.
    while True:
        attempt += 1
        time.sleep(1)

        # Kalau cloudflared sendiri mati, tidak ada gunanya terus memantau.
        if _tunnel_process.poll() is not None:
            print(f"[TUNNEL] cloudflared berhenti (exit={_tunnel_process.returncode}) "
                  f"-- cek {config.TUNNEL_LOG_FILE}")
            return

        try:
            with open(config.TUNNEL_LOG_FILE, "r") as f:
                log_content = f.read()
        except Exception:
            continue

        # findall()[-1]: ambil URL TERBARU. Kalau cloudflared reconnect dan
        # mendapat hostname baru, search() akan mengembalikan yang lama.
        matches = _TUNNEL_URL_PATTERN.findall(log_content)
        if matches:
            url = matches[-1]
            tmp = config.TUNNEL_URL_FILE + ".tmp"
            with open(tmp, "w") as f:
                f.write(url)
            os.replace(tmp, config.TUNNEL_URL_FILE)
            print(f"[TUNNEL] Public URL: {url}  (otomatis tampil di banner dashboard)")
            print("[TUNNEL] Catatan: lewat tunnel, live feed otomatis memakai "
                  "MJPEG. WebRTC butuh UDP langsung ke Pi -- untuk video "
                  "low-latency, buka dashboard lewat IP lokal.")

            if telegram_notify.send_message(f"Seeker System dashboard siap:\n{url}"):
                print("[TUNNEL] Notifikasi Telegram terkirim.")

            return

        if attempt == 30 and not warned:
            warned = True
            print("[TUNNEL] URL belum muncul setelah 30s -- tetap memantau "
                  f"{config.TUNNEL_LOG_FILE} di background.")


def _stop_tunnel():
    if _tunnel_process is not None:
        try:
            _tunnel_process.terminate()
        except Exception:
            pass


atexit.register(_stop_tunnel)


# =========================================
# AUTH (opsional)
# =========================================
def _auth_ok(auth):
    return (
        auth
        and auth.username == config.DASHBOARD_USER
        and auth.password == config.DASHBOARD_PASS
    )


def require_auth(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not config.DASHBOARD_USER:
            return view(*args, **kwargs)  # auth dimatikan (belum diset)
        auth = request.authorization
        if not _auth_ok(auth):
            return Response(
                "Login diperlukan", 401,
                {"WWW-Authenticate": 'Basic realm="Seeker Dashboard"'}
            )
        return view(*args, **kwargs)
    return wrapped


if not config.DASHBOARD_USER:
    print("[WARN] SEEKER_DASH_USER/SEEKER_DASH_PASS belum diset -- dashboard "
          "TIDAK dilindungi password. Aman untuk jaringan lokal saja. Kalau "
          "dashboard ini diexpose lewat Cloudflare Tunnel ke internet, set "
          "kedua env var itu dulu. Lihat README.")


HTML = """
<!DOCTYPE html>
<html>
<head>
<title>SEEKER SYSTEM</title>
<style>
* { box-sizing: border-box; margin: 0; padding: 0; }
body { background: #050505; color: #00ff66; font-family: monospace; }
header { text-align: center; padding: 16px; font-size: 20px; letter-spacing: 4px; border-bottom: 1px solid #00ff6633; }
.tunnel-banner { text-align: center; font-size: 12px; padding: 6px; color: #00ff6699; border-bottom: 1px solid #00ff6622; letter-spacing: 1px; }
.tunnel-banner a { color: #00ffff; }
.container { display: flex; flex-direction: row; align-items: flex-start; gap: 24px; padding: 24px; }
.video-box { flex: 0 0 50%; display: flex; flex-direction: column; gap: 8px; }
.video-box img, .video-box video, .video-box iframe {
    width: 100%; aspect-ratio: 16 / 9; border: 2px solid #00ff66;
    display: block; background: #000;
}
.video-label { font-size: 11px; letter-spacing: 2px; color: #00ff6688; text-align: center; }
.feed-switch { text-align: center; }
.feed-switch button {
    background: transparent; color: #00ff6688; border: 1px solid #00ff6633;
    font-family: monospace; font-size: 10px; letter-spacing: 2px;
    padding: 4px 10px; cursor: pointer;
}
.feed-switch button:hover { color: #00ff66; border-color: #00ff66; }
.data-box { flex: 1; display: flex; flex-direction: column; gap: 16px; }
.state-badge { font-size: 22px; font-weight: bold; letter-spacing: 4px; padding: 12px 20px; border: 2px solid #00ff66; display: inline-block; margin-bottom: 4px; }
.state-LOCK    { color: #00ff66; border-color: #00ff66; }
.state-ACQUIRE { color: #00ccff; border-color: #00ccff; }
.state-LOST    { color: #ffa500; border-color: #ffa500; }
.state-SEARCH  { color: #ffff00; border-color: #ffff00; }
.section-title { font-size: 11px; letter-spacing: 3px; color: #00ff6666; margin-bottom: 6px; border-bottom: 1px solid #00ff6622; padding-bottom: 4px; }
.row { display: flex; justify-content: space-between; align-items: center; padding: 6px 0; border-bottom: 1px solid #00ff6611; font-size: 14px; }
.row .label { color: #00ff6699; letter-spacing: 1px; }
.row .value { color: #00ff66; font-size: 15px; }
.row .value.cyan   { color: #00ffff; }
.row .value.yellow { color: #ffff00; }
.card { background: #0a0a0a; border: 1px solid #00ff6622; padding: 14px 18px; border-radius: 4px; }
</style>
</head>
<body>
<header>&#9632; AI SEEKER SYSTEM</header>
<div class="tunnel-banner" id="tunnel-banner">Public URL: --</div>
<div class="container">
    <div class="video-box">
        <div id="feed-slot"></div>
        <div class="video-label" id="live_label">LIVE FEED (memuat...)</div>
        <div class="feed-switch">
            <button id="feed-toggle" type="button">PAKAI MJPEG</button>
        </div>
    </div>
    <script>
    // ---- Live feed ----
    // WebRTC ditangani sepenuhnya oleh player bawaan MediaMTX lewat <iframe>
    // (http://<host>:8889/seeker/). Tidak ada klien WHEP buatan sendiri di
    // sini: player itu sudah mengurus negosiasi SDP, ICE, dan reconnect.
    //
    // Lewat HTTPS (Cloudflare Tunnel) iframe http:// diblokir sebagai mixed
    // content dan UDP untuk ICE tidak diteruskan -> langsung MJPEG.
    //
    // CATATAN: iframe beda origin, jadi halaman ini tidak bisa tahu kalau
    // isinya gagal memuat. Kalau feed hitam diam (seeker mati / belum
    // publish), pakai tombol PAKAI MJPEG untuk pindah manual.
    (function () {
        const STREAM_PORT = __STREAM_WEB_PORT__;
        const STREAM_PATH = "__STREAM_PATH__";

        const slot   = document.getElementById("feed-slot");
        const label  = document.getElementById("live_label");
        const toggle = document.getElementById("feed-toggle");

        const canWebRTC = (location.protocol === "http:");
        let mode = null;

        function showWebRTC() {
            mode = "webrtc";
            slot.innerHTML = "";
            const f = document.createElement("iframe");
            f.src = "http://" + location.hostname + ":" + STREAM_PORT +
                    "/" + STREAM_PATH + "/";
            f.allow = "autoplay; fullscreen";
            f.allowFullscreen = true;
            slot.appendChild(f);
            label.textContent = "LIVE FEED (WebRTC via MediaMTX)";
            toggle.textContent = "PAKAI MJPEG";
        }

        function showMJPEG(reason) {
            mode = "mjpeg";
            slot.innerHTML = "";
            const img = document.createElement("img");
            img.src = "/video_feed";
            slot.appendChild(img);
            label.textContent = "LIVE FEED (MJPEG" + (reason ? " -- " + reason : "") + ")";
            toggle.textContent = canWebRTC ? "COBA WEBRTC" : "MUAT ULANG MJPEG";
        }

        toggle.addEventListener("click", function () {
            if (mode === "webrtc") showMJPEG("dipilih manual");
            else if (canWebRTC) showWebRTC();
            else showMJPEG("akses jarak jauh");
        });

        if (canWebRTC) showWebRTC();
        else showMJPEG("akses jarak jauh");
    })();
    </script>
    <div class="data-box">
        <div class="card">
            <div class="section-title">STATUS</div>
            <div id="state" class="state-badge state-SEARCH">SEARCH</div>
        </div>
        <div class="card">
            <div class="section-title">TARGET</div>
            <div class="row"><span class="label">CLASS</span><span class="value" id="target_class">--</span></div>
            <div class="row"><span class="label">CONFIDENCE</span><span class="value" id="confidence">--</span></div>
            <div class="row"><span class="label">TARGET X</span><span class="value" id="target_x">--</span></div>
            <div class="row"><span class="label">TARGET Y</span><span class="value" id="target_y">--</span></div>
        </div>
        <div class="card">
            <div class="section-title">GUIDANCE (YAW / PITCH / ROLL / THROTTLE)</div>
            <div class="row"><span class="label">YAW ERR</span><span class="value cyan" id="yaw_error">--</span></div>
            <div class="row"><span class="label">ROLL ERR</span><span class="value cyan" id="roll_error">--</span></div>
            <div class="row"><span class="label">THROTTLE ERR</span><span class="value cyan" id="throttle_error">--</span></div>
            <div class="row"><span class="label">PITCH ERR</span><span class="value cyan" id="pitch_error">--</span></div>
            <div class="row"><span class="label">YAW OUT</span><span class="value cyan" id="yaw_output">--</span></div>
            <div class="row"><span class="label">PITCH OUT</span><span class="value cyan" id="pitch_output">--</span></div>
            <div class="row"><span class="label">ROLL OUT</span><span class="value cyan" id="roll_output">--</span></div>
            <div class="row"><span class="label">THROTTLE OUT</span><span class="value cyan" id="throttle_output">--</span></div>
            <div class="row"><span class="label">MAVLINK</span><span class="value" id="mavlink">--</span></div>
        </div>
        <div class="card">
            <div class="section-title">SYSTEM</div>
            <div class="row"><span class="label">FPS</span><span class="value yellow" id="fps">--</span></div>
            <div class="row"><span class="label">CPU</span><span class="value yellow" id="cpu">--</span></div>
            <div class="row"><span class="label">CPU TEMP</span><span class="value" id="cpu_temp">--</span></div>
        </div>
    </div>
</div>
<script>
function applyTelemetry(data) {
    const stateEl = document.getElementById("state")
    stateEl.innerText = data.state
    stateEl.className = "state-badge state-" + data.state

    document.getElementById("target_class").innerText = data.target_class || "--"
    document.getElementById("confidence").innerText =
        data.confidence !== undefined ? (parseFloat(data.confidence) * 100).toFixed(1) + "%" : "--"
    document.getElementById("target_x").innerText =
        data.target_x !== undefined ? parseFloat(data.target_x).toFixed(1) : "--"
    document.getElementById("target_y").innerText =
        data.target_y !== undefined ? parseFloat(data.target_y).toFixed(1) : "--"
    document.getElementById("yaw_error").innerText =
        data.yaw_error !== undefined ? parseFloat(data.yaw_error).toFixed(2) : "--"
    document.getElementById("pitch_error").innerText =
        data.pitch_error !== undefined ? parseFloat(data.pitch_error).toFixed(3) : "--"
    document.getElementById("roll_error").innerText =
        data.roll_error !== undefined ? parseFloat(data.roll_error).toFixed(2) : "--"
    document.getElementById("throttle_error").innerText =
        data.throttle_error !== undefined ? parseFloat(data.throttle_error).toFixed(2) : "--"
    document.getElementById("yaw_output").innerText =
        data.yaw_output !== undefined ? parseFloat(data.yaw_output).toFixed(4) : "--"
    document.getElementById("pitch_output").innerText =
        data.pitch_output !== undefined ? parseFloat(data.pitch_output).toFixed(4) : "--"
    document.getElementById("roll_output").innerText =
        data.roll_output !== undefined ? parseFloat(data.roll_output).toFixed(4) : "--"
    document.getElementById("throttle_output").innerText =
        data.throttle_output !== undefined ? parseFloat(data.throttle_output).toFixed(4) : "--"
    document.getElementById("mavlink").innerText =
        data.mavlink === true ? "LINK OK" : (data.mavlink === false ? "NO LINK" : "--")
    document.getElementById("fps").innerText = data.fps !== undefined ? data.fps : "--"
    document.getElementById("cpu").innerText = data.cpu !== undefined ? data.cpu + "%" : "--"

    const tempEl = document.getElementById("cpu_temp")
    if (data.cpu_temp !== undefined) {
        tempEl.innerText = data.cpu_temp + "°C"
        tempEl.style.color = data.cpu_temp >= 80 ? "#ff3333" : (data.cpu_temp >= 70 ? "#ff9900" : "#00ff66")
    } else {
        tempEl.innerText = "--"
    }
}

async function pollTelemetry() {
    try {
        const r = await fetch('/telemetry')
        applyTelemetry(await r.json())
    } catch (e) {}
}

// SSE untuk update cepat (kalau didukung) -- TAPI polling di bawah selalu
// tetap jalan juga sebagai jaring pengaman. Sebelumnya polling cuma jadi
// fallback kalau EventSource TIDAK ADA di browser -- masalahnya,
// EventSource tetap "terlihat" tersambung normal walau datanya diam-diam
// tidak pernah sampai (mis. long-lived connection dibuffer oleh proxy/
// Cloudflare Tunnel di tengah jalan), jadi dashboard bisa macet di "--"
// tanpa ada error yang kelihatan. Sekarang polling jalan terus tanpa
// syarat, jadi walau SSE tersendat, data tetap ter-update tiap 1 detik.
if (!!window.EventSource) {
    const es = new EventSource("/telemetry_stream")
    es.onmessage = (e) => { try { applyTelemetry(JSON.parse(e.data)) } catch (err) {} }
    es.onerror = () => { /* browser akan auto-reconnect */ }
}
setInterval(pollTelemetry, 1000)

async function pollTunnel() {
    try {
        const r = await fetch('/status')
        const s = await r.json()
        const el = document.getElementById("tunnel-banner")
        el.innerHTML = s.tunnel_url
            ? 'Public URL: <a href="' + s.tunnel_url + '" target="_blank">' + s.tunnel_url + '</a>'
            : 'Public URL: (tunnel belum aktif -- akses lokal saja)'
    } catch (e) {}
}
pollTunnel()
setInterval(pollTunnel, 10000)
</script>
</body>
</html>
"""

# Port & path MediaMTX disuntikkan ke HTML. Placeholder dipakai (bukan
# f-string / format) karena HTML di atas penuh dengan kurung kurawal CSS
# dan JS yang akan ditafsirkan sebagai field format.
HTML = (HTML
        .replace("__STREAM_WEB_PORT__", str(STREAM_WEB_PORT))
        .replace("__STREAM_PATH__", STREAM_PATH))


def _read_telemetry():
    try:
        with open(config.TELEMETRY_JSON, "r") as f:
            return json.load(f)
    except Exception:
        return {"state": "SEARCH", "confidence": 0, "fps": 0, "cpu": 0, "cpu_temp": 0}


def generate_frames():
    while True:
        try:
            with open(config.PREVIEW_JPEG, "rb") as f:
                frame_bytes = f.read()
            if frame_bytes:
                yield (
                    b'--frame\r\n'
                    b'Content-Type: image/jpeg\r\n\r\n'
                    + frame_bytes +
                    b'\r\n'
                )
        except Exception:
            pass
        time.sleep(1.0 / max(config.JPEG_PUBLISH_FPS, 1))


def generate_telemetry_stream():
    last_payload = None
    while True:
        data = _read_telemetry()
        payload = json.dumps(data)
        if payload != last_payload:
            yield f"data: {payload}\n\n"
            last_payload = payload
        else:
            # heartbeat ringan supaya koneksi SSE tidak dianggap mati oleh proxy/tunnel
            yield ": ping\n\n"
        time.sleep(0.15)


@app.route('/')
@require_auth
def index():
    return render_template_string(HTML)


@app.route('/video_feed')
@require_auth
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/telemetry')
@require_auth
def telemetry():
    return jsonify(_read_telemetry())


@app.route('/telemetry_stream')
@require_auth
def telemetry_stream():
    return Response(
        stream_with_context(generate_telemetry_stream()),
        mimetype='text/event-stream',
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.route('/status')
@require_auth
def status():
    tunnel_url = None
    try:
        with open(config.TUNNEL_URL_FILE, "r") as f:
            tunnel_url = f.read().strip() or None
    except Exception:
        pass
    return jsonify({"tunnel_url": tunnel_url})


if __name__ == "__main__":
    if config.AUTO_TUNNEL:
        threading.Thread(target=_start_tunnel_background, daemon=True).start()
    else:
        print("[TUNNEL] Auto-tunnel dimatikan (SEEKER_AUTO_TUNNEL=0). Jalankan "
              "./scripts/start_tunnel.sh manual kalau mau akses jarak jauh.")

    print(f"[INFO] Dashboard: http://<IP_LOKAL>:{config.DASHBOARD_PORT}  "
          "<- pakai ini untuk live feed WebRTC low-latency.")
    print(f"[INFO] Live feed di-embed dari MediaMTX: "
          f"http://<IP_LOKAL>:{STREAM_WEB_PORT}/{STREAM_PATH}/")

    app.run(
        host=config.DASHBOARD_HOST,
        port=config.DASHBOARD_PORT,
        debug=False,
        threaded=True,
    )
