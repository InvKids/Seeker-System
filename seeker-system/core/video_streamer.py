"""
core/video_streamer.py -- low-latency H.264 -> RTSP publisher for WebRTC.

Kenapa ada ini (jawaban untuk "live feed jangan frame-by-frame, jangan
delay saat wifi jelek"):

    Dashboard lama mengirim video sebagai MJPEG: tiap frame = satu JPEG
    penuh dikirim lewat HTTP (dan lewat Cloudflare Tunnel). Tidak ada
    kompresi antar-frame, dan yang paling parah: kalau jaringan melambat,
    frame MENUMPUK di buffer TCP -> yang kamu lihat makin lama makin
    ketinggalan (delay terus tumbuh, "putus-putus").

    Streamer ini meng-encode frame ber-anotasi (HUD sudah digambar) jadi
    H.264 (kompresi antar-frame, bandwidth jauh lebih kecil) dan mem-publish
    ke MediaMTX lewat RTSP. MediaMTX lalu menyajikannya sebagai WebRTC ke
    browser. WebRTC MEMBUANG frame yang telat (bukan mengantre) dan
    menyesuaikan bitrate -> saat wifi jelek gambar jadi patah-patah sesaat
    TAPI tetap realtime, tidak delay yang menumpuk.

Catatan Raspberry Pi 5:
    Pi 5 TIDAK punya encoder H.264 hardware (beda dari Pi 4). Jadi encoding
    pakai libx264 (software) dengan preset ultrafast + tune zerolatency.
    Beban AI ada di Hailo (NPU terpisah), jadi CPU Pi 5 masih sanggup
    encode 720p30 software. Kalau nanti pindah ke Pi 4 / punya encoder
    V4L2, set SEEKER_STREAM_ENCODER=h264_v4l2m2m.

Desain anti-latency (sama pola dengan core/output_writer.py):
    - Frame dikirim lewat submit() ke queue KECIL (maxsize=2). Kalau penuh
      (encoder/jaringan tertinggal), frame TERLAMA dibuang, bukan
      memblokir loop AI. Prioritas: selalu tampilkan yang terbaru.
    - FFmpeg jalan di subprocess; kita cuma menulis raw BGR ke stdin-nya
      di thread terpisah. Loop deteksi/PID/MAVLink tidak pernah menunggu
      encoder.
    - Auto-restart: kalau ffmpeg mati (mis. MediaMTX belum siap saat
      boot), streamer mencoba menjalankannya lagi dengan backoff.

--------------------------------------------------------------------------
PERBAIKAN DI REVISI INI
--------------------------------------------------------------------------
1. stderr ffmpeg TIDAK LAGI dibuang ke DEVNULL. Sebelumnya pesan seperti
   "Connection refused" atau "Invalid argument" hilang sepenuhnya, sehingga
   satu-satunya informasi adalah "ffmpeg berhenti -- restart dalam 1s" yang
   tidak membedakan MediaMTX mati, argumen salah, atau pipe putus. Sekarang
   stdout+stderr ditulis ke log_path (default /tmp/ffmpeg_seeker.log).

2. EXIT CODE + uptime dicetak setiap restart. Ini yang membedakan penyebab:
       exit=1, uptime<1s   -> hampir selalu RTSP connection refused
                              (MediaMTX belum jalan / port beda)
       exit=0              -> stdin ditutup dari sisi Python (EOF)
       exit=-13 / -9       -> proses kena sinyal
   Ditambah hint eksplisit untuk kasus pertama.

3. BUG BACKOFF: `backoff = 1.0` sebelumnya di-reset tepat setelah _spawn().
   Popen() selalu "berhasil" walau ffmpeg keluar 50 ms kemudian, jadi
   backoff tidak pernah naik -- streamer spawn ulang tiap 1 detik selamanya.
   Sekarang backoff hanya di-reset kalau ffmpeg SEMPAT HIDUP > 30 detik.

4. `-r fps` di sisi INPUT diganti `-use_wallclock_as_timestamps 1`.
   rawvideo tidak membawa timestamp; dengan `-r 30` ffmpeg berasumsi tiap
   frame berjarak persis 1/30 s. Loop AI (Hailo + HUD + Kalman/PID) hampir
   tidak pernah benar-benar 30 fps, jadi asumsi itu membuat stream makin
   tertinggal dari waktu nyata -- delay yang menumpuk, persis masalah yang
   ingin dihindari streamer ini. Wallclock memakai waktu KEDATANGAN frame
   sebagai PTS, jadi tidak ada drift berapa pun fps sebenarnya.

5. `-bufsize` diperbaiki dari `bitrate // 2` menjadi 2x bitrate. VBV buffer
   di bawah bitrate mencekik rate control: kualitas jatuh saat gambar ramai
   dan encoder bekerja lebih keras dari perlunya.

6. Frame divalidasi sebelum ditulis (_prepare): ukuran, dtype uint8, dan
   C-contiguous. rawvideo tidak punya framing -- satu frame dengan stride
   atau ukuran meleset akan men-desync SELURUH stream sesudahnya (gambar
   miring lalu ffmpeg mati), dan penyebabnya nyaris mustahil dilacak.

7. `AttributeError` dihapus dari except saat write. Itu menyembunyikan bug
   sungguhan (mis. submit() menerima None); kondisi proc mati sudah dicek
   eksplisit lewat poll(). Yang tersisa: BrokenPipeError/ValueError/OSError.

8. stop() tidak lagi mematikan proses dari thread pemanggil sementara run()
   masih menulis (race pada self.proc). stop() sekarang memberi sinyal,
   menunggu run() keluar, baru membersihkan.

Sudah divalidasi offline: perintah ffmpeg (rawvideo bgr24 stdin -> libx264
zerolatency) menghasilkan H.264 valid. RTSP muxer standar; yang perlu ada
saat runtime hanyalah MediaMTX yang mendengarkan di rtsp_url.
"""
import shutil
import subprocess
import threading
import queue
import time

import numpy as np


class H264Streamer(threading.Thread):

    _SENTINEL = object()

    def __init__(self, width, height, fps, rtsp_url,
                 bitrate_kbps=2500, encoder="libx264",
                 output_args=None, ffmpeg_bin="ffmpeg",
                 log_path="/tmp/ffmpeg_seeker.log"):
        super().__init__(daemon=True)
        self.width    = int(width)
        self.height   = int(height)
        self.fps      = int(fps) if fps else 30
        self.rtsp_url = rtsp_url
        self.bitrate  = int(bitrate_kbps)
        self.encoder  = encoder
        self.ffmpeg_bin = ffmpeg_bin
        self.log_path = log_path
        self._output_args = output_args  # override sink (dipakai smoke test)
        self.q = queue.Queue(maxsize=2)  # kecil = latency rendah, drop-old
        self.running = True
        self.proc = None
        self._logf = None
        self._dropped = 0
        self._sent = 0

    # ------------------------------------------------------------------ #
    def _build_cmd(self):
        cmd = [
            self.ffmpeg_bin, "-hide_banner", "-loglevel", "warning", "-nostdin",
            # ---- input: raw BGR dari stdin ----
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{self.width}x{self.height}",
            # PTS dari jam dinding, BUKAN asumsi laju konstan (lihat butir 4
            # di docstring). Ini yang mencegah stream makin tertinggal.
            "-use_wallclock_as_timestamps", "1",
            "-i", "pipe:0",
            "-an",  # tanpa audio
            "-c:v", self.encoder,
        ]
        if self.encoder == "libx264":
            cmd += [
                "-preset", "ultrafast",
                "-tune", "zerolatency",
                "-pix_fmt", "yuv420p",
                "-b:v", f"{self.bitrate}k",
                "-maxrate", f"{self.bitrate}k",
                # VBV buffer 2x bitrate. Sebelumnya bitrate//2 -- di bawah
                # bitrate itu sendiri, sehingga rate control tercekik.
                "-bufsize", f"{self.bitrate * 2}k",
                # keyframe tiap 1 detik -> WebRTC cepat mulai & cepat recover
                "-g", str(self.fps),
                "-keyint_min", str(self.fps),
                "-sc_threshold", "0",
            ]
        elif self.encoder == "h264_v4l2m2m":  # Pi 4 / encoder HW lain
            cmd += [
                "-b:v", f"{self.bitrate}k",
                "-g", str(self.fps),
                "-pix_fmt", "yuv420p",
            ]
        # ---- output sink ----
        if self._output_args is not None:
            cmd += list(self._output_args)
        else:
            cmd += ["-f", "rtsp", "-rtsp_transport", "tcp", self.rtsp_url]
        return cmd

    # ------------------------------------------------------------------ #
    def submit(self, frame_bgr):
        """Non-blocking: kirim frame terbaru; buang yang terlama kalau penuh."""
        if not self.running or frame_bgr is None:
            return
        try:
            self.q.put_nowait(frame_bgr)
        except queue.Full:
            try:
                self.q.get_nowait()
                self._dropped += 1
            except queue.Empty:
                pass
            try:
                self.q.put_nowait(frame_bgr)
            except queue.Full:
                self._dropped += 1

    # ------------------------------------------------------------------ #
    def _open_log(self):
        self._close_log()
        try:
            self._logf = open(self.log_path, "ab", buffering=0)
        except Exception as e:
            print(f"[STREAM] tidak bisa membuka {self.log_path} ({e}) -- "
                  "stderr ffmpeg terpaksa dibuang.")
            self._logf = subprocess.DEVNULL

    def _close_log(self):
        if self._logf not in (None, subprocess.DEVNULL):
            try:
                self._logf.close()
            except Exception:
                pass
        self._logf = None

    def _spawn(self):
        self._open_log()
        cmd = self._build_cmd()
        if self._logf not in (None, subprocess.DEVNULL):
            stamp = time.strftime("%Y-%m-%d %H:%M:%S")
            self._logf.write(f"\n===== {stamp} :: {' '.join(cmd)}\n".encode())
        return subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=self._logf,
            stderr=self._logf,   # JANGAN DEVNULL: ini satu-satunya petunjuk
        )                        # kenapa ffmpeg mati.

    # ------------------------------------------------------------------ #
    def _prepare(self, frame):
        """Pastikan frame cocok PERSIS dengan yang dideklarasikan ke ffmpeg.
        rawvideo tidak punya penanda batas frame: satu frame dengan ukuran,
        dtype, atau stride meleset akan men-desync semua frame sesudahnya."""
        if frame is None:
            return None
        if getattr(frame, "ndim", 0) != 3 or frame.shape[2] != 3:
            return None
        if frame.shape[0] != self.height or frame.shape[1] != self.width:
            import cv2  # impor lokal: hanya perlu di jalur perbaikan ukuran
            frame = cv2.resize(frame, (self.width, self.height))
        if frame.dtype != np.uint8:
            frame = frame.astype(np.uint8)
        if not frame.flags["C_CONTIGUOUS"]:
            frame = np.ascontiguousarray(frame)
        return frame

    # ------------------------------------------------------------------ #
    def run(self):
        if shutil.which(self.ffmpeg_bin) is None:
            print(f"[STREAM] '{self.ffmpeg_bin}' tidak ditemukan -- streaming "
                  "WebRTC dimatikan. Install ffmpeg (sudo apt install ffmpeg).")
            self.running = False
            return

        backoff = 1.0
        while self.running:
            try:
                self.proc = self._spawn()
                print(f"[STREAM] ffmpeg -> {self.rtsp_url} "
                      f"({self.width}x{self.height}@{self.fps}, {self.encoder}, "
                      f"{self.bitrate}kbps) log={self.log_path}")
            except Exception as e:
                print(f"[STREAM] gagal start ffmpeg: {e}; retry {backoff:.0f}s")
                time.sleep(backoff)
                backoff = min(backoff * 2, 15)
                continue

            spawn_t = time.time()

            # ---- loop tulis frame ----
            while self.running:
                proc = self.proc
                if proc is None or proc.poll() is not None:
                    break  # ffmpeg mati -> keluar, restart di bawah
                try:
                    item = self.q.get(timeout=0.5)
                except queue.Empty:
                    continue

                if item is self._SENTINEL:
                    self.running = False
                    break

                f = self._prepare(item)
                if f is None:
                    continue

                proc = self.proc
                if proc is None or proc.poll() is not None:
                    break
                try:
                    proc.stdin.write(f.tobytes())
                    self._sent += 1
                except (BrokenPipeError, ValueError, OSError):
                    # Pipe putus / ffmpeg mati di tengah tulis.
                    break

            rc = self.proc.poll() if self.proc is not None else None
            uptime = time.time() - spawn_t
            self._close_proc()
            self._close_log()

            if not self.running:
                break

            print(f"[STREAM] ffmpeg berhenti (exit={rc}, uptime={uptime:.1f}s) "
                  f"-- restart dalam {backoff:.0f}s. Detail: {self.log_path}")
            if rc == 1 and uptime < 3.0:
                print("[STREAM] hint: keluar cepat dengan exit=1 hampir selalu "
                      "'Connection refused' -- pastikan MediaMTX mendengarkan "
                      "di port 8554 (ss -tlnp | grep 8554).")

            time.sleep(backoff)
            # Backoff hanya di-reset kalau ffmpeg SEMPAT jalan lama. Versi
            # lama me-reset tepat setelah spawn, sehingga tidak pernah naik.
            backoff = 1.0 if uptime > 30.0 else min(backoff * 2, 15)

        self._close_proc()
        self._close_log()
        print(f"[STREAM] stopped (terkirim={self._sent}, drop={self._dropped})")

    # ------------------------------------------------------------------ #
    def _close_proc(self):
        if self.proc is not None:
            try:
                if self.proc.stdin and not self.proc.stdin.closed:
                    self.proc.stdin.close()
            except Exception:
                pass
            try:
                if self.proc.poll() is None:
                    self.proc.terminate()
                    self.proc.wait(timeout=2)
            except Exception:
                try:
                    self.proc.kill()
                    self.proc.wait(timeout=2)
                except Exception:
                    pass
            self.proc = None

    def stop(self):
        """Beri sinyal ke run(), tunggu keluar, baru bersihkan. Versi lama
        memanggil _close_proc() langsung dari thread pemanggil sementara
        run() bisa sedang menulis ke self.proc.stdin -- race."""
        if not self.running:
            return
        self.running = False
        try:
            self.q.put_nowait(self._SENTINEL)
        except queue.Full:
            try:
                self.q.get_nowait()
                self.q.put_nowait(self._SENTINEL)
            except (queue.Empty, queue.Full):
                pass
        if self.is_alive():
            self.join(timeout=5.0)
        self._close_proc()
        self._close_log()
