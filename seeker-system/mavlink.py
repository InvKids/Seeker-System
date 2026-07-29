"""
MAVLink / Pixhawk interface.

Bug lama: file ini melakukan `mavutil.mavlink_connection(...)` dan
`wait_heartbeat()` langsung di top-level modul. Kalau di-import biasa,
proses akan BLOCKING sampai Pixhawk mengirim heartbeat -- kalau belum
terpasang (mis. saat test_footage.py dijalankan tanpa flight controller),
program menggantung. Karena blocking inilah realtime_seeker.py tidak
pernah meng-import modul ini sama sekali, jadi yaw_output/pitch_output
yang dihitung PID tidak pernah benar-benar terkirim ke Pixhawk -- link
paling penting di seluruh sistem malah putus diam-diam.

Sekarang jadi class MavlinkLink: connect di background thread (retry
otomatis, tidak block start-up), dan send_yaw()/send_manual_control()
aman dipanggil kapan saja walau belum connect (langsung return False,
tidak melempar error).
"""
import threading
import time

from core import config

try:
    from pymavlink import mavutil
except ImportError:
    mavutil = None


class MavlinkLink:
    def __init__(self, port=None, baud=None, enabled=None):
        self.port = port or config.MAVLINK_PORT
        self.baud = baud or config.MAVLINK_BAUD
        self.enabled = config.ENABLE_MAVLINK if enabled is None else enabled
        self.enabled = self.enabled and mavutil is not None

        self.master = None
        self.connected = False
        self._lock = threading.Lock()
        self._min_interval = 1.0 / config.MAVLINK_SEND_HZ if config.MAVLINK_SEND_HZ > 0 else 0
        self._last_send = 0.0

        if not self.enabled:
            reason = "SEEKER_MAVLINK=0" if mavutil is not None else "pymavlink tidak terinstall"
            print(f"[MAVLINK] Disabled ({reason}).")
            return

        threading.Thread(target=self._connect_loop, daemon=True).start()

    def _connect_loop(self):
        """Loop selamanya di background thread: connect, dan kalau
        send_yaw() menandai koneksi putus (connected=False), otomatis
        coba connect ulang -- bukan cuma sekali di awal program.

        Pakai exponential backoff (mulai MAVLINK_RETRY_MIN, dobel tiap
        gagal sampai MAVLINK_RETRY_MAX) supaya kalau Pixhawk memang belum
        dipasang (kondisi normal untuk sekarang), log tidak dibanjiri
        percobaan connect tiap beberapa detik terus-menerus -- begitu
        Pixhawk dipasang & UART diaktifkan, connect berikutnya akan
        langsung berhasil tanpa perlu restart service."""
        delay = config.MAVLINK_RETRY_MIN
        attempt = 0
        while True:
            if self.connected:
                delay = config.MAVLINK_RETRY_MIN  # reset backoff setelah sukses
                attempt = 0
                time.sleep(1)
                continue
            attempt += 1
            try:
                if attempt == 1:
                    print(f"[MAVLINK] Menghubungkan ke {self.port} @ {self.baud}...")
                self.master = mavutil.mavlink_connection(self.port, baud=self.baud)
                self.master.wait_heartbeat(timeout=5)
                self.connected = True
                print("[MAVLINK] Pixhawk terhubung.")
            except Exception as e:
                # Cuma cetak sesekali (attempt 1, lalu tiap kelipatan 10)
                # supaya log tidak penuh selama Pixhawk belum terpasang.
                if attempt == 1 or attempt % 10 == 0:
                    print(f"[MAVLINK] Belum terhubung ({e}). Percobaan ke-{attempt}, "
                          f"retry tiap {delay:.0f}s. (Normal kalau Pixhawk memang "
                          f"belum dipasang -- yaw command akan otomatis mulai "
                          f"terkirim begitu link ini connect.)")
                time.sleep(delay)
                delay = min(delay * 2, config.MAVLINK_RETRY_MAX)

    def send_yaw(self, yaw_speed):
        """Kirim MAV_CMD_CONDITION_YAW. Return True kalau terkirim, False
        kalau link belum siap (aman dipanggil terus tiap frame tanpa
        perlu cek connected dulu di caller)."""
        if not self.enabled or not self.connected or self.master is None:
            return False

        now = time.time()
        if now - self._last_send < self._min_interval:
            return False  # rate-limit, jangan banjiri serial link Pixhawk

        try:
            with self._lock:
                self.master.mav.command_long_send(
                    self.master.target_system,
                    self.master.target_component,
                    mavutil.mavlink.MAV_CMD_CONDITION_YAW,
                    0,
                    abs(yaw_speed),                    # param1: speed
                    0,                                 # param2: angle
                    1 if yaw_speed > 0 else -1,         # param3: direction
                    0,                                  # param4: relative
                    0, 0, 0,
                )
            self._last_send = now
            return True
        except Exception as e:
            print(f"[MAVLINK] Gagal kirim yaw command: {e}")
            self.connected = False  # trigger reconnect loop kalau mau ditambah nanti
            return False

    def send_manual_control(self, pitch, roll, throttle, yaw):
        """Kirim 4-axis sekaligus lewat MANUAL_CONTROL (gaya joystick), cocok
        untuk visual servoing follow controller (lihat core/guidance.py).

        Argumen ternormalisasi:
            pitch, roll, yaw : [-1..1]  (maju/mundur, kanan/kiri, putar)
            throttle         : [-1..1]  (delta sekitar hover; 0 = tahan tinggi)

        Dipetakan ke skala MAVLink MANUAL_CONTROL:
            x=pitch, y=roll, r=yaw : -1000..1000
            z=throttle             : 0..1000 (500 = tengah/hover)

        Catatan: ArduCopter menerima MANUAL_CONTROL hanya di mode yang membaca
        input pilot (mis. STABILIZE/ALT_HOLD/LOITER) & setelah armed. Aman
        dipanggil walau link belum siap -> langsung return False. WAJIB diuji
        di SITL dulu. Return True kalau terkirim."""
        if not self.enabled or not self.connected or self.master is None:
            return False

        now = time.time()
        if now - self._last_send < self._min_interval:
            return False  # rate-limit serial link

        def _s(v):  # [-1..1] -> [-1000..1000]
            return int(max(-1000.0, min(1000.0, v * 1000.0)))

        z = int(max(0.0, min(1000.0, 500.0 + throttle * 500.0)))  # 0..1000, 500=hover

        try:
            with self._lock:
                self.master.mav.manual_control_send(
                    self.master.target_system,
                    _s(pitch),   # x  -> pitch
                    _s(roll),    # y  -> roll
                    z,           # z  -> throttle
                    _s(yaw),     # r  -> yaw
                    0,           # buttons
                )
            self._last_send = now
            return True
        except Exception as e:
            print(f"[MAVLINK] Gagal kirim manual_control: {e}")
            self.connected = False
            return False
