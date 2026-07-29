"""
core/guidance.py -- visual servoing: piksel 2D (dari seeker) -> perintah
4-axis (yaw, pitch, roll, throttle) untuk menggerakkan autonomous drone
supaya MENGIKUTI target & menjaganya tetap terkunci di frame, dengan
JAGA JARAK (standoff).

Desain FOLLOW + STANDOFF (pengikut/pemantau, bukan pengejar-tabrak):
  Pitch mengatur maju/mundur berdasar UKURAN target di frame (proxy jarak).
  Drone mendekat sampai target mencapai ukuran setpoint lalu BERHENTI
  mendekat -> jaga jarak konstan.

Peta kontrol (kamera depan tetap, tanpa gimbal):
  ex = error horizontal (kiri/kanan dari tengah)  -> YAW  (putar hadap)
                                                   -> ROLL (geser samping, koordinasi)
  ey = error vertikal   (atas/bawah dari tengah)  -> THROTTLE (naik/turun biar ke tengah)
  size (tinggi box / tinggi frame) vs setpoint    -> PITCH (maju/mundur jaga jarak)

Keluaran compute(): dict berisi yaw/pitch/roll/throttle ternormalisasi
[-1..1] (throttle = delta sekitar hover, -1=turun penuh .. +1=naik penuh),
plus data mentah (ex, ey, size_frac, range_err) untuk HUD/telemetry/log.

Gain & setpoint dari core/config.py (GUID_*). SEMUA nilai perlu di-tune di
lapangan / SITL -- default konservatif (pelan), aman untuk mulai. WAJIB uji
di simulator (ArduPilot SITL, lihat ros2_sim/) sebelum ke wahana asli.
"""
from core.pid import PID


def _clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


class Guidance:
    def __init__(self,
                 yaw=(0.9, 0.0, 0.05), roll=(0.5, 0.0, 0.03),
                 throttle=(0.8, 0.0, 0.05), pitch=(1.2, 0.0, 0.08),
                 deadzone=0.04, size_setpoint=0.5, max_cmd=1.0,
                 roll_enable=True):
        self.yaw_pid   = PID(*yaw)
        self.roll_pid  = PID(*roll)
        self.thr_pid   = PID(*throttle)
        self.pitch_pid = PID(*pitch)
        self.deadzone      = deadzone
        self.size_setpoint = size_setpoint
        self.max_cmd       = max_cmd
        self.roll_enable   = roll_enable

    def compute(self, target_x, target_y, box_w, box_h, W, H):
        ex = (target_x - W / 2.0) / (W / 2.0) if W > 0 else 0.0
        ey = (target_y - H / 2.0) / (H / 2.0) if H > 0 else 0.0

        # deadzone tengah -> anti jitter saat target sudah center
        if abs(ex) < self.deadzone:
            ex = 0.0
        if abs(ey) < self.deadzone:
            ey = 0.0

        size_frac = (box_h / float(H)) if H > 0 else 0.0
        range_err = self.size_setpoint - size_frac   # >0: target kecil = jauh = maju

        m = self.max_cmd
        yaw   = _clamp(self.yaw_pid.compute(ex),           -m, m)
        roll  = _clamp(self.roll_pid.compute(ex),          -m, m) if self.roll_enable else 0.0
        # ey<0 (target di ATAS tengah) -> perlu NAIK -> throttle +.
        thr   = _clamp(self.thr_pid.compute(-ey),          -m, m)
        # range_err>0 (terlalu jauh) -> pitch maju (+); di setpoint -> ~0 (jaga jarak);
        # range_err<0 (terlalu dekat) -> pitch mundur (-).
        pitch = _clamp(self.pitch_pid.compute(range_err),  -m, m)

        return {
            "yaw": yaw, "pitch": pitch, "roll": roll, "throttle": thr,
            "ex": ex, "ey": ey, "size_frac": size_frac, "range_err": range_err,
        }

    def reset(self):
        self.yaw_pid.reset()
        self.roll_pid.reset()
        self.thr_pid.reset()
        self.pitch_pid.reset()
