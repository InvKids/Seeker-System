"""
core/target_manager.py -- sticky lock + appearance re-ID + occlusion re-lock
(DJI-style look-back, tahan asap/debu).

Hailo NMS HEF tidak memberi track ID (.id selalu None), jadi persistensi
target dikelola di sini. Modul ini menjaga lock tetap di target yang sama
walau: (a) sempat kedip / tertutup sesaat, dan (b) tertutup LEBIH LAMA oleh
asap/debu lalu muncul lagi -- mirip DJI ActiveTrack.

Tiga lapis pertahanan:

  1. APPEARANCE SIGNATURE. Saat lock, disimpan histogram warna HSV
     (Hue-Saturation) dari crop target = "sidik jari" visual. Dipakai untuk
     membedakan target dari kendaraan lain (anti loncat ID).

  2. MOTION PREDICTION (coast). Kecepatan target (px/detik) diperkirakan dari
     gerak antar-frame. Saat target hilang, posisi-nya di-ekstrapolasi supaya
     kita tahu KE MANA dia menuju di balik asap -- bukan cuma "posisi terakhir".

  3. MEMORY + RE-LOCK. Setelah lock aktif kadaluarsa (lost_timeout), target
     TIDAK langsung dilupakan: identitas + prediksi jalur + signature disimpan
     di memory sampai reid_timeout (default 15s). Begitu ada deteksi muncul
     lagi di sekitar posisi yang DIPREDIKSI (gate yang membesar seiring lama
     occlusion), target di-RE-LOCK dengan ID yang SAMA -- walau warnanya
     berubah karena debu (re-lock utamanya via posisi, appearance jadi bantuan).
     Kendaraan lain yang jauh dari prediksi & beda rupa -> dianggap target
     baru (ID baru), bukan mencuri ID lama.

Batas yang jujur: kalau target BENAR-BENAR tertutup total (asap pekat), tidak
ada detektor yang bisa melihatnya -- itu fisika, bukan soal dataset. Modul ini
menutup celah begitu target MUNCUL LAGI. Untuk occlusion TIPIS (kabut/debu
ringan) di mana model berhenti mendeteksi terlalu dini, itu memang bisa
dibantu dengan augmentasi dataset (haze/cutout/motion-blur) supaya detektor
tidak kehilangan target sejak awal.

Tuning (constructor / bisa dinaikkan kalau asap sering lama):
  lost_timeout        : detik lock aktif ditahan sebelum pindah ke memory.
  reid_timeout        : detik target diingat di memory untuk re-lock (15).
  predict_gate_base   : radius pencarian awal saat re-lock (px).
  predict_gate_growth : pertumbuhan radius per detik occlusion (ketidakpastian
                        posisi makin besar makin lama tertutup).
  predict_gate_max    : batas atas radius pencarian.
  reid_sim_strong     : ambang kemiripan untuk re-lock kalau muncul JAUH dari
                        prediksi tapi rupanya jelas sama.

Kompatibilitas:
  - select_target(boxes, frame=None, allow_new=True). `frame` OPSIONAL --
    kalau None, appearance dimatikan & jatuh ke motion/posisi saja.
  - `frame` = array BGR ukuran penuh (di realtime_seeker.py itu `raw_frame`).
  - manager.target_id = ID persisten (tetap sama saat re-acquire/re-lock).
  - release() dipanggil saat kembali ke SEARCH; TIDAK membuang memory.
"""

import time
import numpy as np

try:
    import cv2
    _HAS_CV2 = True
except Exception:  # pragma: no cover -- appearance dimatikan kalau cv2 absen
    _HAS_CV2 = False


def _iou(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return float(inter / (area_a + area_b - inter + 1e-9))


def _center(box):
    return np.array([(box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0], dtype=np.float32)


def _signature(frame, box):
    """Histogram warna HSV (Hue+Saturation) dari crop box -> 'sidik jari'
    visual target. Return None kalau crop tidak valid / cv2 tidak ada."""
    if not _HAS_CV2 or frame is None:
        return None
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1 = max(0, min(x1, w - 1)); x2 = max(0, min(x2, w))
    y1 = max(0, min(y1, h - 1)); y2 = max(0, min(y2, h))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
    cv2.normalize(hist, hist, 0.0, 1.0, cv2.NORM_MINMAX)
    return hist


def _similarity(a, b):
    """Kemiripan dua histogram, ~[-1, 1] (1 = identik). Correlation stabil
    untuk perubahan cahaya ringan."""
    if a is None or b is None:
        return None
    return float(cv2.compareHist(a, b, cv2.HISTCMP_CORREL))


class TargetManager:
    def __init__(self, iou_min=0.15, dist_max=120, lost_timeout=5.0,
                 appear_min=0.35, appear_strong=0.55, sig_alpha=0.15,
                 reid_timeout=15.0, predict_gate_base=120.0,
                 predict_gate_growth=25.0, predict_gate_max=320.0,
                 reid_sim_strong=0.50):
        # ---- lock aktif ----
        self.last_box  = None
        self.last_time = 0.0
        self.vel       = np.zeros(2, dtype=np.float32)  # px/detik (untuk coast)
        self.signature = None
        self.target_id = 0

        self.iou_min       = iou_min        # IoU minimum agar dianggap target sama
        self.dist_max      = dist_max       # px, gate posisi saat lock aktif
        self.lost_timeout  = lost_timeout   # detik; lewat ini lock -> memory
        self.appear_min    = appear_min     # ambang appearance di dalam gate
        self.appear_strong = appear_strong  # ambang appearance di luar gate
        self.sig_alpha     = sig_alpha      # laju EMA update signature

        # ---- occlusion re-lock (asap/debu) ----
        self.reid_timeout        = reid_timeout
        self.predict_gate_base   = predict_gate_base
        self.predict_gate_growth = predict_gate_growth
        self.predict_gate_max    = predict_gate_max
        self.reid_sim_strong     = reid_sim_strong

        self._mem = None          # memory target hilang: sig,id,center,vel,time
        self._id_counter = 0

    # ------------------------------------------------------------------ #
    def _update_velocity(self, new_center, now):
        if self.last_box is not None and self.last_time > 0:
            dt = max(1e-3, now - self.last_time)
            inst = (new_center - _center(self.last_box)) / dt
            self.vel = (0.5 * inst + 0.5 * self.vel).astype(np.float32)

    def _reacquire(self, box, frame, now):
        """Lanjutkan lock target lama (ID tetap), update posisi/kecepatan +
        signature EMA."""
        c = _center(box.xyxy[0])
        self._update_velocity(c, now)
        self.last_box  = np.array(box.xyxy[0], dtype=np.float32)
        self.last_time = now
        new_sig = _signature(frame, box.xyxy[0])
        if new_sig is not None:
            self.signature = (new_sig if self.signature is None
                              else (1.0 - self.sig_alpha) * self.signature
                                   + self.sig_alpha * new_sig)
        if self.target_id == 0:
            self.target_id = 1
        return box

    def _acquire_new(self, box, frame, now):
        """Kunci target BARU: box, signature baru, kecepatan nol, ID baru."""
        self.last_box  = np.array(box.xyxy[0], dtype=np.float32)
        self.last_time = now
        self.signature = _signature(frame, box.xyxy[0])
        self.vel       = np.zeros(2, dtype=np.float32)
        self._id_counter += 1
        self.target_id = self._id_counter
        return box

    def _restore(self, box, frame, now, mem):
        """Re-lock target lama dari memory (ID lama dipulihkan)."""
        self.last_box  = np.array(box.xyxy[0], dtype=np.float32)
        self.last_time = now
        new_sig = _signature(frame, box.xyxy[0])
        self.signature = new_sig if new_sig is not None else mem["sig"]
        self.vel       = mem["vel"].copy()
        self.target_id = mem["id"]
        self._mem = None
        return box

    def _retire_to_memory(self, now):
        """Pindahkan lock aktif ke memory (dipanggil saat lock kadaluarsa /
        release). Identitas + jalur + signature disimpan untuk re-lock."""
        if self.last_box is not None:
            self._mem = {
                "sig":    self.signature,
                "id":     self.target_id if self.target_id else 1,
                "center": _center(self.last_box),
                "vel":    self.vel.copy(),
                "time":   self.last_time,   # terakhir kali target BENAR terlihat
            }
        self.last_box  = None
        self.signature = None

    # ------------------------------------------------------------------ #
    def _match_active(self, boxes, frame, now):
        """Cocokkan deteksi dengan lock aktif: gate posisi (pakai prediksi
        kecepatan) + appearance."""
        pred = _center(self.last_box) + self.vel * max(0.0, now - self.last_time)
        lcx, lcy = float(pred[0]), float(pred[1])
        best, best_key = None, None
        for box in boxes:
            xy = box.xyxy[0]
            iou = _iou(xy, self.last_box)
            cx = (xy[0] + xy[2]) / 2; cy = (xy[1] + xy[3]) / 2
            dist = float(np.hypot(cx - lcx, cy - lcy))
            in_gate = (iou >= self.iou_min) or (dist <= self.dist_max)
            sim = _similarity(self.signature, _signature(frame, xy))
            if sim is not None:
                if in_gate and sim < self.appear_min:
                    continue  # dekat tapi beda rupa -> kemungkinan mobil lain
                if (not in_gate) and sim < self.appear_strong:
                    continue  # jauh & tidak cukup mirip -> abaikan
                score = sim + 0.5 * iou - 0.001 * dist
            else:
                if not in_gate:
                    continue
                score = iou - 0.001 * dist
            key = (1 if in_gate else 0, score)
            if best_key is None or key > best_key:
                best_key, best = key, box
        return best

    def _match_memory(self, boxes, frame, now):
        """Re-lock target yang sempat tertutup asap/debu. Utamanya via POSISI
        yang diprediksi (tahan perubahan warna); appearance jadi bantuan /
        jalan alternatif kalau muncul jauh tapi jelas mirip."""
        mem = self._mem
        elapsed = max(0.0, now - mem["time"])
        pred = mem["center"] + mem["vel"] * elapsed
        gate = min(self.predict_gate_base + self.predict_gate_growth * elapsed,
                   self.predict_gate_max)
        best, best_score = None, None
        for box in boxes:
            xy = box.xyxy[0]
            cx = (xy[0] + xy[2]) / 2; cy = (xy[1] + xy[3]) / 2
            dist = float(np.hypot(cx - float(pred[0]), cy - float(pred[1])))
            sim = _similarity(mem["sig"], _signature(frame, xy))
            near = dist <= gate
            strong = (sim is not None and sim >= self.reid_sim_strong)
            if not (near or strong):
                continue
            score = (1.0 - dist / max(gate, 1.0)) if near else 0.0
            if sim is not None:
                score += max(0.0, sim)
            if best_score is None or score > best_score:
                best_score, best = score, box
        return best

    # ------------------------------------------------------------------ #
    def select_target(self, boxes, frame=None, allow_new=True):
        now = time.time()

        # lock aktif kadaluarsa -> pindah ke MEMORY (bukan hapus total),
        # supaya masih bisa di-re-lock setelah occlusion lama.
        if self.last_box is not None and (now - self.last_time) > self.lost_timeout:
            self._retire_to_memory(now)

        # memory kadaluarsa -> target dianggap benar-benar hilang.
        if self._mem is not None and (now - self._mem["time"]) > self.reid_timeout:
            self._mem = None

        if len(boxes) == 0:
            return None

        # ---- masih ada lock aktif: re-acquire ----
        if self.last_box is not None:
            best = self._match_active(boxes, frame, now)
            if best is not None:
                return self._reacquire(best, frame, now)
            # tidak ada yang cocok -> LOST (jangan loncat ke objek lain).
            return None

        # ---- tidak ada lock aktif ----
        if not allow_new:
            return None

        # coba RE-LOCK target lama yang sempat tertutup asap/debu.
        if self._mem is not None:
            best = self._match_memory(boxes, frame, now)
            if best is not None:
                return self._restore(best, frame, now, self._mem)

        # bukan target lama -> akuisisi target baru (area terbesar), ID baru.
        best, biggest = None, 0
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0]
            area = (x2 - x1) * (y2 - y1)
            if area > biggest:
                biggest, best = area, box
        if best is not None:
            return self._acquire_new(best, frame, now)
        return None

    def release(self):
        """Dipanggil saat state machine kembali ke SEARCH. JANGAN buang
        memory -- pindahkan lock aktif ke memory supaya re-lock tetap mungkin
        selama masih dalam reid_timeout."""
        self._retire_to_memory(time.time())
