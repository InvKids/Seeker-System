"""
Tracker IOU sederhana untuk backend Hailo.

ByteTrack yang dipakai di kode lama nempel langsung ke
`ultralytics.YOLO.track()` -- tidak bisa dipanggil berdiri sendiri
terhadap deteksi mentah dari HailoRT. Daripada menambah dependency berat
(mis. boxmot) untuk sekadar menjaga ID target tetap stabil di layar,
tracker ini pakai greedy IOU matching antar-frame yang jauh lebih ringan.

Catatan: target_manager.py memilih target berdasarkan box terbesar di
frame saat ini (bukan berdasarkan ID), jadi tracker ini hanya perlu cukup
baik untuk keperluan tampilan/HUD & continuity ID di telemetry -- bukan
re-identification jangka panjang seperti ByteTrack asli.
"""
import itertools


def _iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, (ax2 - ax1)) * max(0.0, (ay2 - ay1))
    area_b = max(0.0, (bx2 - bx1)) * max(0.0, (by2 - by1))
    denom = area_a + area_b - inter
    return inter / denom if denom > 0 else 0.0


class SimpleIOUTracker:
    def __init__(self, iou_threshold=0.3, max_age=10):
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.tracks = {}  # id -> {"box": (x1,y1,x2,y2), "age": int}
        self._next_id = itertools.count(1)

    def update(self, detections):
        """
        detections: list of tuples (x1, y1, x2, y2, conf, label)
        return: same tuples with track_id appended -> (x1,y1,x2,y2,conf,label,track_id)
        """
        unmatched = list(range(len(detections)))
        matched_ids = {}

        for tid, tr in list(self.tracks.items()):
            best_iou, best_j = 0.0, -1
            for j in unmatched:
                iou = _iou(tr["box"], detections[j][:4])
                if iou > best_iou:
                    best_iou, best_j = iou, j
            if best_iou >= self.iou_threshold:
                matched_ids[best_j] = tid
                self.tracks[tid]["box"] = detections[best_j][:4]
                self.tracks[tid]["age"] = 0
                unmatched.remove(best_j)
            else:
                self.tracks[tid]["age"] += 1

        for j in unmatched:
            tid = next(self._next_id)
            self.tracks[tid] = {"box": detections[j][:4], "age": 0}
            matched_ids[j] = tid

        # buang track yang sudah lama tidak match
        self.tracks = {
            tid: tr for tid, tr in self.tracks.items() if tr["age"] <= self.max_age
        }

        return [det + (matched_ids[i],) for i, det in enumerate(detections)]
