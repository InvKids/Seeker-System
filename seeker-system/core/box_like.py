"""
Adapter kecil supaya kode lama (target_manager.py, drawing/HUD di
realtime_seeker.py & test_footage.py) yang ditulis untuk objek
`ultralytics.engine.results.Boxes` (akses lewat .xyxy[0], .conf[0],
.id[0]) tetap jalan tanpa diubah, walaupun deteksi datang dari backend
Hailo (bukan dari model.track() milik ultralytics).

Dengan begini core/detector_hailo.py dan core/detector_torch.py bisa
dipakai bergantian secara transparan oleh sisa pipeline.
"""


class BoxLike:
    __slots__ = ("xyxy", "conf", "id")

    def __init__(self, x1, y1, x2, y2, conf, track_id=None):
        self.xyxy = [[float(x1), float(y1), float(x2), float(y2)]]
        self.conf = [float(conf)]
        self.id = [int(track_id)] if track_id is not None else None
