# Perbandingan di detector selalu lowercase, jadi "Tank" duplikat lama
# dibuang (redundant dengan "tank"). "military" ditambahkan karena itu
# label yang dipakai HailoDetector untuk yolov8n_military.hef (lihat
# core/config.py HEF_MODELS) -- tanpa ini semua deteksi dari model
# military lewat backend Hailo akan tersaring habis secara diam-diam.
ALLOWED_CLASSES = [
    "car", "tank", "military_truck", "military_vehicle", "military",
]
