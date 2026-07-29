"""
Backend deteksi fallback: ultralytics YOLO (.pt) di CPU, dengan ByteTrack
bawaan ultralytics. Logika sama dengan yang dulu ada langsung di
realtime_seeker.py / test_footage.py, dipindah ke sini supaya tidak
duplikasi & backend bisa ditukar (Hailo <-> Torch) tanpa ubah pipeline.
"""
import numpy as np


class TorchDetector:
    def __init__(self, model_path, allowed_classes, imgsz=416, conf=0.25, iou=0.45):
        from ultralytics import YOLO

        self.model = YOLO(model_path)
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        self.allowed_lower = [c.lower() for c in allowed_classes]

        print("Warming up model...")
        dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
        self.model.predict(dummy, imgsz=imgsz, verbose=False)
        print("Model ready.")
        print(f"Model classes: {self.model.names}")

    def infer(self, frame_bgr, conf_threshold=None):
        """Return list of (box, class_name) -- box punya .xyxy[0]/.conf[0]/.id[0]
        persis seperti objek Boxes bawaan ultralytics (karena memang itu).

        conf_threshold opsional per-panggilan -- dipakai untuk hysteresis
        LOCK/SEARCH (lihat realtime_seeker.py), sama seperti HailoDetector."""
        eff_conf = self.conf if conf_threshold is None else float(conf_threshold)

        results = self.model.track(
            frame_bgr,
            persist=True,
            tracker="bytetrack.yaml",
            imgsz=self.imgsz,
            conf=min(self.conf, eff_conf),
            iou=self.iou,
            agnostic_nms=True,
            verbose=False,
        )

        detections = []
        for box in results[0].boxes:
            if float(box.conf[0]) < eff_conf:
                continue
            cls = int(box.cls[0])
            class_name = self.model.names[cls]
            if class_name.lower() not in self.allowed_lower:
                continue
            detections.append((box, class_name))
        return detections

    def close(self):
        pass
