"""
Factory tunggal untuk memilih backend deteksi berdasarkan core/config.py.
Dipakai oleh realtime_seeker.py & test_footage.py supaya keduanya tidak
perlu tahu detail Hailo vs Torch -- tinggal panggil build_detector().
"""
from core import config
from core.class_filter import ALLOWED_CLASSES


def build_detector():
    backend = config.DETECTION_BACKEND

    if backend == "hailo":
        from core.detector_hailo import HailoDetector
        print("[DETECTOR] Backend: Hailo AI HAT+ (13 TOPS)")
        return HailoDetector(
            hef_models=config.HEF_MODELS,
            allowed_classes=ALLOWED_CLASSES,
            input_size=config.AI_INPUT_SIZE,
            conf=config.CONF_THRESHOLD,
        )

    if backend == "torch":
        from core.detector_torch import TorchDetector
        print("[DETECTOR] Backend: PyTorch/Ultralytics (CPU fallback)")
        return TorchDetector(
            model_path=config.TORCH_MODEL_PATH,
            allowed_classes=ALLOWED_CLASSES,
            imgsz=config.TORCH_IMGSZ,
            conf=config.CONF_THRESHOLD,
            iou=config.IOU_THRESHOLD,
        )

    raise ValueError(
        f"SEEKER_BACKEND='{backend}' tidak dikenal. Pakai 'hailo' atau 'torch'."
    )
