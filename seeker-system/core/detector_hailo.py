"""
Backend deteksi untuk AI HAT+ (Hailo-8L, 13 TOPS) menggunakan dua model
.hef sekaligus (car + military) yang sudah kamu compile.

==================================================================
PENTING -- belum pernah dites di hardware Hailo asli
==================================================================
Modul ini ditulis mengikuti HailoRT Python API (`hailo_platform`,
HailoRT >= 4.17) dan format output standar untuk .hef YOLOv8 yang
dicompile dengan NMS ter-embed (pola umum dari Hailo Model Zoo / DFC).
Environment tempat saya kerja tidak punya device Hailo, jadi bagian
_decode_nms_output() di bawah ini TIDAK bisa saya validasi langsung
terhadap output asli dari yolov8n_car.hef / yolov8n_military.hef milikmu.

Sebelum menjalankan pipeline penuh, verifikasi dulu di Raspberry Pi:

    python3 scripts/hailo_probe.py models/hailo/yolov8n_car.hef

Cek nama & shape output vstream yang tercetak, bandingkan dengan asumsi
di _decode_nms_output(). Kalau bentuknya beda (misal HEF-mu dicompile
TANPA NMS ter-embed sehingga outputnya masih grid mentah), sesuaikan
fungsi itu -- jangan langsung terbangkan seeker tanpa cek ini dulu.
==================================================================
"""
import numpy as np
import cv2

from core.box_like import BoxLike
from core.simple_tracker import SimpleIOUTracker

try:
    from hailo_platform import (
        HEF,
        VDevice,
        ConfigureParams,
        HailoStreamInterface,
        InferVStreams,
        InputVStreamParams,
        OutputVStreamParams,
        FormatType,
        HailoSchedulingAlgorithm,
    )
    # Catatan: HailoRT versi lama (<=4.1x-an) punya class `VDeviceParams`
    # yang bisa diinstansiasi langsung. Di HailoRT 4.20.0 (terverifikasi
    # lewat scripts/hailo_api_probe.py di Pi), class itu sudah tidak ada --
    # cara resminya sekarang lewat classmethod `VDevice.create_params()`.
    # Lihat pemakaiannya di HailoDetector.__init__ di bawah.
    HAILO_AVAILABLE = True
except ImportError as _hailo_import_error:
    HAILO_AVAILABLE = False
    _HAILO_IMPORT_ERROR = _hailo_import_error


def _letterbox(frame_bgr, size):
    """Resize+pad ke bujur sangkar `size` x `size` sambil menjaga aspect
    ratio (sama seperti letterbox otomatis ultralytics saat imgsz dipakai
    di TorchDetector). Mengembalikan (canvas, scale, pad_left, pad_top)
    supaya koordinat hasil deteksi bisa dipetakan balik ke frame asli."""
    h, w = frame_bgr.shape[:2]
    scale = size / max(h, w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    resized = cv2.resize(frame_bgr, (nw, nh))

    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    left = (size - nw) // 2
    top = (size - nh) // 2
    canvas[top:top + nh, left:left + nw] = resized
    return canvas, scale, left, top


def _preprocess_frame(frame_bgr, size):
    """Letterbox + BGR->RGB + float32 (TANPA dibagi 255 -- model Hailo
    biasanya sudah punya normalisasi tertanam, lihat catatan di
    _HailoModel.infer()).

    OPTIMASI: sebelumnya tiap _HailoModel (car & military) memanggil
    preprocessing ini sendiri-sendiri per frame, padahal keduanya pakai
    `size` yang identik (AI_INPUT_SIZE yang sama) -- jadi letterbox &
    cvtColor dikerjakan dua kali untuk hasil yang PERSIS SAMA. Sekarang
    dihitung sekali di HailoDetector.infer() dan tensornya dipakai bareng
    oleh semua model."""
    canvas, scale, left, top = _letterbox(frame_bgr, size)
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32)
    return np.expand_dims(rgb, axis=0), scale, left, top


class _HailoModel:
    """Satu network group (satu file .hef) yang jalan di atas VDevice bersama."""

    def __init__(self, vdevice, hef_path, label, input_size):
        self.label = label
        self.input_size = input_size
        self.hef = HEF(hef_path)

        cfg_params = ConfigureParams.create_from_hef(
            self.hef, interface=HailoStreamInterface.PCIe
        )
        self.network_group = vdevice.configure(self.hef, cfg_params)[0]
        # Catatan: TIDAK activate() manual di sini / di infer() -- VDevice
        # dikonfigurasi dengan HailoSchedulingAlgorithm.ROUND_ROBIN (lihat
        # HailoDetector.__init__), jadi scheduler HailoRT sendiri yang
        # otomatis mengurus activate/deactivate tiap network group secara
        # bergantian antar model (car/military). Memanggil activate() manual
        # bentrok dengan scheduler itu -- HailoRT sudah menandainya
        # deprecated & akan jadi error di versi mendatang (dikonfirmasi
        # lewat warning nyata di terminal Pi: "Calls to `activate()` when
        # working with scheduler are deprecated!").

        self.input_info = self.hef.get_input_vstream_infos()[0]
        self.output_infos = self.hef.get_output_vstream_infos()

        self.input_vstreams_params = InputVStreamParams.make(
            self.network_group, quantized=False, format_type=FormatType.FLOAT32
        )
        self.output_vstreams_params = OutputVStreamParams.make(
            self.network_group, quantized=False, format_type=FormatType.FLOAT32
        )

    def infer(self, input_tensor, scale, left, top, conf_threshold):
        """Return list of (x1, y1, x2, y2, conf) dalam koordinat piksel frame asli.

        `input_tensor`/`scale`/`left`/`top` sudah dipreproses di LUAR method
        ini (lihat _preprocess_frame() & HailoDetector.infer()) -- dihitung
        sekali per frame lalu dipakai bareng oleh semua model, bukan
        dihitung ulang identik tiap model seperti sebelumnya.

        PENTING soal tensor input: TIDAK dibagi 255. Model hasil Hailo
        Dataflow Compiler biasanya sudah punya layer normalisasi (mean/std)
        tertanam di dalam .hef itu sendiri -- input yang diharapkan adalah
        piksel mentah 0-255 sebagai float32, BUKAN yang sudah dinormalisasi
        ke 0-1. Membagi 255 akan membuat nilai dobel-kecil dari yang
        diharapkan jaringan, sehingga confidence keluar mendekati nol di
        semua tempat (persis gejala 0 deteksi yang pernah terjadi sebelum
        ini diperbaiki)."""
        input_data = {self.input_info.name: input_tensor}

        with InferVStreams(
            self.network_group, self.input_vstreams_params, self.output_vstreams_params
        ) as pipeline:
            # Tidak ada `with self.network_group.activate(...)` di sini --
            # scheduler ROUND_ROBIN yang mengurus activate/deactivate
            # otomatis. Lihat catatan di __init__.
            raw = pipeline.infer(input_data)

        return self._decode_nms_output(raw, scale, left, top, conf_threshold)

    def _decode_nms_output(self, raw, scale, pad_left, pad_top, conf_threshold):
        """
        Asumsi format (Hailo Model Zoo YOLOv8 dengan NMS postprocess
        ter-embed di HEF):

            raw[output_name][0] -> iterable per-kelas, tiap elemen berupa
            array (N, 5) berisi [ymin, xmin, ymax, xmax, score] yang
            dinormalisasi 0..1 RELATIF terhadap kanvas letterboxed
            (self.input_size x self.input_size), bukan relatif ke frame
            asli -- makanya perlu di-unletterbox pakai scale/pad di bawah.

        Kalau HEF-mu tidak dicompile dengan NMS ter-embed, keluarannya
        akan berupa tensor grid mentah (jauh lebih besar & butuh decoding
        anchor/stride manual) -- fungsi ini TIDAK menangani kasus itu.
        Jalankan scripts/hailo_probe.py untuk memastikan.
        """
        out_name = self.output_infos[0].name
        output = raw[out_name]
        size = self.input_size

        detections = []
        try:
            frame_dets = output[0]  # batch = 1
            for per_class in frame_dets:
                per_class = np.asarray(per_class)
                if per_class.size == 0:
                    continue
                for det in per_class.reshape(-1, 5):
                    ymin, xmin, ymax, xmax, score = det
                    if score < conf_threshold:
                        continue

                    # koordinat normalized -> piksel di kanvas letterboxed
                    x1 = xmin * size
                    y1 = ymin * size
                    x2 = xmax * size
                    y2 = ymax * size

                    # buang padding letterbox, balikin ke skala frame asli
                    x1 = (x1 - pad_left) / scale
                    y1 = (y1 - pad_top) / scale
                    x2 = (x2 - pad_left) / scale
                    y2 = (y2 - pad_top) / scale

                    detections.append((x1, y1, x2, y2, float(score)))
        except Exception as e:
            print(
                f"[HAILO][{self.label}] Bentuk output tidak sesuai dugaan dari "
                f"'{out_name}': {getattr(output, 'shape', type(output))} ({e}). "
                f"Jalankan `python3 scripts/hailo_probe.py <path.hef>` lalu sesuaikan "
                f"_decode_nms_output() di core/detector_hailo.py."
            )
        return detections


class HailoDetector:
    """
    Menjalankan yolov8n_car.hef + yolov8n_military.hef sekaligus di atas
    satu chip Hailo-8L (pakai scheduler round-robin bawaan HailoRT supaya
    tidak perlu activate/deactivate manual tiap ganti model), lalu
    menggabungkan deteksi keduanya jadi satu list yang formatnya sama
    persis dengan yang dipakai TorchDetector -- (box, class_name) dengan
    box bergaya ultralytics (.xyxy[0]/.conf[0]/.id[0]) lewat BoxLike.
    """

    def __init__(self, hef_models: dict, allowed_classes, input_size=640, conf=0.25):
        if not HAILO_AVAILABLE:
            raise RuntimeError(
                f"Package 'hailo_platform' tidak lengkap/tidak ditemukan "
                f"({_HAILO_IMPORT_ERROR}). Di Raspberry Pi, install software suite "
                f"resminya dulu: `sudo apt install hailo-all`, lalu reboot. Ini tidak "
                f"tersedia lewat pip biasa. Kalau `hailo-all` sudah terpasang tapi "
                f"tetap error, jalankan `python3 scripts/hailo_api_probe.py` untuk "
                f"lihat nama API mana yang tidak cocok dengan versi HailoRT-mu."
            )

        self.conf = conf
        self.input_size = input_size
        self.allowed_lower = [c.lower() for c in allowed_classes]

        # VDevice.create_params() -- bukan VDeviceParams() langsung. Lihat
        # catatan di blok import di atas file ini.
        params = VDevice.create_params()
        params.scheduling_algorithm = HailoSchedulingAlgorithm.ROUND_ROBIN
        self.vdevice = VDevice(params)

        self.models = []
        for label, path in hef_models.items():
            try:
                self.models.append(_HailoModel(self.vdevice, path, label, input_size))
            except Exception as e:
                print(f"[HAILO] Gagal load '{label}' dari {path}: {e}")

        if not self.models:
            raise RuntimeError(
                "Tidak ada model Hailo yang berhasil dimuat. Cek path di "
                "core/config.py HEF_MODELS dan pastikan file .hef ada di Pi."
            )

        self.tracker = SimpleIOUTracker()

        # OPTIMASI FPS -- round-robin per-model, bukan semua model tiap
        # frame: sebelumnya tiap frame menjalankan SEMUA model (car DAN
        # military) secara berurutan di NPU, jadi 2x waktu inferensi per
        # frame. Sekarang cuma SATU model yang benar-benar diinferensi tiap
        # frame (gantian), model lain pakai cache hasil deteksi terakhirnya
        # sendiri -- jadi tiap frame cuma 1x forward-pass, ~2x lebih cepat.
        #
        # Ini TIDAK membuat target "berkedip" hilang-muncul: model yang
        # sedang dilewati tetap menyumbang box dari cache (bukan kosong),
        # cuma datanya maksimal (jumlah_model - 1) frame lebih basi -- untuk
        # 2 model di ~20-30fps itu <100ms, tidak berasa untuk target darat
        # yang bergerak lambat. Cache di-reset otomatis tiap kali model itu
        # gantian jalan lagi (selalu pakai deteksi TERBARU dari model itu).
        self._last_detections = {m.label: [] for m in self.models}
        self._frame_counter = 0

        print(f"[HAILO] Loaded {len(self.models)} model: "
              f"{', '.join(m.label for m in self.models)}")

    def infer(self, frame_bgr, conf_threshold=None):
        """conf_threshold opsional per-panggilan -- dipakai realtime_seeker.py
        untuk hysteresis (LOCK terima conf lebih rendah supaya box tidak
        kedip; SEARCH lebih ketat supaya tidak nge-lock noise). Sebelumnya
        argumen ini tidak diterima -> TypeError -> hysteresis diam-diam
        tidak pernah aktif di backend Hailo. Model selalu diinferensi di
        self.conf (floor); filter per-panggilan diterapkan setelahnya,
        supaya cache round-robin tetap menyimpan deteksi mentah lengkap."""
        eff_conf = self.conf if conf_threshold is None else float(conf_threshold)

        # Preprocessing (letterbox + BGR->RGB + float32) dihitung SEKALI per
        # frame, dipakai bareng semua model -- lihat _preprocess_frame().
        tensor, scale, left, top = _preprocess_frame(frame_bgr, self.input_size)

        active_idx = self._frame_counter % len(self.models)
        self._frame_counter += 1

        raw_dets = []  # (x1,y1,x2,y2,conf,label)
        for i, model in enumerate(self.models):
            if i == active_idx:
                dets = model.infer(tensor, scale, left, top, self.conf)
                self._last_detections[model.label] = dets
            else:
                dets = self._last_detections[model.label]  # cache giliran lalu
            for (x1, y1, x2, y2, conf) in dets:
                if conf < eff_conf:
                    continue
                raw_dets.append((x1, y1, x2, y2, conf, model.label))

        tracked = self.tracker.update(raw_dets)

        detections = []
        for (x1, y1, x2, y2, conf, label, track_id) in tracked:
            if label.lower() not in self.allowed_lower:
                continue
            box = BoxLike(x1, y1, x2, y2, conf, track_id)
            detections.append((box, label.upper()))
        return detections

    def close(self):
        try:
            self.vdevice.release()
        except Exception:
            pass
