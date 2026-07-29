#!/usr/bin/env python3
"""
Diagnostik lanjutan -- pelengkap scripts/hailo_probe.py.

hailo_probe.py cuma mencetak shape METADATA statis dari .hef (misal
"(1, 5, 100)" yang tercetak untuk yolov8n_car.hef/yolov8n_military.hef).
Untuk output layer dengan NMS ter-embed, shape metadata itu sering
menggambarkan buffer/alokasi internal HailoRT -- BUKAN struktur array
Python yang sesungguhnya dikembalikan pipeline.infer(). Model NMS biasanya
mengembalikan list per-kelas dengan panjang bervariasi (0..max_bboxes),
bukan array padat berukuran tetap seperti yang tersirat dari shape statis.

Skrip ini menjalankan SATU kali inferensi dengan input dummy (nol) lalu
mencetak struktur ASLI hasilnya -- tipe python, shape/dtype tiap level
nesting -- supaya core/detector_hailo.py -> _decode_nms_output() bisa
disesuaikan berdasarkan bentuk yang BENAR, bukan tebakan.

Catatan: karena inputnya nol/dummy, jumlah deteksi valid kemungkinan 0 --
itu tidak masalah, yang dicari di sini adalah STRUKTUR (list vs ndarray,
kedalaman nesting, dtype), bukan nilai deteksi sungguhan. Verifikasi nilai
deteksi sungguhan menyusul lewat test_footage.py setelah struktur ini beres.

Pemakaian:
    python3 scripts/hailo_inspect_runtime.py models/hailo/yolov8n_car.hef
    python3 scripts/hailo_inspect_runtime.py models/hailo/yolov8n_military.hef
"""
import sys

import numpy as np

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
    )
except ImportError as e:
    print(f"[ERROR] Import hailo_platform gagal: {e}")
    print("Kalau ini soal salah satu nama (bukan package-nya hilang total), "
          "jalankan scripts/hailo_api_probe.py untuk lihat nama yang benar "
          "di versi HailoRT-mu.")
    sys.exit(1)


def describe(x, prefix="  ", max_items=5):
    """Cetak struktur nested (list/ndarray) apa adanya, dibatasi supaya tidak
    membanjiri terminal kalau ternyata memang array besar."""
    if isinstance(x, np.ndarray):
        print(f"{prefix}ndarray  shape={x.shape}  dtype={x.dtype}")
        if x.dtype == object:
            print(f"{prefix}(dtype=object -> tiap elemen dibongkar di bawah)")
            for i, item in enumerate(x):
                if i >= max_items:
                    print(f"{prefix}  ... ({len(x) - max_items} elemen lagi tidak ditampilkan)")
                    break
                print(f"{prefix}  [{i}] ->")
                describe(item, prefix + "    ")
        elif x.size <= 20:
            print(f"{prefix}nilai: {x.tolist()}")
    elif isinstance(x, (list, tuple)):
        print(f"{prefix}{type(x).__name__}  panjang={len(x)}")
        for i, item in enumerate(x):
            if i >= max_items:
                print(f"{prefix}  ... ({len(x) - max_items} elemen lagi tidak ditampilkan)")
                break
            print(f"{prefix}  [{i}] ->")
            describe(item, prefix + "    ")
    else:
        print(f"{prefix}{type(x)}  value={x}")


def main():
    if len(sys.argv) != 2:
        print(f"Usage: python3 {sys.argv[0]} <path_ke.hef>")
        sys.exit(1)

    hef_path = sys.argv[1]
    hef = HEF(hef_path)

    vdevice = VDevice(VDevice.create_params())

    cfg_params = ConfigureParams.create_from_hef(hef, interface=HailoStreamInterface.PCIe)
    network_group = vdevice.configure(hef, cfg_params)[0]
    network_group_params = network_group.create_params()

    input_info = hef.get_input_vstream_infos()[0]
    output_infos = hef.get_output_vstream_infos()

    input_vstreams_params = InputVStreamParams.make(
        network_group, quantized=False, format_type=FormatType.FLOAT32
    )
    output_vstreams_params = OutputVStreamParams.make(
        network_group, quantized=False, format_type=FormatType.FLOAT32
    )

    h, w, c = input_info.shape
    dummy = np.zeros((1, h, w, c), dtype=np.float32)
    input_data = {input_info.name: dummy}

    print(f"=== Inferensi dummy (input nol) terhadap {hef_path} ===")
    print(f"Input: name={input_info.name}  shape={input_info.shape}\n")

    with InferVStreams(network_group, input_vstreams_params, output_vstreams_params) as pipeline:
        with network_group.activate(network_group_params):
            raw = pipeline.infer(input_data)

    for info in output_infos:
        print(f"-- Output '{info.name}' (metadata shape statis={info.shape}) --")
        describe(raw[info.name])
        print()

    print(
        "Salin SELURUH output di atas dan kirim balik -- dari situ "
        "_decode_nms_output() di core/detector_hailo.py bisa disesuaikan "
        "dengan struktur asli (bukan tebakan dari shape metadata statis)."
    )

    try:
        vdevice.release()
    except Exception:
        pass


if __name__ == "__main__":
    main()
