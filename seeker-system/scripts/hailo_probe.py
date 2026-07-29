#!/usr/bin/env python3
"""
Alat diagnostik: cetak info input/output vstream dari file .hef, dan
(opsional) jalankan satu kali inferensi terhadap gambar dummy supaya
kamu bisa lihat BENTUK ASLI output sebelum mempercayai asumsi decoding
di core/detector_hailo.py (_decode_nms_output).

Wajib dijalankan di Raspberry Pi (dengan AI HAT+ terpasang & hailo-all
sudah diinstall), BUKAN di environment pengembangan ini -- saya (asisten)
tidak punya hardware Hailo untuk memverifikasi asumsi format output.

Pemakaian:
    python3 scripts/hailo_probe.py models/hailo/yolov8n_car.hef
    python3 scripts/hailo_probe.py models/hailo/yolov8n_military.hef

Yang perlu dicek dari hasil cetak:
  - Nama & shape input vstream (harus persegi, mis. 640x640x3)
  - Nama & shape/dtype tiap output vstream
  - Kalau ada 1 output dengan shape aneh (bukan "list per kelas berisi
    Nx5"), berarti HEF ini kemungkinan TIDAK punya NMS ter-embed dan
    core/detector_hailo.py perlu decoding manual (anchor/stride) --
    kabari lagi supaya saya bantu sesuaikan.
"""
import sys

try:
    from hailo_platform import HEF
except ImportError:
    print("[ERROR] Package 'hailo_platform' tidak ditemukan di environment ini.")
    print("Jalankan skrip ini di Raspberry Pi setelah `sudo apt install hailo-all`.")
    sys.exit(1)


def main():
    if len(sys.argv) != 2:
        print(f"Usage: python3 {sys.argv[0]} <path_ke.hef>")
        sys.exit(1)

    hef_path = sys.argv[1]
    hef = HEF(hef_path)

    print(f"=== {hef_path} ===\n")

    print("-- INPUT VSTREAMS --")
    for info in hef.get_input_vstream_infos():
        print(f"  name={info.name}  shape={info.shape}")

    print("\n-- OUTPUT VSTREAMS --")
    for info in hef.get_output_vstream_infos():
        print(f"  name={info.name}  shape={info.shape}")

    print(
        "\nCatatan: shape output di atas adalah shape PER-VSTREAM sesuai "
        "metadata HEF. Untuk lihat bentuk array HASIL inferensi yang "
        "sesungguhnya (termasuk apakah sudah ter-NMS jadi list per kelas), "
        "jalankan pipeline penuh (realtime_seeker.py / test_footage.py) "
        "dengan sedikit logging tambahan di core/detector_hailo.py kalau "
        "perlu -- pesan [HAILO][...] yang dicetak otomatis saat shape tidak "
        "sesuai dugaan sudah mengarahkan ke situ."
    )


if __name__ == "__main__":
    main()
