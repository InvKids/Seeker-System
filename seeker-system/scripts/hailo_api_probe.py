#!/usr/bin/env python3
"""
Diagnostik versi API HailoRT yang terpasang di sistemmu.

Kenapa ini perlu: scripts/hailo_probe.py (yang cuma import `HEF`) berhasil
jalan, tapi scripts/hailo_inspect_runtime.py (yang import banyak nama
sekaligus: VDevice, VDeviceParams, ConfigureParams, dst) gagal dengan
"package 'hailo_platform' tidak ditemukan". Itu pesan errornya MENYESATKAN
-- sebenarnya package-nya ADA (terbukti dari hailo_probe.py & hailortcli
jalan normal), tapi salah SATU nama di dalam `from hailo_platform import
(...)` tidak ada di versi HailoRT 4.20.0 yang terpasang (Python melempar
ImportError untuk seluruh baris kalau satu saja nama tidak ketemu, dan
except-nya keliru menganggap itu berarti package-nya hilang total).

Skrip ini TIDAK menebak -- langsung introspeksi modul `hailo_platform`
yang benar-benar terpasang di sistemmu, supaya saya tahu persis nama API
mana yang berubah di versi ini dan bisa perbaiki core/detector_hailo.py
serta scripts/hailo_inspect_runtime.py dengan nama yang benar.

Pemakaian:
    python3 scripts/hailo_api_probe.py
"""
import sys

try:
    import hailo_platform
except ImportError as e:
    print(f"[ERROR] Modul 'hailo_platform' benar-benar tidak ada: {e}")
    sys.exit(1)

print(f"hailo_platform berhasil di-import dari: {hailo_platform.__file__}\n")

# Semua nama yang dipakai core/detector_hailo.py & scripts/hailo_inspect_runtime.py
NAMES_TO_CHECK = [
    "HEF",
    "VDevice",
    "VDeviceParams",
    "ConfigureParams",
    "HailoStreamInterface",
    "InferVStreams",
    "InputVStreamParams",
    "OutputVStreamParams",
    "FormatType",
    "HailoSchedulingAlgorithm",
]

print("=== Cek satu-satu nama yang dibutuhkan ===")
missing = []
for name in NAMES_TO_CHECK:
    if hasattr(hailo_platform, name):
        print(f"  [OK]     {name}")
    else:
        print(f"  [HILANG] {name}")
        missing.append(name)

print("\n=== Semua nama publik yang TERSEDIA di hailo_platform ===")
public_names = sorted(n for n in dir(hailo_platform) if not n.startswith("_"))
for n in public_names:
    print(f"  {n}")

if missing:
    print(f"\nNama yang tidak ditemukan: {missing}")
    print(
        "Kirim balik SELURUH output di atas (terutama daftar 'nama publik yang "
        "tersedia') -- dari situ saya cari padanan nama yang benar untuk versi "
        "HailoRT 4.20.0 ini dan perbaiki core/detector_hailo.py + "
        "scripts/hailo_inspect_runtime.py supaya importnya benar."
    )
else:
    print("\nSemua nama ditemukan -- berarti masalahnya bukan di nama import. "
          "Coba jalankan ulang scripts/hailo_inspect_runtime.py dan kirim "
          "traceback lengkapnya (bukan cuma baris [ERROR] terakhir).")
