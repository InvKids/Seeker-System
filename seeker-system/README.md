# Simulasi ROS2 -- Validasi Output Seeker ke ArduPilot SITL

Tujuan folder ini: memeriksa apakah **output** dari seeker-system (yaw/pitch
error → PID → yaw command) benar-benar bisa membuat drone bergerak
autonomous mengejar target, **sebelum** disambungkan ke Pixhawk asli.
Bukan mensimulasikan ulang logika seeker dari nol -- `seeker_bridge_node.py`
mengimpor langsung `core/pid.py`, `core/kalman_tracker.py`,
`core/predictor.py`, `core/target_manager.py`, `core/class_filter.py`, dan
`core/detector_torch.py` dari repo utama, supaya yang divalidasi memang
kode yang sama dengan yang jalan di Raspberry Pi (bukan port ulang yang
bisa beda perilaku).

---

## Kenapa Docker (bukan install ROS2 langsung di Debian bookworm)

ROS 2 tidak punya paket binary resmi untuk Debian -- dukungan Debian cuma
Tier 3 (build-from-source, tanpa jaminan/tanpa buildfarm resmi). Paket
binary resmi ROS 2 Humble/Jazzy hanya untuk Ubuntu (22.04/24.04), begitu
juga Gazebo dan ArduPilot SITL yang dokumentasi & tooling-nya diarahkan ke
Ubuntu. Daripada build ROS2 dari source di Debian (rawan gagal, lama, sulit
di-debug), `ros2_sim/docker/` menjalankan Ubuntu 22.04 + ROS2 Humble di
dalam container -- **host tetap Debian 12 bookworm headless kamu apa
adanya**, cukup Docker Engine yang perlu ada di sana.

Instal Docker Engine di Debian bookworm: https://docs.docker.com/engine/install/debian/

---

## ⚠️ Batasan yang perlu kamu tahu (jujur soal apa yang belum divalidasi)

1. **Saya tidak bisa menjalankan Gazebo + ROS2 + ArduPilot SITL beneran di
   sini.** Environment tempat saya kerja adalah sandbox ringan tanpa GPU/
   rendering, dan stack ini berat (banyak GB image Docker, build lama).
   Semua file di folder ini saya tulis mengikuti dokumentasi resmi &
   konvensi ROS2/Gazebo/ArduPilot yang saya tahu, TAPI belum pernah
   benar-benar dijalankan end-to-end. Kemungkinan ada penyesuaian kecil
   yang perlu kamu lakukan (nama topic, nama plugin Gazebo yang beda per
   versi, dsb) -- lihat bagian "Kemungkinan perlu disesuaikan" di bawah.
2. **Jalankan simulasi ini di PC/laptop x86_64 terpisah, BUKAN di
   Raspberry Pi 5 kamu.** Gazebo + ArduPilot SITL berat untuk CPU ARM Pi,
   dan Pi-mu sebaiknya tetap fokus menjalankan seeker + Hailo yang
   sebenarnya. Repo seeker-system cukup di-clone/copy ke PC simulasi itu
   (atau di-mount lewat network share) supaya `core/` bisa diimpor.
3. **Sim-to-real gap pada deteksi.** `models/best_test.pt` dilatih dari
   foto kendaraan asli. Target default di simulasi (`moving_target`,
   sebuah kotak polos) kemungkinan besar TIDAK terdeteksi seakurat objek
   asli -- ini simulasi loop kontrol (apakah yaw_output menggerakkan drone
   dengan benar), bukan benchmark akurasi CNN. Untuk sim yang lebih
   representatif, ganti model target dengan mesh mobil bertekstur dari
   Gazebo Fuel (https://app.gazebosim.org/fuel).
4. **pitch_output belum dikirim ke SITL.** Sama seperti catatan di
   `realtime_seeker.py`, ArduPilot tidak punya command MAVLink sesederhana
   `MAV_CMD_CONDITION_YAW` untuk "memiringkan drone" -- pitch biasanya
   lewat gimbal (`MAV_CMD_DO_MOUNT_CONTROL`) atau velocity setpoint NED.
   Belum diimplementasikan di `seeker_bridge_node.py`, cuma yaw. Kabari
   kalau kamu butuh ini juga, saya bantu tambahkan.

---

## Arsitektur
