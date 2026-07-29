Taruh file model Hailo hasil compile kamu di sini:

- `yolov8n_car.hef`
- `yolov8n_military.hef`

Path-nya dibaca dari `core/config.py` (`HEF_MODELS`), bisa dioverride lewat
env var `SEEKER_HEF_CAR` / `SEEKER_HEF_MILITARY` kalau nama filenya beda.

Sebelum dipakai di pipeline penuh, verifikasi dulu dengan:

```bash
python3 scripts/hailo_probe.py models/hailo/yolov8n_car.hef
python3 scripts/hailo_probe.py models/hailo/yolov8n_military.hef
```
