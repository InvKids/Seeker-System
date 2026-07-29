import time

_last_time = time.time()
_fps_ema   = 0.0
_ALPHA     = 0.2  # 0=beku, 1=tanpa smoothing. 0.2 = stabil tapi tetap responsif.


def calculate_fps():
    """FPS loop pemrosesan, di-smooth (EMA) supaya angka di HUD tidak
    lompat-lompat tiap frame tapi tetap mengikuti perubahan beban."""
    global _last_time, _fps_ema

    now = time.time()
    dt = now - _last_time
    _last_time = now

    if dt <= 0:
        return round(_fps_ema, 1)

    inst = 1.0 / dt
    _fps_ema = inst if _fps_ema == 0.0 else (1.0 - _ALPHA) * _fps_ema + _ALPHA * inst
    return round(_fps_ema, 1)
