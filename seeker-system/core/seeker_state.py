# core/seeker_state.py -- 4 state seeker (COAST dihapus).
#
# SEARCH  -> belum ada target; crosshair statis di tengah layar.
# ACQUIRE -> deteksi baru muncul; dikonfirmasi ACQUIRE_FRAMES frame
#            berturut-turut dulu sebelum LOCK (anti nge-lock noise 1 frame).
# LOCK    -> target terkonfirmasi; crosshair/box terus mengikuti objek
#            (surveillance). PID + MAVLink hanya aktif di sini.
# LOST    -> deteksi kedip sesaat (< TARGET_TIMEOUT); posisi terakhir
#            ditahan TANPA extrapolasi. Terlihat lagi -> LOCK; lewat
#            timeout -> SEARCH (Kalman & PID di-reset).


class SeekerState:
    SEARCH  = "SEARCH"
    ACQUIRE = "ACQUIRE"
    LOCK    = "LOCK"
    LOST    = "LOST"
