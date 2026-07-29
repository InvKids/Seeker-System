"""
Kalman filter 2D (posisi + kecepatan) untuk menghaluskan pusat target.

PERBAIKAN PENTING vs versi lama:
  1. errorCovPost & measurementNoiseCov dulu TIDAK pernah di-set. OpenCV
     menginisialisasi semua matriks ke NOL, sehingga Kalman gain ~ 0 dan
     output filter merayap jauh di belakang objek yang bergerak -- inilah
     kenapa crosshair tidak mengikuti mobil walau bounding box deteksinya
     jalan. Sekarang kovarians diinisialisasi dengan benar.
  2. update() mengembalikan state SETELAH koreksi (statePost = posisi
     ter-smooth), bukan hasil predict() yang 1 langkah di depan. Dulu
     output predict() masih ditambah ekstrapolasi lagi di predictor.py ->
     prediksi dobel -> crosshair overshoot. Surveillance: crosshair DUDUK
     di objek, bukan mendahului.
"""
import cv2
import numpy as np

kalman = cv2.KalmanFilter(4, 2)

kalman.measurementMatrix = np.array(
    [[1, 0, 0, 0],
     [0, 1, 0, 0]],
    np.float32
)

kalman.transitionMatrix = np.array(
    [[1, 0, 1, 0],
     [0, 1, 0, 1],
     [0, 0, 1, 0],
     [0, 0, 0, 1]],
    np.float32
)

# Responsif: Q relatif besar terhadap R -> filter cepat mengikuti deteksi.
kalman.processNoiseCov     = np.eye(4, dtype=np.float32) * 0.05
kalman.measurementNoiseCov = np.eye(2, dtype=np.float32) * 2.0
kalman.errorCovPost        = np.eye(4, dtype=np.float32)

initialized = False


def update(measured_x, measured_y):
    """Masukkan pengukuran baru, kembalikan posisi ter-smooth (statePost).
    Frame pertama: langsung snap ke pengukuran (tanpa transien)."""
    global initialized

    measurement = np.array(
        [[np.float32(measured_x)],
         [np.float32(measured_y)]]
    )

    if not initialized:
        state0 = np.array(
            [[measured_x], [measured_y], [0], [0]], np.float32
        )
        kalman.statePre     = state0.copy()
        kalman.statePost    = state0.copy()
        kalman.errorCovPost = np.eye(4, dtype=np.float32)
        initialized = True
        return float(measured_x), float(measured_y)

    kalman.predict()
    corrected = kalman.correct(measurement)
    return float(corrected[0][0]), float(corrected[1][0])


def predict(measured_x, measured_y):
    return update(measured_x, measured_y)


def predict_only():
    if not initialized:
        return None, None
    prediction = kalman.predict()
    return float(prediction[0][0]), float(prediction[1][0])


def reset():
    global initialized
    initialized = False
