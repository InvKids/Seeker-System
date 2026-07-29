#!/usr/bin/env python3
"""
sim_kinematic.py -- simulasi kinematik OFFLINE dari log telemetry seeker.

Tujuan (untuk bab "Pengujian & Validasi" capstone):
  Membuktikan bahwa perintah 4-axis (yaw/pitch/roll/throttle) hasil terjemahan
  koordinat piksel 2D -> memang bisa MENGGERAKKAN sebuah drone di ruang 3D,
  TANPA perlu drone fisik / flight controller. Skrip ini membaca
  outputs/telemetry_log.csv (yang direkam realtime_seeker.py / test_footage.py),
  memperlakukan tiap perintah sebagai setpoint kecepatan, lalu meng-INTEGRASI-
  kannya lewat model kinematik multirotor sederhana -> lintasan 3D + grafik.

PENTING (batas model, tulis di laporan):
  - Ini model KINEMATIK titik-massa + heading, BUKAN dinamika penuh (tanpa
    massa/inersia/drag/motor). Cocok untuk memvisualkan "ke mana drone bergerak
    akibat perintah", bukan untuk memprediksi respons fisik presisi. Untuk itu
    pakai ArduPilot SITL (lihat ros2_sim/).
  - Perintah ternormalisasi [-1..1] diskalakan ke satuan fisik lewat konstanta
    GAIN di bawah (m/s dan rad/s). Nilai gain ini ilustratif -- di wahana asli,
    interpretasinya tergantung mode & tuning flight controller.

Model:
  Perintah (dari CSV, ternormalisasi):
    pitch_output  -> kecepatan MAJU  badan (v_fwd = V_FWD * pitch)
    roll_output   -> kecepatan SAMPING badan (v_lat = V_LAT * roll, + = kanan)
    throttle_output-> kecepatan NAIK  (v_up  = V_UP  * throttle, delta dr hover)
    yaw_output    -> laju YAW (psi_dot = YAW_RATE * yaw)
  Integrasi world-frame (psi = heading):
    x += (v_fwd*cos(psi) - v_lat*sin(psi)) * dt
    y += (v_fwd*sin(psi) + v_lat*cos(psi)) * dt
    z += v_up * dt
    psi += psi_dot * dt
  Frame kosong (SEARCH/LOST, perintah kosong) -> drone HOVER (perintah 0).

Pakai:
  python3 scripts/sim_kinematic.py [path_csv] [--out DIR]
  default csv = outputs/telemetry_log.csv, out = folder csv.
"""
import argparse
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # tanpa display (headless Pi / server)
import matplotlib.pyplot as plt

# ---- GAIN skala perintah -> satuan fisik (ilustratif; ubah sesuai wahana) ----
V_FWD    = 5.0    # m/s pada pitch = 1.0 (maju penuh)
V_LAT    = 3.0    # m/s pada roll  = 1.0 (geser kanan penuh)
V_UP     = 2.0    # m/s pada throttle = +1.0 (naik penuh)
YAW_RATE = np.deg2rad(60.0)   # rad/s pada yaw = 1.0 (60 deg/s)


def _num(series):
    """CSV punya sel kosong (baris SEARCH/LOST) -> jadikan NaN lalu 0."""
    return pd.to_numeric(series, errors="coerce").fillna(0.0).to_numpy()


def simulate(csv_path):
    df = pd.read_csv(csv_path)
    if "t" not in df.columns:
        raise ValueError("CSV tidak punya kolom 't' -- bukan telemetry_log seeker?")

    t = _num(df["t"])
    yaw   = _num(df.get("yaw_output", 0))
    pitch = _num(df.get("pitch_output", 0))
    roll  = _num(df.get("roll_output", 0))
    thr   = _num(df.get("throttle_output", 0))

    n = len(t)
    x = np.zeros(n); y = np.zeros(n); z = np.zeros(n); psi = np.zeros(n)

    for i in range(1, n):
        dt = t[i] - t[i-1]
        if dt <= 0 or dt > 2.0:   # jaga-jaga lompatan waktu / gap
            dt = 0.0
        v_fwd = V_FWD * pitch[i]
        v_lat = V_LAT * roll[i]
        v_up  = V_UP  * thr[i]
        p     = psi[i-1]
        x[i]   = x[i-1] + (v_fwd*np.cos(p) - v_lat*np.sin(p)) * dt
        y[i]   = y[i-1] + (v_fwd*np.sin(p) + v_lat*np.cos(p)) * dt
        z[i]   = z[i-1] + v_up * dt
        psi[i] = p + (YAW_RATE * yaw[i]) * dt

    return df, t, x, y, z, np.rad2deg(psi)


def _rms(a):
    a = a[np.isfinite(a)]
    return float(np.sqrt(np.mean(a**2))) if len(a) else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", default="outputs/telemetry_log.csv")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if not os.path.exists(args.csv):
        print(f"[ERROR] CSV tidak ditemukan: {args.csv}")
        sys.exit(1)
    out_dir = args.out or os.path.dirname(os.path.abspath(args.csv))
    os.makedirs(out_dir, exist_ok=True)

    df, t, x, y, z, psi_deg = simulate(args.csv)

    # ---------- Grafik 1: perintah 4-axis vs waktu ----------
    fig, ax = plt.subplots(figsize=(10, 4))
    for col, lbl in [("yaw_output", "yaw"), ("pitch_output", "pitch"),
                     ("roll_output", "roll"), ("throttle_output", "throttle")]:
        if col in df:
            ax.plot(t, _num(df[col]), label=lbl, linewidth=1.2)
    ax.set_title("Perintah kontrol 4-axis (ternormalisasi) vs waktu")
    ax.set_xlabel("t (detik)"); ax.set_ylabel("command [-1..1]")
    ax.grid(alpha=0.3); ax.legend(loc="upper right")
    f1 = os.path.join(out_dir, "sim_commands.png")
    fig.tight_layout(); fig.savefig(f1, dpi=120); plt.close(fig)

    # ---------- Grafik 2: error per channel vs waktu ----------
    fig, ax = plt.subplots(figsize=(10, 4))
    for col, lbl in [("yaw_error", "yaw err (px)"),
                     ("throttle_error", "throttle err (px, vert)"),
                     ("pitch_error", "pitch err (standoff)")]:
        if col in df:
            ax.plot(t, _num(df[col]), label=lbl, linewidth=1.2)
    ax.axhline(0, color="k", linewidth=0.6)
    ax.set_title("Error per channel vs waktu")
    ax.set_xlabel("t (detik)"); ax.set_ylabel("error")
    ax.grid(alpha=0.3); ax.legend(loc="upper right")
    f2 = os.path.join(out_dir, "sim_errors.png")
    fig.tight_layout(); fig.savefig(f2, dpi=120); plt.close(fig)

    # ---------- Grafik 3: lintasan drone (top-down XY + altitude) ----------
    fig, (axxy, axz) = plt.subplots(1, 2, figsize=(12, 5))
    sc = axxy.scatter(x, y, c=t, cmap="viridis", s=8)
    axxy.plot(x, y, color="gray", linewidth=0.6, alpha=0.6)
    axxy.scatter([x[0]], [y[0]], c="lime", s=60, marker="o", label="start", zorder=5)
    axxy.scatter([x[-1]], [y[-1]], c="red", s=60, marker="X", label="end", zorder=5)
    axxy.set_title("Lintasan drone (top-down, X=Timur Y=Utara)")
    axxy.set_xlabel("X (m)"); axxy.set_ylabel("Y (m)")
    axxy.axis("equal"); axxy.grid(alpha=0.3); axxy.legend()
    fig.colorbar(sc, ax=axxy, label="t (detik)")

    axz.plot(t, z, color="tab:blue")
    axz.set_title("Altitude (integrasi throttle) vs waktu")
    axz.set_xlabel("t (detik)"); axz.set_ylabel("Z (m, relatif start)")
    axz.grid(alpha=0.3)
    f3 = os.path.join(out_dir, "sim_trajectory.png")
    fig.tight_layout(); fig.savefig(f3, dpi=120); plt.close(fig)

    # ---------- Ringkasan metrik ----------
    dur = float(t[-1] - t[0]) if len(t) > 1 else 0.0
    print("=== RINGKASAN SIMULASI KINEMATIK ===")
    print(f"Sampel           : {len(t)} baris, durasi {dur:.1f} s")
    if "state" in df:
        vc = df["state"].value_counts().to_dict()
        print(f"Distribusi state : {vc}")
    print(f"RMS yaw error    : {_rms(_num(df.get('yaw_error', 0))):.2f} px")
    print(f"RMS throttle err : {_rms(_num(df.get('throttle_error', 0))):.2f} px (vertikal)")
    print(f"RMS pitch err    : {_rms(_num(df.get('pitch_error', 0))):.3f} (standoff)")
    print(f"Perpindahan XY   : {np.hypot(x[-1]-x[0], y[-1]-y[0]):.1f} m "
          f"(panjang lintasan {np.sum(np.hypot(np.diff(x), np.diff(y))):.1f} m)")
    print(f"Perubahan altitude: {z[-1]-z[0]:+.1f} m")
    print(f"Perubahan heading : {psi_deg[-1]-psi_deg[0]:+.1f} deg")
    print("Grafik tersimpan :")
    for f in (f1, f2, f3):
        print("  -", f)


if __name__ == "__main__":
    main()
