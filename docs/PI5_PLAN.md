# CAMSF on Raspberry Pi 5 — Plan

Goal: show that CAMSF runs **causally and in real time on a low-cost embedded board**,
using only a Raspberry Pi 5 (no extra sensors). This becomes a new
"Embedded Deployment" chapter of the project report.

## Why the offline pipeline cannot run live as-is

The offline stages normalise each metric with statistics of the **whole drive**
(future frames included):

| Stage | Offline (non-causal) | Online replacement |
|---|---|---|
| Camera confidence (`confidence_metrics.normalize`) | per-drive min/max | fixed bounds (1st/99th percentile) fitted on training drives, clipped to [0, 1] |
| GPS position stability (`gps_quality`) | per-drive mean step distance | running (expanding) mean |
| Satellite quality | per-drive max `numsats` | running max |
| Position accuracy score | per-drive min/max | fixed training bounds |
| Velocity accuracy score | per-drive median/MAD | fixed training median/MAD |
| First-order changes (`np.diff` + back-fill of frame 0) | frame 0 copies frame 1's change | frame 0 change = 0 |
| Weight stability (`adaptive_weights`) | pandas rolling std, then per-drive min/max | 5-frame deque std, fixed training max |

Bounds are fitted **leave-one-drive-out**: when drive *k* is replayed, its own
statistics are never used. The EKF (`AdaptiveEKF.step`) is already causal and
is reused unchanged.

## Phases

### Phase 1 — Benchmark on the Pi (done in code: `pi_replay.py --rate 0`)
Run every drive as fast as possible and record per-stage latency
(camera metrics, quality+confidence, weights, EKF), mean/p95/max ms per frame,
CPU temperature. Compare laptop vs Pi 5.
**Deliverable:** latency table + "frames per second" for each platform.

### Phase 2 — Real-time causal replay (done in code: `online_camsf.py`, `pi_replay.py`)
Feed KITTI one frame every 100 ms (10 Hz, the OXTS rate). Report deadline misses
and the **online RMSE** next to the offline adaptive / fixed-noise baseline RMSE.
**Deliverable:** table "offline vs online RMSE per drive" + real-time factor.

### Phase 3 — Fault injection (done in code: `pi_replay.py --inject`)
Inject faults over frame ranges and plot how the weights react:

```bash
python -m src.pi_replay --drives 2011_09_26_drive_0009_sync --rate 10 \
    --inject gps:100-160 camera:220-280 imu:330-380
```

- `gps`: outage (no fix, `numsats=0`, `pos_accuracy=999`, EKF dead-reckons).
- `camera`: heavy defocus + low light (applied to the image when
  `--dataset-root` is given, otherwise to the stored metrics).
- `imu`: Gaussian noise on accelerations/angular rates and on the EKF yaw-rate input.

Writes `results/realtime/fault_response_<drive>.png`.
Live keyboard/button injection moves to the Phase 4 dashboard.
**Finding:** during a GPS outage the GPS confidence does not fall to zero,
because a frozen position looks "perfectly stable" to the stability metrics.
Worth discussing in the report (and a candidate fix: force GPS confidence to 0
when there is no fix).

### Phase 4 — Live dashboard (done in code: `pi_dashboard.py`)
A web page served by the Pi (Python standard library only, no internet needed):
live trajectory (ground truth, GPS fixes, CAMSF estimate), the three adaptive
weights, the position error, CPU temperature and ms/frame, plus buttons that
inject a GPS outage, camera blur or IMU noise while it runs. Loops over the drives.

```bash
python -m src.pi_dashboard          # open http://raspberrypi.local:8765 on phone/laptop
python -m src.pi_dashboard --dataset-root datasets/KITTI --drives 2011_09_26_drive_0001_sync
```

No login: use it only on your own Wi-Fi or phone hotspot.
**Deliverable:** demo for the viva.

### Phase 5 — Phone as the sensor head (done in code: `phone_live.py`)
The phone streams GPS + IMU to the Pi with **Sensor Logger** (HTTP push) and,
optionally, video with an IP-camera app (e.g. *IP Webcam* on Android). The Pi
maps them onto the KITTI OXTS fields, runs the causal CAMSF at 10 Hz and serves
the same dashboard (fault buttons work too).

1. Phone and Pi on the same Wi-Fi / hotspot. On the Pi: `hostname -I`.
2. Pi: `python -m src.phone_live` (add `--camera-url http://<phone-ip>:8080/video` for video).
3. Sensor Logger → Settings → Data Streaming → HTTP Push → URL
   `http://<pi-ip>:8765/data`, tap *Test Pushing* (expect 200). Enable
   Accelerometer, Gyroscope, Location; start a recording.
4. Lay the phone **flat, screen up** (gyro z = yaw rate). Open
   `http://raspberrypi.local:8765` on the laptop.

Field mapping and honest limits:
- `yaw = 90° − bearing` (OXTS: east, counter-clockwise), `vn/ve` from speed and bearing,
  `wu` = gyro z, `pos_accuracy` = horizontalAccuracy (999 when no fix in 2 s).
- No satellite count from phones → constant 8 while a fix is fresh, 0 otherwise.
- Phone `speedAccuracy` (~1 m/s) is not on KITTI's RTK scale (~0.03 m/s) → neutral value.
- During a GPS loss the last speed is held and the gyro steers (dead-reckoning).
- No camera → camera confidence fixed at 0.5.
- The EKF step is set to the loop period (1/rate), unlike KITTI replay (always 0.1 s).
- No ground truth: the grey line on the dashboard is the raw phone GPS, so evaluate
  qualitatively (cover the phone's camera, tap *Cut GPS*, walk around a building).
Simulated check (20 m circle, 5 m/s, 2 s GPS cut): estimate stays within 0.13 m.

### Phase 6 — On-device reliability prediction (done in code: `--predict`)
`OnlineCAMSF` now records all 37 model features each frame (same names as the
offline CSVs), and the saved Random Forest (`models/best_localization_model.joblib`)
predicts the expected position error live.

```bash
python -m src.pi_replay --rate 0 --predict     # latency + predicted-vs-actual per drive
python -m src.pi_dashboard --predict           # purple "predicted error" line on the page
```

On the development PC: about 15 ms per frame for the 300-tree forest
(`n_jobs` forced to 1; thread start-up costs more than one row of work),
predicted vs actual error correlation 0.61–0.68 on 8 drives, 0.23 on drive 0020.
**Caveat for the report:** the saved model was trained on all 9 drives, so these
correlations are in-sample. The honest figure is the leave-one-drive-out result
already in the README (R² 0.42). The online features are also computed causally,
so they differ slightly from the offline features the model was trained on.
A scikit-learn version mismatch between PC and Pi only raises a warning, but keep
them on the same version.

## Pi 5 setup

```bash
# Raspberry Pi OS 64-bit (Bookworm)
sudo apt install -y python3-venv
python3 -m venv ~/camsf-venv && source ~/camsf-venv/bin/activate
pip install numpy pandas opencv-python-headless scikit-learn joblib matplotlib pytest
git clone https://github.com/vishwa-10147/CAMSF.git && cd CAMSF
```

To get all 9 drives' images on the Pi (camera + OXTS only, no LiDAR):
`bash tools/download_kitti_drives.sh`. KITTI images are optional. Without them, the replay uses the camera metrics
already stored in `results/camera_quality_metrics_<drive>.csv`; with them
(`--dataset-root datasets/KITTI`) it computes the metrics live from each PNG,
which is the realistic load.

## Running

```bash
# Phase 2: real-time replay of one drive at 10 Hz
python -m src.pi_replay --drives 2011_09_26_drive_0001_sync --rate 10

# Phase 1: benchmark all drives, as fast as possible
python -m src.pi_replay --rate 0

# Same, computing camera metrics from the KITTI images
python -m src.pi_replay --rate 0 --dataset-root datasets/KITTI
```

Outputs go to `results/realtime/`:
`online_trajectory_<drive>.csv`, `online_latency_<drive>.csv`, `online_summary.csv`.

## First results (development PC, x86-64, metrics from CSV)

Leave-one-drive-out bounds, all 9 drives, 2,472 frames:

| Drive | Online (causal) RMSE | Offline adaptive RMSE | Fixed-noise baseline RMSE |
|:--:|:--:|:--:|:--:|
| 0001 | **2.44** | 2.48 | 2.95 |
| 0002 | 4.51 | **4.48** | 4.62 |
| 0005 | 2.54 | **2.53** | 2.61 |
| 0009 | **2.72** | **2.72** | 2.75 |
| 0011 | 2.30 | **2.28** | 2.36 |
| 0015 | 3.12 | **3.09** | 3.15 |
| 0018 | **1.77** | 1.85 | 1.87 |
| 0020 | **2.54** | 2.55 | 2.63 |
| 0022 | **3.26** | 3.28 | 3.27 |
| **Pooled** | **2.88** | 2.89 | 2.94 |

- The causal version loses nothing against the offline one and beats the
  fixed-noise baseline on all 9 drives.
- Online weights track the offline weights closely (drive 0009 correlation:
  GPS 0.97, IMU 0.95, camera 0.83).
- Fusion-only latency is about 0.25 ms per frame. Computing the camera metrics
  from a 1242×375 frame adds about 9 ms on the PC. Measure both on the Pi 5;
  the 10 Hz budget is 100 ms.
- `tests/test_online_camsf.py` proves causality: corrupting frames ≥ k leaves
  every output before k unchanged.

## Raspberry Pi 5 results (aarch64, Raspberry Pi OS, metrics from CSV)

All 9 drives, `--rate 0` (benchmark) and `--rate 10` (real time):

| Drive | Frames | Online RMSE (m) | Mean latency (ms) | P95 latency (ms) | Deadline misses |
|:--:|:--:|:--:|:--:|:--:|:--:|
| 0001 | 108 | 2.44 | 0.26 | 0.31 | 0 |
| 0002 | 77 | 4.51 | 0.28 | 0.30 | 0 |
| 0005 | 154 | 2.54 | 0.31 | 0.64 | 0 |
| 0009 | 447 | 2.72 | 0.28 | 0.30 | 0 |
| 0011 | 233 | 2.30 | 0.28 | 0.30 | 0 |
| 0015 | 297 | 3.12 | 0.28 | 0.31 | 0 |
| 0018 | 270 | 1.77 | 0.27 | 0.29 | 0 |
| 0020 | 86 | 2.54 | 0.67 | 1.30 | 0 |
| 0022 | 800 | 3.26 | 0.27 | 0.32 | 0 |
| **All** | **2472** | **2.88** | **≈0.29** | | **0** |

- RMSE on the Pi is identical to the PC on every drive (deterministic across x86 and ARM).
- Fusion uses about 0.3 % of the 100 ms frame budget (≈3,400 frames/s possible);
  the Pi is only ~1.2× slower than the development PC (≈0.25 ms).
- In real-time mode (`--rate 10`, drive 0001) the mean rises to 0.52 ms because the
  CPU down-clocks while idle between frames; still 0 deadline misses.
- CPU temperature stayed around 54 °C.
- **Full live load** (camera metrics computed from each 1242×375 KITTI PNG,
  `--dataset-root`, drive 0001, `--rate 10`): mean **25.6 ms**, p95 **30.3 ms**,
  0 deadline misses, RMSE unchanged (2.44 m). That is about a quarter of the 100 ms
  budget; image decoding and quality metrics dominate, fusion is ~1 % of it.
  A 30 Hz camera (33 ms budget) would be too tight at p95 without downscaling.

## Raspberry Pi 5 results with live camera processing (all 9 drives)

Camera metrics computed from every KITTI PNG on the Pi (`--dataset-root`, `--rate 0`):

| Drive | Frames | Online RMSE (m) | Mean latency (ms) | P95 latency (ms) | Deadline misses |
|:--:|:--:|:--:|:--:|:--:|:--:|
| 0001 | 108 | 2.44 | 27.11 | 32.27 | 0 |
| 0002 | 77 | 4.51 | 28.29 | 37.62 | 0 |
| 0005 | 154 | 2.54 | 26.62 | 30.00 | 0 |
| 0009 | 447 | 2.72 | 26.20 | 30.55 | 0 |
| 0011 | 233 | 2.30 | 27.77 | 35.48 | 0 |
| 0015 | 297 | 3.12 | 25.65 | 28.74 | 0 |
| 0018 | 270 | 1.77 | 25.92 | 28.47 | 0 |
| 0020 | 86 | 2.54 | 26.91 | 30.40 | 0 |
| 0022 | 800 | 3.26 | 25.80 | 28.32 | 0 |
| **All** | **2472** | **2.88** | **26.3** (frame-weighted) | ≤ 37.6 | **0** |

- Full pipeline (PNG decode + 7 image metrics + confidence + weights + CDA-EKF) uses
  about 26 % of the 100 ms budget; the worst drive's p95 is 37.6 ms.
- RMSE is the same as with the stored metrics: live image processing on the Pi
  reproduces the offline camera features.
- CPU temperature ≈ 57 °C after all drives (no throttling).

## What to put in the report

1. Table: per-stage latency (mean / p95 ms) on laptop vs Pi 5.
2. Table: offline adaptive RMSE vs online (causal) RMSE vs fixed-noise baseline.
3. Statement of the causal changes above (a methodological improvement:
   the offline framework used future frames for normalisation).
4. Phase 3 figure and Phase 4 screenshot, if completed.
