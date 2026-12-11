"""
Real-time replay and latency benchmark of the causal CAMSF (Raspberry Pi 5).

Feeds each KITTI drive one frame per tick through ``OnlineCAMSF`` and records
per-stage latency, deadline misses and the online RMSE next to the offline
results. Normalisation bounds are fitted leave-one-drive-out.

    python -m src.pi_replay --rate 10                    # real time, 10 Hz
    python -m src.pi_replay --rate 0                     # benchmark, as fast as possible
    python -m src.pi_replay --rate 0 --dataset-root datasets/KITTI   # live image metrics
"""

from __future__ import annotations

import argparse
import platform
import time
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import pandas as pd

from .camera_quality import DEFAULT_DRIVES
from .online_camsf import OnlineCAMSF, fit_bounds
from .quality_metrics import CameraQualityMetrics

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def cpu_temperature_c() -> float | None:
    """Pi/Linux SoC temperature, or None elsewhere."""

    try:
        return int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000.0
    except (OSError, ValueError):
        return None


def replay_drive(
    drive: str,
    results_dir: Path,
    train_drives: list[str],
    rate_hz: float,
    dataset_root: Path | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    oxts_df = pd.read_csv(results_dir / f"degraded_oxts_{drive}.csv")
    schedule = pd.read_csv(results_dir / f"gps_degradation_schedule_{drive}.csv")
    cam_csv = pd.read_csv(results_dir / f"camera_quality_metrics_{drive}.csv")
    if not (len(oxts_df) == len(schedule) == len(cam_csv)):
        raise RuntimeError(f"Frame count mismatch in result CSVs for {drive}.")

    image_dir = None
    if dataset_root is not None:
        image_dir = dataset_root / drive[:10] / drive / "image_02" / "data"
        if not image_dir.is_dir():
            raise FileNotFoundError(f"KITTI images not found: {image_dir}")
    metric_calculator = CameraQualityMetrics()

    camsf = OnlineCAMSF(fit_bounds(results_dir, train_drives))
    oxts_rows = oxts_df.to_dict("records")
    period = 1.0 / rate_hz if rate_hz > 0 else 0.0
    next_tick = time.perf_counter()
    trajectory, latency = [], []

    for frame, oxts in enumerate(oxts_rows):
        t0 = time.perf_counter()
        if image_dir is not None:
            gray = cv2.imread(str(image_dir / f"{frame:010d}.png"), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                raise FileNotFoundError(f"Could not read frame {frame} of {drive}")
            metrics = metric_calculator.compute(gray)
        else:
            metrics = cam_csv.iloc[frame].to_dict()
        t1 = time.perf_counter()
        cam_conf = camsf.camera_confidence(metrics)
        gps_conf, imu_conf = camsf.gps_imu_confidence(oxts)
        t2 = time.perf_counter()
        weights = camsf.weights({"Camera": cam_conf, "GPS": gps_conf, "IMU": imu_conf})
        t3 = time.perf_counter()
        row = schedule.iloc[frame]
        state = camsf.ekf_step(
            oxts,
            (float(row["X Fix (m)"]), float(row["Y Fix (m)"])),
            bool(row["GPS Available"]),
            weights,
        )
        t4 = time.perf_counter()

        error = float(np.hypot(state[0] - row["X GT (m)"], state[1] - row["Y GT (m)"]))
        trajectory.append({
            "Frame": frame, "X Online": state[0], "Y Online": state[1],
            "Camera Confidence": cam_conf, "GPS Confidence": gps_conf, "IMU Confidence": imu_conf,
            "Camera Weight": weights["Camera"], "GPS Weight": weights["GPS"], "IMU Weight": weights["IMU"],
            "GPS State": row["GPS State"], "Online Position Error (m)": error,
        })
        total_ms = (t4 - t0) * 1000.0
        latency.append({
            "Frame": frame,
            "Camera Metrics (ms)": (t1 - t0) * 1000.0,
            "Quality+Confidence (ms)": (t2 - t1) * 1000.0,
            "Weights (ms)": (t3 - t2) * 1000.0,
            "EKF (ms)": (t4 - t3) * 1000.0,
            "Total (ms)": total_ms,
            "Deadline Miss": bool(period and total_ms > period * 1000.0),
        })

        if period:
            next_tick += period
            sleep = next_tick - time.perf_counter()
            if sleep > 0:
                time.sleep(sleep)
            else:  # fell behind: resync instead of bursting to catch up
                next_tick = time.perf_counter()

    return pd.DataFrame(trajectory), pd.DataFrame(latency)


def summarise(drive: str, traj: pd.DataFrame, lat: pd.DataFrame, results_dir: Path) -> dict:
    offline = pd.read_csv(results_dir / f"fusion_trajectory_{drive}.csv")
    rmse = lambda s: float(np.sqrt(np.mean(np.square(s))))  # noqa: E731
    total = lat["Total (ms)"]
    return {
        "Drive": drive,
        "Frames": len(traj),
        "Online RMSE (m)": rmse(traj["Online Position Error (m)"]),
        "Offline Adaptive RMSE (m)": rmse(offline["Adaptive Position Error (m)"]),
        "Fixed-noise Baseline RMSE (m)": rmse(offline["Baseline Position Error (m)"]),
        "Mean Latency (ms)": float(total.mean()),
        "P95 Latency (ms)": float(total.quantile(0.95)),
        "Max Latency (ms)": float(total.max()),
        "Mean Camera Metrics (ms)": float(lat["Camera Metrics (ms)"].mean()),
        "Deadline Misses": int(lat["Deadline Miss"].sum()),
    }


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--drives", nargs="+", default=list(DEFAULT_DRIVES))
    parser.add_argument("--rate", type=float, default=10.0, help="Replay rate in Hz; 0 = as fast as possible.")
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--dataset-root", type=Path, default=None,
                        help="KITTI root; if given, camera metrics are computed live from the images.")
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    output_dir = args.output_dir or args.results_dir / "realtime"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Platform: {platform.machine()} | {platform.platform()} | CPU temp: {cpu_temperature_c()} C")

    rows = []
    for drive in args.drives:
        train = [d for d in DEFAULT_DRIVES if d != drive]  # leave-one-drive-out bounds
        traj, lat = replay_drive(drive, args.results_dir, train, args.rate, args.dataset_root)
        traj.to_csv(output_dir / f"online_trajectory_{drive}.csv", index=False)
        lat.to_csv(output_dir / f"online_latency_{drive}.csv", index=False)
        row = summarise(drive, traj, lat, args.results_dir)
        rows.append(row)
        print(f"{drive}: online RMSE {row['Online RMSE (m)']:.2f} m "
              f"(offline {row['Offline Adaptive RMSE (m)']:.2f}, baseline {row['Fixed-noise Baseline RMSE (m)']:.2f}) | "
              f"latency mean {row['Mean Latency (ms)']:.2f} ms, p95 {row['P95 Latency (ms)']:.2f} ms, "
              f"misses {row['Deadline Misses']}")

    summary = pd.DataFrame(rows)
    summary["Platform"] = platform.machine()
    summary["CPU Temp End (C)"] = cpu_temperature_c()
    summary.to_csv(output_dir / "online_summary.csv", index=False)
    print(f"Summary -> {output_dir / 'online_summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
