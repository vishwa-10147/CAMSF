"""
Real-time replay and latency benchmark of the causal CAMSF (Raspberry Pi 5).

Feeds each KITTI drive one frame per tick through ``OnlineCAMSF`` and records
per-stage latency, deadline misses and the online RMSE next to the offline
results. Normalisation bounds are fitted leave-one-drive-out.

    python -m src.pi_replay --rate 10                    # real time, 10 Hz
    python -m src.pi_replay --rate 0                     # benchmark, as fast as possible
    python -m src.pi_replay --rate 0 --dataset-root datasets/KITTI   # live image metrics
    python -m src.pi_replay --drives 2011_09_26_drive_0009_sync --inject gps:100-160 camera:220-280 imu:330-380
"""

from __future__ import annotations

import argparse
import platform
import time
import warnings
from pathlib import Path
from typing import Callable, Iterable, Iterator

import cv2
import numpy as np
import pandas as pd

from .camera_quality import DEFAULT_DRIVES
from .online_camsf import OnlineCAMSF, fit_bounds
from .quality_metrics import CameraQualityMetrics

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FAULT_SENSORS = ("gps", "camera", "imu")
IMU_NOISE_COLUMNS = ("ax", "ay", "az", "wx", "wy", "wz")


def parse_faults(specs: Iterable[str]) -> dict[str, list[tuple[int, int]]]:
    """Parse ``sensor:start-end`` (inclusive frames), e.g. ``gps:100-160``."""

    faults: dict[str, list[tuple[int, int]]] = {name: [] for name in FAULT_SENSORS}
    for spec in specs:
        try:
            sensor, span = spec.split(":")
            start, end = (int(v) for v in span.split("-"))
        except ValueError:
            raise ValueError(f"Bad --inject value {spec!r}; expected sensor:start-end") from None
        if sensor not in faults or start > end or start < 0:
            raise ValueError(f"Bad --inject value {spec!r}; sensor must be one of {FAULT_SENSORS}")
        faults[sensor].append((start, end))
    return faults


def _active(faults: dict[str, list[tuple[int, int]]], sensor: str, frame: int) -> bool:
    return any(start <= frame <= end for start, end in faults.get(sensor, ()))


def degrade_image(gray: np.ndarray) -> np.ndarray:
    """Simulated camera fault: heavy defocus plus low light."""

    return cv2.convertScaleAbs(cv2.GaussianBlur(gray, (31, 31), 0), alpha=0.25)


def degrade_camera_metrics(metrics: dict) -> dict:
    """CSV-only replay: apply the effect degrade_image has on each metric."""

    m = dict(metrics)
    m["Brightness"] *= 0.25
    m["Contrast"] *= 0.10
    m["Blur"] *= 0.001
    m["Edge Density"] = 0.0
    m["Entropy"] *= 0.6
    m["Noise"] *= 0.05
    return m


def load_error_model(path: Path) -> dict:
    """Load the saved reliability model for single-frame inference."""

    import joblib

    import sklearn

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # sklearn patch-version mismatch warning
        try:
            bundle = joblib.load(path)
        except (TypeError, ValueError, AttributeError) as exc:
            raise SystemExit(
                f"Could not load {path} with scikit-learn {sklearn.__version__}: the model was saved "
                "with a different version (1.9.0 for the committed model).\n"
                "Fix: pip install 'scikit-learn==1.9.0', or retrain here with\n"
                "  python -m src.ml_drive_holdout --model-output models/pi_model.joblib\n"
                "and pass --model models/pi_model.joblib"
            ) from exc
    bundle["model"].n_jobs = 1  # thread start-up costs more than one row of work
    return bundle


def predict_error(bundle: dict, features: dict) -> float:
    x = np.array([[features[name] for name in bundle["feature_names"]]], dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # model was fitted with column names; a bare array is fine
        return float(bundle["model"].predict(x)[0])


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
    faults: dict[str, list[tuple[int, int]]] | None = None,
    seed: int = 0,
    error_model: dict | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    faults = faults or {}
    rows = list(replay_frames(drive, results_dir, train_drives, rate_hz, dataset_root,
                              lambda sensor, frame: _active(faults, sensor, frame), seed,
                              error_model))
    return pd.DataFrame([r[0] for r in rows]), pd.DataFrame([r[1] for r in rows])


def replay_frames(
    drive: str,
    results_dir: Path,
    train_drives: list[str],
    rate_hz: float,
    dataset_root: Path | None,
    is_faulty: Callable[[str, int], bool] = lambda sensor, frame: False,
    seed: int = 0,
    error_model: dict | None = None,
) -> Iterator[tuple[dict, dict]]:
    """Yield (trajectory row, latency row) per frame, paced at ``rate_hz``."""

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
    rng = np.random.default_rng(seed)

    camsf = OnlineCAMSF(fit_bounds(results_dir, train_drives))
    oxts_rows = oxts_df.to_dict("records")
    period = 1.0 / rate_hz if rate_hz > 0 else 0.0
    next_tick = time.perf_counter()

    for frame, oxts in enumerate(oxts_rows):
        row = schedule.iloc[frame]
        gps_available = bool(row["GPS Available"])
        active = {s: is_faulty(s, frame) for s in FAULT_SENSORS}  # read once: may be toggled live
        cam_fault = active["camera"]
        if active["gps"]:  # same convention as the seeded outages
            oxts = {**oxts, "numsats": 0.0, "pos_accuracy": 999.0}
            gps_available = False
        if active["imu"]:
            oxts = dict(oxts)
            for column in IMU_NOISE_COLUMNS:
                oxts[column] += rng.normal(0.0, 2.0)
            oxts["wu"] += rng.normal(0.0, 0.05)  # corrupts the EKF yaw-rate input too

        t0 = time.perf_counter()
        if image_dir is not None:
            gray = cv2.imread(str(image_dir / f"{frame:010d}.png"), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                raise FileNotFoundError(f"Could not read frame {frame} of {drive}")
            metrics = metric_calculator.compute(degrade_image(gray) if cam_fault else gray)
        else:
            metrics = cam_csv.iloc[frame].to_dict()
            if cam_fault:
                metrics = degrade_camera_metrics(metrics)
        t1 = time.perf_counter()
        cam_conf = camsf.camera_confidence(metrics)
        gps_conf, imu_conf = camsf.gps_imu_confidence(oxts)
        t2 = time.perf_counter()
        weights = camsf.weights({"Camera": cam_conf, "GPS": gps_conf, "IMU": imu_conf})
        t3 = time.perf_counter()
        state = camsf.ekf_step(
            oxts,
            (float(row["X Fix (m)"]), float(row["Y Fix (m)"])),
            gps_available,
            weights,
        )
        t4 = time.perf_counter()
        predicted = predict_error(error_model, camsf.features) if error_model else float("nan")
        t5 = time.perf_counter()

        error = float(np.hypot(state[0] - row["X GT (m)"], state[1] - row["Y GT (m)"]))
        traj_row = {
            "Frame": frame, "X Online": state[0], "Y Online": state[1],
            "X GT (m)": float(row["X GT (m)"]), "Y GT (m)": float(row["Y GT (m)"]),
            "X Fix (m)": float(row["X Fix (m)"]), "Y Fix (m)": float(row["Y Fix (m)"]),
            "GPS Available": gps_available,
            "Camera Confidence": cam_conf, "GPS Confidence": gps_conf, "IMU Confidence": imu_conf,
            "Camera Weight": weights["Camera"], "GPS Weight": weights["GPS"], "IMU Weight": weights["IMU"],
            "GPS State": row["GPS State"], "Online Position Error (m)": error,
            "Predicted Error (m)": predicted,
            **{f"{s.upper()} Fault": active[s] for s in FAULT_SENSORS},
        }
        total_ms = (t5 - t0) * 1000.0
        lat_row = {
            "Frame": frame,
            "Camera Metrics (ms)": (t1 - t0) * 1000.0,
            "Quality+Confidence (ms)": (t2 - t1) * 1000.0,
            "Weights (ms)": (t3 - t2) * 1000.0,
            "EKF (ms)": (t4 - t3) * 1000.0,
            "ML Predict (ms)": (t5 - t4) * 1000.0,
            "Total (ms)": total_ms,
            "Deadline Miss": bool(period and total_ms > period * 1000.0),
        }
        yield traj_row, lat_row

        if period:
            next_tick += period
            sleep = next_tick - time.perf_counter()
            if sleep > 0:
                time.sleep(sleep)
            else:  # fell behind: resync instead of bursting to catch up
                next_tick = time.perf_counter()


def plot_fault_response(traj: pd.DataFrame, faults: dict, drive: str, path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"camera": "tab:orange", "gps": "tab:blue", "imu": "tab:green"}
    fig, (ax_w, ax_e) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for name in ("Camera", "GPS", "IMU"):
        ax_w.plot(traj["Frame"], traj[f"{name} Weight"], label=f"{name} weight", color=colors[name.lower()])
    ax_e.plot(traj["Frame"], traj["Online Position Error (m)"], color="black", label="Online position error")
    for sensor, spans in faults.items():
        for i, (start, end) in enumerate(spans):
            for ax in (ax_w, ax_e):
                ax.axvspan(start, end, color=colors[sensor], alpha=0.15,
                           label=f"{sensor.upper()} fault" if ax is ax_w and i == 0 else None)
    ax_w.set_ylabel("Adaptive weight")
    ax_w.legend(loc="upper right", fontsize=8, ncol=2)
    ax_e.set_ylabel("Error (m)")
    ax_e.set_xlabel("Frame (10 Hz)")
    ax_w.set_title(f"Injected sensor faults - {drive}")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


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
        "Mean ML Predict (ms)": float(lat["ML Predict (ms)"].mean()),
        "Predicted vs Actual Error Corr": float(traj["Predicted Error (m)"].corr(traj["Online Position Error (m)"])),
        "Prediction MAE (m)": float((traj["Predicted Error (m)"] - traj["Online Position Error (m)"]).abs().mean()),
    }


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--drives", nargs="+", default=list(DEFAULT_DRIVES))
    parser.add_argument("--rate", type=float, default=10.0, help="Replay rate in Hz; 0 = as fast as possible.")
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--dataset-root", type=Path, default=None,
                        help="KITTI root; if given, camera metrics are computed live from the images.")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--inject", nargs="+", default=[], metavar="SENSOR:START-END",
                        help="Inject faults, e.g. gps:100-160 camera:220-280 imu:330-380")
    parser.add_argument("--predict", action="store_true",
                        help="Also predict the localization error per frame with the saved model.")
    parser.add_argument("--model", type=Path, default=PROJECT_ROOT / "models" / "best_localization_model.joblib")
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    faults = parse_faults(args.inject)
    error_model = load_error_model(args.model) if args.predict else None
    output_dir = args.output_dir or args.results_dir / "realtime"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Platform: {platform.machine()} | {platform.platform()} | CPU temp: {cpu_temperature_c()} C")

    rows = []
    for drive in args.drives:
        train = [d for d in DEFAULT_DRIVES if d != drive]  # leave-one-drive-out bounds
        traj, lat = replay_drive(drive, args.results_dir, train, args.rate, args.dataset_root, faults,
                                 error_model=error_model)
        traj.to_csv(output_dir / f"online_trajectory_{drive}.csv", index=False)
        lat.to_csv(output_dir / f"online_latency_{drive}.csv", index=False)
        if args.inject:
            fig = plot_fault_response(traj, faults, drive, output_dir / f"fault_response_{drive}.png")
            print(f"Fault response figure -> {fig}")
        row = summarise(drive, traj, lat, args.results_dir)
        rows.append(row)
        print(f"{drive}: online RMSE {row['Online RMSE (m)']:.2f} m "
              f"(offline {row['Offline Adaptive RMSE (m)']:.2f}, baseline {row['Fixed-noise Baseline RMSE (m)']:.2f}) | "
              f"latency mean {row['Mean Latency (ms)']:.2f} ms, p95 {row['P95 Latency (ms)']:.2f} ms, "
              f"misses {row['Deadline Misses']}"
              + (f" | ML {row['Mean ML Predict (ms)']:.1f} ms, corr {row['Predicted vs Actual Error Corr']:.2f}"
                 if error_model else ""))

    summary = pd.DataFrame(rows)
    summary["Platform"] = platform.machine()
    summary["CPU Temp End (C)"] = cpu_temperature_c()
    summary.to_csv(output_dir / "online_summary.csv", index=False)
    print(f"Summary -> {output_dir / 'online_summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
