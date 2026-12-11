"""
CAMSF with a phone as the sensor head (Phase 5), running on the Raspberry Pi 5.

The phone streams GPS + IMU with the *Sensor Logger* app (HTTP push) and,
optionally, video with an IP-camera app. Every 100 ms the Pi turns the latest
readings into the same OXTS-style fields KITTI provides, runs the causal CAMSF
and shows it on the live dashboard page.

    python -m src.phone_live                                   # GPS + IMU only
    python -m src.phone_live --camera-url http://<phone-ip>:8080/video

In Sensor Logger: Settings -> Data Streaming -> HTTP Push, URL
``http://<pi-ip>:8765/data``; enable Accelerometer, Gyroscope and Location.
Lay the phone flat, screen up (gyroscope z is then the vehicle yaw rate).
There is no ground truth: the dashboard's grey line is the raw phone GPS.
No authentication: use it only on your own Wi-Fi or phone hotspot.
"""

from __future__ import annotations

import argparse
import json
import math
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Iterable
from urllib.parse import urlparse

import cv2

from .adaptive_ekf import AdaptiveEKFConfig
from .camera_quality import DEFAULT_DRIVES
from .gps_quality import EARTH_RADIUS_METERS
from .online_camsf import OnlineCAMSF, fit_bounds
from .pi_dashboard import DashboardState, _clean, make_handler
from .pi_replay import PROJECT_ROOT, degrade_image
from .quality_metrics import CameraQualityMetrics

GPS_TIMEOUT_S = 2.0
KITTI_IMAGE_WIDTH = 1242  # camera bounds were fitted on KITTI frames of this width


class PhoneSensors:
    """Latest phone readings, filled by Sensor Logger HTTP pushes."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.location: dict | None = None
        self.location_time = 0.0
        self.accel = (0.0, 0.0, 0.0)
        self.gyro: list[tuple[float, float, float]] = []  # samples since the last tick

    def ingest(self, message: dict) -> int:
        count = 0
        with self.lock:
            for item in message.get("payload", []):
                name, values = item.get("name"), item.get("values") or {}
                try:
                    if name == "location":
                        self.location = {k: float(values[k]) for k in ("latitude", "longitude", "speed", "bearing")}
                        self.location["altitude"] = float(values.get("altitude", 0.0))
                        self.location["horizontalAccuracy"] = float(values.get("horizontalAccuracy", 10.0))
                        self.location_time = time.monotonic()
                    elif name == "accelerometer":
                        self.accel = (float(values["x"]), float(values["y"]), float(values["z"]))
                    elif name == "gyroscope":
                        self.gyro.append((float(values["x"]), float(values["y"]), float(values["z"])))
                    else:
                        continue
                    count += 1
                except (KeyError, TypeError, ValueError):
                    continue  # skip malformed readings, keep the rest
        return count

    def take_frame(self) -> tuple[dict | None, bool, tuple, tuple]:
        """Location, whether it is fresh, accel, and the mean gyro since the last call."""

        with self.lock:
            fresh = self.location is not None and time.monotonic() - self.location_time < GPS_TIMEOUT_S
            gyro = tuple(sum(axis) / len(self.gyro) for axis in zip(*self.gyro)) if self.gyro else (0.0, 0.0, 0.0)
            self.gyro = []
            return self.location, fresh, self.accel, gyro


def to_oxts(location: dict, fresh: bool, accel: tuple, gyro: tuple, vel_acc_neutral: float) -> dict:
    """Map phone readings onto the KITTI OXTS fields OnlineCAMSF uses."""

    # Without a fix, keep the last GPS speed: the phone has no other speed source,
    # and the gyro still steers, so short outages are dead-reckoned.
    speed = max(location["speed"], 0.0)
    bearing = math.radians(location["bearing"]) if location["bearing"] >= 0 else 0.0
    return {
        "lat": location["latitude"], "lon": location["longitude"], "alt": location["altitude"],
        # OXTS yaw: 0 = east, counter-clockwise; phone bearing: 0 = north, clockwise.
        "yaw": math.pi / 2 - bearing,
        "vn": speed * math.cos(bearing), "ve": speed * math.sin(bearing), "vu": 0.0, "vf": speed,
        "ax": accel[0], "ay": accel[1], "az": accel[2],
        "wx": gyro[0], "wy": gyro[1], "wz": gyro[2], "wu": gyro[2],  # phone flat, screen up
        # Same no-fix convention as the KITTI outages.
        "pos_accuracy": location["horizontalAccuracy"] if fresh else 999.0,
        "numsats": 8.0 if fresh else 0.0,  # shortcut: phones do not report satellites; use a GNSS API if needed
        # shortcut: phone speedAccuracy (~1 m/s) is not on KITTI's RTK scale (~0.03 m/s); neutral value
        # until bounds are fitted on phone data.
        "vel_accuracy": vel_acc_neutral,
    }


def run_loop(state: DashboardState, sensors: PhoneSensors, camsf: OnlineCAMSF,
             camera_url: str | None, rate_hz: float) -> None:
    metric_calculator = CameraQualityMetrics()
    capture = cv2.VideoCapture(camera_url) if camera_url else None
    origin: tuple[float, float] | None = None
    period = 1.0 / rate_hz
    next_tick = time.perf_counter()
    frame = 0
    with state.lock:
        state.drive, state.run = "phone (live)", state.run + 1

    while True:
        location, fresh, accel, gyro = sensors.take_frame()
        if location is None:  # wait for the first GPS fix
            time.sleep(0.2)
            next_tick = time.perf_counter()
            continue
        t0 = time.perf_counter()
        if state.is_faulty("gps", frame):
            fresh = False
        oxts = to_oxts(location, fresh, accel, gyro, camsf.bounds.vel_acc_median)
        if state.is_faulty("imu", frame):
            oxts["wu"] += 0.05 * math.sin(frame)  # deterministic noise is enough for a demo
            for k in ("ax", "ay", "az"):
                oxts[k] += 2.0 * math.sin(frame * 1.7)

        metrics = None
        if capture is not None:
            ok, image = capture.read()
            if ok:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                scale = KITTI_IMAGE_WIDTH / gray.shape[1]
                gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                metrics = metric_calculator.compute(degrade_image(gray) if state.is_faulty("camera", frame) else gray)
        # No camera (or a dropped frame): mid-range confidence so it neither dominates nor vanishes.
        cam_conf = camsf.camera_confidence(metrics) if metrics else 0.5
        gps_conf, imu_conf = camsf.gps_imu_confidence(oxts)
        weights = camsf.weights({"Camera": cam_conf, "GPS": gps_conf, "IMU": imu_conf})

        lat0, lon0 = origin = origin or (oxts["lat"], oxts["lon"])
        fx = EARTH_RADIUS_METERS * math.radians(oxts["lon"] - lon0) * math.cos(math.radians(lat0))
        fy = EARTH_RADIUS_METERS * math.radians(oxts["lat"] - lat0)
        state_vec = camsf.ekf_step(oxts, (fx, fy), fresh, weights)
        total_ms = (time.perf_counter() - t0) * 1000.0

        row = {"f": frame, "x": state_vec[0], "y": state_vec[1], "gx": fx, "gy": fy, "fx": fx, "fy": fy,
               "ok": fresh, "wc": weights["Camera"], "wg": weights["GPS"], "wi": weights["IMU"],
               "e": None, "p": None}
        with state.lock:
            state.rows.append({k: _clean(v) for k, v in row.items()})
            state.latency_ms = total_ms
        frame += 1

        next_tick += period
        sleep = next_tick - time.perf_counter()
        if sleep > 0:
            time.sleep(sleep)
        else:
            next_tick = time.perf_counter()


def make_phone_handler(state: DashboardState, sensors: PhoneSensors):
    base = make_handler(state)

    class PhoneHandler(base):
        def do_POST(self) -> None:  # noqa: N802
            if urlparse(self.path).path != "/data":
                return super().do_POST()
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= 5_000_000:
                    raise ValueError("bad length")
                count = sensors.ingest(json.loads(self.rfile.read(length)))
            except (ValueError, json.JSONDecodeError):
                return self._send(400, b"expected Sensor Logger JSON", "text/plain")
            self._send(200, json.dumps({"readings": count}).encode(), "application/json")

    return PhoneHandler


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera-url", default=None, help="e.g. http://<phone-ip>:8080/video (IP Webcam)")
    parser.add_argument("--rate", type=float, default=10.0)
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    state, sensors = DashboardState(), PhoneSensors()
    # Live data: the EKF step must equal the loop period (KITTI replay uses its own 10 Hz).
    camsf = OnlineCAMSF(fit_bounds(args.results_dir, list(DEFAULT_DRIVES)), AdaptiveEKFConfig(dt=1.0 / args.rate))
    threading.Thread(target=run_loop, args=(state, sensors, camsf, args.camera_url, args.rate), daemon=True).start()
    server = ThreadingHTTPServer((args.host, args.port), make_phone_handler(state, sensors))
    print(f"Sensor Logger push URL: http://<pi-ip>:{args.port}/data")
    print(f"Dashboard:              http://raspberrypi.local:{args.port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
