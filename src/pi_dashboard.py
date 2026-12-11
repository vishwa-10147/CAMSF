"""
Live CAMSF dashboard for the Raspberry Pi 5 (Phase 4).

Replays the KITTI drives at 10 Hz through the causal CAMSF in a background
thread and serves a single web page (no external libraries) that shows the
trajectory, adaptive weights and error live, with buttons to inject faults.

    python -m src.pi_dashboard                 # then open http://raspberrypi.local:8765
    python -m src.pi_dashboard --predict       # also show the ML-predicted error
    python -m src.pi_dashboard --dataset-root datasets/KITTI --drives 2011_09_26_drive_0001_sync

No authentication: run it only on a network you trust (home Wi-Fi / phone hotspot).
"""

from __future__ import annotations

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Iterable
from urllib.parse import parse_qs, urlparse

from .camera_quality import DEFAULT_DRIVES
from .pi_replay import FAULT_SENSORS, PROJECT_ROOT, cpu_temperature_c, load_error_model, replay_frames

# Short keys keep the JSON small for phones on a hotspot.
FIELDS = {
    "f": "Frame", "x": "X Online", "y": "Y Online", "gx": "X GT (m)", "gy": "Y GT (m)",
    "fx": "X Fix (m)", "fy": "Y Fix (m)", "ok": "GPS Available",
    "wc": "Camera Weight", "wg": "GPS Weight", "wi": "IMU Weight",
    "e": "Online Position Error (m)", "p": "Predicted Error (m)",
}


def _clean(value):
    if isinstance(value, float):
        return None if value != value else round(value, 3)  # NaN is not valid JSON
    return value


class DashboardState:
    """Shared between the replay thread and the HTTP handlers."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.drive = ""
        self.run = 0  # bumps when a new drive starts so the page clears its plots
        self.rows: list[dict] = []
        self.latency_ms = 0.0
        self.faults = {sensor: False for sensor in FAULT_SENSORS}

    def is_faulty(self, sensor: str, _frame: int) -> bool:
        with self.lock:
            return self.faults[sensor]

    def toggle(self, sensor: str) -> None:
        with self.lock:
            self.faults[sensor] = not self.faults[sensor]

    def snapshot(self, run: int, since: int) -> dict:
        with self.lock:
            start = since if run == self.run else 0
            return {
                "drive": self.drive, "run": self.run, "faults": dict(self.faults),
                "latency_ms": round(self.latency_ms, 2), "temp_c": cpu_temperature_c(),
                "rows": self.rows[start:], "next": len(self.rows),
            }


def replay_forever(state: DashboardState, drives: list[str], results_dir: Path,
                   dataset_root: Path | None, rate_hz: float, error_model: dict | None = None) -> None:
    while True:
        for drive in drives:
            train = [d for d in DEFAULT_DRIVES if d != drive]
            with state.lock:
                state.drive, state.rows = drive, []
                state.run += 1
            for traj, lat in replay_frames(drive, results_dir, train, rate_hz, dataset_root,
                                           state.is_faulty, error_model=error_model):
                row = {k: _clean(traj[c]) for k, c in FIELDS.items()}
                with state.lock:
                    state.rows.append(row)
                    state.latency_ms = lat["Total (ms)"]


def make_handler(state: DashboardState) -> type[BaseHTTPRequestHandler]:
    page = (Path(__file__).with_name("pi_dashboard.html")).read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, kind: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            url = urlparse(self.path)
            if url.path == "/":
                return self._send(200, page, "text/html; charset=utf-8")
            if url.path == "/state":
                q = parse_qs(url.query)
                try:
                    run, since = int(q.get("run", ["0"])[0]), max(int(q.get("since", ["0"])[0]), 0)
                except ValueError:
                    return self._send(400, b"bad query", "text/plain")
                body = json.dumps(state.snapshot(run, since)).encode()
                return self._send(200, body, "application/json")
            self._send(404, b"not found", "text/plain")

        def do_POST(self) -> None:  # noqa: N802
            sensor = urlparse(self.path).path.removeprefix("/fault/")
            if sensor not in FAULT_SENSORS:
                return self._send(404, b"unknown sensor", "text/plain")
            state.toggle(sensor)
            self._send(200, json.dumps(state.faults).encode(), "application/json")

        def log_message(self, *_args) -> None:  # keep the SSH console quiet
            pass

    return Handler


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--drives", nargs="+", default=list(DEFAULT_DRIVES))
    parser.add_argument("--rate", type=float, default=10.0)
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--predict", action="store_true", help="Show the model's predicted error live.")
    parser.add_argument("--model", type=Path, default=PROJECT_ROOT / "models" / "best_localization_model.joblib")
    parser.add_argument("--port", type=int, default=8765)  # 8000/8080 are often taken (e.g. Docker)
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    state = DashboardState()
    threading.Thread(
        target=replay_forever,
        args=(state, args.drives, args.results_dir, args.dataset_root, args.rate,
              load_error_model(args.model) if args.predict else None),
        daemon=True,
    ).start()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"CAMSF dashboard on http://raspberrypi.local:{args.port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
