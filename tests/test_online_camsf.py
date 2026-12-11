"""Checks for the causal online CAMSF. Run: python -m pytest tests -q"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.camera_quality import DEFAULT_DRIVES
from src.pi_replay import replay_drive

RESULTS = Path(__file__).resolve().parents[1] / "results"
DRIVE = "2011_09_26_drive_0001_sync"
TRAIN = [d for d in DEFAULT_DRIVES if d != DRIVE]


def test_outputs_do_not_depend_on_future_frames(tmp_path):
    """Corrupting frames >= k must not change any output before frame k."""

    for name in ("degraded_oxts", "gps_degradation_schedule", "camera_quality_metrics",
                 "adaptive_sensor_weights", "fusion_trajectory"):
        for d in DEFAULT_DRIVES:
            src = RESULTS / f"{name}_{d}.csv"
            (tmp_path / src.name).write_bytes(src.read_bytes())

    k = 50
    oxts = pd.read_csv(tmp_path / f"degraded_oxts_{DRIVE}.csv")
    oxts.loc[k:, ["lat", "lon", "vf", "wu", "numsats", "pos_accuracy"]] *= 1.5
    oxts.to_csv(tmp_path / f"degraded_oxts_{DRIVE}.csv", index=False)
    cam = pd.read_csv(tmp_path / f"camera_quality_metrics_{DRIVE}.csv")
    cam.loc[k:, "Blur"] = 0.0
    cam.to_csv(tmp_path / f"camera_quality_metrics_{DRIVE}.csv", index=False)

    original, _ = replay_drive(DRIVE, RESULTS, TRAIN, 0, None)
    corrupted, _ = replay_drive(DRIVE, tmp_path, TRAIN, 0, None)
    cols = ["X Online", "Y Online", "Camera Weight", "GPS Weight", "IMU Weight"]
    np.testing.assert_allclose(original.loc[: k - 1, cols], corrupted.loc[: k - 1, cols])
    assert not np.allclose(original.loc[k:, cols], corrupted.loc[k:, cols])


def test_weights_are_valid_and_online_beats_fixed_noise_baseline():
    traj, lat = replay_drive(DRIVE, RESULTS, TRAIN, 0, None)
    w = traj[["Camera Weight", "GPS Weight", "IMU Weight"]]
    assert ((w >= 0) & (w <= 1)).all().all()
    np.testing.assert_allclose(w.sum(axis=1), 1.0)

    offline = pd.read_csv(RESULTS / f"fusion_trajectory_{DRIVE}.csv")
    rmse = lambda s: np.sqrt(np.mean(np.square(s)))  # noqa: E731
    assert rmse(traj["Online Position Error (m)"]) < rmse(offline["Baseline Position Error (m)"])
    assert (lat["Total (ms)"] < 100).all()  # 10 Hz budget on any desktop-class CPU


def test_injected_faults_lower_the_faulty_sensor_weight():
    from src.pi_replay import parse_faults

    faults = parse_faults(["camera:20-60", "imu:70-100", "gps:30-40"])
    clean, _ = replay_drive(DRIVE, RESULTS, TRAIN, 0, None)
    faulty, _ = replay_drive(DRIVE, RESULTS, TRAIN, 0, None, faults)
    assert faulty.loc[25:60, "Camera Weight"].mean() < 0.5 * clean.loc[25:60, "Camera Weight"].mean()
    assert faulty.loc[75:100, "IMU Weight"].mean() < 0.5 * clean.loc[75:100, "IMU Weight"].mean()
    assert faulty["CAMERA Fault"].sum() == 41


def test_dashboard_serves_state_and_toggles_faults():
    import json
    import threading
    import time
    import urllib.request
    from http.server import ThreadingHTTPServer

    from src.pi_dashboard import DashboardState, make_handler, replay_forever
    from src.pi_replay import load_error_model

    state = DashboardState()
    threading.Thread(target=replay_forever, args=(state, [DRIVE], RESULTS, None, 100, load_error_model(RESULTS.parent / "models" / "best_localization_model.joblib")), daemon=True).start()  # 100 Hz: no restart within the wait
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        time.sleep(0.5)
        assert b"CAMSF" in urllib.request.urlopen(base + "/").read()
        snap = json.load(urllib.request.urlopen(base + "/state?run=0&since=0"))
        assert snap["drive"] == DRIVE and snap["rows"]
        assert all(r["p"] is not None for r in snap["rows"])  # predictions survive JSON
        req = urllib.request.Request(base + "/fault/gps", method="POST")
        assert json.load(urllib.request.urlopen(req))["gps"] is True
        assert state.is_faulty("gps", 0)
    finally:
        server.shutdown()
