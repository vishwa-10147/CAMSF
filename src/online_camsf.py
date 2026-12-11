"""
Causal, frame-by-frame CAMSF for real-time use (Raspberry Pi 5).

The offline stages normalise metrics with whole-drive statistics (future
frames included). ``OnlineCAMSF.step`` reproduces the same formulas using only
the current and past frames, plus fixed bounds fitted on *other* drives
(see ``fit_bounds``). The CDA-EKF is reused unchanged.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from .adaptive_ekf import AdaptiveEKF, AdaptiveEKFConfig
from .confidence_metrics import ConfidenceMetrics
from .gps_confidence import GPS_CONFIDENCE_WEIGHTS
from .gps_quality import EARTH_RADIUS_METERS
from .imu_confidence import IMU_CONFIDENCE_WEIGHTS

CAMERA_COLUMNS = ("Brightness", "Contrast", "Blur", "Entropy", "Edge Density", "Noise")
CONFIDENCES = ("Camera", "GPS", "IMU")
CAMERA_WEIGHTS = ConfidenceMetrics().weights


@dataclass(frozen=True)
class OnlineBounds:
    """Fixed normalisation constants fitted on training drives."""

    camera_low: dict[str, float]
    camera_high: dict[str, float]
    pos_acc_low: float
    pos_acc_high: float
    vel_acc_median: float
    vel_acc_mad: float
    stability_high: dict[str, float]  # per confidence, 99th pct of rolling std


def fit_bounds(results_dir: Path, drives: Sequence[str], rolling_window: int = 5) -> OnlineBounds:
    """Fit bounds from the offline result CSVs of ``drives`` (exclude the test drive)."""

    if not drives:
        raise ValueError("fit_bounds needs at least one training drive.")
    cam = pd.concat(pd.read_csv(results_dir / f"camera_quality_metrics_{d}.csv") for d in drives)
    oxts = pd.concat(pd.read_csv(results_dir / f"degraded_oxts_{d}.csv") for d in drives)

    stability_high = {}
    weights = [pd.read_csv(results_dir / f"adaptive_sensor_weights_{d}.csv") for d in drives]
    for name in CONFIDENCES:
        stds = pd.concat(
            w[f"{name} Confidence"].rolling(rolling_window, min_periods=1).std().fillna(0.0)
            for w in weights
        )
        stability_high[name] = max(float(stds.quantile(0.99)), 1e-8)

    vel = oxts["vel_accuracy"].astype(float)
    median = float(vel.median())
    return OnlineBounds(
        camera_low={c: float(cam[c].quantile(0.01)) for c in CAMERA_COLUMNS},
        camera_high={c: float(cam[c].quantile(0.99)) for c in CAMERA_COLUMNS},
        pos_acc_low=float(oxts["pos_accuracy"].quantile(0.01)),
        pos_acc_high=float(oxts["pos_accuracy"].quantile(0.99)),
        vel_acc_median=median,
        vel_acc_mad=max(float((vel - median).abs().median()), 1e-6),
        stability_high=stability_high,
    )


def _scale(value: float, low: float, high: float) -> float:
    return min(max((value - low) / (high - low + 1e-8), 0.0), 1.0)


def _haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dlat, dlon = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlon / 2) ** 2
    return EARTH_RADIUS_METERS * 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


class OnlineCAMSF:
    """One-frame-at-a-time CAMSF. Call ``step`` once per 10 Hz tick."""

    def __init__(
        self,
        bounds: OnlineBounds,
        ekf_config: AdaptiveEKFConfig | None = None,
        rolling_window: int = 5,
    ) -> None:
        self.bounds = bounds
        self.ekf_config = ekf_config or AdaptiveEKFConfig()
        self.history = {name: deque(maxlen=rolling_window) for name in CONFIDENCES}
        self.ekf: AdaptiveEKF | None = None
        self._prev: dict[str, float] | None = None
        self._distance_sum = 0.0
        self._frames = 0
        self._max_sats = 1e-8
        self.features: dict[str, float] = {}  # this frame's values, named as in the offline CSVs

    # ------------------------------------------------------------------ quality
    def camera_confidence(self, metrics: dict[str, float]) -> float:
        b = self.bounds
        score = 0.0
        for column in CAMERA_COLUMNS:
            norm = _scale(metrics[column], b.camera_low[column], b.camera_high[column])
            if column == "Noise":  # noise is inversely related to confidence
                norm = 1.0 - norm
            score += CAMERA_WEIGHTS[column] * norm
        self.features.update(metrics)
        self.features["Camera Confidence"] = score
        return score

    def gps_imu_confidence(self, oxts: dict[str, float]) -> tuple[float, float]:
        b = self.bounds
        speed = math.sqrt(oxts["vn"] ** 2 + oxts["ve"] ** 2 + oxts["vu"] ** 2)
        acc = math.sqrt(oxts["ax"] ** 2 + oxts["ay"] ** 2 + oxts["az"] ** 2)
        ang = math.sqrt(oxts["wx"] ** 2 + oxts["wy"] ** 2 + oxts["wz"] ** 2)

        prev = self._prev
        if prev is None:  # frame 0: no past frame, so no change observed
            distance = d_speed = d_yaw = d_acc = d_ang = 0.0
        else:
            distance = _haversine(prev["lat"], prev["lon"], oxts["lat"], oxts["lon"])
            d_speed = abs(speed - prev["speed"])
            d_yaw = abs(oxts["yaw"] - prev["yaw"])
            d_acc = abs(acc - prev["acc"])
            d_ang = abs(ang - prev["ang"])
        self._prev = {"lat": oxts["lat"], "lon": oxts["lon"], "speed": speed,
                      "yaw": oxts["yaw"], "acc": acc, "ang": ang}

        self._frames += 1
        self._distance_sum += distance
        mean_distance = max(self._distance_sum / self._frames, 1e-8)
        self._max_sats = max(self._max_sats, float(oxts["numsats"]))

        gps_quality = {
            "GPS Position Stability": math.exp(-distance / mean_distance),
            "GPS Velocity Stability": 1.0 / (1.0 + d_speed),
            "GPS Heading Stability": 1.0 / (1.0 + d_yaw),
            "Satellite Quality": float(oxts["numsats"]) / self._max_sats,
            "Position Accuracy Score": 1.0 - _scale(oxts["pos_accuracy"], b.pos_acc_low, b.pos_acc_high),
            "Velocity Accuracy Score": math.exp(
                -abs(oxts["vel_accuracy"] - b.vel_acc_median) / (3.0 * b.vel_acc_mad)
            ),
        }
        imu_quality = {
            "Motion Smoothness": 1.0 / (1.0 + d_acc),
            "Angular Stability": 1.0 / (1.0 + d_ang),
        }
        gps = sum(GPS_CONFIDENCE_WEIGHTS[k] * v for k, v in gps_quality.items())
        imu = sum(IMU_CONFIDENCE_WEIGHTS[k] * v for k, v in imu_quality.items())
        self.features.update(oxts)
        self.features.update(gps_quality)
        self.features.update(imu_quality)
        self.features.update({
            "GPS Distance (m)": distance, "GPS Confidence": gps, "IMU Confidence": imu,
            "Sensor Confidence Index": 0.60 * gps + 0.40 * imu,  # same formula as imu_confidence.py
        })
        return gps, imu

    # ------------------------------------------------------------------ weights
    def weights(self, confidences: dict[str, float]) -> dict[str, float]:
        reliability = {}
        for name, value in confidences.items():
            hist = self.history[name]
            hist.append(value)
            std = float(np.std(hist, ddof=1)) if len(hist) > 1 else 0.0  # matches pandas rolling std
            stability_norm = min(std / self.bounds.stability_high[name], 1.0)
            reliability[name] = value * (1.0 - stability_norm)
            self.features[f"{name} Confidence Stability"] = std
            self.features[f"{name} Confidence Reliability"] = reliability[name]
        total = sum(reliability.values())
        if total <= 0:  # every sensor unreliable: fall back to equal shares
            weights = {name: 1.0 / len(reliability) for name in reliability}
        else:
            weights = {name: r / total for name, r in reliability.items()}
        self.features.update({f"{name} Weight": w for name, w in weights.items()})
        self.features["Weight Sum"] = sum(weights.values())
        return weights

    # ------------------------------------------------------------------ fusion
    def ekf_step(
        self,
        oxts: dict[str, float],
        fix_xy: tuple[float, float],
        gps_available: bool,
        weights: dict[str, float],
    ) -> np.ndarray:
        v_gps = math.sqrt(oxts["vn"] ** 2 + oxts["ve"] ** 2)
        if self.ekf is None:  # same initialisation as run_adaptive_ekf
            self.ekf = AdaptiveEKF([fix_xy[0], fix_xy[1], oxts["yaw"], oxts["vf"]], self.ekf_config)
            return self.ekf.state.copy()
        return self.ekf.step(
            vf=oxts["vf"],
            wu=oxts["wu"],
            z=(fix_xy[0], fix_xy[1], v_gps),
            dt=self.ekf_config.dt,
            imu_weight=weights["IMU"],
            camera_weight=weights["Camera"],
            gps_weight=weights["GPS"],
            gps_available=gps_available,
        )
