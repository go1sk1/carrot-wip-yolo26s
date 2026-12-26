from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Calibration:
    camera: str
    image_size: tuple[int, int]
    K: np.ndarray
    distortion: np.ndarray
    distortion_model: str
    R_camera_to_vehicle: np.ndarray
    translation_m: np.ndarray
    validated: bool
    revision: str
    contact_bias: float = 0.
    max_radius: float | None = None
    max_contact_m: float | None = None

    def __post_init__(self):
        self.K = np.asarray(self.K, np.float64)
        self.distortion = np.asarray(self.distortion, np.float64)
        self.R_camera_to_vehicle = np.asarray(self.R_camera_to_vehicle, np.float64)
        self.translation_m = np.asarray(self.translation_m, np.float64)
        r = self.R_camera_to_vehicle
        if self.camera not in ("road", "wide") or self.K.shape != (3, 3) or r.shape != (3, 3):
            raise ValueError("invalid calibration matrices")
        if self.translation_m.shape != (3,) or not .5 < self.translation_m[2] < 3:
            raise ValueError("invalid camera height")
        if len(self.image_size) != 2 or any(type(x) is not int or x <= 0 for x in self.image_size):
            raise ValueError("invalid calibration image size")
        if self.distortion_model not in ("pinhole", "fisheye") or self.distortion.ndim != 1:
            raise ValueError("invalid distortion model")
        if len(self.distortion) not in ((4,) if self.distortion_model == "fisheye" else (4, 5, 8)):
            raise ValueError("invalid distortion coefficients")
        if not all(np.isfinite(x).all() for x in (self.K, self.distortion, r, self.translation_m)):
            raise ValueError("non-finite calibration")
        if not np.allclose(r @ r.T, np.eye(3), atol=1e-3) or not np.isclose(np.linalg.det(r), 1., atol=1e-3):
            raise ValueError("invalid rotation")
        if self.K[0, 0] <= 0 or self.K[1, 1] <= 0 or not np.allclose(self.K[2], [0, 0, 1]):
            raise ValueError("invalid intrinsics")
        if type(self.validated) is not bool or not self.revision:
            raise ValueError("invalid calibration identity")
        if not -.015 <= self.contact_bias <= .015 or (self.max_radius is not None and not .1 <= self.max_radius <= 2.):
            raise ValueError("invalid calibrated image region")
        if self.max_contact_m is not None and not 1 <= self.max_contact_m <= 60:
            raise ValueError("invalid contact range")

    def pixels(self, ground, image_size):
        """Project ground points using the same lens model and ROI as ground()."""
        import cv2
        points = np.asarray(ground, np.float64)
        if points.ndim != 2 or points.shape[1] not in (2, 3):
            raise ValueError("expected ground plane coordinates")
        xy = points[:, :2]
        xyz = points if points.shape[1] == 3 else np.column_stack((xy, np.zeros(len(xy))))
        rays = (xyz - self.translation_m) @ self.R_camera_to_vehicle
        valid = (np.isfinite(rays).all(axis=1) & (rays[:, 2] > 1e-4) &
                 (xy[:, 0] >= 1.) & (xy[:, 0] <= 60.) & (abs(xy[:, 1]) <= 20.))
        rays[~valid] = (0., 0., 1.)
        norm = rays[:, :2] / rays[:, 2, None]
        if self.max_radius is not None:
            valid &= np.sum(norm * norm, axis=1) <= self.max_radius ** 2
        if self.distortion_model == "fisheye":
            uv = cv2.fisheye.distortPoints(norm.reshape(-1, 1, 2), self.K, self.distortion).reshape(-1, 2)
        elif np.any(self.distortion):
            uv = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), self.K, self.distortion)[0].reshape(-1, 2)
        else:
            uv = norm @ self.K[:2, :2].T + self.K[:2, 2]
        uv *= np.asarray(image_size) / self.image_size
        valid &= (uv >= 1.).all(1) & (uv < np.asarray(image_size) - 1.).all(1)
        uv[~valid] = np.nan
        return uv

    def contacts(self, pixels, image_size):
        """Box bottom bias is independent of the pose and lane pixel mapping."""
        points = np.asarray(pixels, dtype=float).reshape(-1, 2).copy()
        points[:, 1] += image_size[1] * self.contact_bias
        result = self.ground(points, image_size)
        result[(points[:, 1] < 0) | (points[:, 1] >= image_size[1])] = np.nan
        if self.max_contact_m is not None:
            result[result[:, 0] > self.max_contact_m] = np.nan
        return result

    def ground(self, pixels, image_size):
        """Flat-ground projection after lens correction. Invalid rays become NaN."""
        import cv2

        if len(pixels) == 0:
            return np.empty((0, 2))
        k = self.K.copy()
        k[0] *= image_size[0] / self.image_size[0]
        k[1] *= image_size[1] / self.image_size[1]
        points = np.asarray(pixels, np.float64).reshape(-1, 1, 2)
        if self.distortion_model == "fisheye":
            xy = cv2.fisheye.undistortPoints(points, k, self.distortion).reshape(-1, 2)
        elif not np.any(self.distortion) and k[0, 1] == 0 and k[1, 0] == 0:
            xy = (points.reshape(-1, 2) - k[:2, 2]) / (k[0, 0], k[1, 1])
        else:
            xy = cv2.undistortPoints(points, k, self.distortion).reshape(-1, 2)
        rays = np.column_stack((xy, np.ones(len(xy)))) @ self.R_camera_to_vehicle.T
        valid = rays[:, 2] < -1e-4
        if self.max_radius is not None:
            valid &= (xy[:, 0]**2 + xy[:, 1]**2) <= self.max_radius**2
        scale = np.full(len(rays), np.nan)
        scale[valid] = -self.translation_m[2] / rays[valid, 2]
        xyz = rays * scale[:, None] + self.translation_m
        xyz[(xyz[:, 0] < 1) | (xyz[:, 0] > 60) | (abs(xyz[:, 1]) > 20)] = np.nan
        return xyz[:, :2]


def load_calibrations(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    result = {name: Calibration(**data[name]) for name in ("road", "wide")}
    if any(c.camera != name for name, c in result.items()):
        raise ValueError("calibration camera mismatch")
    return result


def interp(x, xs, ys):
    """Never extrapolate a lane or model path outside its observed extent."""
    return np.interp(x, xs, ys, left=np.nan, right=np.nan)
