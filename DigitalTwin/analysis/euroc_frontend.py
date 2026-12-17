"""Causal metric stereo odometry, gyro fallback, and preparation for EuRoC."""
from __future__ import annotations

import argparse
from pathlib import Path
import platform
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from DigitalTwin.analysis import euroc_data as data

FEATURES = ("dt_s", "visual_vx", "visual_vy", "visual_vz", "visual_wx", "visual_wy", "visual_wz",
            "gyro_x", "gyro_y", "gyro_z", "accel_x", "accel_y", "accel_z", "visual_valid", "inlier_fraction")


def source_times(left, right, start, end):
    """Nominal 10-Hz ticks; missing stereo pairs become IMU-only states."""
    first = np.searchsorted(right, start)
    if first == len(right):
        raise ValueError("No camera timestamp within common reference support")
    origin = int(right[first])
    grid = origin + np.arange((int(end)-origin)//100_000_000+1, dtype=np.int64)*100_000_000
    index = np.searchsorted(right, grid)
    later = np.clip(index, 0, len(right)-1)
    earlier = np.clip(index-1, 0, len(right)-1)
    nearest = np.where(np.abs(right[earlier]-grid) <= np.abs(right[later]-grid), earlier, later)
    matched_right = np.abs(right[nearest]-grid) <= 1_000_000
    stamps = np.where(matched_right, right[nearest], grid)
    paired = matched_right & np.isin(stamps, left)
    return stamps, paired


def imu_interval(stamps, samples, start, end, rotation):
    """Left-held samples only; no reading later than the camera timestamp."""
    index = np.searchsorted(stamps, start, side="right") - 1
    stop = np.searchsorted(stamps, end, side="right")
    if index < 0 or stop <= index or end <= start:
        return np.zeros(6), np.eye(3), False
    used_t = stamps[index:stop]
    values = samples[index:stop].copy()
    values[:, :3] = values[:, :3] @ rotation.T
    values[:, 3:] = values[:, 3:] @ rotation.T
    edges = np.r_[start, used_t[1:], end]
    dt = np.diff(edges) / 1e9
    good = ((end - used_t[-1]) / 1e9 <= data.IMU_GAP_S
            and (start - used_t[0]) / 1e9 <= data.IMU_GAP_S
            and np.all(np.diff(used_t) / 1e9 <= data.IMU_GAP_S))
    mean = (values * dt[:, None]).sum(axis=0) / dt.sum()
    relative = np.eye(3)
    for omega, step in zip(values[:, :3], dt):
        relative = relative @ Rotation.from_rotvec(omega * step).as_matrix()
    return mean, relative, bool(good)


class StereoFrontend:
    def __init__(self, left, right):
        def intrinsics(c):
            fx, fy, cx, cy = c["intrinsics"]
            return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]], float)
        self.left, self.right = left, right
        T_B0, T_B1 = data.transform(left), data.transform(right)
        T_10 = np.linalg.inv(T_B1) @ T_B0
        size = tuple(left["resolution"])
        K0, K1 = intrinsics(left), intrinsics(right)
        D0, D1 = np.array(left["distortion_coefficients"]), np.array(right["distortion_coefficients"])
        R0, R1, P0, P1, _, _, _ = cv2.stereoRectify(K0, D0, K1, D1, size,
                                                     T_10[:3, :3].copy(), T_10[:3, 3:4].copy(),
                                                     flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
        self.maps = (cv2.initUndistortRectifyMap(K0, D0, R0, P0, size, cv2.CV_32FC1),
                     cv2.initUndistortRectifyMap(K1, D1, R1, P1, size, cv2.CV_32FC1))
        self.K = P0[:3, :3]
        self.baseline = abs(P1[0, 3] / P1[0, 0])
        if self.baseline < .01:
            raise ValueError("Stereo calibration has no usable metric baseline")
        self.T_BR = T_B0.copy()
        self.T_BR[:3, :3] = T_B0[:3, :3] @ R0.T
        self.stereo = cv2.StereoSGBM_create(minDisparity=0, numDisparities=96, blockSize=5,
            P1=8*25, P2=32*25, uniquenessRatio=10, speckleWindowSize=50, speckleRange=2,
            disp12MaxDiff=1, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        self.previous = None

    def rectify(self, left, right):
        return tuple(cv2.remap(im, *maps, cv2.INTER_LINEAR) for im, maps in zip((left, right), self.maps))

    def process(self, left, right, dt, gyro_rotation, fallback_velocity):
        left, right = self.rectify(left, right)
        disparity = self.stereo.compute(left, right).astype(float) / 16.
        delta = np.eye(4)
        delta[:3, :3] = gyro_rotation
        delta[:3, 3] = fallback_velocity * dt
        success, ratio = False, 0.
        if self.previous is not None:
            old, old_disp = self.previous
            points = cv2.goodFeaturesToTrack(old, 800, .01, 8)
            if points is not None and len(points) >= 20:
                tracked, status, _ = cv2.calcOpticalFlowPyrLK(old, left, points, None,
                    winSize=(21, 21), maxLevel=3,
                    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, .01))
                backward, back_status, _ = cv2.calcOpticalFlowPyrLK(left, old, tracked, None,
                    winSize=(21, 21), maxLevel=3)
                p, q = points[:, 0], tracked[:, 0]
                h, w = old.shape
                x = np.clip(np.rint(p[:, 0]).astype(int), 0, w-1)
                y = np.clip(np.rint(p[:, 1]).astype(int), 0, h-1)
                disp = old_disp[y, x]
                valid = status[:, 0].astype(bool) & back_status[:, 0].astype(bool)
                valid &= np.linalg.norm(backward[:, 0] - p, axis=1) < 1.
                valid &= (disp > 1.) & (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)
                z = self.K[0, 0] * self.baseline / np.maximum(disp, 1.)
                valid &= (z > .2) & (z < 30.)
                xyz = np.column_stack(((p[:, 0] - self.K[0, 2])*z/self.K[0, 0],
                                       (p[:, 1] - self.K[1, 2])*z/self.K[1, 1], z))
                if valid.sum() >= 12:
                    ok, rvec, tvec, inliers = cv2.solvePnPRansac(xyz[valid], q[valid], self.K, None,
                        iterationsCount=100, reprojectionError=2., confidence=.999, flags=cv2.SOLVEPNP_EPNP)
                    if ok and inliers is not None and len(inliers) >= 12:
                        ids = inliers[:, 0]
                        rvec, tvec = cv2.solvePnPRefineLM(xyz[valid][ids], q[valid][ids], self.K, None, rvec, tvec)
                        T_new_old = np.eye(4)
                        T_new_old[:3, :3], _ = cv2.Rodrigues(rvec)
                        T_new_old[:3, 3] = tvec[:, 0]
                        candidate = self.T_BR @ np.linalg.inv(T_new_old) @ np.linalg.inv(self.T_BR)
                        if np.linalg.norm(candidate[:3, 3]) <= 10*dt and Rotation.from_matrix(candidate[:3, :3]).magnitude() <= 15*dt:
                            delta, success, ratio = candidate, True, len(ids) / int(valid.sum())
        self.previous = (left, disparity)
        return delta, success, ratio


def prepare(root, output, flight, smoke_frames=None):
    mav = Path(root) / flight / "mav0"
    audit = data.audit_flight(root, flight)
    allowed = ("audited", "metadata_only", "reference_review_required") if smoke_frames is not None else ("audited",)
    if audit["status"] not in allowed:
        raise ValueError(f"Dataset audit failed: {audit}")
    if smoke_frames is None and audit["status"] != "audited":
        raise ValueError("Full preparation requires all flight images")
    output = Path(output) / flight
    if output.exists():
        raise ValueError(f"Preparation output exists; use a fresh directory: {output}")
    output.mkdir(parents=True)
    t0, f0 = data.table(mav / "cam0/data.csv")
    t1, f1 = data.table(mav / "cam1/data.csv")
    ti, fi = data.table(mav / "imu0/data.csv")
    ref_t, ref_pose, ref_intervals = data.aligned_reference(mav)
    gyro_accel = fi.iloc[:, 1:7].to_numpy(float)
    left_names = dict(zip(t0, f0.iloc[:, 1].astype(str)))
    right_names = dict(zip(t1, f1.iloc[:, 1].astype(str)))
    stamps, paired = source_times(t0, t1, max(ti[0], ref_t[0], t0[0]),
                                  min(ti[-1], ref_t[-1], t0[-1], t1[-1]))
    if smoke_frames is not None:
        stamps = stamps[:smoke_frames]
        paired = paired[:smoke_frames]
    if len(stamps) < 2:
        raise ValueError("Too few paired images")
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    frontend = StereoFrontend(data.calibration(mav / "cam0/sensor.yaml"), data.calibration(mav / "cam1/sensor.yaml"))
    imu_rotation = data.transform(data.calibration(mav / "imu0/sensor.yaml"))[:3, :3]
    deltas, features, elapsed, valid = [], [], [], []
    velocity = np.zeros(3)
    for i, stamp in enumerate(stamps):
        start = time.perf_counter()
        dt = 0. if i == 0 else (int(stamp) - int(stamps[i-1]))/1e9
        mean, gyro, supported = (np.zeros(6), np.eye(3), True) if i == 0 else imu_interval(ti, gyro_accel, int(stamps[i-1]), int(stamp), imu_rotation)
        if paired[i]:
            names = [mav / cam / "data" / names[int(stamp)] for cam, names in (("cam0", left_names), ("cam1", right_names))]
            images = [cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) for path in names]
            if any(im is None for im in images):
                raise ValueError(f"Missing or unreadable image at {stamp}")
            delta, visual, ratio = frontend.process(*images, dt, gyro, velocity)
        else:
            delta = np.eye(4)
            delta[:3, :3], delta[:3, 3] = gyro, velocity * dt
            frontend.previous = None
            visual, ratio = False, 0.
        if i == 0:
            delta = np.eye(4)
        else:
            velocity = delta[:3, :3].T @ (delta[:3, 3] / dt)
        v = delta[:3, 3]/dt if dt else np.zeros(3)
        w = Rotation.from_matrix(delta[:3, :3]).as_rotvec()/dt if dt else np.zeros(3)
        features.append(np.r_[dt, v, w, mean, float(visual), ratio])
        deltas.append(delta)
        elapsed.append(time.perf_counter() - start)
        valid.append(supported and dt <= data.CAMERA_GAP_S)
        if (i+1) % 100 == 0:
            print(f"{flight}: {i+1}/{len(stamps)} stereo frames", flush=True)
    # Reference poses are read after sensor-only feature extraction; the support
    # interval above only selects camera times with a defined initial reference.
    reference, observable = data.interpolate_reference(ref_t, ref_pose, ref_intervals, stamps)
    if not observable[0]:
        raise ValueError("Initial known pose lacks aligned reference support")
    np.savez_compressed(output / "sensor_features.npz", timestamp_ns=stamps,
        features=np.asarray(features), delta=np.asarray(deltas), sensor_valid=np.asarray(valid),
        stereo_pair_available=paired,
        frontend_elapsed_s=np.asarray(elapsed), feature_names=np.array(FEATURES))
    np.savez_compressed(output / "reference.npz", timestamp_ns=ref_t, pose=ref_pose,
        valid_intervals=ref_intervals, source_pose=reference, source_observable=observable)
    data.save_json(output / "initial_pose.json", dict(timestamp_ns=int(stamps[0]), pose=reference[0].tolist(),
        source="one provider aligned reference initial body pose; no further reference updates at inference"))
    data.save_json(output / "preparation.json", dict(flight=flight, complete=smoke_frames is None,
        schema="euroc_prepared_v1", audit=audit, frontend_source_sha256=data.digest(Path(__file__)),
        data_source_sha256=data.digest(Path(data.__file__)), features=list(FEATURES),
        frames=len(stamps), duration_s=(int(stamps[-1])-int(stamps[0]))/1e9,
        imu_only_frames=int((~paired).sum()), sensor_valid_fraction=float(np.mean(valid)),
        visual_success_fraction=float(np.mean(np.asarray(features)[1:, -2])),
        frontend_median_ms=float(np.median(elapsed)*1000), frontend_p95_ms=float(np.quantile(elapsed,.95)*1000),
        versions=dict(opencv=cv2.__version__, numpy=np.__version__),
        hardware=dict(platform=platform.platform(), processor=platform.processor(), opencv_threads=cv2.getNumThreads()),
        artifacts={name:data.digest(output / name) for name in ("sensor_features.npz", "reference.npz", "initial_pose.json")}))
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=data.ROOT / "public_datasets/euroc")
    p.add_argument("--output", type=Path, default=data.ROOT / "results/euroc_prepared_aligned")
    p.add_argument("--flights", nargs="+", choices=data.FLIGHTS, default=["V2_01_easy"])
    p.add_argument("--smoke-frames", type=int)
    args = p.parse_args()
    for name in args.flights:
        print(prepare(args.root, args.output, name, args.smoke_frames))
