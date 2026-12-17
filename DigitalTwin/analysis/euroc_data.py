"""EuRoC sensor/reference audit and independent, gap-aware full-pose reference."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation, Slerp
import yaml

ROOT = Path(__file__).resolve().parents[2]
FLIGHTS = ("V1_01_easy", "V1_02_medium", "V1_03_difficult",
           "V2_01_easy", "V2_02_medium", "V2_03_difficult")
SEEDS = (42, 1042, 2042)
REFERENCE_GAP_S = .03
IMU_GAP_S = .02
CAMERA_GAP_S = .15


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def table(path):
    frame = pd.read_csv(path)
    frame.columns = [str(c).strip().lstrip("#").strip() for c in frame.columns]
    # Parse nanosecond timestamps as int64, never through floating-point seconds.
    stamps = frame.iloc[:, 0].to_numpy(dtype=np.int64)
    if len(stamps) < 2 or np.any(np.diff(stamps) <= 0):
        raise ValueError(f"Nonmonotone or insufficient timestamps: {path}")
    return stamps, frame


def transform(value):
    matrix = np.asarray(value["T_BS"]["data"], dtype=float).reshape(4, 4)
    if not np.allclose(matrix[3], [0, 0, 0, 1]) or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-5):
        raise ValueError("Invalid rigid extrinsic T_BS")
    if not np.isclose(np.linalg.det(matrix[:3, :3]), 1., atol=1e-5):
        raise ValueError("Extrinsic contains a reflection")
    return matrix


def calibration(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def pose_matrices(frame):
    values = frame.iloc[:, 1:8].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite raw Vicon pose")
    qwxyz = values[:, 3:7]
    if np.max(np.abs(np.linalg.norm(qwxyz, axis=1) - 1)) > .02:
        raise ValueError("Invalid raw Vicon quaternion norms")
    matrices = np.repeat(np.eye(4)[None], len(frame), axis=0)
    matrices[:, :3, :3] = Rotation.from_quat(qwxyz[:, [1, 2, 3, 0]]).as_matrix()
    matrices[:, :3, 3] = values[:, :3]
    return matrices


def raw_reference(mav):
    """T_RB = T_RS inv(T_BS). No IMU-fused reference is substituted."""
    stamps, frame = table(mav / "vicon0/data.csv")
    T_BS = transform(calibration(mav / "vicon0/sensor.yaml"))
    poses = pose_matrices(frame) @ np.linalg.inv(T_BS)
    dt = np.diff(stamps) / 1e9
    rotation_step = Rotation.from_matrix(np.swapaxes(poses[:-1, :3, :3], 1, 2) @ poses[1:, :3, :3]).magnitude()
    speed = np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1) / dt
    # Fixed gross-outlier checks mask intervals, without selecting by estimator error.
    good_intervals = (dt <= REFERENCE_GAP_S) & (rotation_step / dt <= 25.) & (speed <= 15.)
    return stamps, poses, good_intervals


def aligned_reference(mav):
    """Provider's time-aligned Vicon/IMU batch estimate of the body pose."""
    path = Path(mav) / "state_groundtruth_estimate0/data.csv"
    stamps, frame = table(path)
    if frame.shape[1] != 17:
        raise ValueError("Expected 16 provider state fields after the timestamp")
    if not np.isfinite(frame.iloc[:, 1:].to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite provider reference state")
    poses = pose_matrices(frame)
    dt = np.diff(stamps) / 1e9
    step = Rotation.from_matrix(np.swapaxes(poses[:-1, :3, :3], 1, 2) @ poses[1:, :3, :3]).magnitude()
    speed = np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1) / dt
    good = (dt <= REFERENCE_GAP_S) & (step / dt <= 25.) & (speed <= 15.)
    return stamps, poses, good


def interpolate_reference(stamps, poses, interval_valid, query):
    query = np.asarray(query, dtype=np.int64)
    right = np.searchsorted(stamps, query, side="right")
    left = np.clip(right - 1, 0, len(stamps) - 2)
    exact = np.searchsorted(stamps, query, side="left")
    exact = np.clip(exact, 0, len(stamps) - 1)
    exact_match = stamps[exact] == query
    valid = ((query >= stamps[0]) & (query <= stamps[-1]) & interval_valid[left])
    sample_valid = np.r_[interval_valid[0], interval_valid[:-1] | interval_valid[1:], interval_valid[-1]]
    valid = np.where(exact_match, sample_valid[exact], valid)
    time = (stamps - stamps[0]) / 1e9
    qt = np.clip((query - stamps[0]) / 1e9, time[0], time[-1])
    result = np.repeat(np.eye(4)[None], len(query), axis=0)
    result[:, :3, :3] = Slerp(time, Rotation.from_matrix(poses[:, :3, :3]))(qt).as_matrix()
    result[:, :3, 3] = np.column_stack([np.interp(qt, time, poses[:, axis, 3]) for axis in range(3)])
    result[~valid] = np.nan
    return result, valid


def rotation_alignment_diagnostic(reference_stamps, poses, intervals, imu_stamps, gyro_body):
    """Audit only: compare raw Vicon angular motion with sensor gyro at fixed shifts."""
    dt = np.diff(reference_stamps)/1e9
    reference_rate = Rotation.from_matrix(np.swapaxes(poses[:-1,:3,:3],1,2) @ poses[1:,:3,:3]).as_rotvec()/dt[:,None]
    midpoint = reference_stamps[:-1] + (np.diff(reference_stamps)//2)
    rows = []
    for shift in (-25,-10,0,10,25):
        q = midpoint+int(shift*1e6)
        index = np.searchsorted(imu_stamps,q,side="right")-1
        safe = np.clip(index,0,len(imu_stamps)-1)
        use = intervals & (index>=0) & (q<=imu_stamps[-1]) & ((q-imu_stamps[safe])/1e9<=IMU_GAP_S)
        error = np.linalg.norm(reference_rate[use]-gyro_body[safe[use]],axis=1)
        rows.append(dict(imu_clock_shift_ms=shift, comparisons=int(use.sum()),
            median_vector_difference_radps=float(np.median(error)) if len(error) else None,
            p95_vector_difference_radps=float(np.quantile(error,.95)) if len(error) else None))
    return dict(fixed_shifts=rows, applied_shift_ms=0,
        interpretation="Diagnostic includes calibration, gyro noise/bias, and reference differentiation; no offset is selected or applied")


def processed_reference_diagnostic(mav, raw_t, raw_poses, raw_valid):
    """Compare 1-s body motions, so a constant world-frame rotation cancels."""
    path = mav/"state_groundtruth_estimate0/data.csv"
    if not path.exists():
        return dict(status="unavailable", requires_review=True)
    t, poses, processed_valid = aligned_reference(mav)
    q = t[::20]
    q = q[q>=t[0]+1_000_000_000]
    values, valid = [], []
    for times in (q-1_000_000_000,q):
        r, rv = interpolate_reference(raw_t,raw_poses,raw_valid,times)
        p, pv = interpolate_reference(t,poses,processed_valid,times)
        values.append((r,p))
        valid.append(rv & pv)
    use = valid[0] & valid[1]
    if use.sum() < 100:
        return dict(status="insufficient_common_motion", requires_review=True)
    raw_relative = np.linalg.inv(values[0][0][use]) @ values[1][0][use]
    fused_relative = np.linalg.inv(values[0][1][use]) @ values[1][1][use]
    rotation = np.rad2deg(Rotation.from_matrix(np.swapaxes(raw_relative[:,:3,:3],1,2) @ fused_relative[:,:3,:3]).magnitude())
    position = np.linalg.norm(raw_relative[:,:3,3]-fused_relative[:,:3,3],axis=1)
    rp95, pp95 = float(np.quantile(rotation,.95)), float(np.quantile(position,.95))
    return dict(status="compared", comparisons=int(use.sum()), horizon_s=1,
        median_rotation_difference_deg=float(np.median(rotation)), p95_rotation_difference_deg=rp95,
        median_position_difference_m=float(np.median(position)), p95_position_difference_m=pp95,
        requires_review=rp95>2.5 or pp95>.10,
        processed_sha256=digest(path),
        interpretation="Diagnostic raw-vs-aligned disagreement reflects, among other factors, reference time alignment and Vicon/IMU batch fitting. It is not an accuracy bound. No offset is fitted to the held-out estimator.")


def audit_flight(root, flight):
    if flight not in FLIGHTS:
        raise ValueError("Only the six Vicon-room flights support this full-pose design")
    mav = Path(root) / flight / "mav0"
    required = [mav / sensor / filename for sensor in ("cam0", "cam1", "imu0", "vicon0", "state_groundtruth_estimate0")
                for filename in ("data.csv", "sensor.yaml")]
    missing = [str(p.relative_to(Path(root))) for p in required if not p.is_file()]
    result = dict(flight=flight, status="missing", missing=missing,
        known_issue="Published processed orientation issue; raw Vicon checked separately" if flight == "V1_01_easy" else None,
        reference="provider state_groundtruth_estimate0; Vicon/IMU batch solution with time offset estimation",
        reference_timing="Provider aligned timestamps; no offset fitted to test estimator errors")
    if missing:
        return result
    try:
        streams = {}
        file_hashes = {p.relative_to(mav).as_posix(): digest(p) for p in required}
        for sensor in ("cam0", "cam1", "imu0", "vicon0", "state_groundtruth_estimate0"):
            stamps, frame = table(mav / sensor / "data.csv")
            dt = np.diff(stamps) / 1e9
            streams[sensor] = dict(count=len(stamps), first_ns=int(stamps[0]), last_ns=int(stamps[-1]),
                median_interval_s=float(np.median(dt)), max_gap_s=float(dt.max()))
            if sensor.startswith("cam"):
                files = [mav / sensor / "data" / str(v).strip() for v in frame.iloc[:, 1]]
                absent = [p.name for p in files if not p.is_file()]
                streams[sensor]["missing_images"] = len(absent)
                streams[sensor]["missing_image_examples"] = absent[:3]
                file_hashes.update({p.relative_to(mav).as_posix(): digest(p) for p in files if p.is_file()})
            else:
                if not np.isfinite(frame.iloc[:, 1:].to_numpy(dtype=float)).all():
                    raise ValueError(f"Nonfinite {sensor} values")
            meta = calibration(mav / sensor / "sensor.yaml")
            transform(meta)
            if sensor == "state_groundtruth_estimate0" and "Vicon pose and IMU" not in meta.get("comment", ""):
                raise ValueError("Provider reference provenance differs from declared policy")
        t0, _ = table(mav / "cam0/data.csv")
        t1, _ = table(mav / "cam1/data.csv")
        common = np.intersect1d(t0, t1)
        if len(common) / min(len(t0), len(t1)) < .99:
            raise ValueError("Insufficient exact stereo overlap")
        raw_t, raw_poses, raw_intervals = raw_reference(mav)
        stamps, poses, intervals = aligned_reference(mav)
        _, reference_valid = interpolate_reference(stamps, poses, intervals, common)
        imu_t, imu_frame = table(mav / "imu0/data.csv")
        gyro_body = imu_frame.iloc[:,1:4].to_numpy(float) @ transform(calibration(mav / "imu0/sensor.yaml"))[:3,:3].T
        if len(common) < 100 or (common[-1] - common[0]) / 1e9 < 15:
            raise ValueError("Insufficient camera duration")
        start = max(int(common[0]), int(stamps[0]), int(imu_t[0]))
        end = min(int(common[-1]), int(stamps[-1]), int(imu_t[-1]))
        if end - start < 15_000_000_000:
            raise ValueError("Less than 15 s common sensor/reference support")
        result.update(status="audited" if all(streams[c]["missing_images"] == 0 for c in ("cam0", "cam1")) else "metadata_only",
            streams=streams, stereo_matches=len(common),
            stereo_overlap_shorter_fraction=float(len(common) / min(len(t0), len(t1))),
            stereo_overlap_longer_fraction=float(len(common) / max(len(t0), len(t1))),
            unmatched_cam0_timestamps=int(len(t0)-len(common)),
            unmatched_cam1_timestamps=int(len(t1)-len(common)),
            aligned_reference_valid_at_stereo_fraction=float(reference_valid.mean()),
            reference_excluded_interval_count=int((~intervals).sum()),
            common_interval_ns=[start, end], common_duration_s=(end-start)/1e9,
            excluded_stereo_before_reference=int(np.sum(common < start)),
            excluded_stereo_after_reference=int(np.sum(common > end)),
            file_sha256=file_hashes,
            rotation_alignment=rotation_alignment_diagnostic(stamps,poses,intervals,imu_t,gyro_body),
            frames="Provider state is body/IMU pose in gravity-aligned world; raw Vicon marker pose uses T_RS inv(T_BS) for diagnostics",
            aligned_reference_sha256=digest(mav / "state_groundtruth_estimate0/data.csv"))
        result["raw_vs_aligned_diagnostic"] = processed_reference_diagnostic(mav,raw_t,raw_poses,raw_intervals)
        if flight == "V1_01_easy":
            result["reference_quality_warning"] = ("OpenVINS reports inaccurate orientation in the provider V1_01_easy reference; "
                "retain this flight with its raw-relative-motion audit and report a prespecified leave-V1_01-out sensitivity")
            if result["raw_vs_aligned_diagnostic"]["requires_review"]:
                result.update(status="reference_review_required", reason="V1_01 provider orientation warning and material raw-relative-motion disagreement")
        if reference_valid.mean() < .95:
            result.update(status="reference_review_required", reason="Less than 95% aligned reference support at camera times")
        if streams["imu0"]["median_interval_s"] > .01:
            result.update(status="invalid", reason="Unexpected IMU sampling rate")
    except (ValueError, KeyError, OSError) as exc:
        result.update(status="invalid", reason=str(exc))
    return result


def audit(root, output):
    rows = [audit_flight(root, flight) for flight in FLIGHTS]
    report = dict(schema="euroc_data_audit_v1", complete=all(r["status"] == "audited" for r in rows),
        dataset_root=str(Path(root).resolve()), flights=rows,
        source="https://doi.org/10.3929/ethz-b-000690084",
        rights="ETH record: In Copyright - Non-Commercial Use Permitted; raw data not redistributed",
        synchronization_note="Clock overlap and gap checks do not measure the provider's reference time uncertainty")
    save_json(output, report)
    print(json.dumps({r["flight"]: r["status"] for r in rows}, indent=2))
    return report


def verify_files(mav, hashes):
    for relative, expected in hashes.items():
        path = Path(mav) / relative
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f"Raw input hash mismatch: {path}")


def source_hashes():
    paths = [Path(__file__), ROOT / "DigitalTwin/analysis/euroc_frontend.py",
             ROOT / "DigitalTwin/analysis/euroc_train.py", ROOT / "DigitalTwin/analysis/euroc_evaluate.py",
             ROOT / "configs/euroc_study.json"]
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT / "public_datasets/euroc")
    p.add_argument("--output", type=Path, default=ROOT / "results/euroc_preparation/dataset_audit.json")
    a = p.parse_args()
    audit(a.root, a.output)
