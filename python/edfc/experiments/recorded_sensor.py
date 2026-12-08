"""Data-hashed offline EuRoC gyro/Vicon replay through the C++ filter kernel."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np
from scipy.spatial.transform import Rotation

from edfc import linear

NS = 1_000_000_000
H = np.array([1., 0.])
A = np.array([[0., -1.], [0., 0.]])
B = np.zeros(2)


def load_csv(path, fields):
    times, data = [], []
    with path.open(newline="", encoding="utf-8") as fp:
        for row in csv.reader(fp):
            if not row or row[0].lstrip().startswith("#"):
                continue
            if len(row) != fields + 1:
                raise ValueError(f"invalid row length in {path.name}")
            times.append(int(row[0]))
            data.append([float(x) for x in row[1:]])
    t = np.asarray(times, dtype=np.int64)
    v = np.asarray(data, dtype=float)
    if len(t) < 2 or not np.isfinite(v).all() or np.any(np.diff(t) <= 0):
        raise ValueError(f"bad rows or nonmonotone clock in {path.name}")
    return t, v


def extrinsics(path):
    """Read the specific checksum-pinned ASL T_BS format without a YAML dependency."""
    s = path.read_text(encoding="utf-8")
    mat = re.search(r"(?m)^T_BS:\s*(?:!!opencv-matrix\s*)?\n.*?\bdata:\s*\[(.*?)\]", s, re.S)
    if mat is None:
        raise ValueError("missing sensor calibration matrix")
    raw = np.asarray([float(q.strip()) for q in mat.group(1).split(",")]).reshape(4, 4)
    rot = raw[:3, :3]
    defect = np.linalg.norm(rot.T @ rot - np.eye(3))
    if not np.allclose(raw[3], [0, 0, 0, 1], atol=1e-13, rtol=0) or defect > 5e-4 or np.linalg.det(rot) <= 0:
        raise ValueError("invalid fixed sensor extrinsics")
    l, _, r = np.linalg.svd(rot)
    return l @ r, s, float(defect)


def load_recordings(data, cfg):
    for p, digest in cfg["input_sha256"].items():
        if hashlib.sha256((data / p).read_bytes()).hexdigest() != digest:
            raise ValueError(f"recorded dataset checksum mismatch: {p}")
    imu_time, imu_raw = load_csv(data / "mav0/imu0/data.csv", 6)
    vicon_time, vicon_raw = load_csv(data / "mav0/vicon0/data.csv", 7)
    imu_axes, imu_yaml, imu_defect = extrinsics(data / "mav0/imu0/sensor.yaml")
    vicon_axes, _, vicon_defect = extrinsics(data / "mav0/vicon0/sensor.yaml")
    measured_gyro = imu_raw[:, :3] @ imu_axes.T
    quats = vicon_raw[:, [4, 5, 6, 3]]
    if np.max(abs(np.linalg.norm(quats, axis=1) - 1.)) > .01:
        raise ValueError("implausible recorded quaternion norm")
    reference_attitude = Rotation.from_quat(quats).as_matrix() @ vicon_axes.T
    gyro_density = float(re.search(r"(?m)^gyroscope_noise_density:\s*([^\s#]+)", imu_yaml)[1])
    return imu_time, measured_gyro, vicon_time, reference_attitude, gyro_density, {
        "imu_extrinsic_rounding_defect": imu_defect, "vicon_extrinsic_rounding_defect": vicon_defect
    }


def prepare_window(recordings, cfg, window):
    it, gyro, vt, _, _, _ = recordings
    first = int(np.searchsorted(vt, max(int(it[0]), int(vt[0])) + round(window["offset_s"] * NS)))
    start = int(vt[first])
    end = start + round(cfg["duration_s"] * NS)
    if end > min(it[-1], vt[-1]):
        raise ValueError("window extends beyond recorded overlap")
    last = int(np.searchsorted(vt, end, side="right"))
    ids = np.arange(first + 1, last)
    group = cfg["candidate_group"]
    bases = ids[:len(ids) // group * group:group]
    jitter_rng, select_rng = (np.random.default_rng(x) for x in np.random.SeedSequence(window["seed"]).spawn(2))
    candidates = bases + jitter_rng.choice(cfg["candidate_offsets"], size=len(bases))
    score = np.setdiff1d(ids, candidates, assume_unique=True)
    angular_speed = np.linalg.norm(gyro[np.searchsorted(it, vt[candidates], side="left") - 1], axis=1)
    selected = classify(vt[candidates], angular_speed, start, select_rng.random(len(candidates)), cfg["admission"])
    adaptive = candidates[selected]
    periodic = periodic_budget(candidates, len(adaptive))
    if not len(adaptive) or not len(score):
        raise ValueError("configured experiment has no packets or no scoring frames")
    return dict(first=first, start_ns=start, end_ns=end, candidates=candidates, score=score,
                adaptive=adaptive, periodic=periodic, angular_speed=angular_speed, selected=selected)


def classify(candidate_times, angular_speed, start, uniforms, spec):
    """Causal packet admission: measured prior gyro, previous accepted burst state, and supplied draws.

    This is a discrete generator on the recorded Vicon candidate clock, not a
    fitted continuous Hawkes likelihood and not a change to acquisition times.
    """
    last = int(start)
    burst = 0.0
    out = np.zeros(len(candidate_times), dtype=np.bool_)
    for j, (t, s, u) in enumerate(zip(candidate_times, angular_speed, uniforms, strict=True)):
        dt = (int(t) - last) / NS
        if dt <= 0:
            raise ValueError("nonpositive candidate interval")
        prop = np.clip((s - spec["gyro_threshold_rad_s"]) / spec["gyro_ramp_rad_s"], 0., 1.)
        b = spec["burst_decay_hz"]
        hazard = (spec["base_rate_hz"] + prop * spec["gyro_boost_hz"]) * dt
        hazard += burst * (-math.expm1(-b * dt)) / b
        burst *= math.exp(-b * dt)
        out[j] = u < -math.expm1(-hazard)
        if out[j]:
            burst += spec["burst_amplitude_hz"]
        last = int(t)
    return out


def periodic_budget(candidates, count):
    """Evenly spaced candidate ranks, same packet count, no sensor values used."""
    if not 0 <= count <= len(candidates):
        raise ValueError("invalid budget")
    if count == 0:
        return candidates[:0]
    rank = (np.arange(count) + .5) * len(candidates) / count
    return candidates[rank.astype(int)]


class Update:
    def __init__(self, cfg, gyro_density, native_module=None):
        self.native = native_module
        self.sigma = np.diag([gyro_density, cfg["bias_walk_rad_s_sqrt_hz"]])
        self.cov = np.repeat(np.diag([math.radians(cfg["initial_attitude_std_deg"])**2,
                                     cfg["initial_bias_std_rad_s"]**2])[None, :, :], 3, axis=0)
        self.r = math.radians(cfg["orientation_std_deg"]) ** 2
        self.zero = np.zeros(2)

    def __call__(self, dt, residual):
        if self.native is None:
            phi, g, q = linear.discretize(A, B[:, None], self.sigma, dt)
        else:
            phi, g, q = self.native.discretize2(A, B, self.sigma, dt)
        mean = np.empty((3, 2))
        for k in range(3):
            z = float(residual[k])
            if self.native is None:
                p, c = linear.predict(self.zero, self.cov[k], phi, g, q, np.zeros(1))
                mu, cov, _ = linear.update(p, c, H, self.r, z)
            else:
                mu, cov, _ = self.native.kf_step2(self.zero, self.cov[k], phi, g, q, 0., H, self.r, z)
            self.cov[k] = cov
            mean[k] = mu
        return mean[:, 0], mean[:, 1]


def replay(recordings, cfg, schedule, vicon_inputs, module):
    it, gyro, vt, poses, density, _ = recordings
    start, stop = schedule["start_ns"], schedule["end_ns"]
    j = int(np.searchsorted(it, start, side="right") - 1)
    initial_r = poses[schedule["first"]].copy()
    r, bias = initial_r, np.zeros(3)
    update = Update(cfg, density, module)
    packet = dict(zip(vt[vicon_inputs].tolist(), vicon_inputs.tolist(), strict=True))
    scores = set(vt[schedule["score"]].tolist())
    sample_times = np.union1d(vt[vicon_inputs], vt[schedule["score"]])
    stream = np.union1d(it[j+1:np.searchsorted(it, stop, side="right")], sample_times)
    predictions, biases = [], []
    prev = last_packet = start
    for t0 in stream:
        t = int(t0)
        here = r @ Rotation.from_rotvec((gyro[j] - bias) * ((t - prev) / NS)).as_matrix()
        accepted = t in packet
        imu_event = j + 1 < len(it) and int(it[j + 1]) == t
        if accepted:
            residual = Rotation.from_matrix(here.T @ poses[packet[t]]).as_rotvec()
            angle, correction = update((t - last_packet) / NS, residual)
            here = here @ Rotation.from_rotvec(angle).as_matrix()
            bias = bias + correction
            last_packet = t
        if t in scores:
            # Score queries do not affect the nominal integration checkpoints,
            # even at floating-point precision. Only sample actual inputs.
            predictions.append(here.copy())
            biases.append(bias.copy())
        if imu_event:
            j += 1
        if imu_event or accepted:
            r, prev = here, t
    return np.asarray(predictions), np.asarray(biases), update.cov.copy()


def geodesic_degree(a, b):
    return np.rad2deg(Rotation.from_matrix(np.swapaxes(a, -1, -2) @ b).magnitude())


def metrics(errors):
    return {
        "rmse_deg": float(np.sqrt(np.mean(errors**2))),
        "p95_deg": float(np.quantile(errors, .95)),
        "max_deg": float(errors.max()),
        "n": len(errors),
    }


def packet_diagnostics(recordings, schedule, selection, cfg):
    it, gyro, vt, _, _, _ = recordings
    actual = vt[selection]
    intervals = np.diff(np.r_[schedule["start_ns"], actual, schedule["end_ns"]]) / NS
    speeds = np.linalg.norm(gyro[np.searchsorted(it, actual, side="left")-1], axis=1)
    threshold = cfg["admission"]["gyro_threshold_rad_s"]
    return dict(pose_packets_excluding_initialization=len(selection), average_pose_packets_hz=len(selection)/cfg["duration_s"],
                median_gap_s=float(np.median(intervals)), p95_gap_s=float(np.quantile(intervals, .95)),
                max_gap_s=float(intervals.max()), fraction_gaps_under_100ms=float(np.mean(intervals < .1)),
                fraction_packets_above_gyro_threshold=float(np.mean(speeds >= threshold)))


def run_window(recordings, cfg, window, native):
    schedule = prepare_window(recordings, cfg, window)
    it, gyro, vt, poses, _, _ = recordings
    score_idx = schedule["score"]
    true = poses[score_idx]
    result = {
        "role": window["role"], "offset_s": window["offset_s"], "schedule_seed": window["seed"],
        "duration_s": cfg["duration_s"],
        "imu_samples": int(np.count_nonzero((it > schedule["start_ns"]) & (it <= schedule["end_ns"]))),
        "imu_median_hz": float(NS / np.median(np.diff(it[(it > schedule["start_ns"]) & (it <= schedule["end_ns"])]))),
        "pose_candidates": int(len(schedule["candidates"])), "withheld_scores": int(len(score_idx)),
        "methods": {}, "parity": {}
    }
    speed = np.linalg.norm(gyro[np.searchsorted(it, vt[score_idx], side="left") - 1], axis=1)
    high = speed >= cfg["admission"]["gyro_threshold_rad_s"]
    for name, inputs in (("adaptive", schedule["adaptive"]), ("periodic_equal_count", schedule["periodic"]),
                         ("gyro_only", schedule["adaptive"][:0])):
        estimate, bias, cov = replay(recordings, cfg, schedule, inputs, native)
        err = geodesic_degree(true, estimate)
        m = dict(overall=metrics(err), high_rate=metrics(err[high]), low_rate=metrics(err[~high]))
        if len(inputs):
            m["schedule"] = packet_diagnostics(recordings, schedule, inputs, cfg)
            p, b, c = replay(recordings, cfg, schedule, inputs, None)
            parity = {
                "max_posterior_attitude_difference_rad": float(np.deg2rad(geodesic_degree(p, estimate).max())),
                "max_bias_component_difference_rad_s": float(np.abs(b - bias).max()),
                "max_final_covariance_component_difference": float(np.abs(c - cov).max()),
            }
            if max(parity.values()) > cfg["native_parity_tolerance"]:
                raise ArithmeticError(f"native/Python parity failed: {name} {parity}")
            result["parity"][name] = parity
        result["methods"][name] = m
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/recorded_sensor.json"))
    parser.add_argument("--out", type=Path, default=Path("results/recorded_sensor/summary.json"))
    args = parser.parse_args(argv)
    try:
        import edfc_native
    except ImportError as error:
        parser.error(f"native edfc_native extension is required; build cpp/ and extend PYTHONPATH: {error}")
    raw = args.config.read_bytes()
    cfg = json.loads(raw)
    rec = load_recordings(args.data, cfg)
    result = {
        "dataset": cfg["dataset"], "upstream": cfg["upstream"], "pinned_archive": cfg["pinned_source"],
        "input_sha256": cfg["input_sha256"], "config_sha256": hashlib.sha256(raw).hexdigest(),
        "gyro_noise_density": rec[-2], "fixed_extrinsics_checks": rec[-1],
        "scope": "recorded gyroscope and Vicon values; simulated packet admission; same-tracker held-out scoring",
        "backend": "edfc_native.discretize2 + edfc_native.kf_step2 per local axis; compared against edfc.linear",
        "native_build": dict(edfc_native.build_config),
        "windows": [run_window(rec, cfg, window, edfc_native) for window in cfg["windows"]],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
