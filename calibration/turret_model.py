"""Turret geometry model: servo angles <-> laser ray in the stereo camera frame.

Coordinates: the LEFT rectified camera frame from stereo_calib.npz, in mm.
X = right, Y = down, Z = forward (straight out of the cameras).

Model (14 parameters):
    rvec (3)        rotation of the turret's "home" frame relative to the cameras
    pivot (3)       where the pan/tilt pivot sits, mm
    pan0, kp        pan servo: real pan angle (deg) = kp * (pan_cmd - pan0)
    tilt0, kt       tilt servo: real tilt angle (deg) = kt * (tilt_cmd - tilt0)
    ux, uy          laser offset from the pivot, perpendicular to the beam, mm
                    (the laser sits a few cm above the tilt axis)
    cp, ct          servo curve: extra degrees added at 45 deg from command 90,
                    growing with the square of the distance (hobby servos are not
                    perfectly even; the 2026-11-28 sweep showed 0.5 deg at tilt 100)

Real servo angles:
    pan  = kp * (pan_cmd - pan0)   + cp * ((pan_cmd - 90) / 45)^2
    tilt = kt * (tilt_cmd - tilt0) + ct * ((tilt_cmd - 90) / 45)^2
(Older 12-parameter calibrations still load: missing cp, ct count as 0.)

In the turret frame, pan a (+ = right) rotates about the vertical axis, tilt b
(+ = down) about the horizontal axis, giving the beam direction
    d = [sin a cos b, sin b, cos a cos b].
kp/kt absorb the servo's real degrees per commanded degree. (A 270-degree
servo driven as 180 gives ~1.5.) Their signs absorb which way each servo turns.

Fit: Levenberg-Marquardt (numpy only) minimizing each measured laser dot's
perpendicular distance from its predicted beam. Depth errors from stereo lie
mostly ALONG the beam (cameras and turret look from nearly the same place), so
they barely affect this residual.
"""
import json

import numpy as np

NAMES = ["rx", "ry", "rz", "px", "py", "pz", "pan0", "kp", "tilt0", "kt", "ux", "uy", "cp", "ct"]
N_PARAMS = len(NAMES)
OFFSET_PRIOR_MM = 60.0       # weak prior: laser offset ~ within a few cm of the pivot
CURVE_PRIOR_DEG = 3.0        # weak prior: servo curve ~ a few degrees at most
SERVO_NOISE_DEG = 0.3        # servo repeatability, sets the per-point weight
STEREO_NOISE_MM = 3.0
SERVO_LIMITS = (5.0, 175.0)


def rodrigues(r):
    th = float(np.linalg.norm(r))
    if th < 1e-12:
        return np.eye(3)
    k = np.asarray(r, float) / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def _turret_rot(a, b):
    """Pan a (about Y, + = toward +X), then tilt b (+ = toward +Y)."""
    ca, sa, cb, sb = np.cos(a), np.sin(a), np.cos(b), np.sin(b)
    Ry = np.array([[ca, 0, sa], [0, 1, 0], [-sa, 0, ca]])
    Rx = np.array([[1, 0, 0], [0, cb, sb], [0, -sb, cb]])
    return Ry @ Rx


def servo_angles(params, pan_cmd, tilt_cmd):
    """Real pan and tilt angles (deg) for the commanded ones."""
    p = params
    cp, ct = (p[12], p[13]) if len(p) > 12 else (0.0, 0.0)
    a = p[7] * (pan_cmd - p[6]) + cp * ((pan_cmd - 90.0) / 45.0) ** 2
    b = p[9] * (tilt_cmd - p[8]) + ct * ((tilt_cmd - 90.0) / 45.0) ** 2
    return a, b


def ray(params, pan_cmd, tilt_cmd):
    """Beam origin (mm) and unit direction in the camera frame."""
    p = np.asarray(params, float)
    R = rodrigues(p[0:3])
    a, b = np.radians(servo_angles(p, pan_cmd, tilt_cmd))
    M = _turret_rot(a, b)
    d = R @ (M @ np.array([0.0, 0.0, 1.0]))
    o = p[3:6] + R @ (M @ np.array([p[10], p[11], 0.0]))
    return o, d


def perp_miss(params, pan_cmd, tilt_cmd, P):
    """Vector from the beam to point P, perpendicular to the beam (mm)."""
    o, d = ray(params, pan_cmd, tilt_cmd)
    v = np.asarray(P, float) - o
    return v - (v @ d) * d


def _sigma(P):
    rng = float(np.linalg.norm(P))
    return STEREO_NOISE_MM + rng * np.radians(SERVO_NOISE_DEG)


def _residuals(params, samples):
    out = []
    for s in samples:
        out.extend(perp_miss(params, s["pan"], s["tilt"], s["P"]) / _sigma(s["P"]))
    out.append(params[10] / OFFSET_PRIOR_MM)
    out.append(params[11] / OFFSET_PRIOR_MM)
    out.append(params[12] / CURVE_PRIOR_DEG)
    out.append(params[13] / CURVE_PRIOR_DEG)
    return np.array(out)


def _lm(fun, x0, free, iters=300):
    x = np.array(x0, float)
    r = fun(x)
    cost = r @ r
    lam = 1e-3
    idx = np.flatnonzero(free)
    for _ in range(iters):
        J = np.empty((len(r), len(idx)))
        for j, i in enumerate(idx):
            h = 1e-6 * max(1.0, abs(x[i]))
            xp, xm = x.copy(), x.copy()
            xp[i] += h
            xm[i] -= h
            J[:, j] = (fun(xp) - fun(xm)) / (2 * h)
        A, g = J.T @ J, J.T @ r
        improved = False
        for _ in range(10):
            try:
                step = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), -g)
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            xn = x.copy()
            xn[idx] += step
            rn = fun(xn)
            cn = rn @ rn
            if cn < cost:
                x, r, cost, lam, improved = xn, rn, cn, max(lam / 10, 1e-9), True
                break
            lam *= 10
        if not improved or np.max(np.abs(step)) < 1e-9:
            break
    return x, J, r


def initial_guess(samples, pivot_guess=(97.0, 100.0, 0.0)):
    """Rough start: straight-line fit of servo command vs the apparent angle."""
    p0 = np.asarray(pivot_guess, float)
    pans = np.array([s["pan"] for s in samples], float)
    tilts = np.array([s["tilt"] for s in samples], float)
    V = np.array([s["P"] for s in samples], float) - p0
    az = np.degrees(np.arctan2(V[:, 0], V[:, 2]))
    el = np.degrees(np.arctan2(V[:, 1], np.hypot(V[:, 0], V[:, 2])))
    if np.ptp(pans) < 1 or np.ptp(tilts) < 1:
        raise ValueError("samples need a spread of BOTH pan and tilt angles")
    kp, cp = np.polyfit(pans, az, 1)
    kt, ct = np.polyfit(tilts, el, 1)
    return np.array([0, 0, 0, *p0, -cp / kp, kp, -ct / kt, kt, 0, 0, 0, 0], float)


def fit(samples, reject=True, curve=True):
    """Fit the model. Returns a dict with params, per-sample errors and a summary."""
    if len(samples) < 8:
        raise ValueError(f"need at least 8 samples, have {len(samples)}")
    used = list(samples)
    x = initial_guess(used)
    no_offset = np.ones(N_PARAMS, bool)
    no_offset[10:] = False                       # stage 1: no laser offset, no servo curve
    full = np.ones(N_PARAMS, bool)
    full[12:] = curve
    dropped = []
    for _ in range(3):
        x, _, _ = _lm(lambda q: _residuals(q, used), x, no_offset)   # stage 1: no laser offset
        x, J, r = _lm(lambda q: _residuals(q, used), x, full)
        miss = np.array([np.linalg.norm(perp_miss(x, s["pan"], s["tilt"], s["P"])) for s in used])
        z = miss / np.array([_sigma(s["P"]) for s in used])        # miss in units of expected noise
        bad = np.flatnonzero(z > max(4.0, 3.0 * float(np.median(z)))) if reject else []
        if len(bad) == 0 or len(used) - len(bad) < 8:
            break
        dropped += [used[i] for i in bad]
        used = [s for i, s in enumerate(used) if i not in set(bad)]

    # Parameter uncertainty from the Jacobian (scaled by the actual fit quality).
    dof = max(1, len(r) - J.shape[1])
    s2 = (r @ r) / dof
    std = np.zeros(N_PARAMS)
    try:
        cov = np.linalg.inv(J.T @ J) * s2
        std[np.flatnonzero(full)] = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        std[:] = np.nan

    ranges = np.array([np.linalg.norm(s["P"]) for s in used])
    ang = np.degrees(miss / np.maximum(ranges, 1.0))
    return {
        "params": x.tolist(),
        "param_std": std.tolist(),
        "names": NAMES,
        "n_used": len(used),
        "n_dropped": len(dropped),
        "rms_mm": float(np.sqrt(np.mean(miss ** 2))),
        "max_mm": float(miss.max()),
        "rms_deg": float(np.sqrt(np.mean(ang ** 2))),
        "range_min_mm": float(ranges.min()),
        "range_max_mm": float(ranges.max()),
        "per_sample_mm": miss.round(1).tolist(),
    }


def describe(result):
    p, sd = result["params"], result["param_std"]
    rot = np.degrees(p[0:3])
    lines = [
        f"samples used {result['n_used']} (dropped {result['n_dropped']} outliers), "
        f"distances {result['range_min_mm']/1000:.2f}-{result['range_max_mm']/1000:.2f} m",
        f"aim error: RMS {result['rms_mm']:.1f} mm ({result['rms_deg']:.2f} deg), "
        f"worst {result['max_mm']:.1f} mm",
        f"pivot (mm, from left camera): X {p[3]:+.0f} +/-{sd[3]:.0f}  Y {p[4]:+.0f} +/-{sd[4]:.0f}  "
        f"Z {p[5]:+.0f} +/-{sd[5]:.0f}",
        f"turret rotation vs cameras (deg): {rot[0]:+.1f} {rot[1]:+.1f} {rot[2]:+.1f}",
        f"pan: straight ahead at cmd {p[6]:.1f}, {p[7]:+.3f} real deg per cmd deg",
        f"tilt: level at cmd {p[8]:.1f}, {p[9]:+.3f} real deg per cmd deg",
        f"laser offset from pivot (mm): {p[10]:+.0f}, {p[11]:+.0f}",
    ]
    if len(p) > 12:
        lines.append(f"servo curve (deg at 45 from cmd 90): pan {p[12]:+.2f} +/-{sd[12]:.2f}  "
                     f"tilt {p[13]:+.2f} +/-{sd[13]:.2f}")
    if result["range_max_mm"] < 1.5 * result["range_min_mm"]:
        lines.append("WARNING: all points at similar distance. Add near points (cardboard "
                     "~3 ft) so the pivot position is pinned down.")
    return "\n".join(lines)


def aim(params, T, iters=20):
    """Servo commands (pan, tilt) whose beam passes through point T (mm).

    Returns (pan_cmd, tilt_cmd, predicted_miss_mm, clamped).
    """
    p = np.asarray(params, float)
    T = np.asarray(T, float)
    R = rodrigues(p[0:3])
    v = R.T @ (T - p[3:6])
    a = np.degrees(np.arctan2(v[0], v[2]))
    b = np.degrees(np.arctan2(v[1], np.hypot(v[0], v[2])))
    u = np.array([a / p[7] + p[6], b / p[9] + p[8]])   # start ignoring offset and curve
    for _ in range(iters):                     # Gauss-Newton for the laser offset + curve
        r = perp_miss(p, u[0], u[1], T)
        J = np.empty((3, 2))
        for j in range(2):
            du = np.zeros(2)
            du[j] = 1e-4
            J[:, j] = (perp_miss(p, *(u + du), T) - perp_miss(p, *(u - du), T)) / 2e-4
        step = np.linalg.lstsq(J, -r, rcond=None)[0]
        u += step
        if np.max(np.abs(step)) < 1e-6:
            break
    lo, hi = SERVO_LIMITS
    clamped = bool(np.any(u < lo) or np.any(u > hi))
    u = np.clip(u, lo, hi)
    miss = float(np.linalg.norm(perp_miss(p, u[0], u[1], T)))
    return float(u[0]), float(u[1]), miss, clamped


def save(path, result, extra=None):
    data = dict(result)
    data.update(extra or {})
    path.write_text(json.dumps(data, indent=2))


def load(path):
    return json.loads(path.read_text())
