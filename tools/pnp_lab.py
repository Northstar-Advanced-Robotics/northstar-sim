"""Plate-pose (PnP) experiments on recorded detections, against the simulator's ground truth.

    python tools/pnp_lab.py RUN_DIR [RUN_DIR ...]

Northstar-CV logs each tracked plate's light-bar ends, the camera's pose and its intrinsics (det
telemetry, image_points / optical_in_base / camera_in_base / camera_matrix), so its PnP can be re-run
here every which way without rendering again. Each strategy's range and yaw errors are reported by
how tilted the robot was (level, on a ramp) and how far the plate was turned from the camera.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

SMALL = (0.132, 0.057)  # light-bar spacing and length (Northstar-CV's PnPSolver), m
LARGE = (0.223, 0.057)
TILT = math.radians(15.0)


def _jsonl(path: Path):
    with open(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def model_points(large: bool) -> np.ndarray:
    w, h = LARGE if large else SMALL
    return np.array([[0, w / 2, -h / 2], [0, w / 2, h / 2], [0, -w / 2, h / 2], [0, -w / 2, -h / 2]], float)


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def ground_rotation(g) -> np.ndarray:
    n = np.array([-g[0], -g[1], 1.0])
    n /= np.linalg.norm(n)
    a = np.array([-n[1], n[0], 0.0])
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + K + K @ K / (1 + n[2])


def plates(run: Path):
    """Each tracked plate PnP saw, with the truth it should have found."""
    frames = {f["seq"]: f for f in _jsonl(run / "frames.jsonl")}
    slope = {}
    for m in _jsonl(run / "telemetry.jsonl"):
        if m.get("type") == "track" and m.get("pf_alive") and "slope" in m["state"]:
            slope[m["seq"]] = np.asarray(m["state"]["slope"])
    last_slope = np.zeros(2)
    for m in _jsonl(run / "telemetry.jsonl"):
        if m.get("type") != "det" or m["seq"] not in frames or "camera_matrix" not in m:
            if m.get("type") == "track" and m["seq"] in slope:
                last_slope = slope[m["seq"]]
            continue
        gt = frames[m["seq"]]["gt"]
        K = np.asarray(m["camera_matrix"]).reshape(3, 3)
        D = np.asarray(m["dist_coeffs"])
        for p in m["plates"]:
            if "image_points" not in p:
                continue
            pos = np.asarray(p["position"])
            best = min(((np.linalg.norm(np.asarray(tp["center_base"]) - pos), tp, t) for t in gt["targets"] for tp in t["plates"]),
                       key=lambda x: x[0])
            if best[0] > 0.4:
                continue
            _, tp, t = best
            up = np.asarray(t.get("up", [0, 0, 1.0]))
            yield {
                "t": gt["t"], "pts": np.asarray(p["image_points"]).reshape(4, 2), "K": K, "D": D,
                "R_ob": np.asarray(p["optical_in_base"]).reshape(3, 3), "cam": np.asarray(p["camera_in_base"]),
                "large": p["type"] == "large", "truth": np.asarray(tp["center_base"]), "normal": np.asarray(tp["normal"]),
                "true_slope": -up[:2] / up[2], "tilt_deg": math.degrees(math.acos(min(1.0, up[2]))),
                "tracked_slope": last_slope.copy(), "cv_position": pos,
            }


def fixed_tilt(pl, g=(0.0, 0.0), yaw_range=None):
    """Northstar-CV's PnPSolver::solveFixedTilt with the chassis on ground of gradient g:
    (yaw, position in base, normal in base, RMS residual px)."""
    norm = cv2.undistortPoints(pl["pts"].reshape(-1, 1, 2).astype(np.float64), pl["K"], pl["D"]).reshape(-1, 2)
    model = model_points(pl["large"])
    G = ground_rotation(g)
    base_tilt = rot_y(TILT)
    R_ob = pl["R_ob"]

    def fit(yaw):
        R = R_ob.T @ G @ rot_z(yaw) @ base_tilt  # plate in optical
        if R[2, 0] <= 0:
            return 1e9, None, None
        X = model @ R.T
        A = np.zeros((8, 3))
        b = np.zeros(8)
        for i in range(4):
            x, y = norm[i]
            A[2 * i] = [1, 0, -x]
            b[2 * i] = -(X[i, 0] - x * X[i, 2])
            A[2 * i + 1] = [0, 1, -y]
            b[2 * i + 1] = -(X[i, 1] - y * X[i, 2])
        t = np.linalg.lstsq(A, b, rcond=None)[0]
        if t[2] <= 0:
            return 1e9, None, None
        P = X + t
        e = P[:, :2] / P[:, 2:3] - norm
        return float((e ** 2).sum()), R, t

    lo, hi = yaw_range if yaw_range else (-math.pi, math.pi)
    grid = np.arange(lo, hi, math.pi / 90.0)
    errs = [fit(y)[0] for y in grid]
    k = int(np.argmin(errs))
    a, b = grid[k] - math.pi / 90.0, grid[k] + math.pi / 90.0
    gr = 0.5 * (math.sqrt(5) - 1)
    for _ in range(30):
        c, d = b - gr * (b - a), a + gr * (b - a)
        if fit(c)[0] < fit(d)[0]:
            b = d
        else:
            a = c
    yaw = 0.5 * (a + b)
    err, R, t = fit(yaw)
    if R is None:
        return None
    R_base = R_ob @ R
    return {"yaw": yaw, "position": R_ob @ t + pl["cam"], "normal": -R_base[:, 0],
            "residual": math.sqrt(err / 4) * pl["K"][0, 0], "slope": np.asarray(g, float)}


def full_pnp(pl):
    model = model_points(pl["large"]).astype(np.float32)
    ok, rvec, tvec = cv2.solvePnP(model, pl["pts"].astype(np.float32), pl["K"], pl["D"], flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return None
    R, _ = cv2.Rodrigues(rvec)
    R_base = pl["R_ob"] @ R
    return {"position": pl["R_ob"] @ tvec.ravel() + pl["cam"], "normal": -R_base[:, 0], "residual": 0.0}


def slope_fit(pl, prior, sigma_g=0.15, sigma_px=0.5, starts=None):
    """The chassis slope that best explains the plate's image, near `prior`: minimize
    (residual / sigma_px)^2 + |g - prior|^2 / sigma_g^2 by pattern search, each g solved with fixed tilt."""
    prior = np.asarray(prior, float)
    cache = {}

    def J(g, yaw_hint=None):
        key = (round(g[0], 4), round(g[1], 4))
        if key not in cache:
            rng = (yaw_hint - 0.3, yaw_hint + 0.3) if yaw_hint is not None else None
            sol = fixed_tilt(pl, g, rng)
            cache[key] = (math.inf, None) if sol is None else (
                (sol["residual"] / sigma_px) ** 2 + float(((g - prior) ** 2).sum()) / sigma_g ** 2, sol)
        return cache[key]

    best_g, (best_j, best_sol) = None, (math.inf, None)
    for start in (starts if starts is not None else [prior, np.zeros(2)]):
        j, sol = J(np.asarray(start, float))
        if j < best_j:
            best_g, best_j, best_sol = np.asarray(start, float), j, sol
    if best_sol is None:
        return None
    step = 0.1
    while step > 0.005:
        moved = False
        for d in ([step, 0], [-step, 0], [0, step], [0, -step]):
            g = best_g + d
            j, sol = J(g, best_sol["yaw"])
            if j < best_j:
                best_g, best_j, best_sol, moved = g, j, sol, True
        if not moved:
            step /= 2
    return best_sol


SHRINK_PX, SHRINK_K = 0.67, 19.8  # Northstar-CV's bar-end correction (LIGHT_END_SHRINK_*, sub-pixel ends)


def reshrink_by_distance(pl, distance):
    """The plate's bar ends as if the end correction used the bar's length head-on at `distance`
    (as a level plate's would be) instead of its foreshortened length in the image."""
    pts = pl["pts"].copy()
    fx = pl["K"][0, 0]
    ref = fx * SMALL[1] * math.cos(TILT) / distance
    for bottom, top in ((0, 1), (3, 2)):
        along = pts[bottom] - pts[top]
        after = float(np.linalg.norm(along))
        along /= after
        b = after + 2 * SHRINK_PX
        raw = 0.5 * (b + math.sqrt(max(0.0, b * b - 8 * SHRINK_K)))  # undo PX - K / raw
        delta = (SHRINK_PX - SHRINK_K / ref) - (SHRINK_PX - SHRINK_K / raw)
        pts[top] += delta * along
        pts[bottom] -= delta * along
    return {**pl, "pts": pts}


def by_distance(solve, pl):
    first = solve(pl)
    if first is None:
        return None
    return solve(reshrink_by_distance(pl, float(np.linalg.norm(first["position"] - pl["cam"]))))


def strategies(pl):
    level = fixed_tilt(pl)
    out = {"level": level}
    tracked = fixed_tilt(pl, pl["tracked_slope"]) if np.any(pl["tracked_slope"]) else level
    pick = tracked if tracked and level and tracked["residual"] < level["residual"] else level
    out["next6 pick"] = pick
    out["next6 + fallback"] = full_pnp(pl) if pick and pick["residual"] > 1.0 else pick
    out["full PnP"] = full_pnp(pl)
    out["true slope"] = fixed_tilt(pl, pl["true_slope"])
    out["slope fit"] = slope_fit(pl, pl["tracked_slope"])
    out["true slope, by dist"] = by_distance(lambda q: fixed_tilt(q, q["true_slope"]), pl)
    out["level, by dist"] = by_distance(fixed_tilt, pl)
    out["fallback, by dist"] = by_distance(
        lambda q: (lambda pick: full_pnp(q) if pick and pick["residual"] > 1.0 else pick)(
            min([x for x in (fixed_tilt(q), fixed_tilt(q, q["tracked_slope"]) if np.any(q["tracked_slope"]) else None) if x],
                key=lambda x: x["residual"], default=None)), pl)
    return out


def evaluate(runs: list[Path], every: int = 3) -> None:
    rows = []
    for run in runs:
        for i, pl in enumerate(plates(run)):
            if i % every:
                continue
            ray = pl["truth"] - pl["cam"]
            ray /= np.linalg.norm(ray)
            to_cam = -ray[:2] / np.linalg.norm(ray[:2])
            n_h = pl["normal"][:2] / np.linalg.norm(pl["normal"][:2])
            turn = math.degrees(math.acos(np.clip(n_h @ to_cam, -1, 1)))
            for name, sol in strategies(pl).items():
                if sol is None:
                    continue
                err = sol["position"] - pl["truth"]
                ye = math.degrees(math.atan2(sol["normal"][1], sol["normal"][0]) - math.atan2(pl["normal"][1], pl["normal"][0]))
                ye = (ye + 180) % 360 - 180
                rows.append((name, pl["tilt_deg"], turn, float(err @ ray), abs(ye), sol["residual"]))
    names = list(dict.fromkeys(r[0] for r in rows))
    bins = [("level, facing (<40)", lambda tilt, turn: tilt < 1 and turn < 40), ("level, turned (40+)", lambda tilt, turn: tilt < 1 and turn >= 40),
            ("tilted 1-10", lambda tilt, turn: 1 <= tilt < 10), ("tilted 10+", lambda tilt, turn: tilt >= 10)]
    print(f"{'strategy':18s} | " + " | ".join(f"{b:^30s}" for b, _ in bins))
    print(f"{'':18s} | " + " | ".join(f"{'range cm mean/sd':>17s} {'|yaw| p50/p90':>12s}" for _ in bins))
    for name in names:
        cells = []
        for _, f in bins:
            r = np.array([(x[3], x[4]) for x in rows if x[0] == name and f(x[1], x[2])])
            cells.append(f"{r[:,0].mean()*100:+6.1f}/{r[:,0].std()*100:4.1f} n{len(r):4d} {np.median(r[:,1]):4.1f}/{np.percentile(r[:,1],90):5.1f}"
                         if len(r) else f"{'-':^30s}")
        print(f"{name:18s} | " + " | ".join(cells))


if __name__ == "__main__":
    evaluate([Path(p) for p in sys.argv[1:]])
