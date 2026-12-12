"""
Student test harness (Python).

Runs your estimator in a closed loop with a simulated robot and reports
whether the robot reached its objective (every waypoint, in order).

    python run_harness.py                              # all scenarios in ../scenarios or ./scenarios
    python run_harness.py scenarios/default.json       # one scenario
    python run_harness.py my_a.json my_b.json --trials 10
    python run_harness.py scenarios/default.json --verbose

Options:
    --student FILE   estimator file (default: the one <id>_estimator.py in the current directory)
    --trials N       run N trials per scenario with seeds seed, seed+1, ... (default 1)
    --verbose        print the true state, your estimate and the distance to goal each step
    --plot           show a figure for the first trial of each scenario (needs matplotlib)
    --plot-dir DIR   save those figures as PNGs in DIR instead of showing them

Requires numpy (and matplotlib for --plot). Scenario files are described in SCENARIOS.md.

State vector everywhere: [x, y, vx, vy, omega]  (omega > 0 turns counterclockwise).
"""
import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SELECTION_MODES = ("nearest", "round_robin")
SLOW_CALL_SECONDS = 1.0
STATE_SIZE = 5
# True motion is integrated with RK4 using substeps no longer than this (s); the number of
# substeps for an interval dt is max(1, ceil(dt / RK4_MAX_SUBSTEP - 1e-9)). Same as grading.
RK4_MAX_SUBSTEP = 0.05
MAX_TURN_RATE_LIMIT = 4.0  # rad/s: the RK4 truth is only accurate up to about this turn rate


# ----------------------------------------------------------------------------
# Scenario loading and validation
# ----------------------------------------------------------------------------
def _require(cond, path, msg):
    if not cond:
        sys.exit(f"error: scenario {path}: {msg}")


def _vec(value, n, path, name, example):
    ok = (isinstance(value, list) and len(value) == n
          and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value))
    _require(ok, path, f"'{name}' must be a list of {n} numbers, e.g. {example}")
    return np.array(value, dtype=float)


def nominal_speed(sc):
    """Speed of the true initial velocity (the controller's nominal speed v0)."""
    return float(np.linalg.norm(np.array(sc["robot"]["initial_state"], dtype=float)[2:4]))


def scenario_warnings(sc):
    """Non-fatal warnings for scenarios the robot may be unable to finish."""
    warnings = []
    v0 = nominal_speed(sc)
    tol = float(sc["objective"]["tolerance"])
    r_min = v0 / float(sc["robot"]["max_turn_rate"])
    if tol < r_min:
        warnings.append(f"objective.tolerance ({tol:g} m) is below the minimum turning radius "
                        f"speed/max_turn_rate ({r_min:g} m): the robot may orbit a waypoint forever")
    if tol < v0 * float(sc["simulation"]["dt"]):
        warnings.append(f"objective.tolerance ({tol:g} m) is below the distance covered in one "
                        f"step speed*dt ({v0 * float(sc['simulation']['dt']):g} m)")
    return warnings


def load_scenario(path):
    path = Path(path)
    try:
        sc = json.loads(path.read_text())
    except json.JSONDecodeError as e:
        sys.exit(f"error: {path} is not valid JSON: {e}")

    for section in ("robot", "objective", "simulation", "sensors", "sensor_model"):
        _require(section in sc, path, f"missing section '{section}'")
    _require(("waypoints" in sc["objective"]) != ("position" in sc["objective"]), path,
             "'objective' needs exactly one of 'waypoints' or 'position'")
    for section, keys in {
        "robot": ("initial_state", "initial_estimate", "initial_estimate_std",
                  "max_turn_rate", "process_noise_std"),
        "objective": ("tolerance",),
        "simulation": ("dt", "max_steps", "seed"),
        "sensor_model": ("range_noise_std",),
    }.items():
        for k in keys:
            _require(k in sc[section], path, f"missing '{section}.{k}'")

    r, o, s, m = sc["robot"], sc["objective"], sc["simulation"], sc["sensor_model"]
    state = _vec(r["initial_state"], 5, path, "robot.initial_state", "[5.0, 5.0, 2.0, 0.0, 0.0]")
    _vec(r["initial_estimate"], 5, path, "robot.initial_estimate", "[6.0, 4.0, 1.8, 0.3, 0.0]")
    std = _vec(r["initial_estimate_std"], 5, path, "robot.initial_estimate_std",
               "[2.0, 2.0, 0.5, 0.5, 0.1]")
    noise = _vec(r["process_noise_std"], 3, path, "robot.process_noise_std", "[0.05, 0.05, 0.02]")
    _require(np.linalg.norm(state[2:4]) > 0, path,
             "robot.initial_state needs a nonzero velocity [vx, vy] (its magnitude is the speed)")
    _require(np.all(std > 0), path, "robot.initial_estimate_std entries must be > 0")
    _require(np.all(noise >= 0), path, "robot.process_noise_std entries must be >= 0")
    _require(r["max_turn_rate"] > 0, path, "robot.max_turn_rate must be > 0")
    _require(r["max_turn_rate"] <= MAX_TURN_RATE_LIMIT, path,
             f"robot.max_turn_rate must be <= {MAX_TURN_RATE_LIMIT:g} rad/s (the true motion is integrated "
             "numerically, which is only accurate up to about this turn rate)")
    if "waypoints" in o:
        _require(isinstance(o["waypoints"], list) and len(o["waypoints"]) >= 1, path,
                 "'objective.waypoints' must be a non-empty list of [x, y] pairs")
        for i, w in enumerate(o["waypoints"]):
            _vec(w, 2, path, f"objective.waypoints[{i}]", "[45.0, 45.0]")
    else:
        _vec(o["position"], 2, path, "objective.position", "[45.0, 45.0]")
    _require(s["dt"] > 0, path, "simulation.dt must be > 0")
    _require(s.get("initial_offset", 0.0) >= 0, path, "simulation.initial_offset must be >= 0")
    _require(s["max_steps"] >= 1, path, "simulation.max_steps must be >= 1")
    _require(o["tolerance"] > 0, path, "objective.tolerance must be > 0")
    _require(m["range_noise_std"] > 0, path, "sensor_model.range_noise_std must be > 0")
    _require(m.get("max_range") is None or m["max_range"] > 0, path,
             "sensor_model.max_range must be null (unlimited) or > 0")
    _require(m.get("selection", "nearest") in SELECTION_MODES, path,
             f"sensor_model.selection must be one of {SELECTION_MODES}")
    _require(isinstance(sc["sensors"], list) and len(sc["sensors"]) >= 1, path,
             "'sensors' must be a non-empty list")
    for i, sensor in enumerate(sc["sensors"]):
        _require("id" in sensor and "position" in sensor, path,
                 f"sensors[{i}] needs 'id' and 'position'")
        _vec(sensor["position"], 2, path, f"sensors[{i}].position", "[0.0, 0.0]")
    return sc


# ----------------------------------------------------------------------------
# Simulation (true robot + sensors).  Students never see this state directly.
# ----------------------------------------------------------------------------
def state_derivative(s, noise):
    """Equations of motion: s = [x, y, vx, vy, omega]; noise = [v_ax, v_ay, v_alpha]."""
    return np.array([s[2], s[3], -s[4] * s[3] + noise[0], s[4] * s[2] + noise[1], noise[2]])


class RobotSimulator:
    """Constant-speed, constant-turn-rate robot.

    State [x, y, vx, vy, omega]; control u is applied as omega <- omega + u; the robot limits
    the command so the true |omega| stays <= max_turn_rate. The disturbance
    v ~ N(0, diag(process_noise_std^2)) is drawn once per step and held constant over it
    (it enters vx', vy' and omega'). Integrated with RK4.
    """

    def __init__(self, sc, rng):
        self.x = np.array(sc["robot"]["initial_state"], dtype=float)
        self.q = np.array(sc["robot"]["process_noise_std"], dtype=float)
        self.max_turn_rate = float(sc["robot"]["max_turn_rate"])
        self.sensors = [(str(s["id"]), np.array(s["position"], dtype=float))
                        for s in sc["sensors"]]
        m = sc["sensor_model"]
        self.range_noise_std = float(m["range_noise_std"])
        self.max_range = m.get("max_range")
        self.selection = m.get("selection", "nearest")
        self.rng = rng
        self._rr = 0

    def limit_control(self, u):
        """The part of command u the robot can apply while keeping |omega| <= max_turn_rate."""
        target = min(max(self.x[4] + float(u), -self.max_turn_rate), self.max_turn_rate)
        return target - self.x[4]

    def step(self, u, dt):
        """Apply u (omega += u) and advance dt. Returns the (n+1, 2) positions along the way."""
        noise = self.rng.normal(0.0, self.q)  # three draws, in this order
        s = self.x.copy()
        s[4] += float(u)
        n = max(1, int(math.ceil(dt / RK4_MAX_SUBSTEP - 1e-9)))
        h = dt / n
        path = [s[:2].copy()]
        for _ in range(n):
            k1 = state_derivative(s, noise)
            k2 = state_derivative(s + 0.5 * h * k1, noise)
            k3 = state_derivative(s + 0.5 * h * k2, noise)
            k4 = state_derivative(s + h * k3, noise)
            s = s + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            path.append(s[:2].copy())
        self.x = s
        return np.array(path)

    def measure(self):
        pos = self.x[:2]
        cands = self.sensors
        if self.max_range is not None:
            cands = [s for s in cands if np.linalg.norm(s[1] - pos) <= self.max_range]
        if not cands:
            return None
        if self.selection == "nearest":
            sid, spos = min(cands, key=lambda s: np.linalg.norm(s[1] - pos))
        else:  # round_robin
            sid, spos = cands[self._rr % len(cands)]
            self._rr += 1
        rng_noisy = float(np.linalg.norm(spos - pos)) + self.rng.normal(0.0, self.range_noise_std)
        return {
            "sensor_id": sid,
            "sensor_position": spos.tolist(),
            "range": float(rng_noisy),
            "range_noise_std": self.range_noise_std,
        }


def objective_waypoints(sc):
    """The objective as a list of [x, y] arrays, visited in order."""
    o = sc["objective"]
    raw = o["waypoints"] if "waypoints" in o else [o["position"]]
    return [np.array(w, dtype=float) for w in raw]


def go_to_goal(est, goal, nominal_speed, max_turn_rate):
    """Pure-pursuit steering (the grader's control law): returns the scalar control u.

    Turn rate of the circular arc through the goal, omega_des = 2 v0 sin(e) / d, where e is the
    heading error between your estimated velocity direction and the bearing to the goal, d the
    estimated distance and v0 the nominal speed. If the goal is behind the robot (|e| >= 90 deg)
    it turns at the maximum rate. omega_des is clipped to +/- max_turn_rate and
    u = omega_des - omega_hat to +/- 2 max_turn_rate.
    """
    est = np.asarray(est, dtype=float)
    to_goal = goal - est[:2]
    dist = float(np.linalg.norm(to_goal))
    if dist < 1e-9:
        omega_des = 0.0
    else:
        heading = math.atan2(est[3], est[2])
        bearing = math.atan2(to_goal[1], to_goal[0])
        err = math.atan2(math.sin(bearing - heading), math.cos(bearing - heading))
        if math.cos(err) > 0.0:
            omega_des = 2.0 * nominal_speed * math.sin(err) / dist
        else:
            omega_des = math.copysign(max_turn_rate, err)
    omega_des = min(max(omega_des, -max_turn_rate), max_turn_rate)
    limit = 2.0 * max_turn_rate
    return min(max(omega_des - est[4], -limit), limit)


def min_distance_to_path(point, path):
    """Smallest distance from point to the polyline path (an (n, 2) array)."""
    if len(path) == 1:
        return float(np.linalg.norm(path[0] - point))
    a, b = path[:-1], path[1:]
    ab = b - a
    denom = np.einsum("ij,ij->i", ab, ab)
    t = np.where(denom > 0.0,
                 np.einsum("ij,ij->i", point - a, ab) / np.where(denom > 0.0, denom, 1.0), 0.0)
    closest = a + np.clip(t, 0.0, 1.0)[:, None] * ab
    return float(np.min(np.linalg.norm(closest - point, axis=1)))


# ----------------------------------------------------------------------------
# Student code
# ----------------------------------------------------------------------------
def find_student():
    """The single <id>_estimator.py in the current directory (not the unrenamed template)."""
    found = sorted(p for p in Path.cwd().glob("*_estimator.py") if p.name != "student_estimator.py")
    if len(found) != 1:
        sys.exit("error: expected exactly one <id>_estimator.py in the current directory "
                 f"(found {len(found)}); rename student_estimator.py to your UT EID, "
                 "e.g. abc1234_estimator.py, or pass --student FILE")
    return found[0]


def load_student(path):
    path = Path(path).resolve()
    if not path.is_file():
        sys.exit(f"error: estimator file not found: {path}")
    spec = importlib.util.spec_from_file_location("student_module", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "estimate"):
        sys.exit(f"error: {path.name} does not define estimate(observation, context)")
    return module.estimate


def check_output(out, step):
    """Validate what estimate() returned; return (state_estimate, context)."""
    if not (isinstance(out, (tuple, list)) and len(out) == 2):
        raise ValueError(f"step {step}: estimate() must return (state_estimate, context)")
    est = np.asarray(out[0], dtype=float).ravel()
    if est.size < STATE_SIZE:
        raise ValueError(f"step {step}: state_estimate needs at least {STATE_SIZE} entries "
                         f"[x, y, vx, vy, omega], got {est.size}")
    if not np.all(np.isfinite(est[:STATE_SIZE])):
        raise ValueError(f"step {step}: state_estimate contains NaN/Inf: {est[:STATE_SIZE]}")
    return est[:STATE_SIZE], out[1]


# ----------------------------------------------------------------------------
# One closed-loop trial
# ----------------------------------------------------------------------------
def run_trial(sc, estimate_fn, seed, verbose=False):
    rng = np.random.default_rng(seed)
    sim = RobotSimulator(sc, rng)
    waypoints = objective_waypoints(sc)
    n_wp = len(waypoints)
    tol = float(sc["objective"]["tolerance"])
    v0 = nominal_speed(sc)
    max_turn_rate = float(sc["robot"]["max_turn_rate"])
    dt = float(sc["simulation"]["dt"])
    max_steps = int(sc["simulation"]["max_steps"])
    prior = {"mean": [float(v) for v in sc["robot"]["initial_estimate"]],
             "std": [float(v) for v in sc["robot"]["initial_estimate_std"]]}

    # Time from the prior (t = 0) to the first observation. The robot drifts with zero
    # control (process noise only) over this interval; the estimator is told via
    # observation["dt"] and observation["control_applied"] = 0 on step 0.
    offset = float(sc["simulation"].get("initial_offset", 0.0))
    context, control, t = None, None, 0.0
    path = sim.x[None, :2].copy()
    if offset > 0:
        control = 0.0
        path = sim.step(control, offset)
        t = offset
    errors, est = [], np.array(prior["mean"])
    trace = dict(t=[], true=[sim.x.copy()], est=[], has_meas=[], path=[sim.x[:2].copy()])
    steps, success = max_steps, False

    def advance(idx, seg):
        """Skip every waypoint the TRUE path during this step came within tolerance of."""
        while idx < n_wp and min_distance_to_path(waypoints[idx], seg) <= tol:
            idx += 1
        return idx

    wp = advance(0, path)
    if wp == n_wp:
        return dict(success=True, steps=0, rmse=float("nan"), rmse_vel=float("nan"),
                    rmse_omega=float("nan"), final_error=float("nan"),
                    final_true=sim.x.copy(), trace=trace, waypoints_reached=n_wp,
                    n_waypoints=n_wp)

    for step in range(max_steps):
        measurement = sim.measure()
        observation = {
            "step": step, "t": t, "dt": offset if step == 0 else dt,
            "control_applied": control,
            "measurement": measurement,
            "initial_estimate": prior if step == 0 else None,
        }
        # JSON round trip: the estimator sees exactly the types it will see when graded.
        observation = json.loads(json.dumps(observation))

        t0 = time.perf_counter()
        out = estimate_fn(observation, context)
        elapsed = time.perf_counter() - t0
        if elapsed > SLOW_CALL_SECONDS:
            print(f"  warning: estimate() took {elapsed:.1f} s on step {step}")
        est, context = check_output(out, step)

        errors.append(est - sim.x)  # error vs truth at the same time
        trace["t"].append(t)
        trace["est"].append(est.copy())
        trace["has_meas"].append(measurement is not None)
        # The robot limits the controller's command; you are told the control actually applied.
        control = sim.limit_control(go_to_goal(est, waypoints[wp], v0, max_turn_rate))
        path = sim.step(control, dt)
        t += dt
        trace["true"].append(sim.x.copy())
        trace["path"].extend(list(path[1:]))

        if verbose:
            print(f"  step={step:4d}  true={sim.x}  est={est}  u={control:+.3f}  "
                  f"waypoint={wp + 1}/{n_wp}  "
                  f"dist_to_goal={np.linalg.norm(sim.x[:2] - waypoints[wp]):.2f}")
        wp = advance(wp, path)
        if wp == n_wp:
            steps, success = step + 1, True
            break

    e = np.array(errors)
    return dict(success=success, steps=steps,
                rmse=float(np.sqrt(np.mean(np.sum(e[:, :2] ** 2, axis=1)))),
                rmse_vel=float(np.sqrt(np.mean(np.sum(e[:, 2:4] ** 2, axis=1)))),
                rmse_omega=float(np.sqrt(np.mean(e[:, 4] ** 2))),
                final_error=float(np.linalg.norm(e[-1, :2])), final_true=sim.x.copy(),
                trace=trace, waypoints_reached=wp, n_waypoints=n_wp)


# ----------------------------------------------------------------------------
# Plotting
# ----------------------------------------------------------------------------
def plot_trial(sc, res, title, save_path=None):
    """Left: map (sensors, goal, true vs estimated path). Right: position error, velocity
    error and turn rate (true vs estimate) against time."""
    import matplotlib
    if save_path:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    tr = res["trace"]
    true, est = np.array(tr["true"]), np.array(tr["est"])
    path = np.array(tr["path"])
    has = np.array(tr["has_meas"], dtype=bool)
    waypoints = objective_waypoints(sc)
    prior = np.array(sc["robot"]["initial_estimate"], dtype=float)
    prior_std = np.array(sc["robot"]["initial_estimate_std"], dtype=float)
    max_range = sc["sensor_model"].get("max_range")

    fig = plt.figure(figsize=(13, 7))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.3, 1])
    ax = fig.add_subplot(gs[:, 0])
    for s in sc["sensors"]:
        p = np.array(s["position"], dtype=float)
        ax.plot(*p, "^", color="tab:green", ms=9, zorder=3)
        ax.annotate(str(s["id"]), p, textcoords="offset points", xytext=(6, 6))
        if max_range is not None:
            ax.add_patch(Circle(p, max_range, fill=False, ls="--", ec="tab:green", alpha=0.5))
    ax.plot([], [], "^", color="tab:green", label="sensor")
    for i, w in enumerate(waypoints):
        ax.add_patch(Circle(w, float(sc["objective"]["tolerance"]), fill=True,
                            fc="gold", ec="goldenrod", alpha=0.5))
        ax.plot(*w, "*", color="goldenrod", ms=14, zorder=3,
                label="waypoint" if i == 0 else None)
        if len(waypoints) > 1:
            ax.annotate(str(i + 1), w, textcoords="offset points", xytext=(8, -12))
    ax.add_patch(Circle(prior[:2], float(np.linalg.norm(prior_std[:2])), fill=False,
                        ls=":", ec="tab:red"))
    ax.plot(*prior[:2], "x", color="tab:red", label="prior mean (position std circle)")
    ax.plot(path[:, 0], path[:, 1], "-", color="k", lw=1.8, label="true path")
    ax.plot(est[:, 0], est[:, 1], "-", color="tab:red", lw=1.2, alpha=0.9, label="your estimate")
    ax.plot(*true[0, :2], "ko", label="true start")
    if (~has).any():
        ax.plot(true[:-1][~has, 0], true[:-1][~has, 1], ".", color="tab:orange", ms=7,
                label="no measurement", zorder=4)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    ax.set_title("Map")

    t = np.array(tr["t"])
    step_len = t[1] - t[0] if len(t) > 1 else 1.0
    err = est - true[:-1]
    panels = [
        (fig.add_subplot(gs[0, 1]), "position error (m)", np.linalg.norm(err[:, :2], axis=1), None),
        (fig.add_subplot(gs[1, 1]), "velocity error (m/s)", np.linalg.norm(err[:, 2:4], axis=1), None),
        (fig.add_subplot(gs[2, 1]), "turn rate omega (rad/s)", est[:, 4], true[:-1, 4]),
    ]
    for pax, label, y, truth in panels:
        pax.plot(t, y, "-", color="tab:red", label="estimate" if truth is not None else None)
        if truth is not None:
            pax.plot(t, truth, "-", color="k", label="true")
            pax.legend(fontsize=8)
        for tk, h in zip(t, has):
            if not h:
                pax.axvspan(tk, tk + step_len, color="tab:orange", alpha=0.2, lw=0)
        pax.set_ylabel(label); pax.grid(alpha=0.3)
    panels[0][0].set_title("Estimate error (shaded = no measurement)")
    panels[-1][0].set_xlabel("time (s)")
    fig.suptitle(title)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300)
        plt.close(fig)
        print(f"  saved {save_path}")

# ----------------------------------------------------------------------------
def find_scenarios(args):
    if not args:
        for cand in (Path("scenarios"), HERE / "scenarios", HERE.parent / "scenarios"):
            if cand.is_dir():
                args = [str(cand)]
                break
        else:
            sys.exit("error: no scenarios given and no scenarios/ folder found")
    files = []
    for a in args:
        p = Path(a)
        if p.is_dir():
            files += sorted(p.glob("*.json"))
        elif p.is_file():
            files.append(p)
        else:
            sys.exit(f"error: scenario not found: {a}")
    if not files:
        sys.exit("error: no .json scenario files found")
    return files


def main():
    ap = argparse.ArgumentParser(description="Student estimator test harness")
    ap.add_argument("scenarios", nargs="*", help="scenario .json files and/or folders")
    ap.add_argument("--student")
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--plot-dir")
    args = ap.parse_args()
    do_plot = args.plot or args.plot_dir is not None
    if do_plot:
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            sys.exit("error: plotting needs matplotlib (pip install matplotlib)")
        if args.plot_dir:
            Path(args.plot_dir).mkdir(parents=True, exist_ok=True)

    estimate_fn = load_student(args.student or find_student())
    rows, all_ok = [], True
    for path in find_scenarios(args.scenarios):
        sc = load_scenario(path)
        print(f"\n=== {path.name}: {sc.get('description', '')}")
        for warning in scenario_warnings(sc):
            print(f"  warning: {warning}")
        results = []
        for k in range(args.trials):
            seed = int(sc["simulation"]["seed"]) + k
            res = run_trial(sc, estimate_fn, seed, verbose=args.verbose)
            results.append(res)
            if do_plot and k == 0:
                title = (f"{path.stem} (seed {seed}): "
                         f"{'SUCCESS' if res['success'] else 'TIMEOUT'} in {res['steps']} steps")
                save = str(Path(args.plot_dir) / f"{path.stem}.png") if args.plot_dir else None
                plot_trial(sc, res, title, save)
            if np.isnan(res["rmse"]):  # the objective was already met before the first step
                errors_text = "RMS error: n/a (no steps taken)"
            else:
                errors_text = (f"RMS error: position {res['rmse']:.2f} m, velocity {res['rmse_vel']:.2f} m/s, "
                               f"omega {res['rmse_omega']:.3f} rad/s")
            print(f"Trial {k} (seed {seed}): {'SUCCESS' if res['success'] else 'TIMEOUT'} "
                  f"in {res['steps']} steps "
                  f"({res['waypoints_reached']}/{res['n_waypoints']} waypoints), "
                  f"{errors_text}, final true state={res['final_true']}")
        ok = sum(r["success"] for r in results)
        all_ok &= ok == len(results)
        rmses = [r["rmse"] for r in results if not np.isnan(r["rmse"])]
        rows.append((path.name, ok, len(results),
                     np.mean([r["steps"] for r in results]),
                     np.mean(rmses) if rmses else float("nan")))

    if args.plot and not args.plot_dir:
        import matplotlib.pyplot as plt
        plt.show()

    print("\nSummary")
    print(f"  {'scenario':<28} {'success':>9} {'avg steps':>10} {'avg RMSE (m)':>13}")
    for name, ok, n, steps, rmse in rows:
        rmse_text = "n/a" if np.isnan(rmse) else f"{rmse:.2f}"
        print(f"  {name:<28} {f'{ok}/{n}':>9} {steps:>10.1f} {rmse_text:>13}")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
