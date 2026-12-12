"""
Student submission template (Python).

BEFORE YOU RUN: rename this file to <id>_estimator.py, where <id> is your UT EID, e.g.
abc1234_estimator.py.

Implement `estimate(observation, context)`. It is called once per
simulation step and must return (state_estimate, context).

The state is x = [x, y, vx, vy, omega] (m, m, m/s, m/s, rad/s; omega > 0 turns
counterclockwise). The robot moves at constant speed and turn rate omega between steps; the
project writeup (Section 3) gives the equations of motion. Before propagating over a step,
add the control to the turn rate: omega <- omega + control_applied.

observation (dict):
    {
        "step": int,                          # 0-indexed step counter
        "t": float,                           # simulation time at this step (s)
        "dt": float,                          # time elapsed since the previous call (s);
                                          # on step 0: time since the prior (usually 0)
        "control_applied": float | None,       # the scalar control u actually applied to the
                                                # robot at the start of the last dt (it changes
                                                # omega: omega <- omega + u). None on step 0,
                                                # unless the first observation is offset from
                                                # the prior: then 0.0 and dt > 0
        "measurement": {
            "sensor_id": str,
            "sensor_position": [x, y],
            "range": float,                    # noisy range reading from that sensor
            "range_noise_std": float,          # known 1-sigma noise of the range sensor
        } | None,                              # None if no sensor is currently in range
        "initial_estimate": {                  # prior on the starting state; only
            "mean": [x, y, vx, vy, omega],     # present on step 0 (None afterwards)
            "std": [sx, sy, svx, svy, somega], # 1-sigma uncertainty of each state
        } | None,
    }

context: whatever you returned from the previous call (None on step 0).
    Use it to carry your filter's state estimate, covariance, or any other
    bookkeeping you need between calls. It stays in Python's memory, so it
    can be any Python object (dict, numpy arrays, a class instance, ...).

Returns:
    state_estimate: list/array of floats [x, y, vx, vy, omega] -- at least these FIVE
        entries, in this order. The harness uses all of them (position, velocity
        direction and turn rate) to choose the robot's next control action.
    context: updated context to be passed back to you next step.
"""
import numpy as np
from dataclasses import dataclass
from typing import Callable

### dataclasses & constants ###
nx, nv = 5, 3
@dataclass
class SystemInfo:
    F: Callable
    Gamma: Callable
    D: np.ndarray
    H: Callable
    Q: np.ndarray
    filter: str = "pf"
    ukf_alpha: float = 1e-3
    ukf_kappa: float = 0.0
    pf_particles: int = 5000

### measurements ###
def h(x, o):
    x, y = x[0], x[1]
    ox, oy = o[0], o[1]
    return np.sqrt((x - ox)**2 + (y - oy)**2)

def H(x, o):
    x, y = x[0], x[1]
    ox, oy = o[0], o[1]
    rho = np.sqrt((x - ox)**2 + (y - oy)**2)

    H = np.zeros(nx)
    H[0] = (x - ox) / rho
    H[1] = (y - oy) / rho

    return H.reshape(1, nx)

### dynamics ###
W_EPS = 1e-3
def _safe_w(w):
    return np.where(np.abs(w) < W_EPS, np.where(w < 0, -W_EPS, W_EPS), w)

def f(x, dt):
    x, y, xdot, ydot, w = x
    ws = _safe_w(w)
    theta = ws * dt
    s, c = np.sin(theta), np.cos(theta)
    return np.array([
        x + (s*xdot - (1-c)*ydot) / ws,
        y + ((1-c)*xdot + s*ydot) / ws,
        c*xdot - s*ydot,
        s*xdot + c*ydot,
        w
    ])

def F(x, dt):
    x, y, xdot, ydot, w = x
    w = _safe_w(w)
    theta = w * dt
    s, c = np.sin(theta), np.cos(theta)

    F_xw = (theta * (xdot * c - ydot * s) - xdot * s + ydot * (1 - c)) / w**2
    F_yw = (theta * (xdot * s + ydot * c) - xdot * (1 - c) - ydot * s) / w**2

    return np.array([
        [1, 0, s/w, -1*(1-c)/w, F_xw],
        [0, 1, (1-c)/w, s/w, F_yw],
        [0, 0, c, -s, -dt * (xdot * s + ydot * c)],
        [0, 0, s, c, dt * (xdot * c - ydot * s)],
        [0, 0, 0, 0, 1]
    ])

def Gamma(x, dt):
    x, y, xdot, ydot, w = x
    w = _safe_w(w)
    theta = w * dt
    s, c = np.sin(theta), np.cos(theta)

    C2 = (theta**2*s + 2*theta*c - 2*s) / w**3
    S2 = (-theta**2*c + 2*theta*s - 2*(1-c)) / w**3
    Gamma_xw = -(S2*xdot + C2*ydot) / 2
    Gamma_yw =  (C2*xdot - S2*ydot) / 2
    
    return np.array([
        [(1-c)/w**2, -1 * (theta - s)/w**2, Gamma_xw],
        [(theta - s)/w**2, (1-c)/w**2, Gamma_yw],
        [s/w, -1 * (1-c)/w, (-dt**2/2)*(xdot*s + ydot * c)],
        [(1-c)/w, s/w, (dt**2/2)*(xdot*c - ydot*s)],
        [0*w, 0*w, dt+0*w] # hack to allow vectorization in pf
    ])


### EKF ###
def ekf(observation, context, system:SystemInfo):
    # unpack args
    F, Gamma, D, H, Q = system.F, system.Gamma, system.D, system.H, system.Q
    dt = observation["dt"]
    x, P = context["xs"][-1].copy(), context["Ps"][-1]

    # propogation
    u = observation["control_applied"]
    if u is not None:
        x[4] += u
        Fk, Gk = F(x, dt), Gamma(x, dt)
        x = f(x, dt)
        P = Fk @ P @ Fk.T + Gk @ Q @ Gk.T

    # measurement update
    measurement = observation["measurement"]
    nu, S = None, None
    if measurement is not None:
        z, o = measurement["range"], measurement["sensor_position"]
        R = measurement["range_noise_std"]**2
        Hk = H(x, o)
        nu = z - h(x, o)
        S = Hk @ P @ Hk.T + R
        W = P @ Hk.T @ np.linalg.inv(S)
        x = x + W[:,0] * nu
        P = P - W @ S @ W.T

    return x, P, nu, S

### UKF ###
def unscented_transform(x, P, N, g, alpha=1e-3, beta=2, kappa=0):
    nx, nn = len(x), len(N)
    n = nx + nn
    lam = alpha**2 * (n + kappa) - n

    # create sigma points
    xa = np.concatenate([x, np.zeros(nn)])
    Pa = np.block([[P, np.zeros((nx, nn))], [np.zeros((nn, nx)), N]])
    S = np.sqrt(n + lam) * np.linalg.cholesky(Pa)
    X = np.vstack([xa, xa + S.T, xa - S.T])

    # push through g
    Y = np.array([g(p[:nx], p[nx:]) for p in X])

    # compute stats
    Wm = np.full(2*n + 1, 1 / (2*(n + lam)))
    Wc = Wm.copy()
    Wm[0] = lam / (n + lam)
    Wc[0] = Wm[0] + 1 - alpha**2 + beta

    y = Wm @ Y
    dX, dY = X[:, :nx] - x, Y - y
    Pyy = dY.T @ (Wc[:, None] * dY)
    Pxy = dX.T @ (Wc[:, None] * dY)
    return y, Pyy, Pxy

def ukf(observation, context, system:SystemInfo):
    F, Gamma, D, H, Q = system.F, system.Gamma, system.D, system.H, system.Q
    dt = observation["dt"]
    x, P = context["xs"][-1].copy(), context["Ps"][-1]

    # prediction
    u = observation["control_applied"]
    if u is not None:
        def f_aug(xi, v):
            xi = xi.copy()
            xi[4] += u
            return f(xi, dt) + Gamma(xi, dt) @ v
        x, P, _ = unscented_transform(x, P, Q, f_aug, alpha=system.ukf_alpha, kappa=system.ukf_kappa)

    # measurement update
    measurement = observation["measurement"]
    nu, S = None, None
    if measurement is not None:
        z, o = measurement["range"], measurement["sensor_position"]
        R = np.array([[measurement["range_noise_std"]**2]])
        zbar, S, Pxz = unscented_transform(x, P, R, lambda xi, w: h(xi, o) + w,
                                           alpha=system.ukf_alpha, kappa=system.ukf_kappa)
        nu = z - zbar
        W = Pxz @ np.linalg.inv(S)
        x = x + W @ nu
        P = P - W @ S @ W.T

    return x, P, nu, S

### Particle Filter ###
np.random.seed(42)
def pf(observation, context, system:SystemInfo, r_floor=0.1):
    num_particles = system.pf_particles
    F, Gamma, D, H, Q = system.F, system.Gamma, system.D, system.H, system.Q
    dt = observation["dt"]

    # sample initial particles
    if "X" not in context:
        context["X"] = np.random.multivariate_normal(context["xs"][-1], context["Ps"][-1], size=num_particles).T
        context["w"] = np.full(num_particles, 1/num_particles)

    X, w = context["X"].copy(), context["w"].copy()

    # propogation
    u = observation["control_applied"]
    if u is not None:
        X[4] += u
        V = np.random.multivariate_normal(np.zeros(nv), Q, size=num_particles).T
        X = f(X, dt) + np.einsum("ijk,jk->ik", Gamma(X, dt), V)
    
    # measurement
    measurement = observation["measurement"]
    nu, S = None, None
    if measurement is not None:
        z, o = measurement["range"], measurement["sensor_position"]
        R = [measurement["range_noise_std"]**2 + r_floor**2]

        # innovation & its covariance from the predicted particles (for NIS)
        Z = h(X, o)
        zhat = w @ Z
        nu = z - zhat
        S = np.array([[w @ (Z - zhat)**2 + R[0]]])

        # reweight
        logw = -0.5 * (z - Z)**2 / R + np.log(w)
        w = np.exp(logw - np.max(logw))
        w /= w.sum()

    # statistics
    x = X @ w
    dX = (X - x[:, None])
    P = (w * dX) @ dX.T

    # resample
    if 1 / np.sum(w**2) < num_particles/2:
        X = X[:, np.random.choice(num_particles, size=num_particles, p=w)]
        w = np.full(num_particles, 1/num_particles)

    context["X"], context["w"] = X, w

    return x, P, nu, S

### main ###
D = np.vstack((np.zeros((2,3)), np.eye(3)))
Q = np.diag([0.05**2, 0.05**2, 0.02**2])

system = SystemInfo(F, Gamma, D, H, Q)

def estimate(observation, context):
    # init context
    if context is None:
        prior = observation["initial_estimate"]
        context = {
            "xs": [np.array(prior["mean"])],
            "Ps": [np.diag(np.square(prior["std"]))],
            "nus": list(),
            "Ss": list()
        }
    
    # run estimator
    filters = {"ekf": ekf, "ukf": ukf, "pf": pf}
    x_hat, P, nu, S = filters[system.filter](observation, context, system)

    # update context
    context["xs"].append(x_hat)
    context["Ps"].append(P)
    context["nus"].append(nu)
    context["Ss"].append(S)


    state_estimate = x_hat
    return state_estimate, context
