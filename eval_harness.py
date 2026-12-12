import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import chi2

import mn29924_estimator as est
from run_harness import load_scenario, run_trial

TRIALS = 50
Q_SCALES = [0.5, 1.0, 1.5, 2.0, 3.0]
FILTERS = ["ekf", "ukf", "pf"]
COLORS = {"ekf": "#257de0", "ukf": "#f47230", "pf": "#00b894"}

Q_nominal = est.system.Q.copy()
GROUPS = {"Provided scenarios": Path("scenarios"), "Custom scenarios": Path("scenarios/custom")}
groups = {g: [p.stem for p in sorted(d.glob("*.json"))] for g, d in GROUPS.items()}
scenarios = {p.stem: load_scenario(p) for d in GROUPS.values() for p in sorted(d.glob("*.json"))}

SETTINGS = ["filter", "scenario", "q_scale", "ukf_alpha", "ukf_kappa", "pf_particles"]
FIELDS = SETTINGS + ["trial", "sim_seed", "success", "diverged", "steps", "rmse", "rmse_vel",
                     "rmse_omega", "mean_nis", "n_meas"]
csv_out = None  # open CSV file while simulating
saved = None    # {settings: [results]} when replotting with --from-csv

def current_settings(name):
    s = est.system
    q_scale = round(float(np.sqrt(s.Q[0, 0] / Q_nominal[0, 0])), 6)
    return (s.filter, name, q_scale, float(s.ukf_alpha), float(s.ukf_kappa), int(s.pf_particles))

def load_csv(path):
    data = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            key = (row["filter"], row["scenario"], float(row["q_scale"]), float(row["ukf_alpha"]),
                   float(row["ukf_kappa"]), int(row["pf_particles"]))
            data.setdefault(key, []).append(dict(
                success=row["success"] == "1", steps=int(row["steps"]), rmse=float(row["rmse"]),
                mean_nis=float(row["mean_nis"]), n_meas=int(row["n_meas"])))
    return data

def run_seeds(name, trials):
    """Run `trials` seeds of one scenario with the current est.system settings, saving each
    trial to the CSV (or look them up when replotting from one)."""
    key = current_settings(name)
    if saved is not None:
        return saved[key]
    sc = scenarios[name]
    results = []
    for k in range(trials):
        np.random.seed(k)
        last = {}
        def estimate(obs, ctx):  # run_trial doesn't return the context, so grab it here
            out = est.estimate(obs, ctx)
            last["ctx"] = out[1]
            return out
        sim_seed = sc["simulation"]["seed"] + k
        try:
            r = run_trial(sc, estimate, sim_seed)
        except (ValueError, np.linalg.LinAlgError):  # estimate went NaN/Inf -> count as failure
            r = {"success": False, "steps": sc["simulation"]["max_steps"], "rmse": np.inf,
                 "rmse_vel": np.inf, "rmse_omega": np.inf}
        nis = nis_values(last.get("ctx"))
        r["mean_nis"], r["n_meas"] = float(nis.mean()) if len(nis) else np.nan, len(nis)
        results.append(r)
        csv.DictWriter(csv_out, FIELDS, extrasaction="ignore").writerow(
            {**r, **dict(zip(SETTINGS, key)), "trial": k, "sim_seed": sim_seed,
             "success": int(r["success"]), "diverged": int(not np.isfinite(r["rmse"]))})
    csv_out.flush()
    return results

def nis_values(ctx):
    """NIS = nu^T S^-1 nu for every step that had a measurement."""
    if ctx is None:
        return np.array([])
    return np.array([float(np.atleast_1d(nu) @ np.linalg.solve(np.atleast_2d(S), np.atleast_1d(nu)))
                     for nu, S in zip(ctx["nus"], ctx["Ss"]) if nu is not None])

def evaluate(name, trials=TRIALS):
    """Returns (successes, mean steps, median RMSE)."""
    results = run_seeds(name, trials)
    return (sum(r["success"] for r in results),
            np.mean([r["steps"] for r in results]),
            np.nanmedian([r["rmse"] for r in results]))

def q_sweep(trials, filters):
    print(f"{'filter':<6} {'Q scale':>7}  {'scenario':<22} {'success':>8} {'steps':>7} {'RMSE':>6}")
    for filt in filters:
        est.system.filter = filt
        for s in Q_SCALES:
            est.system.Q = s**2 * Q_nominal
            rows = [evaluate(name, trials) for name in scenarios]
            for name, (ok, steps, rmse) in zip(scenarios, rows):
                print(f"{filt:<6} {s:>7}  {name:<22} {ok:>5}/{trials} {steps:>7.1f} {rmse:>6.2f}")
            ok, steps, rmse = np.array(rows).T
            # median over scenarios: one diverged EKF/UKF scenario would swamp a mean
            print(f"{filt:<6} {s:>7}  {'ALL':<22} {int(ok.sum()):>4}/{trials*len(rows)} {steps.mean():>7.1f} {np.median(rmse):>6.2f}\n")
    est.system.Q = Q_nominal

def filter_compare(trials, filters, out, nis_out):
    """Run each filter on every scenario; box-plot per-trial RMSE and per-trial mean NIS."""
    rmse, nis, n_meas = {}, {}, []  # (filter, scenario) -> per-trial values
    print(f"{'filter':<6} {'scenario':<22} {'success':>8} {'steps':>7} {'RMSE med':>9} {'NIS med':>8}")
    for filt in filters:
        est.system.filter = filt
        for name in scenarios:
            res = run_seeds(name, trials)
            r = np.array([x["rmse"] for x in res], dtype=float)
            rmse[filt, name] = r[np.isfinite(r)]  # NaN/Inf (incomplete) trials are excluded from both plots
            m = np.array([x["mean_nis"] for x in res])
            nis[filt, name] = m[np.isfinite(r) & np.isfinite(m)]
            n_meas += [x["n_meas"] for x in res if x["n_meas"]]
            ok = sum(x["success"] for x in res)
            print(f"{filt:<6} {name:<22} {ok:>5}/{trials} {np.mean([x['steps'] for x in res]):>7.1f} "
                  f"{np.median(r):>9.2f} {np.nanmedian(m):>8.2f}  ({len(r) - len(rmse[filt, name])} diverged)")

    boxplot_rows(rmse, filters, out, ylabel="Position RMSE per trial [m] (log scale)",
                 title="RMSE by filter and scenario", ymax=1e3)

    # A consistent filter has E[NIS] = 1 (scalar range measurement). The mean of n NIS values
    # then lies in chi2_n/n's 95% interval; n varies per trial, so use the median n for the band.
    n = int(np.median(n_meas))
    band = (chi2.ppf(0.025, n) / n, chi2.ppf(0.975, n) / n)
    boxplot_rows(nis, filters, nis_out, ylabel="Mean NIS per trial (log scale)",
                 title="NIS by filter and scenario",
                 ymax=1e4, ref=1.0, band=band)
    plt.show()

def boxplot_rows(data, filters, out, ylabel, title, ymax, ref=None, band=None):
    """Grouped box plot: one panel per scenario group side by side, one box per filter."""
    width = 0.8 / len(filters)
    ymin = 0.7 * min(v[v > 0].min() for v in data.values() if (v > 0).any())
    ncols = max(len(n) for n in groups.values())
    fig, axes = plt.subplots(1, len(groups), figsize=(max(8, 1.6 * ncols) * len(groups), 5),
                             sharey=True, squeeze=False)
    for ax, (group, names) in zip(axes[0], groups.items()):
        if band is not None:
            ax.axhspan(*band, color="#e5e5e5", zorder=0)
        if ref is not None:
            ax.axhline(ref, color="#666666", linewidth=1, linestyle="--", zorder=0)
        for i, filt in enumerate(filters):
            pos = np.arange(len(names)) + (i - (len(filters) - 1) / 2) * width
            ax.boxplot([data[filt, n] for n in names], positions=pos, widths=width * 0.85,
                       patch_artist=True, showfliers=True,
                       boxprops=dict(facecolor=COLORS[filt], edgecolor="#191919", linewidth=0.8),
                       medianprops=dict(color="#191919", linewidth=1.5),
                       whiskerprops=dict(color="#666666"), capprops=dict(color="#666666"),
                       flierprops=dict(marker="o", markersize=3, markerfacecolor=COLORS[filt],
                                       markeredgecolor="none", alpha=0.6))
            for x, n in zip(pos, names):  # pin off-scale trials to the top edge, labelled with their count
                if count := int((data[filt, n] > ymax).sum()):
                    ax.plot(x, ymax, "^", color=COLORS[filt], markeredgecolor="#191919",
                            markersize=8, clip_on=False, zorder=5)
                    ax.annotate(str(count), (x, ymax), xytext=(0, 6), textcoords="offset points",
                                ha="center", fontsize=9, annotation_clip=False)
            ax.plot([], [], "s", color=COLORS[filt], markersize=10, label=filt.upper())
        ax.set_xticks(np.arange(len(names)), names, rotation=20, ha="right")
        ax.set_xlim(-0.5, ncols - 0.5)  # same box widths in both panels
        ax.set_yscale("log")
        ax.set_ylim(ymin, ymax)
        ax.set_title(group, pad=20)
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0, 0].set_ylabel(ylabel)
    axes[0, 0].legend(frameon=False, ncols=len(filters), loc="upper left")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"saved {out}")

UKF_ALPHAS = [1e-3, 1e-2, 0.1, 0.5, 1.0]
UKF_KAPPAS = [0.0, 1.0, 3.0]
PF_PARTICLES = [500, 1000, 2000, 5000, 10000, 20000]

def pooled(trials):
    """Run every scenario with the current est.system settings; pool per-trial results."""
    res = [r for name in scenarios for r in run_seeds(name, trials)]
    rm = np.array([r["rmse"] for r in res], dtype=float)
    return dict(rmse=np.where(np.isfinite(rm), rm, np.nan), ok=sum(r["success"] for r in res),
                steps=np.mean([r["steps"] for r in res]), diverged=int(np.sum(~np.isfinite(rm))), n=len(res))

def param_sweep(trials, filters, out):
    """RMSE (pooled over all scenarios) vs UKF alpha/kappa and vs PF particle count."""
    panels = []  # (title, xlabel, xs, {label: [pooled results]})
    print(f"{'setting':<28} {'success':>10} {'steps':>7} {'RMSE med':>9} {'diverged':>9}")
    def row(label, p):
        print(f"{label:<28} {p['ok']:>5}/{p['n']:<4} {p['steps']:>7.1f} {np.nanmedian(p['rmse']):>9.2f} {p['diverged']:>9}")
    if "ukf" in filters:
        est.system.filter = "ukf"
        lines = {}
        for kappa in UKF_KAPPAS:
            lines[f"kappa = {kappa:g}"] = []
            for alpha in UKF_ALPHAS:
                est.system.ukf_alpha, est.system.ukf_kappa = alpha, kappa
                lines[f"kappa = {kappa:g}"].append(p := pooled(trials))
                row(f"ukf alpha={alpha:g} kappa={kappa:g}", p)
        est.system.ukf_alpha, est.system.ukf_kappa = 1e-3, 0.0
        panels.append(("UKF", "alpha", UKF_ALPHAS, lines))
    if "pf" in filters:
        est.system.filter = "pf"
        lines = {"PF": []}
        for N in PF_PARTICLES:
            est.system.pf_particles = N
            lines["PF"].append(p := pooled(trials))
            row(f"pf N={N}", p)
        est.system.pf_particles = 5000
        panels.append(("PF", "number of particles", PF_PARTICLES, lines))
    if not panels:
        print("nothing to sweep: pass --filters ukf and/or pf")
        return

    palette = list(COLORS.values())
    fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 4.5), sharey=True, squeeze=False)
    for ax, (title, xlabel, xs, lines) in zip(axes[0], panels):
        for color, (label, ps) in zip(palette, lines.items()):
            med = [np.nanmedian(p["rmse"]) for p in ps]
            lo = [np.nanpercentile(p["rmse"], 25) for p in ps]
            hi = [np.nanpercentile(p["rmse"], 75) for p in ps]
            ax.fill_between(xs, lo, hi, color=color, alpha=0.15, linewidth=0)
            ax.plot(xs, med, "-o", color=color, linewidth=2, markersize=8, label=label)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        ax.grid(color="#e5e5e5", linewidth=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if len(lines) > 1:
            ax.legend(frameon=False)
    axes[0, 0].set_ylabel("Position RMSE per trial [m] (log scale)")
    fig.suptitle(f"RMSE pooled over all {len(scenarios)} scenarios ({trials} seeds each): "
                 "median, band = 25-75%")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"saved {out}")
    plt.show()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["q", "filters", "sweep"])
    ap.add_argument("-n", "--trials", type=int, default=TRIALS)
    ap.add_argument("--filters", nargs="+", default=FILTERS, choices=FILTERS)
    ap.add_argument("-o", "--out", default="rmse_boxplot.png")
    ap.add_argument("--nis-out", default="nis_boxplot.png")
    ap.add_argument("--sweep-out", default="param_sweep.png")
    ap.add_argument("--from-csv", help="redraw tables/figures from a saved CSV instead of simulating")
    args = ap.parse_args()
    if args.from_csv:
        saved = load_csv(args.from_csv)
        args.trials = len(next(iter(saved.values())))
        args.filters = [f for f in args.filters if any(key[0] == f for key in saved)]
    else:
        Path("results").mkdir(exist_ok=True)
        # "x": never overwrite saved results; move or delete the old file to rerun
        csv_out = open(f"results/{args.mode}_n{args.trials}.csv", "x", newline="")
        csv.DictWriter(csv_out, FIELDS).writeheader()
    if args.mode == "q":
        q_sweep(args.trials, args.filters)
    elif args.mode == "sweep":
        param_sweep(args.trials, args.filters, args.sweep_out)
    else:
        filter_compare(args.trials, args.filters, args.out, args.nis_out)
