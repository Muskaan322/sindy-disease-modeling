"""
Structural vs practical identifiability of the SIR model.

  Structural: with PERFECT data, do the equations allow only one beta and one gamma?
  Practical:  with REAL data (noisy, short), can we actually find them?

Model (fractions):  ds/dt = -beta*s*i,   di/dt = beta*s*i - gamma*i
Measured: i only (people currently sick).

Steps:
  1. Structural: remove s by algebra. The equation left has only i, beta and gamma.
  2. Structural, missed cases: we measure y = k*i with k unknown.
  3. Practical, simulated data: profile likelihood with 10, 20, 30 and 160 days of data.
  4. Practical, real flu data (1978): first 5, 6, 7 days and all 14 days.
  5. Italy COVID-19, cases only: what a fixed-rate SIR model does with early data.

Profile likelihood: fix beta at one value, refit everything else, note the error, and
repeat for many values. A clear lowest point = beta can be found. A flat curve = it cannot.

Background: A. Alsammani, "A Tutorial on Symbolic Structural Identifiability Analysis of
ODE Models in Julia", Bulletin of Mathematical Biology 88, 212 (2026), arXiv:2605.18910.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sympy as sp
from scipy.integrate import odeint
from scipy.optimize import least_squares
from scipy.stats import chi2, f as f_dist

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)

BETA, GAMMA, I0 = 0.3, 0.1, 0.01  # simulated epidemic, same as part 2
NOISE = 0.01  # noise std as a fraction of the peak
SIM_DAYS = [10, 20, 30, 160]
N_FLU, FLU_DAYS = 763, [5, 6, 7, 14]
N_ITALY, GAMMA_ITALY = 60_000_000, 0.0360  # gamma from the recovery data (part 3)
CONFIDENCE = 0.95
LOW, HIGH = np.log([1e-3, 1e-3, 1e-8]), np.log([50, 50, 0.4])  # limits for beta, gamma, i0
SHADES = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]  # light to dark = less to more data
rng = np.random.default_rng(0)
lines = []


def log(text=""):
    print(text)
    lines.append(text)


def simulate(beta, gamma, i0, t, s0=None):
    """SIR solved for (s, log i), which stays stable when i is tiny."""
    def rhs(x, _):
        return [-beta * x[0] * np.exp(x[1]), beta * x[0] - gamma]

    s0 = 1 - i0 if s0 is None else s0
    return np.exp(odeint(rhs, [s0, np.log(i0)], t, rtol=1e-8, atol=1e-10, mxstep=5000)[:, 1])


def refit(t, y, scale, start, fixed=None):
    """Least squares for log(beta, gamma, i0). fixed=(index, value) holds one of them."""
    free = [n for n in range(3) if fixed is None or n != fixed[0]]

    def full(p):
        q = np.empty(3)
        q[free] = p
        if fixed is not None:
            q[fixed[0]] = fixed[1]
        return q

    def residual(p):
        return np.nan_to_num(scale(simulate(*np.exp(full(p)), t)) - scale(y), nan=1e3, posinf=1e3, neginf=-1e3)

    p0 = np.clip(np.asarray(start)[free], LOW[free] + 1e-6, HIGH[free] - 1e-6)
    fit = least_squares(residual, p0, bounds=(LOW[free], HIGH[free]), max_nfev=200)
    return 2 * fit.cost, full(fit.x)


def best_fit(t, y, scale):
    growth = max(np.log(y[2] / y[0]) / (t[2] - t[0]), 0.02)
    starts = [np.log([growth + g, g, y[0]]) for g in (0.03, 0.1, 0.3, 1.0, 5.0)]
    return min((refit(t, y, scale, p) for p in starts), key=lambda r: r[0])


def profile(t, y, scale, index, best, rise):
    """Error for many fixed values, walking away from the best fit in both directions."""
    points = [(best[1][index], *best)]
    for sign, room in ((1, HIGH[index] - best[1][index]), (-1, best[1][index] - LOW[index])):
        start, step, moved = best[1], 1e-3, 0
        while moved < room:  # small steps near the best fit, then up to 8% each
            moved, step = min(moved + step, room), min(step * 1.5, 0.08)
            value = best[1][index] + sign * moved
            err, start = refit(t, y, scale, start, (index, value))
            points.append((value, err, start))
            if rise(err, best[0]) > 5:  # far outside the range: stop here
                break
    points.sort(key=lambda q: q[0])
    return np.array([q[0] for q in points]), np.array([q[1] for q in points]), np.exp([q[2] for q in points])


def analyse(t, y, scale, sigma=None):
    """Best fit and 95% range of beta and gamma. sigma = noise std, if it is known."""
    best = best_fit(t, y, scale)
    result = {"fit": np.exp(best[1]), "rmse": np.sqrt(best[0] / len(t))}
    dof = len(t) - 3

    def rise_in_error(err, lowest):
        """1 = edge of the 95% range."""
        if sigma is not None:
            return (err - lowest) / sigma**2 / chi2.ppf(CONFIDENCE, 1)
        # noise level unknown: F test, which allows for very few data points
        return (err / lowest - 1) * dof / f_dist.ppf(CONFIDENCE, 1, dof)

    for index, name in enumerate(["beta", "gamma"]):
        x, err, pars = profile(t, y, scale, index, best, rise_in_error)
        rise = rise_in_error(err, err.min())
        root = np.sqrt(np.maximum(rise, 0))  # close to a straight line, so easy to interpolate
        inside = np.flatnonzero(rise <= 1)
        a, b = inside[0], inside[-1]
        low = -np.inf if a == 0 else np.interp(1, [root[a], root[a - 1]], [x[a], x[a - 1]])
        high = np.inf if b == len(x) - 1 else np.interp(1, [root[b], root[b + 1]], [x[b], x[b + 1]])
        result[name] = {
            "x": np.exp(x),
            "rise": rise,  # above 1 = outside the 95% range
            "low": np.exp(low),
            "high": np.exp(high),
            "difference": pars[inside, 0] - pars[inside, 1],
        }
    return result


def show(r):
    low = "no lower limit" if r["low"] == 0 else f"{r['low']:.3f}"
    high = "no upper limit" if np.isinf(r["high"]) else f"{r['high']:.3f}"
    return f"[{low}, {high}]"


# 1. Structural identifiability: remove s
log("=" * 70)
log("STRUCTURAL vs PRACTICAL IDENTIFIABILITY OF THE SIR MODEL")
log("=" * 70)
beta, gamma, k, s, i = sp.symbols("beta gamma k s i", positive=True)
ds, di = -beta * s * i, beta * s * i - gamma * i
y0, y1, y2 = sp.symbols("y y' y''")


def derivatives(output):
    d1 = sp.diff(output, s) * ds + sp.diff(output, i) * di
    return output, d1, sp.diff(d1, s) * ds + sp.diff(d1, i) * di


def io_equation(output):
    """Equation with only the measured y: write s and i with y and y', put them into y''."""
    o0, o1, o2 = derivatives(output)
    sol = sp.solve([o0 - y0, o1 - y1], [s, i], dict=True)[0]
    eq = sp.expand(sp.simplify((y2 - o2.subs(sol)) * y0))
    values = dict(zip([y0, y1, y2], derivatives(output)))
    assert sp.simplify(eq.subs(values, simultaneous=True)) == 0
    return sp.Poly(eq, y0, y1, y2)


log("\nSTEP 1: STRUCTURAL, i IS MEASURED (y = i)")
eq = io_equation(i)
c1, c2 = eq.coeff_monomial(y0**2 * y1), eq.coeff_monomial(y0**3)
log(f"  Equation without s:  {eq.as_expr()} = 0")
log(f"  Its coefficients:    {c1}  and  {c2}")
log(f"  The first gives beta, the second / the first gives gamma: one answer each -> STRUCTURALLY IDENTIFIABLE")

log("\nSTEP 2: STRUCTURAL, MISSED CASES (y = k*i, k and the starting values unknown)")
eq = io_equation(k * i)
c1, c2 = eq.coeff_monomial(y0**2 * y1), eq.coeff_monomial(y0**3)
log(f"  Its coefficients:    {c1}  and  {c2}")
log(f"  The second / the first still gives gamma, but only the ratio beta/k is known -> beta is NOT IDENTIFIABLE")
t = np.arange(0, 161.0)
one = 0.5 * simulate(BETA, GAMMA, I0, t)
two = 1.0 * simulate(2 * BETA, GAMMA, I0 / 2, t, s0=(1 - I0) / 2)
log(f"  Check: beta = {BETA} with k = 0.5, and beta = {2 * BETA} with k = 1 and half the starting s and i,")
log(f"  give the same measured curve (largest difference {np.abs(one - two).max() / one.max():.0e} of the peak).")

# 3. Practical identifiability, simulated data
true = simulate(BETA, GAMMA, I0, t)
sigma = NOISE * true.max()
data = np.clip(true + sigma * rng.standard_normal(len(t)), 1e-4, None)
log(f"\nSTEP 3: PRACTICAL, SIMULATED DATA (true beta = {BETA}, gamma = {GAMMA}, noise {NOISE:.0%} of the peak)")
log(f"  Peak on day {t[true.argmax()]:.0f}. Ranges are {CONFIDENCE:.0%} profile likelihood ranges.")
table, sim = [], {}
for days in SIM_DAYS:
    use = t < days
    sim[days] = r = analyse(t[use], data[use], lambda x: x, sigma)
    d = r["beta"]["difference"]
    log(f"  first {days:3d} days: beta {show(r['beta'])}  gamma {show(r['gamma'])}  beta - gamma [{d.min():.3f}, {d.max():.3f}]")
    table.append(["simulated", days, *r["fit"][:2], show(r["beta"]), show(r["gamma"])])

# 4. Practical identifiability, flu data
flu = pd.read_csv(os.path.join(ROOT, "4_real_flu_school_1978", "data", "flu_boarding_school_1978.csv"))
t_flu, y_flu = flu["day"].to_numpy(float), flu["in_bed"].to_numpy(float) / N_FLU
log("\nSTEP 4: PRACTICAL, FLU 1978 (boys in bed; peak on day 5, the 6th data point)")
flu_results = {}
for days in FLU_DAYS:
    flu_results[days] = r = analyse(t_flu[:days], y_flu[:days], lambda x: x)
    b, g, _ = r["fit"]
    log(f"  first {days:2d} days: beta = {b:.2f} {show(r['beta'])}  gamma = {g:.2f} {show(r['gamma'])}  error {r['rmse'] * N_FLU:.0f} boys/day")
    table.append(["flu 1978", days, b, g, show(r["beta"]), show(r["gamma"])])
log(f"  All 14 days: R0 = {b / g:.2f}  (SINDy in part 4: 3.54, published: 3.89)")

# 5. Italy, cases only
raw = pd.read_csv(os.path.join(ROOT, "3_real_covid_italy", "data", "italy_covid_national.csv"))
raw["date"] = pd.to_datetime(raw["data"]).dt.normalize()
cases = raw.set_index("date").loc["2020-02-26":"2020-03-15", "totale_positivi"].astype(float)
y_it, t_it = cases.to_numpy() / N_ITALY, np.arange(len(cases), dtype=float)
err, p = best_fit(t_it, y_it, np.log)
b, g, _ = np.exp(p)
err_fixed, p_fixed = refit(t_it, y_it, np.log, np.log([0.2, GAMMA_ITALY, y_it[0]]), (1, np.log(GAMMA_ITALY)))
half = len(t_it) // 2
early, late = np.polyfit(t_it[:half], np.log(y_it[:half]), 1)[0], np.polyfit(t_it[half:], np.log(y_it[half:]), 1)[0]
log("\nSTEP 5: ITALY COVID-19, CASES ONLY (26 Feb - 15 Mar 2020)")
log(f"  Best fit: beta = {b:.2f}, gamma = {g:.2f}  <- not realistic (gamma from recovery data: {GAMMA_ITALY})")
log(f"  Only the difference is sensible: beta - gamma = {b - g:.3f} per day")
log(f"  Growth slowed from {early:.3f} to {late:.3f} per day while s stayed above 99.9%.")
log("  A fixed-rate SIR model can only slow down by using up s, so it needs a huge beta.")
log(f"  With gamma = {GAMMA_ITALY} from the recovery data: beta = {np.exp(p_fixed[0]):.3f}")
log(f"  (typical error {np.sqrt(err_fixed / len(t_it)):.0%} instead of {np.sqrt(err / len(t_it)):.0%}: the fit is worse, the rates are realistic)")
log("  Two problems together: s hardly changes (practical identifiability), and the real")
log("  rates were changing (the model is too simple).")
table.append(["Italy, cases only", len(t_it), b, g, "", ""])

pd.DataFrame(table, columns=["data", "days", "beta", "gamma", "beta 95% range", "gamma 95% range"]).round(4).to_csv(
    os.path.join(OUT, "identifiability_table.csv"), index=False)
with open(os.path.join(OUT, "identifiability_results.txt"), "w", encoding="utf-8") as file:
    file.write("\n".join(lines) + "\n")


# Figures
def plot_profiles(results, limits, ticks, title, filename, truth=None):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, name in zip(axes, ["beta", "gamma"]):
        for color, (days, r) in zip(SHADES, results.items()):
            ax.plot(r[name]["x"], r[name]["rise"], color=color, lw=2, label=f"first {days} days")
        ax.axhline(1, color="0.45", lw=1, ls="--")
        if truth is not None:
            ax.axvline(truth[name], color="0.45", lw=1, ls=":")
            ax.text(truth[name], 3.05, f"true {name}", ha="center", va="bottom", color="0.3", fontsize=9)
        ax.set_xscale("log")
        ax.set_xticks(ticks[name], [f"{v:g}" for v in ticks[name]])
        ax.minorticks_off()
        ax.set_xlim(*limits[name])
        ax.set_ylim(0, 3)
        ax.set_xlabel(f"{name} (per day, log scale)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("rise in error (1 = 95% limit)")
    axes[0].text(limits["beta"][0] * 1.05, 1.04, "95% limit", color="0.3", fontsize=9)
    fig.suptitle(title)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="lower center", ncol=len(results))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(os.path.join(OUT, filename), dpi=150)


plot_profiles(sim, {"beta": (0.1, 3), "gamma": (0.005, 3)},
              {"beta": [0.1, 0.3, 1, 3], "gamma": [0.01, 0.1, 1]},
              "Simulated SIR: same equations, more data. Narrow valley = can be found",
              "profile_simulated.png", {"beta": BETA, "gamma": GAMMA})
plot_profiles(flu_results, {"beta": (0.7, 10), "gamma": (0.005, 10)},
              {"beta": [1, 2, 5, 10], "gamma": [0.01, 0.1, 1, 10]},
              "Flu 1978: early days only vs the full outbreak", "profile_flu.png")
print(f"\nResults saved in: {OUT}")
