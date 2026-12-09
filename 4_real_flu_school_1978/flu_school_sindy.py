"""
SINDy on REAL data: influenza outbreak in an English boarding school, 1978.

Data: 763 boys, 14 days. Two numbers per day:
  I = boys in bed (sick)
  C = boys convalescent (out of bed, getting better)
Source: "Influenza in a boarding school", British Medical Journal (1978), via the
R package 'outbreaks' (dataset influenza_england_1978_school).

SIR model (fractions: s = S/N, i = I/N):
  ds/dt = -beta * s * i
  di/dt =  beta * s * i - gamma * i

Problem: s (healthy boys) is never measured.
Trick: everyone who is not in bed and not healthy has left bed, so
  s = 1 - i - gamma * j        where j(t) = running total (integral) of i
Putting this into di/dt gives an equation with ONLY i and j:
  di/dt = a*i + b*i^2 + c*i*j      a = beta - gamma,  b = -beta,  c = -beta*gamma
So SINDy can work on the library [i, i^2, i*j] using the in-bed data alone.

We fit it two ways with SINDy's algorithm (STLSQ, the paper's Code 1):
  1. derivative form:  di/dt from the data
  2. integral form ("weak SINDy"): integrate both sides, no derivatives needed.
     Better for small, rough data.
Then: beta = -b, gamma = c / b, R0 = beta / gamma.
Built-in check: the free coefficient a should equal beta - gamma.

The convalescent (C) data is not used: boys move from bed to convalescent with a
delay of a day or two, which this simple model does not include.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pysindy as ps
from scipy.integrate import cumulative_trapezoid, solve_ivp

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)

N = 763  # boys in the school
THRESHOLD = 0.05  # SINDy sparsity knob
TERMS = ["i", "i^2", "i*j"]
lines = []


def log(text=""):
    print(text)
    lines.append(text)


def stlsq(A, y):
    """SINDy's sparse regression (sequential thresholded least squares)."""
    opt = ps.STLSQ(threshold=THRESHOLD, alpha=0.0)  # plain least squares, as in the paper's Code 1
    opt.fit(A, y.reshape(-1, 1))
    return opt.coef_[0]


def integral(x):
    return cumulative_trapezoid(x, t, initial=0)


def simulate(beta, gamma, t_eval):
    def rhs(_, x):
        s, i = x
        return [-beta * s * i, beta * s * i - gamma * i]

    return solve_ivp(rhs, (0, t[-1]), [1 - I[0] / N, I[0] / N], t_eval=t_eval, rtol=1e-8).y * N


# Data
df = pd.read_csv(os.path.join(HERE, "data", "flu_boarding_school_1978.csv"))
t = df["day"].to_numpy(dtype=float)
I = df["in_bed"].to_numpy(dtype=float)
i = I / N
j = integral(i)
library = np.column_stack([i, i**2, i * j])

log("=" * 62)
log("INFLUENZA, BOARDING SCHOOL 1978: SINDy ANALYSIS")
log("=" * 62)
log(f"Boys: {N},  days: {len(t)},  peak in bed: {I.max():.0f} on day {t[I.argmax()]:.0f}")
log("Library (using in-bed data only): " + ", ".join(TERMS))

results = {}
for form in ["derivative", "integral"]:
    if form == "derivative":
        coef = stlsq(library, np.gradient(i, t))  # di/dt = a i + b i^2 + c i j
    else:
        lib_int = np.column_stack([integral(col) for col in library.T])
        coef = stlsq(lib_int, i - i[0])  # i(t) - i(0) = a*int(i) + b*int(i^2) + c*int(i j)
    a, b, cc = coef
    beta, gamma = -b, cc / b
    results[form] = (beta, gamma)
    eq = "  ".join(f"{v:+.4f} {n}" for v, n in zip(coef, TERMS) if v != 0)
    log("")
    log(f"{form.upper()} FORM")
    log(f"  (i)' = {eq}")
    log(f"  beta  = -b    = {beta:.3f} per day")
    log(f"  gamma = c / b = {gamma:.3f} per day  ->  average time in bed {1 / gamma:.1f} days")
    log(f"  R0    = beta / gamma = {beta / gamma:.2f}")
    log(f"  check: a = {a:.3f},  beta - gamma = {beta - gamma:.3f}  (should be equal)")

# Final model: integral form (more robust with only 14 rough points)
beta, gamma = results["integral"]
sim_days = simulate(beta, gamma, t)
t_fine = np.linspace(0, t[-1], 300)
sim = simulate(beta, gamma, t_fine)
log("")
log("FINAL MODEL (integral form)")
log(f"  beta = {beta:.3f},  gamma = {gamma:.3f},  R0 = {beta / gamma:.2f}")
log(f"  Average error in bed: {np.abs(sim_days[1] - I).mean():.1f} boys per day")
log(f"  Peak in bed: model {sim[1].max():.0f} on day {t_fine[sim[1].argmax()]:.1f},  data {I.max():.0f} on day {t[I.argmax()]:.0f}")
log(f"  Boys who got sick in total (model): {sim[0][0] - sim[0][-1]:.0f} of {N}")

# Table for hand-written notes
table = pd.DataFrame({
    "day": t.astype(int),
    "I (in bed)": I.astype(int),
    "J = running total of I": integral(I).round(1),
    "dI/dt": np.gradient(I, t),
})
log("")
log("TABLE FOR HAND CALCULATION")
log("  J: trapezoid rule, J(t) = J(t-1) + (I(t-1) + I(t)) / 2")
log("  dI/dt: (I tomorrow - I yesterday) / 2")
log(table.to_string(index=False))
table.to_csv(os.path.join(OUT, "flu_table.csv"), index=False)

with open(os.path.join(OUT, "flu_results.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")

# Figure
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(t, I, "ro", label="data: in bed (I)")
ax.plot(t_fine, sim[1], "r-", label="SINDy model: I")
ax.plot(t_fine, sim[0], "g--", label="SINDy model: S (healthy, not measured)")
ax.set_xlabel("day (day 0 = 22 Jan 1978)")
ax.set_ylabel("number of boys")
ax.set_title(f"Flu in a boarding school, 1978  |  R0 = {beta / gamma:.2f}")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "flu_fit.png"), dpi=150)
print(f"\nResults saved in: {OUT}")
