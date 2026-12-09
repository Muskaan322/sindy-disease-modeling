"""
SINDy on an SIR epidemic model (our own test, not in the paper).

Model (fractions of the population, so s + i + r = 1):
  ds/dt = -beta * s * i
  di/dt =  beta * s * i - gamma * i
  dr/dt =  gamma * i            (not needed: r = 1 - s - i)

We simulate the epidemic, give SINDy only the s(t) and i(t) data,
and check whether it finds the equations and the values of beta and gamma.
Then we add measurement noise to see where it starts to fail.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pysindy as ps
from scipy.integrate import solve_ivp

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)

BETA, GAMMA = 0.3, 0.1  # infection rate, recovery rate (R0 = 3)
X0 = [0.99, 0.01]  # 99% healthy, 1% sick at day 0
DT = 0.1  # 10 measurements per day
THRESHOLD = 0.05  # drop terms with coefficients smaller than this
NOISE_LEVELS = [0.0, 0.01, 0.05, 0.10, 0.20]  # noise std as a fraction of the data range
rng = np.random.default_rng(0)


def sir(t, x):
    s, i = x
    return [-BETA * s * i, BETA * s * i - GAMMA * i]


t = np.arange(0, 160, DT)
X = solve_ivp(sir, (t[0], t[-1]), X0, t_eval=t, rtol=1e-10, atol=1e-10).y.T

# Save the clean fake data so it can be opened in Excel
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA, exist_ok=True)
np.savetxt(
    os.path.join(DATA, "sir_fake_data.csv"),
    np.column_stack([t, X, 1 - X.sum(axis=1)]),
    delimiter=",",
    header="day,s,i,r",
    comments="",
    fmt="%.6f",
)


def fit(X_data):
    model = ps.SINDy(
        optimizer=ps.STLSQ(threshold=THRESHOLD, alpha=0.0),  # plain least squares, as in the paper's Code 1
        feature_library=ps.PolynomialLibrary(degree=2, include_bias=False),
        differentiation_method=ps.SmoothedFiniteDifference(),
    )
    model.fit(X_data, t=DT, feature_names=["s", "i"])
    return model


def estimates(model):
    """Read beta and gamma from the found coefficients.

    beta appears in both equations, so we get two estimates:
      beta_s from (s)' = -beta s i
      beta_i from (i)' =  beta s i - gamma i
    R0 uses beta_i, so that beta and gamma come from the same equation.
    """
    feats = model.get_feature_names()
    c = model.coefficients()
    beta_s = -c[0, feats.index("s i")]
    beta_i = c[1, feats.index("s i")]
    gamma = -c[1, feats.index("i")]
    return beta_s, beta_i, gamma


def pct(found, true):
    return abs(found - true) / true * 100


def correct_terms(model):
    feats = model.get_feature_names()
    c = model.coefficients() != 0
    want = np.zeros_like(c)
    want[0, feats.index("s i")] = True
    want[1, feats.index("s i")] = True
    want[1, feats.index("i")] = True
    return bool(np.all(c == want))


lines = [
    "TRUE model:",
    f"  (s)' = -{BETA} s i",
    f"  (i)' =  {BETA} s i - {GAMMA} i",
    "",
]
fig, axes = plt.subplots(1, len(NOISE_LEVELS), figsize=(4.2 * len(NOISE_LEVELS), 3.8), sharey=True)
for ax, level in zip(axes, NOISE_LEVELS):
    noise = level * (X.max(axis=0) - X.min(axis=0))
    X_noisy = X + noise * rng.standard_normal(X.shape)
    model = fit(X_noisy)
    beta_s, beta_i, gamma = estimates(model)

    lines.append(f"===== Noise = {level * 100:g}% =====")
    lines += [f"  ({n})' = {eq}" for n, eq in zip(["s", "i"], model.equations(precision=4))]
    lines.append(f"  correct terms found: {'YES' if correct_terms(model) else 'NO'}")
    lines.append(f"  beta from (s)' = {beta_s:.4f}  (true {BETA}, error {pct(beta_s, BETA):.2f}%)")
    lines.append(f"  beta from (i)' = {beta_i:.4f}  (true {BETA}, error {pct(beta_i, BETA):.2f}%)")
    lines.append(f"  gamma          = {gamma:.4f}  (true {GAMMA}, error {pct(gamma, GAMMA):.2f}%)")
    lines.append(f"  R0 = beta_i/gamma = {beta_i / gamma:.3f}  (true {BETA / GAMMA:.1f})")
    lines.append("")

    try:
        sim = model.simulate(X0, t)
    except ValueError:  # found model is unstable and blows up
        sim = np.full_like(X, np.nan)
        lines.insert(-1, "  simulation: found model BLOWS UP (unstable)")
    ax.plot(t, X_noisy[:, 1], ".", ms=1.5, color="0.6", label="data (i)")
    ax.plot(t, X[:, 1], "k-", lw=1.5, label="true i(t)")
    ax.plot(t, sim[:, 1], "r--", lw=1.5, label="SINDy i(t)")
    ax.set_title(f"noise {level * 100:g}%  |  terms {'OK' if correct_terms(model) else 'WRONG'}")
    ax.set_xlabel("day")
axes[0].set_ylabel("fraction infected")
axes[0].legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "sir_noise_test.png"), dpi=150)

text = "\n".join(lines)
print(text)
with open(os.path.join(OUT, "sir_equations.txt"), "w", encoding="utf-8") as f:
    f.write(text + "\n")
print(f"Figure saved in: {OUT}")
