"""
Re-run of the Lorenz example (Section 4.2) from:
Brunton, Proctor & Kutz (2016), "Discovering governing equations from data:
Sparse identification of nonlinear dynamical systems", PNAS.

Settings taken from the paper (page 12 of the arXiv version):
  sigma = 10, rho = 28, beta = 8/3
  initial condition [x, y, z] = [-8, 7, 27]
  data from t = 0 to t = 100, time step 0.001
  library: polynomials up to degree 5
  noise added to the derivatives, eta = 0.01 and eta = 10 (variance)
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

SIGMA, RHO, BETA = 10.0, 28.0, 8.0 / 3.0
X0 = [-8.0, 7.0, 27.0]
DT = 0.001
THRESHOLD = 0.025  # sparsity knob (lambda) used in the authors' code
rng = np.random.default_rng(0)


def lorenz(t, s):
    x, y, z = s
    return [SIGMA * (y - x), x * (RHO - z) - y, x * y - BETA * z]


# 1. Make the data (same as the paper)
t = np.arange(0, 100, DT)
sol = solve_ivp(lorenz, (t[0], t[-1]), X0, t_eval=t, rtol=1e-12, atol=1e-12)
X = sol.y.T
X_dot_true = np.array([lorenz(0, s) for s in X])

# True coefficients, in PySINDy's library order, for comparison
names = ["x", "y", "z"]
true_terms = [
    {"x": -SIGMA, "y": SIGMA},
    {"x": RHO, "y": -1.0, "x z": -1.0},
    {"z": -BETA, "x y": 1.0},
]


def fit(eta):
    """Fit SINDy with Gaussian noise of variance eta added to the derivatives."""
    X_dot = X_dot_true + np.sqrt(eta) * rng.standard_normal(X_dot_true.shape)
    model = ps.SINDy(
        optimizer=ps.STLSQ(threshold=THRESHOLD, alpha=0.0),  # plain least squares, as in Code 1
        feature_library=ps.PolynomialLibrary(degree=5),
    )
    model.fit(X, t=DT, x_dot=X_dot, feature_names=names)
    return model


def simulate(model, x0, t_eval):
    """Integrate the identified equations (much faster than model.simulate)."""
    powers = model.feature_library.powers_
    coefs = model.coefficients()
    keep = np.any(coefs != 0, axis=0)
    powers, coefs = powers[keep], coefs[:, keep]

    def rhs(_, s):
        return coefs @ np.prod(s ** powers, axis=1)

    out = solve_ivp(rhs, (t_eval[0], t_eval[-1]), x0, t_eval=t_eval, rtol=1e-10, atol=1e-10)
    sim = np.full((len(t_eval), len(x0)), np.nan)
    sim[: out.y.shape[1]] = out.y.T
    return sim


def max_coef_error_percent(model):
    feats = model.get_feature_names()
    coefs = model.coefficients()
    worst = 0.0
    for row, terms in enumerate(true_terms):
        for term, true_val in terms.items():
            found = coefs[row, feats.index(term)]
            worst = max(worst, abs(found - true_val) / abs(true_val) * 100)
    return worst


def n_wrong_terms(model):
    feats = model.get_feature_names()
    coefs = model.coefficients()
    wrong = 0
    for row, terms in enumerate(true_terms):
        for j, f in enumerate(feats):
            if (coefs[row, j] != 0) != (f in terms):
                wrong += 1
    return wrong


report = []
models = {}
for eta in [0.01, 10.0]:
    m = fit(eta)
    models[eta] = m
    report.append(f"===== Noise eta = {eta} =====")
    report += [f"  ({n})' = {eq}" for n, eq in zip(names, m.equations(precision=4))]
    report.append(f"  wrong terms (missing or extra): {n_wrong_terms(m)}")
    report.append(f"  largest coefficient error: {max_coef_error_percent(m):.4f} %")
    report.append("")

report.append("TRUE equations:")
report.append(f"  (x)' = {-SIGMA} x + {SIGMA} y")
report.append(f"  (y)' = {RHO} x - 1 y - 1 x z")
report.append(f"  (z)' = {-BETA:.4f} z + 1 x y")
text = "\n".join(report)
print(text)
with open(os.path.join(OUT, "lorenz_equations.txt"), "w", encoding="utf-8") as f:
    f.write(text + "\n")

# 2. Figure like the paper's Fig. 4: true vs identified attractor (t = 0..20)
t_short = np.arange(0, 20, DT)
X_short = X[: len(t_short)]
fig = plt.figure(figsize=(15, 5))
panels = [("Full simulation (true)", X_short)]
for eta in [0.01, 10.0]:
    panels.append((f"Identified system, eta = {eta}", simulate(models[eta], X0, t_short)))
for i, (title, data) in enumerate(panels, 1):
    ax = fig.add_subplot(1, 3, i, projection="3d")
    ax.plot(data[:, 0], data[:, 1], data[:, 2], lw=0.5)
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig4_attractor.png"), dpi=150)

# 3. Figure like the paper's Fig. 5: x(t) and y(t), true vs identified
fig, axes = plt.subplots(2, 2, figsize=(12, 6), sharex=True)
for col, eta in enumerate([0.01, 10.0]):
    sim = panels[col + 1][1]
    for row, k in enumerate([0, 1]):
        ax = axes[row, col]
        ax.plot(t_short, X_short[:, k], "k-", lw=1, label="true")
        ax.plot(t_short, sim[:, k], "r--", lw=1, label="SINDy")
        ax.set_ylabel(names[k])
        ax.set_title(f"eta = {eta}" if row == 0 else "")
        ax.legend(loc="upper right")
axes[1, 0].set_xlabel("Time")
axes[1, 1].set_xlabel("Time")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig5_timeseries.png"), dpi=150)

# 4. Figure like the paper's Fig. 6: error vs time for growing noise
fig, ax = plt.subplots(figsize=(7, 4.5))
for eta in [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0]:
    sim = simulate(fit(eta), X0, t_short)
    err = np.linalg.norm(sim - X_short, axis=1)
    ax.semilogy(t_short, err + 1e-12, label=f"eta = {eta}")
ax.set_xlabel("Time")
ax.set_ylabel("Error")
ax.set_title("Error vs time for growing noise (paper Fig. 6)")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig6_error_vs_noise.png"), dpi=150)

print(f"\nFigures saved in: {OUT}")
