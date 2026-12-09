"""
The paper's own algorithm ("Code 1", page 6, MATLAB), translated line by line
into Python with only NumPy. No PySINDy.

MATLAB (from the paper)                      Python (this file)
-----------------------------------------    ---------------------------------
Xi = Theta\\dXdt;                             Xi = lstsq(Theta, dXdt)
for k=1:10                                   for k in range(10):
  smallinds = (abs(Xi)<lambda);                smallinds = abs(Xi) < lam
  Xi(smallinds)=0;                             Xi[smallinds] = 0
  for ind = 1:n                                for ind in range(n):
    biginds = ~smallinds(:,ind);                 biginds = ~smallinds[:, ind]
    Xi(biginds,ind) = Theta(:,biginds)\\dXdt(:,ind);   Xi[biginds, ind] = lstsq(...)
"""
from itertools import combinations_with_replacement

import numpy as np
from scipy.integrate import solve_ivp

SIGMA, RHO, BETA = 10.0, 28.0, 8.0 / 3.0
X0 = [-8.0, 7.0, 27.0]
DT = 0.001
LAMBDA = 0.025
ETA = 0.01  # noise variance on the derivatives
NAMES = ["x", "y", "z"]


def lorenz(t, s):
    x, y, z = s
    return [SIGMA * (y - x), x * (RHO - z) - y, x * y - BETA * z]


def pool_data(X, max_degree):
    """Build Theta(X): columns 1, x, y, z, x^2, xy, ..., z^5 (paper Eq. 23)."""
    cols, names = [np.ones(len(X))], ["1"]
    for degree in range(1, max_degree + 1):
        for combo in combinations_with_replacement(range(X.shape[1]), degree):
            cols.append(np.prod(X[:, combo], axis=1))
            names.append(" ".join(NAMES[i] for i in combo))
    return np.column_stack(cols), names


def sparsify_dynamics(Theta, dXdt, lam, n):
    """Paper's Code 1: sequential thresholded least squares."""
    Xi = np.linalg.lstsq(Theta, dXdt, rcond=None)[0]  # initial guess: least squares
    for _ in range(10):
        smallinds = np.abs(Xi) < lam  # find small coefficients
        Xi[smallinds] = 0  # and threshold
        for ind in range(n):  # n is state dimension
            biginds = ~smallinds[:, ind]
            # regress dynamics onto remaining terms to find sparse Xi
            Xi[biginds, ind] = np.linalg.lstsq(Theta[:, biginds], dXdt[:, ind], rcond=None)[0]
    return Xi


# Data, exactly as in the paper's Lorenz example
t = np.arange(0, 100, DT)
X = solve_ivp(lorenz, (t[0], t[-1]), X0, t_eval=t, rtol=1e-12, atol=1e-12).y.T
dXdt = np.array([lorenz(0, s) for s in X])
dXdt += np.sqrt(ETA) * np.random.default_rng(0).standard_normal(dXdt.shape)

Theta, terms = pool_data(X, max_degree=5)
Xi = sparsify_dynamics(Theta, dXdt, LAMBDA, n=3)

print(f"Theta(X) has {Theta.shape[0]} rows (time points) and {Theta.shape[1]} columns (candidate terms)\n")
print("Equations found by the paper's Code 1:")
for k, name in enumerate(NAMES):
    parts = [f"{Xi[j, k]:+.4f} {terms[j]}" for j in range(len(terms)) if Xi[j, k] != 0]
    print(f"  ({name})' = " + "  ".join(parts))
print("\nTrue equations:")
print("  (x)' = -10 x + 10 y")
print("  (y)' = 28 x - 1 y - 1 x z")
print("  (z)' = -2.6667 z + 1 x y")
