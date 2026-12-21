"""
SINDy on REAL COVID-19 data: Italy, first wave (24 Feb - 30 Jun 2020).

Data: Italian Civil Protection (github.com/pcm-dpc/COVID-19), national daily file.
  I = totale_positivi              (currently sick)
  R = dimessi_guariti + deceduti   (recovered + died)
  S = N - I - R

Steps:
  1. Build s, i, r (fractions of the population) and smooth with a 7-day average.
  2. Show the trap: s stays ~1, so the terms "s*i" and "i" look the same.
  3. The fix: SINDy with a small library [i, r] on the (i, r) equations.
       di/dt = k * i      with k = beta*s - gamma   (growth rate)
       dr/dt = gamma * i                            (recovery rate)
     then beta = (k + gamma) / s
  4. Compare before vs after the lockdown (9 March 2020), with 7-day block bootstrap ranges.
  5. Sliding 14-day window -> beta(t), gamma(t), R(t) over time.
  6. Test: fit on 17-30 April, predict May-June, compare with the real data.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pysindy as ps
from scipy.integrate import solve_ivp

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)

N = 60_000_000  # Italy population (approximate)
START, END = "2020-02-24", "2020-06-30"
LOCKDOWN = pd.Timestamp("2020-03-09")
PERIODS = {
    "before lockdown effect (26 Feb - 15 Mar)": ("2020-02-26", "2020-03-15"),
    "after lockdown (1 Apr - 30 Jun)": ("2020-04-01", "2020-06-30"),
}
WINDOW = 14  # days in each sliding window
N_BOOT = 500  # bootstrap repeats for the uncertainty ranges
BLOCK = 7  # bootstrap block length in days
MIN_DAYS_FOR_RANGE = 4 * BLOCK  # shorter periods: show how R changed instead of a range
THRESHOLD = 0.001  # SINDy sparsity knob (rates are per day; real rates can be ~0.004)
rng = np.random.default_rng(0)
lines = []


def log(text=""):
    print(text)
    lines.append(text)


# 1. Load and build s, i, r
raw = pd.read_csv(os.path.join(HERE, "data", "italy_covid_national.csv"))
raw["date"] = pd.to_datetime(raw["data"]).dt.normalize()
raw = raw.set_index("date").loc[START:"2020-07-10"]  # a few extra days for smoothing
I = raw["totale_positivi"].astype(float)
R = (raw["dimessi_guariti"] + raw["deceduti"]).astype(float)


def build(I, R, center=True):
    """7-day average, fractions s, i, r and their daily derivatives.

    center=True averages 3 days before and after (best for describing the past).
    center=False uses only the past 7 days (needed for an honest forecast).
    """
    d = pd.DataFrame({"I": I, "R": R}).rolling(7, center=center, min_periods=4).mean().dropna()
    d["i"], d["r"] = d["I"] / N, d["R"] / N
    d["s"] = 1 - d["i"] - d["r"]
    d["di"] = np.gradient(d["i"].to_numpy())  # per day
    d["dr"] = np.gradient(d["r"].to_numpy())
    return d


df = build(I, R).loc[START:END]

log("=" * 60)
log("ITALY COVID-19, FIRST WAVE: SINDy ANALYSIS")
log("=" * 60)
log(f"Days used: {len(df)}  ({START} to {END})")
log(f"Peak currently sick: {df['I'].max():,.0f} on {df['I'].idxmax().date()}")
log(f"Lowest s (healthy fraction): {df['s'].min():.5f}")

# 2. The trap
corr = np.corrcoef(df["s"] * df["i"], df["i"])[0, 1]
log("")
log("STEP 2: THE TRAP")
log(f"  s stays between {df['s'].min():.4f} and {df['s'].max():.4f}, so s*i ~ i.")
log(f"  Correlation between the columns 's*i' and 'i': {corr:.8f}")
naive = np.linalg.lstsq(np.column_stack([df["s"] * df["i"], df["i"]]), df["di"], rcond=None)[0]
log("  Naive fit di/dt = beta*s*i - gamma*i using only the I data gives:")
log(f"    beta = {naive[0]:.2f},  gamma = {-naive[1]:.2f}   <- huge, meaningless numbers")
log("  Conclusion: beta and gamma are not PRACTICALLY identifiable from I data alone (see part 5).")


# 3. The fix: SINDy on (i, r) with a small library
def sindy_fit(d):
    """Fit di/dt and dr/dt, each on the library [i]; return (k, gamma, beta, equations).

    In SIR both rates depend only on i. Offering r as well lets SINDy pick
    nonsense r terms, because i and r rise together in the real data.
    """
    coefs, eqs = [], []
    for target in ["di", "dr"]:
        model = ps.SINDy(
            # alpha=0: plain least squares as in the paper's Code 1. PySINDy's default
            # ridge penalty (0.05) wipes out everything because i is ~0.001.
            optimizer=ps.STLSQ(threshold=THRESHOLD, alpha=0.0),
            feature_library=ps.PolynomialLibrary(degree=1, include_bias=False),
        )
        model.fit(d[["i"]].to_numpy(), t=1.0, x_dot=d[[target]].to_numpy(), feature_names=["i"])
        coefs.append(model.coefficients()[0, 0])
        eqs.append(model.equations(precision=4)[0])
    k, gamma = coefs
    beta = (k + gamma) / d["s"].mean()
    return k, gamma, beta, eqs


def bootstrap(d):
    """Refit on resampled data to get a 90% range for beta, gamma and R.

    Block bootstrap: resample whole 7-day blocks, not single days. After the
    7-day average, neighbouring days are linked, so resampling single days
    would give ranges that are too narrow.
    """
    vals = []
    n_blocks = int(np.ceil(len(d) / BLOCK))
    for _ in range(N_BOOT):
        starts = rng.integers(0, len(d) - BLOCK + 1, n_blocks)
        idx = np.concatenate([np.arange(s0, s0 + BLOCK) for s0 in starts])[: len(d)]
        sample = d.iloc[idx]
        A = sample[["i"]].to_numpy()
        k = np.linalg.lstsq(A, sample["di"], rcond=None)[0][0]
        g = np.linalg.lstsq(A, sample["dr"], rcond=None)[0][0]
        b = (k + g) / sample["s"].mean()
        vals.append((b, g, b * sample["s"].mean() / g))
    return np.percentile(np.array(vals), [5, 95], axis=0)


# 5. Sliding window: beta(t), gamma(t), R(t) (computed here, also used in step 4)
rows = []
for j in range(len(df) - WINDOW + 1):
    d = df.iloc[j : j + WINDOW]
    A = d[["i"]].to_numpy()
    k = np.linalg.lstsq(A, d["di"], rcond=None)[0][0]
    g = np.linalg.lstsq(A, d["dr"], rcond=None)[0][0]
    b = (k + g) / d["s"].mean()
    rows.append((d.index[WINDOW // 2], b, g, b * d["s"].mean() / g))
win = pd.DataFrame(rows, columns=["date", "beta", "gamma", "R"]).set_index("date")
win.to_csv(os.path.join(OUT, "italy_beta_gamma_R_over_time.csv"), float_format="%.5f")

log("")
log("STEP 3 + 4: SINDy WITH A SMALL LIBRARY, BEFORE vs AFTER LOCKDOWN")
for name, (a, b) in PERIODS.items():
    d = df.loc[a:b]
    k, gamma, beta, eqs = sindy_fit(d)
    log(f"\n  Period: {name}, {len(d)} days")
    for lhs, eq in zip(["i", "r"], eqs):
        log(f"    ({lhs})' = {eq}")
    word = "doubling" if k > 0 else "halving"
    log(f"    growth k  = {k:+.4f} per day  ({word} time {np.log(2) / abs(k):.1f} days)")
    if len(d) >= MIN_DAYS_FOR_RANGE:
        lo, hi = bootstrap(d)
        log(f"    gamma     = {gamma:.4f} per day   90% range [{lo[1]:.4f}, {hi[1]:.4f}]")
        log(f"    beta      = {beta:.4f} per day   90% range [{lo[0]:.4f}, {hi[0]:.4f}]")
        log(f"    R = beta/gamma = {beta / gamma:.2f}          90% range [{lo[2]:.2f}, {hi[2]:.2f}]")
    else:
        # Too short for a range, and R was changing: report how R changed instead
        log(f"    gamma     = {gamma:.4f} per day")
        log(f"    beta      = {beta:.4f} per day")
        log(f"    average R = {beta / gamma:.2f}")
        w = win.loc[a:b, "R"]
        points = [w.index[0], LOCKDOWN, w.index[-1]] if w.index[0] < LOCKDOWN < w.index[-1] else [w.index[0], w.index[-1]]
        change = " -> ".join(f"{w.loc[p]:.1f} ({p.day} {p.strftime('%b')})" for p in points)
        log(f"    R was falling during this period: {change}")

below_one = win.index[win["R"] < 1]
log("")
log("STEP 5: SLIDING 14-DAY WINDOW")
log(f"  beta at start: {win['beta'].iloc[0]:.3f}/day,  at end: {win['beta'].iloc[-1]:.3f}/day")
if len(below_one):
    log(f"  R first drops below 1 around: {below_one[0].date()}")

# 6. Forecast test: fit on the last 14 days of April, predict May-June.
# The training data is rebuilt from data up to 30 April only, with a past-only
# average, so the fit never sees May (no "peeking" at the future).
past = build(I.loc[:"2020-04-30"], R.loc[:"2020-04-30"], center=False)
train, test = past.loc["2020-04-17":"2020-04-30"], df.loc["2020-05-01":END]
k, gamma, beta, _ = sindy_fit(train)


def rhs(t, x):
    return [k * x[0], gamma * x[0]]


x0 = train[["i", "r"]].iloc[-1].to_numpy()
days = np.arange(1, len(test) + 1)
pred = solve_ivp(rhs, (0, days[-1]), x0, t_eval=days).y.T * N
err = np.abs(pred[:, 0] - test["I"].to_numpy()) / test["I"].to_numpy() * 100
log("")
log("STEP 6: FORECAST TEST (fit on 17-30 April, predict May-June)")
log(f"  Rates from training window: k = {k:+.4f}/day, gamma = {gamma:.4f}/day, R = {beta / gamma:.2f}")
log(f"  Average error in currently sick: {err.mean():.1f}%")
log(f"  On 30 June: predicted {pred[-1, 0]:,.0f}, real {test['I'].iloc[-1]:,.0f}")

with open(os.path.join(OUT, "italy_results.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")

# Figures
fmt = mdates.DateFormatter("%d %b")
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(df.index, df["I"], "r-", label="I: currently sick")
axes[0].set_title("Real data, Italy 2020 (7-day average)")
axes[1].plot(df.index, df["R"], "b-", label="R: recovered + died")
for ax in axes:
    ax.axvline(LOCKDOWN, color="k", ls=":", label="lockdown 9 Mar")
    ax.xaxis.set_major_formatter(fmt)
    ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "italy_data.png"), dpi=150)

fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
for ax, col, label in zip(axes, ["beta", "gamma", "R"], ["beta(t): infection rate", "gamma(t): recovery rate", "R(t) = beta/gamma"]):
    ax.plot(win.index, win[col], "k-")
    ax.axvline(LOCKDOWN, color="r", ls=":", label="lockdown 9 Mar")
    ax.set_ylabel(label)
    ax.legend()
axes[2].axhline(1, color="g", ls="--")
axes[2].set_yscale("log")
axes[2].xaxis.set_major_formatter(fmt)
axes[0].set_title("SINDy on sliding 14-day windows")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "italy_beta_over_time.png"), dpi=150)

fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(df.index, df["I"], "k-", label="real data")
ax.plot(test.index, pred[:, 0], "r--", label="SINDy forecast (fit on 17-30 April)")
ax.axvspan(pd.Timestamp("2020-04-17"), pd.Timestamp("2020-04-30"), color="0.9", label="training window")
ax.set_ylabel("currently sick (I)")
ax.xaxis.set_major_formatter(fmt)
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "italy_forecast.png"), dpi=150)
print(f"\nResults and figures saved in: {OUT}")
