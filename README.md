# Finding disease equations from data with SINDy

This project re-runs the SINDy paper and applies it to epidemic models:

> Brunton, S. L., Proctor, J. L., & Kutz, J. N. (2016). *Discovering governing equations
> from data by sparse identification of nonlinear dynamical systems.* PNAS 113(15),
> 3932-3937. [arXiv:1509.03580](https://arxiv.org/abs/1509.03580)

SINDy takes measured data and finds the few terms of a differential equation that
explain it. Its main equation is `Ẋ = Θ(X) Ξ`. Here Θ(X) is a table of candidate terms
(x, y, xy, x², ...) and Ξ is a sparse set of coefficients, found by sequential
thresholded least squares.

The project has five parts:

1. **Paper re-run.** The Lorenz example, with the paper's settings.
2. **Simulated SIR data.** Does SINDy find the SIR epidemic equations, and how much noise can it handle?
3. **Real COVID-19 data, Italy 2020.** What changes with real, messy data?
4. **Real influenza data, boarding school 1978.** A small, classic dataset with published answers to check against.
5. **Structural vs practical identifiability.** Can β and γ be found with perfect data, and with real data?

## Repository layout

| Folder | Contents |
|---|---|
| `1_paper_rerun/` | Lorenz example with PySINDy, and the paper's "Code 1" translated line by line to NumPy |
| `2_fake_sir_data/` | SIR data simulated with known β and γ, plus a noise test |
| `3_real_covid_italy/` | Italy COVID-19 first wave (24 Feb to 30 Jun 2020) |
| `4_real_flu_school_1978/` | Influenza outbreak in a boarding school (763 boys, 14 days) |
| `5_identifiability/` | Structural (algebra) and practical (profile likelihood) identifiability of the SIR model |

Each folder holds its script, a `data/` folder where needed, and a `results/` folder.

## How to run

You need Python 3.10 or newer.

```
python -m venv venv
venv\Scripts\activate          # Windows  (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt

python 1_paper_rerun/lorenz_rerun_pysindy.py
python 1_paper_rerun/lorenz_paper_code1_by_hand.py
python 2_fake_sir_data/sir_fake_data_sindy.py
python 3_real_covid_italy/italy_covid_sindy.py
python 4_real_flu_school_1978/flu_school_sindy.py
python 5_identifiability/identifiability.py
```

The Lorenz re-run takes 1 to 2 minutes and part 5 about 30 seconds. The other scripts take a few seconds.

## Results

### 1. Paper re-run (Lorenz system)

The run uses the paper's settings: σ = 10, ρ = 28, β = 8/3, start point [-8, 7, 27],
Δt = 0.001, t from 0 to 100, and polynomials up to degree 5.

```
Found:  x' = -9.9999 x + 9.9999 y
        y' = 28.0009 x - 1.0004 y - 1.0000 x z
        z' = -2.6667 z + 1.0000 x y
```

The largest coefficient error is 0.035%; the paper reports about 0.03%. The paper's own
Code 1, translated to plain NumPy, gives the same numbers.

![Lorenz attractor: true vs identified](1_paper_rerun/results/fig4_attractor.png)

### 2. Simulated SIR data (true β = 0.3, γ = 0.1, R0 = 3)

| Noise | Correct terms found | β | γ | R0 |
|---|---|---|---|---|
| 0% | yes | 0.300 | 0.100 | 3.00 |
| 5% | yes | 0.295 | 0.0995 | 2.97 |
| 10% | yes | 0.252 | 0.082 | 3.06 |
| 20% | no (model blows up) | - | - | - |

At 10% noise, β and γ are each about 17% too low, but their ratio R0 stays close to 3.
The ratio is easier to identify than the two rates separately.

![SIR noise test](2_fake_sir_data/results/sir_noise_test.png)

### 3. Real COVID-19 data, Italy 2020

- **Identifiability problem.** The healthy fraction S stayed above 99.6%, so the
  candidate terms `S·I` and `I` are 99.9999% correlated. From case data alone, β and γ
  are not practically identifiable: a naive fit gives β = 36.6 (see part 5).
- **Fix.** Take γ from the recovered data (dR/dt = γ·I), then β from the case data.
- **Before the lockdown** (26 Feb to 15 Mar), R was already falling:
  6.4 (2 Mar) → 5.2 (9 Mar) → 4.3 (15 Mar). Cases doubled every 4.5 days.
- **After the lockdown** (1 Apr to 30 Jun), R = 0.80 (90% range 0.49 to 1.02, from a
  7-day block bootstrap).
- R(t) first drops below 1 around **22 April 2020**.
- A forecast with fixed rates fails: it predicted 105,100 sick on 30 June against
  15,825 real, because R kept falling. The rates must be allowed to change over time.

![R over time, Italy](3_real_covid_italy/results/italy_beta_over_time.png)

### 4. Real influenza data, boarding school 1978

The healthy boys (S) were never counted. So S is removed from the equation using the
running total j of the in-bed fraction i:

```
di/dt = a·i + b·i² + c·i·j        with a = β − γ,  b = −β,  c = −β·γ
```

This SINDy library ([i, i², i·j]) needs only the in-bed data. Using the integral
("weak") form to avoid noisy derivatives:

| | β | γ | R0 |
|---|---|---|---|
| SINDy, integral form | 1.73 | 0.49 | **3.54** |
| SINDy, derivative form | 1.84 | 0.40 | 4.60 |
| Published (Bayesian SIR fit) | | | 3.89 (95% range 3.40 to 4.47) |

The model's average error is 16 boys per day. A known limit: simple SIR predicts that
about 733 boys got sick, while records report 512.

![Flu fit](4_real_flu_school_1978/results/flu_fit.png)

### 5. Structural vs practical identifiability

- **Structural:** with perfect data, do the equations allow only one β and one γ?
- **Practical:** with real data (noisy and short), can we actually find them?

**Structural, by algebra.** If the sick fraction y = i is measured, s can be removed from
the SIR equations:

```
y·y'' − (y')² + β·y²·y' + β·γ·y³ = 0
```

The coefficients are β and βγ, so β and γ each have one answer: they are structurally
identifiable. If only an unknown share k of the cases is reported (y = k·i) and the
starting values are unknown, the coefficients become β/k and βγ/k. Then γ can still be
found, but β cannot, however good the data are.

**Practical, by profile likelihood.** Same equations, same 1% noise, more and more days of
simulated data (true β = 0.3, γ = 0.1, peak on day 27):

| Data used | 95% range of β | 95% range of γ |
|---|---|---|
| first 10 days | 0.159 to 1.241 | no lower limit, up to 0.897 |
| first 20 days | 0.217 to 0.302 | 0.041 to 0.099 |
| first 30 days | 0.298 to 0.312 | 0.099 to 0.104 |
| all 160 days | 0.297 to 0.301 | 0.099 to 0.100 |

![Profile likelihood, simulated SIR](5_identifiability/results/profile_simulated.png)

(The 20-day range for γ just misses the true 0.1. A 95% range does this about 1 time in 20.)

Early in an epidemic s ≈ 1, so only the difference β − γ is visible. The two rates
separate once the epidemic gets close to its peak and s has clearly dropped.

**Flu 1978.** With only the first 5 days, γ has no lower limit. With all 14 days,
β = 1.79 (1.58 to 2.03) and γ = 0.46 (0.42 to 0.50), so R0 = 3.92. This direct fit is close
to the published 3.89.

**Italy, cases only.** The best fit is β = 9.3 and γ = 9.1, which is not realistic. There
are two problems: s hardly changed (practical identifiability), and the real rates were
changing while the model keeps them fixed (the model is too simple).

The ranges assume independent errors and a correct model. The simple SIR model misses the
flu data by about 16 boys per day, so the real uncertainty for the flu is larger.

## Lessons

- SINDy recovers known equations from clean data very accurately.
- Noise makes individual rates uncertain before it breaks the overall model.
- With real data, small choices matter: a domain-based library, no ridge penalty for
  small-valued data, and the integral form for short or noisy series.
- The SIR rates are structurally identifiable from perfect data on i, but practical
  identifiability depends on the data. They can be separated in the
  flu outbreak, where most people got sick, but not in early COVID, where almost nobody had.

## Reference for part 5

Alsammani, A. (2026). *A Tutorial on Symbolic Structural Identifiability Analysis of ODE
Models in Julia.* Bulletin of Mathematical Biology 88, 212.
[arXiv:2605.18910](https://arxiv.org/abs/2605.18910)

## Data sources

- **Italy COVID-19:** Italian Civil Protection Department, [pcm-dpc/COVID-19](https://github.com/pcm-dpc/COVID-19)
  (CC BY 4.0), file `dpc-covid19-ita-andamento-nazionale.csv`.
- **Influenza 1978:** "Influenza in a boarding school", *British Medical Journal* (1978),
  via the R package [outbreaks](https://github.com/reconhub/outbreaks)
  (dataset `influenza_england_1978_school`).
- **Published R0 for the flu data:** Grinsztajn et al., *Bayesian workflow for disease
  transmission modeling in Stan* (2021), [arXiv:2006.02985](https://arxiv.org/abs/2006.02985).

## Software

[PySINDy](https://github.com/dynamicslab/pysindy) 2.1.0, NumPy, SciPy, SymPy, pandas, matplotlib.
Versions are listed in `requirements.txt`.
