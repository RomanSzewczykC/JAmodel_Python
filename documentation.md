---
title: "JAmodel_Python: Documentation and Usage Guide"
author: "JAmodel_Python authors"
geometry: margin=2cm
fontsize: 11pt
documentclass: article
header-includes:
  - \usepackage{amsmath}
  - \usepackage{booktabs}
  - \usepackage{longtable}
mainfont: "Latin Modern Roman"
---

# JAmodel_Python: Complete Documentation

## 1. Physical Background

### 1.1 Magnetic Hysteresis

Magnetic hysteresis describes the nonlinear, history-dependent
relationship between the magnetizing field $H$ and the magnetic flux
density $B$ in ferromagnetic materials. When an external field is
applied, magnetic domains align with the field. When the field is
removed, some alignment remains, giving rise to remanence. The area
enclosed by the hysteresis loop represents the energy dissipated as
heat per cycle.

For soft magnetic materials (ferrites, amorphous alloys, grain-oriented
steel), the coercivity is low ($H_c < 100$ A/m), the loop is narrow,
and the magnetization process is dominated by domain wall motion. For
hard magnetic materials, domain rotation dominates, producing wide
loops.

### 1.2 The Jiles-Atherton Model

The Jiles-Atherton (JA) model [Jiles \& Atherton, 1986] is a physically
based model of magnetic hysteresis that describes the magnetization
process through the motion of domain walls. Unlike purely mathematical
hysteresis models such as Preisach, the JA model relates its
parameters to physical properties of the material:

- $a$: quantifies the domain wall density (A/m),
- $k$: average energy required to break a pinning site (A/m),
- $c$: magnetization reversibility, in $[0,1]$ (dimensionless),
- $M_s$: saturation magnetization (A/m),
- $\alpha$: inter-domain coupling coefficient (dimensionless).

The model separates magnetization into an irreversible
(pinning-dominated) component and a reversible (domain wall bowing)
component.

### 1.3 Anisotropy in Magnetic Materials

Real magnetic materials are rarely perfectly isotropic. Amorphous
alloys exhibit residual stress-induced anisotropy from rapid
quenching. Grain-oriented electrical steels have crystalline
anisotropy aligned with the rolling direction. The anisotropic JA
model [Ramesh, Jiles, Roderik, 1996] introduces:

- $K_{an}$: anisotropy energy density (J/m\textsuperscript{3}),
- $\psi$: angle between easy axis and applied field (rad),
- $t$: participation of the anisotropic phase, in $[0,1]$
  (dimensionless).

### 1.4 Variable Pinning: the $k(M)$ Extension

In the original JA model, the pinning parameter $k$ is constant.
However, experimental evidence shows that the density of domain walls
changes during magnetization. Near saturation, fewer domain walls
remain, and each experiences stronger pinning. Szewczyk (2007)
proposed a magnetization-dependent pinning parameter:

$$
k(M) = k_0 + \frac{e^{k_2(1-|M|/M_s)} - 1}{e^{k_2} - 1} \cdot (k_1 - k_0),
$$

where $k_0$ is the maximal pinning at saturation, $k_1$ is the
minimal pinning at zero magnetization, and $k_2$ controls the shape
of the transition.

\newpage
## 2. Mathematical Formulation

### 2.1 Constitutive Relations

Effective field:

$$ H_e = H + \alpha M. $$

Anhysteretic magnetization (isotropic, Langevin function):

$$
M_{an} = M_s \left[ \coth\!\left(\frac{H_e}{a}\right) - \frac{a}{H_e} \right].
$$

Irreversible magnetization rate:

$$
\frac{dM_{irr}}{dH_e} = \delta_M \, \frac{M_{an} - M_{irr}}
{\delta\, k - \alpha\,(M_{an} - M_{irr})}.
$$

Reversible magnetization:

$$ M_{rev} = c\,(M_{an} - M_{irr}). $$

Total magnetization:

$$ M = M_{irr} + M_{rev}. $$

Flux density:

$$ B = \mu_0\,(M + H). $$

The directional sign $\delta = +1$ for increasing field and $\delta =
-1$ for decreasing field. The constraint factor $\delta_M$ prevents
negative incremental susceptibility:

- $\delta_M = 0$ when $(M_{an} - M)$ has opposite sign to the sweep
  direction,
- $\delta_M = 1$ otherwise.

### 2.2 Anisotropic Anhysteretic Magnetization

For anisotropic materials, the anhysteretic magnetization is a
weighted average over all possible domain orientations:

$$
M_{an,\,aniso} = M_s\,
\frac{\displaystyle \int_0^{\pi}
   e^{(E^{(1)}+E^{(2)})/2}\,\sin\theta\,\cos\theta\,d\theta}
{\displaystyle \int_0^{\pi}
   e^{(E^{(1)}+E^{(2)})/2}\,\sin\theta\,d\theta}.
$$

For uniaxial anisotropy:

$$
E^{(i)} = \frac{H_e}{a}\cos\theta
- \frac{K_{an}}{M_s\,a\,\mu_0}\sin^2\phi_i,
\qquad \phi_{1,2} = \psi \pm \theta.
$$

For grain-oriented (GO) anisotropy:

$$
E^{(i)} = \frac{H_e}{a}\cos\theta
- \frac{K_{an}}{M_s\,a\,\mu_0}\!
\left[\cos^2\phi_i\,\sin^2\phi_i + \tfrac{1}{4}\sin^4\phi_i\right].
$$

Mixed magnetization:

$$
M_{an,\,mixed} = t \cdot M_{an,\,aniso} + (1-t)\cdot M_{an,\,iso}.
$$

Neither integral has a closed-form solution; numerical integration
is required. The implementation subtracts the pointwise maximum of
the exponent before applying $\exp$ to avoid overflow when $H_e/a$
is large; the normalization constant cancels in the ratio.

### 2.3 Differential Equation Variants

The model provides four formulations for $dM/dH$:

\begin{longtable}{p{2.6cm} p{9.2cm} p{1.6cm}}
\toprule
\textbf{Variant} & \textbf{Equation} & \textbf{$k(M)$ valid?} \\
\midrule
Standard \newline (\texttt{model\_type=0})
& $\dfrac{dM}{dH} = \dfrac{M_{an}-M}{(1+c)\bigl[\delta\,k - \alpha\,(M_{an}-M)\bigr]} + \dfrac{c}{1+c}\,\dfrac{dM_{an}}{dH_e}$
& No \\
\addlinespace
$dM/dH$ \newline (\texttt{model\_type=1})
& $\dfrac{dM}{dH} = \dfrac{(M_{an}-M)/[\delta\,k - \alpha\,(M_{an}-M)] + c\,dM_{an}/dH_e}{1 + c - c\,\alpha\,dM_{an}/dH_e}$
& No \\
\addlinespace
Venkataraman \newline (\texttt{model\_type=2})
& $\dfrac{dM}{dH} = \dfrac{\delta\,k\,c\,dM_{an}/dH_e + (M_{an}-M)}{\delta\,k - \alpha\,(M_{an}-M) - \delta\,k\,c\,\alpha\,dM_{an}/dH_e}$
& No \\
\addlinespace
Direct \newline (\texttt{model\_type=3})
& $\dfrac{dM}{dH} = \dfrac{(M_{an}-M)/[\delta\,k(M)] + c\,dM_{an}/dH_e}{1 - c\,\alpha\,dM_{an}/dH_e}$
& \textbf{Yes} \\
\bottomrule
\end{longtable}

Only the direct formulation (\texttt{model\_type=3}) is valid for
variable $k(M)$ because it does not assume $\partial k/\partial M = 0$.

\textbf{Note on the standard formulation.} The right-hand side of the
standard variant uses $dM_{an}/dH_e$ rather than $dM_{an}/dH$.
This follows the original 1986 Jiles--Atherton paper, where the
approximation $dH_e \approx dH$ is implicit. The error is negligible
for typical values of $\alpha \ll 1$.

\newpage
## 3. Implementation

### 3.1 Module Structure

```
JAmodel_Python/
+- ja_model.py             # Core physics: anhysteretic, ODE, k(M)
+- ja_identify.py          # Identification: DE, Nelder-Mead, metrics
+- demo_isotropic.py       # Isotropic demo
+- demo_anisotropic.py     # Anisotropic demo
+- demo_identification.py  # DE parameter fitting demo
+- data/                   # .mat measurement files
+- results/plots/          # Generated plots
```

### 3.2 Anhysteretic Curve Computation

#### Isotropic (`man_isotropic`)

Direct evaluation of the Langevin function with the singular point
$H_e=0$ returning $0$ (the analytic limit is $M_s\,H_e/(3a)$, but the
isolated point evaluates to zero by symmetry).

#### Anisotropic (`man_anisotropic`)

Numerical integration over $\theta \in [0, \pi]$ using either:

- Gaussian quadrature (`scipy.integrate.quad`): high accuracy,
  adaptive,
- Trapezoidal rule (`quad_trapz`, 90 points): faster, fixed step.

The integrands $F_1(\theta)$ and $F_2(\theta)$ are evaluated
vectorially. The exponent maximum is subtracted before $\exp$ to
prevent overflow. When $K_{an} = 0$, the function reduces to the
isotropic Langevin expression.

#### Derivatives (`dman`)

All derivatives $\partial M_{an}/\partial H_e$ are computed
numerically via central differences with step $\Delta H = 10^{-6}$
A/m:

$$
\frac{dM_{an}}{dH_e} \approx \frac{M_{an}(H_e + \Delta H)
- M_{an}(H_e - \Delta H)}{2\,\Delta H}.
$$

### 3.3 ODE Solvers

#### Fixed-step RK4 (`solver='rk4'`)

Classical fourth-order Runge-Kutta with $N$ fixed steps per
monotonic segment:

$$ y_{n+1} = y_n + \tfrac{1}{6}\,(k_1 + 2k_2 + 2k_3 + k_4). $$

Default: $N=50$ steps. Used in all reference comparisons because
it matches the original Octave implementation.

#### Adaptive solvers (`solver='RK45'`, `'RK23'`, `'Radau'`)

Via `scipy.integrate.solve_ivp`:

- `RK45`: Dormand-Prince method (non-stiff, adaptive step),
- `RK23`: Bogacki-Shampine method,
- `Radau`: Implicit Radau IIA (stiff problems).

Default tolerances: `rtol=1e-4`, `atol=1e-6`.

### 3.4 Loop Computation

The `single_loop()` function:

1. Detects monotonic segments in the $H$ waveform by tracking
   direction changes,
2. Solves the ODE on each segment with initial condition $M_0$ taken
   from the previous segment endpoint,
3. Interpolates the solution onto the original $H$ grid using cubic
   splines,
4. Closes the loop by removing linear drift between $B(0)$ and
   $B(\text{end})$,
5. Symmetrizes the loop around zero when $H_{perm}=0$,
6. Computes $B = \mu_0(M + H)$.

\textbf{Note on n\_cycles}: the parameter `n_cycles>1` re-traces the
same $H$ array using the previous final $M$ as the new starting $M$.
This is rarely useful, because the first segment of the second cycle
starts from a non-physical $(H_0, M_{end})$ rather than from a
converged loop branch. \textbf{Always use \texttt{n\_cycles=1}} unless
you understand the consequences.

### 3.5 k(M) Extension

```python
def _eval_k(k, M, Ms):
    if k is a 3-element vector [k0, k1, k2]:
        x = clip(|M| / Ms, 0, 1)
        num = exp(k2 * (1-x)) - 1
        den = exp(k2) - 1
        return k0 + (num/den) * (k1 - k0)
    else:
        return float(k)
```

### 3.6 Anhysteretic Curve (Multi-Root Handling)

Function `anhysteretic_curve` solves the implicit equation
$M = M_{an}(H + \alpha M)$. For materials with strong easy-axis
anisotropy this equation can have three roots. The implementation
sweeps $H$ in increasing order, brackets each root locally around
the previous solution, and falls back to a full-range search only
if no local sign change is found. This preserves branch continuity
across the curve.

### 3.7 Parameter Identification

#### Differential Evolution

Differential Evolution [Storn \& Price, 1997] is a population-based
global optimizer particularly effective for the JA model due to its
multimodal objective landscape.

Algorithm:

1. Initialize a population of $N_p$ parameter vectors within bounds,
2. For each target vector $x_i$,
   - Select three random distinct individuals $a, b, c$,
   - Create a mutant: $v = a + F\,(b - c)$,
   - Crossover: mix $v$ with $x_i$ to create trial vector $u$,
   - Select: keep the better of $x_i$ and $u$,
3. Repeat until convergence.

Settings used in this package:

- Population: $N_p = 5\!\cdot\!D$ to $15\!\cdot\!D$
  ($D$ = number of parameters),
- Mutation factor $F \in [0.5, 1.0]$,
- Crossover rate $CR = 0.7$,
- Convergence tolerance: $10^{-7}$.

#### Objective Function

The target function minimizes a weighted sum of squared errors:

$$
F = \sum_{j=1}^{N_{loops}}\sum_{i=1}^{N_j}
   w_j(H_i)\,\bigl[B_{meas,j}(H_i) - B_{sim,j}(H_i)\bigr]^2.
$$

Per-loop scaling makes loops of different amplitude contribute
proportionally:

$$ w_j(H) = \frac{1}{\max|B_j|}\!
\left[1 + 4 \exp\!\left(-\frac{H^2}{\sigma_j^2}\right)\right],
\qquad \sigma_j = \frac{\max|H_j|}{3}. $$

The Gaussian factor gives roughly four times higher weight to
points near the coercive field $H \approx 0$.

#### Physical Constraints

Invalid parameter vectors receive a large penalty ($10^{30}$):

- $a < 0$, $M_s < 0$, $\alpha < 0$, $K_{an} < 0$,
- $k < 0$ (or $k_0 < 0$, $k_1 < 0$ for $k(M)$),
- $c < 0$ or $c > 1$,
- $t < 0$ or $t > 1$.

#### Goodness-of-Fit Metrics

```
RMSE    = sqrt(SSE / N)
R^2     = 1 - SSE / SST
R^2_adj = 1 - (SSE/(N-p)) / (SST/(N-1))
```

where
$\mathrm{SSE} = \sum (B_{meas} - B_{sim})^2$,
$\mathrm{SST} = \sum (B_{meas} - \bar{B}_{meas})^2$,
and $p$ is the number of fitted parameters.

\newpage
## 4. Test Data

### 4.1 Datasets

\begin{longtable}{p{3.0cm} p{3.4cm} p{2.6cm} p{1.6cm} p{4.6cm}}
\toprule
\textbf{Dataset} & \textbf{Material} & \textbf{Type} &
\textbf{Shape} & \textbf{File} \\
\midrule
MnZn ferrite & Soft ferrite & Isotropic & (129, 4) &
\texttt{isotropic\_MnZn\_ferrite\_*.mat} \\
MnZn HP ferrite & High-perm.\ ferrite & Isotropic & (129, 4) &
\texttt{isotropic\_MnZn\_HP\_ferrite\_*.mat} \\
Amorphous alloy & Metallic glass & Anisotropic & (322, 1) &
\texttt{anisotropic\_amorphous\_*.mat} \\
M130-27s steel & Grain-oriented steel & Mixed & (256, 3) &
\texttt{mixed\_M130\_27s\_*.mat} \\
\bottomrule
\end{longtable}

### 4.2 Data Format

MATLAB v7 .mat files contain the variables:

- `HmeasT`: magnetizing field matrix (A/m), each column is one loop,
- `BmeasT`: flux density matrix (T), each column is one loop.

### 4.3 Measurement Conditions

- Instrument: HBPL hysteresigraph,
- Temperature: room temperature,
- Waveform: triangle-shaped magnetizing field,
- Estimated error: below 5\%.

\newpage
## 5. Usage Examples

### 5.1 Isotropic Simulation

```python
from ja_model import n_loops
from scipy.io import loadmat

H = loadmat('data/isotropic_MnZn_ferrite_H.mat')['HmeasT']
B = loadmat('data/isotropic_MnZn_ferrite_B.mat')['BmeasT']

# Identified for this package (see Section 6)
a, k, c, Ms, alpha = 5.288, 5.182, 0.998, 256464.3, 1.279e-06
Bsim = n_loops(a, k, c, Ms, alpha, H,
               solver='rk4', model_type=0,
               aniso_type='isotropic',
               n_cycles=1, n_steps=50)
```

### 5.2 Anisotropic Simulation

```python
import numpy as np
Bsim = n_loops(a, k, c, Ms, alpha, H,
               solver='rk4', model_type=0,
               Kan=147.2, psi=np.pi/2,
               aniso_type='uniaxial', int_method='trapz',
               n_cycles=1, n_steps=50)
```

### 5.3 k(M) Extension

```python
import numpy as np
k_arr = np.array([10.0, 4.14, -5.0])  # [k0, k1, k2]
Bsim = n_loops(a, k_arr, c, Ms, alpha, H,
               solver='rk4', model_type=3,
               aniso_type='isotropic',
               n_cycles=1, n_steps=50)
```

### 5.4 Parameter Identification

```python
from ja_identify import identify_differential_evolution

bounds = [(0.1, 50), (0.1, 50), (0, 1), (1e5, 5e5), (1e-12, 1e-3)]
result = identify_differential_evolution(
    H, B, bounds,
    param_names=['a', 'k', 'c', 'Ms', 'alpha'],
    solver='rk4', model_type=0, maxiter=200, popsize=15)
print(result['params'])
```

\newpage
## 6. References

[1] D.C. Jiles, D.L. Atherton, "Theory of ferromagnetic hysteresis",
*Journal of Magnetism and Magnetic Materials* \textbf{61} (1986) 48
to 60.

[2] A. Ramesh, D.C. Jiles, J.L. Roderik, "A model of anisotropic
anhysteretic magnetization", *IEEE Transactions on Magnetics*
\textbf{32} (1996) 4234 to 4236.

[3] R. Szewczyk, "Extension of the model of the magnetic
characteristics of anisotropic metallic glasses", *Journal of
Physics D: Applied Physics* \textbf{40} (2007) 4109 to 4113.
doi:10.1088/0022-3727/40/14/002

[4] R. Storn, K. Price, "Differential Evolution: A Simple and
Efficient Heuristic for Global Optimization over Continuous
Spaces", *Journal of Global Optimization* \textbf{11} (1997)
341 to 359.

[5] K. Chwastek, J. Szczyglowski, "Identification of a hysteresis
model parameters with genetic algorithms", *Mathematics and
Computers in Simulation* \textbf{71} (2006) 206 to 211.

[6] A. Ramesh, D.C. Jiles, Y. Bi, "Generalization of hysteresis
modeling to anisotropic materials", *Journal of Applied Physics*
\textbf{81} (1997) 5585 to 5587.
