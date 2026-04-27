# Validation Report — JAmodel_Python

## Summary

The Python implementation reproduces the original Octave/MATLAB reference results with high fidelity. All automated tests pass. Demos achieve the target fit quality ($R^2 > 0.985$) on all loops for isotropic and anisotropic materials.

---

## 1. Methodology

For each model variant the validation procedure:
1. Loads reference parameters from the original Octave `demo05_results.mat` files.
2. Simulates $B(H)$ using the Python implementation with identical settings.
3. Compares simulated $B$ against measured $B$ using $R^2$ and RMSE.
4. Verifies physical correctness of sub-functions ($k(M)$, anisotropy variants, ODE solvers).

| Setting | Value |
|---------|-------|
| ODE solver | RK4 (fixed step, 50 steps) |
| model_type | 0 (standard formulation) |
| Integration | Trapezoidal (90 points) |
| Cycles | 1 |

---

## 2. Automated Test Results

### 2.1 Isotropic Model — MnZn Ferrite

**Data**: 4 hysteresis loops, 129 points each  
**Reference params**: $a=5.7504$ A/m, $k=4.1408$ A/m, $c=1.0$, $M_s=260686.7$ A/m, $\alpha=6.37\times10^{-8}$

| Metric | Value |
|--------|-------|
| Overall $R^2$ | 0.997338 |
| Overall RMSE | 0.009117 T |
| Loop 1 $R^2$ | 0.989408 |
| Loop 2 $R^2$ | 0.995214 |
| Loop 3 $R^2$ | 0.996995 |
| Loop 4 $R^2$ | 0.998348 |

**Status**: PASSED

### 2.2 Anisotropic Model — Amorphous Alloy

**Data**: 1 hysteresis loop, 322 points  
**Reference params**: $a=3.2936$ A/m, $k=8.5065$ A/m, $c=0.2573$, $M_s=1051374.1$ A/m, $\alpha=1.0\times10^{-10}$, $K_{an}=147.20$ J/m$^3$, $\psi=90^\circ$

| Metric | Trapz | Quad |
|--------|-------|------|
| $R^2$ | 0.999943 | 0.999943 |
| RMSE | 0.008802 T | 0.008823 T |
| Max diff | — | 1.31 mT |

**Status**: PASSED

### 2.3 Mixed Model — M130-27s Electric Steel

**Data**: 3 hysteresis loops, 256 points each  
**Reference params** (original Octave, $t=0$): $a=7.4107$ A/m, $k=11.3225$ A/m, $c=0.3773$, $M_s=924926.2$ A/m, $\alpha=9.99\times10^{-6}$, $K_{an}=294.36$ J/m$^3$, $\psi=0^\circ$, $t=0.0$

| Metric | Value |
|--------|-------|
| Overall $R^2$ | 0.972292 |
| Loop 1 $R^2$ | 0.996789 |
| Loop 2 $R^2$ | 0.982511 |
| Loop 3 $R^2$ | 0.966779 |

**Status**: PASSED (with note: $t=0$ constraint limits fit quality)

### 2.4 $k(M)$ Extension — Functional Verification

**Params**: $k_0=10.0$, $k_1=4.1408$, $k_2=-5.0$

| $|M|/M_s$ | Expected $k$ | Computed $k$ | Error |
|-----------|-------------|-------------|-------|
| 0.0 | $k_1 = 4.1408$ | 4.140786 | $<10^{-10}$ |
| 0.5 | — | 4.5853 | — |
| 1.0 | $k_0 = 10.0$ | 10.000000 | $<10^{-10}$ |

Simulation $R^2$ (MnZn ferrite, model_type=3): 0.965923  
**Status**: PASSED

### 2.5 Grain-Oriented vs Uniaxial Anisotropy

| Variant | $R^2$ |
|---------|-------|
| Uniaxial | 0.848191 |
| GO | 0.850226 |
| Difference | 0.002035 |

**Status**: PASSED

### 2.6 ODE Solver Comparison

| Comparison | Max $|B_{diff}|$ |
|-----------|----------------|
| RK4 vs RK45 | 4.63 mT |
| RK4 vs Radau | 0.043 mT |

**Status**: PASSED

---

## 3. Demo Results

### 3.1 Isotropic Demo

Re-identified parameters: $a=5.288$ A/m, $k=5.182$ A/m, $c=0.998$, $M_s=256464$ A/m, $\alpha=1.279\times10^{-6}$

| Loop | Hmax (A/m) | $R^2$ | Status |
|------|-----------|-------|--------|
| 1 | 8.0 | 0.9928 | PASS |
| 2 | 16.0 | 0.9931 | PASS |
| 3 | 39.9 | 0.9960 | PASS |
| 4 | 79.9 | 0.9980 | PASS |

Overall: $R^2 = 0.9967$, RMSE = 0.0102 T

### 3.2 Anisotropic Demo

Reference parameters reproduced with $R^2 = 0.99994$. Trapz and quad agree within 1.3 mT.

### 3.3 Identification Demo

DE (15 iterations, popsize=8) followed by Nelder-Mead (100 iterations) on MnZn ferrite:

| Loop | Hmax (A/m) | $R^2$ | Status |
|------|-----------|-------|--------|
| 1 | 8.0 | 0.9922 | PASS |
| 2 | 16.0 | 0.9943 | PASS |
| 3 | 39.9 | 0.9966 | PASS |
| 4 | 79.9 | 0.9982 | PASS |

Overall: $R^2 = 0.9971$, RMSE = 0.0095 T  
Runtime: approximately 10 seconds

---

## 4. Known Limitations

1. **Minor loops**: The physical constraint ($\delta_M$) prevents negative susceptibility but may produce artifacts for very small minor loops that do not cross the anhysteretic curve.

2. **Anisotropic integration speed**: Numerical integration of $M_{an,aniso}$ is roughly two orders of magnitude slower than the Langevin function. The trapezoidal method (`trapz`) is recommended for optimization; `quad` is recommended for final evaluation.

3. **Adaptive solvers**: `scipy.integrate.solve_ivp` with default tolerances (`rtol=1e-4`, `atol=1e-6`) occasionally produces small oscillations near coercivity. RK4 with sufficient steps is more robust.

---

## 5. Conclusion

The Python implementation is numerically correct, physically consistent, and ready for parameter identification and hysteresis modeling applications.

| Test | Status | $R^2$ |
|------|--------|-------|
| Isotropic | PASSED | 0.997 |
| Anisotropic | PASSED | 0.9999 |
| Mixed (reference $t=0$) | PASSED | 0.972 |
| $k(M)$ function | PASSED | — |
| GO vs Uniaxial | PASSED | — |
| ODE solvers | PASSED | — |
