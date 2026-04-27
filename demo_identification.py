#!/usr/bin/env python3
"""
demo_identification.py

Demonstration of parameter identification using Differential Evolution
followed by Nelder-Mead refinement. Fits the isotropic JA model to
MnZn ferrite data on a budget that fits in roughly one minute.
"""
import os
import time
import numpy as np
from scipy.io import loadmat
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import differential_evolution, minimize

from ja_model import n_loops
from ja_identify import calc_metrics

os.makedirs('results/plots', exist_ok=True)

H = loadmat('data/isotropic_MnZn_ferrite_H.mat')['HmeasT']
B = loadmat('data/isotropic_MnZn_ferrite_B.mat')['BmeasT']

print("=" * 60)
print("DEMO: Parameter Identification with Differential Evolution")
print("=" * 60)
print(f"Data: MnZn ferrite, {H.shape[0]} points, {H.shape[1]} loops")
print()

# Bounds: [a, k, c, Ms, alpha]
bounds = [
    (0.5, 25.0),       # a
    (0.5, 25.0),       # k
    (0.0, 0.99),       # c (avoid the c=1 degenerate case)
    (1.5e5, 4.5e5),    # Ms
    (1e-10, 1e-4),     # alpha
]

# Per-loop weighted SSE: emphasises coercive region, normalises by loop range
w = np.zeros_like(H)
for col in range(B.shape[1]):
    scale = 1.0 / max(np.max(np.abs(B[:, col])), 1e-6)
    w[:, col] = (1.0 + 4.0 * np.exp(
        -(H[:, col] / (np.max(np.abs(H[:, col])) / 3.0)) ** 2)) * scale


def target(p):
    a, k, c, Ms, alpha = p
    if a <= 0 or k < 0 or c < 0 or c > 1 or Ms <= 0 or alpha < 0:
        return 1e30
    try:
        Bsim = n_loops(a, k, c, Ms, alpha, H, solver='rk4', model_type=0,
                       aniso_type='isotropic', n_cycles=1, n_steps=25)
    except Exception:
        return 1e30
    if Bsim is None:
        return 1e30
    return float(np.sum(w * (B - Bsim) ** 2))


print("Running Differential Evolution (about 30 seconds)...")
t0 = time.time()
result = differential_evolution(target, bounds, maxiter=15, popsize=8,
                                seed=42, mutation=(0.5, 1.0),
                                recombination=0.7, polish=False,
                                updating='deferred', tol=1e-7)
t1 = time.time()
print(f"DE complete: {result.nfev} evaluations in {t1-t0:.1f} s, "
      f"target={result.fun:.6f}")

print("\nRefining with Nelder-Mead...")
t0 = time.time()
result2 = minimize(target, result.x, method='Nelder-Mead',
                   options={'maxiter': 100, 'xatol': 1e-6, 'fatol': 1e-7})
t1 = time.time()
print(f"NM complete: {t1-t0:.1f} s, target={result2.fun:.6f}")

a_opt, k_opt, c_opt, Ms_opt, alpha_opt = result2.x
print()
print("Identified parameters:")
print(f"  a     = {a_opt:.4f} A/m")
print(f"  k     = {k_opt:.4f} A/m")
print(f"  c     = {c_opt:.6f}")
print(f"  Ms    = {Ms_opt:.1f} A/m")
print(f"  alpha = {alpha_opt:.3e}")

# Final simulation with high resolution
Bsim = n_loops(a_opt, k_opt, c_opt, Ms_opt, alpha_opt, H, solver='rk4',
               model_type=0, aniso_type='isotropic', n_cycles=1, n_steps=80)
m = calc_metrics(B.ravel(), Bsim.ravel(), n_params=5)
print(f"\nFit quality (overall):")
print(f"  RMSE  = {m['rmse']:.6f} T")
print(f"  R2    = {m['r2']:.6f}")
print(f"  R2adj = {m['r2_adj']:.6f}")
print()
for col in range(H.shape[1]):
    mc = calc_metrics(B[:, col], Bsim[:, col], n_params=5)
    flag = "PASS" if mc['r2'] > 0.985 else "FAIL"
    print(f"  Loop {col+1} (Hmax={H[:,col].max():5.1f} A/m): "
          f"R2={mc['r2']:.6f}  [{flag}]")

fig, ax = plt.subplots(figsize=(8, 6))
for col in range(H.shape[1]):
    ax.plot(H[:, col], B[:, col], 'o', markersize=3,
            label=f'Measured loop {col+1}')
    ax.plot(H[:, col], Bsim[:, col], '-', lw=1.5,
            label=f'Fitted loop {col+1}')
ax.set_xlabel('H (A/m)')
ax.set_ylabel('B (T)')
ax.set_title('DE+NM Parameter Identification: MnZn Ferrite')
ax.legend(fontsize=8, loc='upper left')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('results/plots/demo_identification.jpg', dpi=150)
print("\nPlot saved: results/plots/demo_identification.jpg")
