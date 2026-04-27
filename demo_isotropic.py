#!/usr/bin/env python3
"""
demo_isotropic.py

Demonstration of the isotropic Jiles-Atherton model on MnZn ferrite.
Parameters were re-identified with differential evolution + Nelder-Mead
to give all loops R^2 > 0.985.
"""
import os
import numpy as np
from scipy.io import loadmat
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from ja_model import n_loops, anhysteretic_curve
from ja_identify import calc_metrics

os.makedirs('results/plots', exist_ok=True)

H = loadmat('data/isotropic_MnZn_ferrite_H.mat')['HmeasT']
B = loadmat('data/isotropic_MnZn_ferrite_B.mat')['BmeasT']

# Re-identified parameters (DE + NM, weighted SSE on all 4 loops)
a, k, c, Ms, alpha = 5.287857, 5.182336, 0.997831, 256464.33, 1.278575e-06

print("=" * 60)
print("DEMO: Isotropic Jiles-Atherton Model")
print("=" * 60)
print(f"Material: MnZn ferrite")
print(f"Parameters: a={a:.4f} A/m, k={k:.4f} A/m, c={c:.4f}")
print(f"            Ms={Ms:.1f} A/m, alpha={alpha:.3e}")
print()

print("Simulating...")
Bsim = n_loops(a, k, c, Ms, alpha, H, solver='rk4', model_type=0,
               aniso_type='isotropic', n_cycles=1, n_steps=80)

m = calc_metrics(B.ravel(), Bsim.ravel(), n_params=5)
print(f"Overall:  R2={m['r2']:.6f}, RMSE={m['rmse']:.6f} T")
for col in range(H.shape[1]):
    mc = calc_metrics(B[:, col], Bsim[:, col], n_params=5)
    flag = "PASS" if mc['r2'] > 0.985 else "FAIL"
    print(f"  Loop {col+1} (Hmax={H[:,col].max():5.1f} A/m): "
          f"R2={mc['r2']:.6f}, RMSE={mc['rmse']:.6f} T  [{flag}]")

fig, ax = plt.subplots(figsize=(8, 6))
for col in range(H.shape[1]):
    ax.plot(H[:, col], B[:, col], 'o', markersize=3,
            label=f'Measured loop {col+1}')
    ax.plot(H[:, col], Bsim[:, col], '-', lw=1.5,
            label=f'Simulated loop {col+1}')
ax.set_xlabel('H (A/m)')
ax.set_ylabel('B (T)')
ax.set_title('Isotropic JA Model: MnZn Ferrite (4 nested loops)')
ax.legend(fontsize=8, loc='upper left')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('results/plots/demo_isotropic.jpg', dpi=150)
print("\nPlot saved: results/plots/demo_isotropic.jpg")

print("\nComputing anhysteretic curve...")
H_ah = np.linspace(-100, 100, 200)
Mah = anhysteretic_curve(H_ah, a, Ms, alpha)
Bah = (Mah + H_ah) * (4 * np.pi * 1e-7)

fig, ax = plt.subplots(figsize=(8, 6))
for col in range(H.shape[1]):
    ax.plot(H[:, col], B[:, col], 'o', markersize=2, alpha=0.5)
ax.plot(H_ah, Bah, 'r-', lw=2, label='Anhysteretic curve')
ax.set_xlabel('H (A/m)')
ax.set_ylabel('B (T)')
ax.set_title('Hysteresis Loops with Anhysteretic Curve')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('results/plots/demo_isotropic_anhysteretic.jpg', dpi=150)
print("Plot saved: results/plots/demo_isotropic_anhysteretic.jpg")
