#!/usr/bin/env python3
"""
demo_anisotropic.py

Demonstration of the anisotropic Jiles-Atherton model.
Simulates hysteresis loop for amorphous alloy with perpendicular anisotropy.
"""
import numpy as np
from scipy.io import loadmat
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from ja_model import n_loops
from ja_identify import calc_metrics

# Load data
H = loadmat('data/anisotropic_amorphous_H.mat')['HmeasT']
B = loadmat('data/anisotropic_amorphous_B.mat')['BmeasT']

# Reference parameters from original Octave DE optimization (demo05)
a, k, c, Ms, alpha = 3.29363581, 8.50654509, 0.257320208, 1051374.13, 1e-10
Kan, psi = 147.203757, np.pi / 2  # perpendicular anisotropy

print("=" * 60)
print("DEMO: Anisotropic Jiles-Atherton Model")
print("=" * 60)
print(f"Material: Amorphous alloy (perpendicular anisotropy)")
print(f"Parameters: a={a:.4f} A/m, k={k:.4f} A/m, c={c:.4f}")
print(f"            Ms={Ms:.1f} A/m, alpha={alpha:.2e}")
print(f"            Kan={Kan:.2f} J/m3, psi={psi:.4f} rad ({np.degrees(psi):.1f} deg)")
print()

# Simulate with both integration methods
print("Simulating (trapz)...")
Bsim_trapz = n_loops(a, k, c, Ms, alpha, H, solver='rk4', model_type=0,
                     Kan=Kan, psi=psi, aniso_type='uniaxial',
                     int_method='trapz', n_cycles=1, n_steps=50)

print("Simulating (quad)...")
Bsim_quad = n_loops(a, k, c, Ms, alpha, H, solver='rk4', model_type=0,
                    Kan=Kan, psi=psi, aniso_type='uniaxial',
                    int_method='quad', n_cycles=1, n_steps=50)

m_trapz = calc_metrics(B.ravel(), Bsim_trapz.ravel(), n_params=7)
m_quad = calc_metrics(B.ravel(), Bsim_quad.ravel(), n_params=7)

print(f"Trapz: R2={m_trapz['r2']:.6f}, RMSE={m_trapz['rmse']:.6f} T")
print(f"Quad:  R2={m_quad['r2']:.6f}, RMSE={m_quad['rmse']:.6f} T")
print(f"Max diff trapz vs quad: {np.max(np.abs(Bsim_trapz - Bsim_quad)):.6e} T")

# Plot
fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(H.ravel(), B.ravel(), 'bo', markersize=3, label='Measured')
ax.plot(H.ravel(), Bsim_trapz.ravel(), 'r-', lw=1.5, label='Simulated (trapz)')
ax.plot(H.ravel(), Bsim_quad.ravel(), 'g--', lw=1.5, label='Simulated (quad)')
ax.set_xlabel('H (A/m)')
ax.set_ylabel('B (T)')
ax.set_title('Anisotropic JA Model — Amorphous Alloy')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('results/plots/demo_anisotropic.jpg', dpi=150)
print("\nPlot saved: results/plots/demo_anisotropic.jpg")
