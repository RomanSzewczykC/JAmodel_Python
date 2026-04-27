#!/usr/bin/env python3
"""
Validation test: Python implementation against original Octave/MATLAB results.

Loads reference parameters from demo results, runs Python implementation,
and compares simulated B against original measurements.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from scipy.io import loadmat
from ja_model import n_loops, MU0
from ja_identify import calc_metrics

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')

def test_isotropic():
    """Validate isotropic model against demo05_results (DE optimization)."""
    print("=" * 70)
    print("TEST 1: Isotropic MnZn ferrite")
    print("=" * 70)

    H = loadmat(os.path.join(DATA_DIR, 'isotropic_MnZn_ferrite_H.mat'))['HmeasT']
    B = loadmat(os.path.join(DATA_DIR, 'isotropic_MnZn_ferrite_B.mat'))['BmeasT']

    # Reference parameters from demo05_results.mat (DE best)
    # [a, k, c, Ms, alpha]
    ref = np.array([5.75042022, 4.14078615, 1.0, 260686.655, 6.37387538e-08])
    a, k, c, Ms, alpha = ref

    print(f"Reference params: a={a:.4f}, k={k:.4f}, c={c:.6f}, Ms={Ms:.1f}, alpha={alpha:.2e}")

    Bsim = n_loops(a, k, c, Ms, alpha, H, solver='rk4', model_type=0,
                   aniso_type='isotropic', int_method='trapz', n_cycles=1, n_steps=50)

    m = calc_metrics(B.ravel(), Bsim.ravel(), n_params=5)
    print(f"Metrics: RMSE={m['rmse']:.6f} T, R2={m['r2']:.6f}, R2adj={m['r2_adj']:.6f}")

    # Check each loop
    for col in range(H.shape[1]):
        mc = calc_metrics(B[:, col], Bsim[:, col], n_params=5)
        print(f"  Loop {col+1}: R2={mc['r2']:.6f}, RMSE={mc['rmse']:.6f} T")

    assert m['r2'] > 0.99, f"R2 too low: {m['r2']}"
    print("  PASSED")
    return m


def test_anisotropic():
    """Validate anisotropic model against demo05_results (DE optimization)."""
    print()
    print("=" * 70)
    print("TEST 2: Anisotropic amorphous alloy")
    print("=" * 70)

    H = loadmat(os.path.join(DATA_DIR, 'anisotropic_amorphous_H.mat'))['HmeasT']
    B = loadmat(os.path.join(DATA_DIR, 'anisotropic_amorphous_B.mat'))['BmeasT']

    # Reference parameters from demo05_results.mat (DE best)
    # [a, k, c, Ms, alpha, Kan, psi]
    ref = np.array([3.29363581, 8.50654509, 0.257320208, 1051374.13, 1e-10, 147.203757, np.pi/2])
    a, k, c, Ms, alpha, Kan, psi = ref

    print(f"Reference params: a={a:.4f}, k={k:.4f}, c={c:.6f}, Ms={Ms:.1f}")
    print(f"                  alpha={alpha:.2e}, Kan={Kan:.2f}, psi={psi:.4f}")

    Bsim = n_loops(a, k, c, Ms, alpha, H, solver='rk4', model_type=0,
                   Kan=Kan, psi=psi, aniso_type='uniaxial', int_method='trapz',
                   n_cycles=1, n_steps=50)

    m = calc_metrics(B.ravel(), Bsim.ravel(), n_params=7)
    print(f"Metrics: RMSE={m['rmse']:.6f} T, R2={m['r2']:.6f}, R2adj={m['r2_adj']:.6f}")

    assert m['r2'] > 0.99, f"R2 too low: {m['r2']}"
    print("  PASSED")
    return m


def test_kM_extension():
    """Test k(M) extension with model_type=3."""
    print()
    print("=" * 70)
    print("TEST 3: k(M) extension (Szewczyk 2007)")
    print("=" * 70)

    H = loadmat(os.path.join(DATA_DIR, 'isotropic_MnZn_ferrite_H.mat'))['HmeasT']
    B = loadmat(os.path.join(DATA_DIR, 'isotropic_MnZn_ferrite_B.mat'))['BmeasT']

    # Use k(M) with the same a, Ms, alpha but k0, k1, k2
    a, Ms, alpha = 5.75042022, 260686.655, 6.37387538e-08
    c = 1.0
    k_arr = np.array([10.0, 4.14078615, -5.0])  # k0, k1, k2

    print(f"k(M) params: k0={k_arr[0]:.2f}, k1={k_arr[1]:.4f}, k2={k_arr[2]:.2f}")

    Bsim = n_loops(a, k_arr, c, Ms, alpha, H, solver='rk4', model_type=3,
                   aniso_type='isotropic', int_method='trapz', n_cycles=1, n_steps=50)

    m = calc_metrics(B.ravel(), Bsim.ravel(), n_params=5)
    print(f"Metrics: RMSE={m['rmse']:.6f} T, R2={m['r2']:.6f}")

    # Verify k(M) function works correctly
    from ja_model import _eval_k
    k_at_0 = _eval_k(k_arr, 0.0, Ms)
    k_at_Ms = _eval_k(k_arr, Ms, Ms)
    k_at_half = _eval_k(k_arr, 0.5*Ms, Ms)
    print(f"k(0) = {k_at_0:.4f} (should be k1={k_arr[1]:.4f})")
    print(f"k(Ms) = {k_at_Ms:.4f} (should be k0={k_arr[0]:.4f})")
    print(f"k(0.5Ms) = {k_at_half:.4f}")

    assert abs(k_at_0 - k_arr[1]) < 1e-10, f"k(0) incorrect: {k_at_0}"
    assert abs(k_at_Ms - k_arr[0]) < 1e-10, f"k(Ms) incorrect: {k_at_Ms}"
    print("  PASSED")
    return m


def test_go_anisotropy():
    """Test grain-oriented anisotropy variant."""
    print()
    print("=" * 70)
    print("TEST 4: Grain-Oriented (GO) anisotropy)")
    print("=" * 70)

    H = loadmat(os.path.join(DATA_DIR, 'mixed_M130_27s_H.mat'))['HmeasT']
    B = loadmat(os.path.join(DATA_DIR, 'mixed_M130_27s_B.mat'))['BmeasT']

    a, k, c, Ms, alpha = 7.41066471, 11.3225498, 0.377315127, 924926.217, 9.99126031e-06
    Kan, psi = 294.358538, 0.0

    Bsim_uni = n_loops(a, k, c, Ms, alpha, H, solver='rk4', model_type=0,
                       Kan=Kan, psi=psi, aniso_type='uniaxial', int_method='trapz',
                       n_cycles=1, n_steps=50)
    Bsim_go = n_loops(a, k, c, Ms, alpha, H, solver='rk4', model_type=0,
                      Kan=Kan, psi=psi, aniso_type='go', int_method='trapz',
                      n_cycles=1, n_steps=50)

    m_uni = calc_metrics(B.ravel(), Bsim_uni.ravel(), n_params=7)
    m_go = calc_metrics(B.ravel(), Bsim_go.ravel(), n_params=7)

    print(f"Uniaxial: R2={m_uni['r2']:.6f}")
    print(f"GO:       R2={m_go['r2']:.6f}")
    print(f"Difference: {abs(m_uni['r2'] - m_go['r2']):.6f}")

    # GO and uniaxial should produce different results when Kan > 0
    assert abs(m_uni['r2'] - m_go['r2']) > 1e-6, "GO and uniaxial should differ"
    print("  PASSED")
    return m_uni, m_go


def test_adaptive_solvers():
    """Test adaptive ODE solvers against RK4."""
    print()
    print("=" * 70)
    print("TEST 5: Adaptive ODE solvers (RK45, Radau)")
    print("=" * 70)

    H = loadmat(os.path.join(DATA_DIR, 'isotropic_MnZn_ferrite_H.mat'))['HmeasT']
    B = loadmat(os.path.join(DATA_DIR, 'isotropic_MnZn_ferrite_B.mat'))['BmeasT']

    a, k, c, Ms, alpha = 5.75042022, 4.14078615, 1.0, 260686.655, 6.37387538e-08

    B_rk4 = n_loops(a, k, c, Ms, alpha, H, solver='rk4', model_type=0, n_cycles=1, n_steps=50)
    B_rk45 = n_loops(a, k, c, Ms, alpha, H, solver='RK45', model_type=0, n_cycles=1, n_steps=50)
    B_radau = n_loops(a, k, c, Ms, alpha, H, solver='Radau', model_type=0, n_cycles=1, n_steps=50)

    diff_rk45 = np.max(np.abs(B_rk4 - B_rk45))
    diff_radau = np.max(np.abs(B_rk4 - B_radau))

    print(f"Max diff RK4 vs RK45:   {diff_rk45:.6e} T")
    print(f"Max diff RK4 vs Radau:  {diff_radau:.6e} T")

    assert diff_rk45 < 1e-2, f"RK45 differs too much from RK4: {diff_rk45}"
    assert diff_radau < 1e-2, f"Radau differs too much from RK4: {diff_radau}"
    print("  PASSED")


if __name__ == '__main__':
    results = {}
    results['isotropic'] = test_isotropic()
    results['anisotropic'] = test_anisotropic()
    results['kM'] = test_kM_extension()
    test_go_anisotropy()
    test_adaptive_solvers()

    print()
    print("=" * 70)
    print("ALL TESTS PASSED")
    print("=" * 70)
