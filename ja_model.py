"""
Jiles-Atherton model of magnetic hysteresis.

Consolidates isotropic, anisotropic (uniaxial and grain-oriented),
and mixed variants into a single module.

References:
    [1] Jiles D.C., Atherton D. "Theory of ferromagnetic hysteresis"
        Journal of Magnetism and Magnetic Materials 61 (1986) 48.
    [2] Ramesh A., Jiles D., Roderik J. "A model of anisotropic
        anhysteretic magnetization" IEEE Trans. Magn. 32 (1996) 4234.
    [3] Chwastek K., Szczyglowski J. "Identification of a hysteresis
        model parameters with genetic algorithms" Math. Comp. Sim. 71 (2006).
    [4] Szewczyk R. "Extension of the model of the magnetic
        characteristics of anisotropic metallic glasses"
        J. Phys. D: Appl. Phys. 40 (2007) 4109.
"""

import numpy as np
from scipy.integrate import quad as scipy_quad
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

MU0 = 4.0 * np.pi * 1e-7


# ---------------------------------------------------------------------------
# k(M) evaluation (Szewczyk 2007 extension)
# ---------------------------------------------------------------------------

def _eval_k(k, M, Ms):
    """Evaluate k, supporting both constant k and k(M) from Szewczyk 2007.

    For variable k: k = (k0, k1, k2) where
        k = k0 + (exp(k2*(1-|M|/Ms)) - 1) / (exp(k2) - 1) * (k1 - k0)
    """
    try:
        k_vec = np.asarray(k, dtype=float)
        if k_vec.ndim == 1 and k_vec.size == 3:
            k0, k1, k2 = k_vec[0], k_vec[1], k_vec[2]
            if Ms <= 0:
                return float(k0)
            x = abs(M) / Ms
            x = np.clip(x, 0.0, 1.0)
            if abs(k2) < 1e-10:
                return k0 + (1.0 - x) * (k1 - k0)
            num = np.exp(k2 * (1.0 - x)) - 1.0
            den = np.exp(k2) - 1.0
            if abs(den) < 1e-70:
                den = 1e-70
            return k0 + (num / den) * (k1 - k0)
    except (TypeError, ValueError):
        pass
    return float(k)


def _k_is_valid(k):
    """Check if k parameter is physically valid."""
    try:
        k_vec = np.asarray(k, dtype=float)
        if k_vec.ndim == 1 and k_vec.size == 3:
            return k_vec[0] > 0 and k_vec[1] > 0
    except (TypeError, ValueError):
        pass
    return float(k) >= 0


# ---------------------------------------------------------------------------
# Anhysteretic magnetization
# ---------------------------------------------------------------------------

def man_isotropic(a, Ms, He):
    """Langevin function: Man = Ms * (coth(He/a) - a/He). He=0 returns 0."""
    scalar_input = np.ndim(He) == 0
    He = np.atleast_1d(np.asarray(He, dtype=float))
    if Ms == 0 or a == 0:
        result = np.zeros_like(He)
        return float(result[0]) if scalar_input else result

    singular = He == 0
    He_safe = He.copy()
    He_safe[singular] = 1.0

    result = Ms * (1.0 / np.tanh(He_safe / a) - a / He_safe)
    result[singular] = 0.0
    return float(result[0]) if scalar_input else result


def _anisotropy_integrands(He, a, Ms, Kan, psi, aniso_type):
    """Return (F1, F2) callables for the anisotropic Man integral.

    Subtracts max exponent before exp() to avoid overflow for large
    He/a or Kan/(Ms*a*MU0). The constant cancels in the ratio p1/p2.
    """
    if aniso_type == 'go':
        def e_avg(theta):
            return ((He / a) * np.cos(theta)
                    - 0.5 * Kan / (Ms * a * MU0)
                    * ((np.cos(psi - theta)**2 * np.sin(psi - theta)**2
                        + 0.25 * np.sin(psi - theta)**4)
                       + (np.cos(psi + theta)**2 * np.sin(psi + theta)**2
                          + 0.25 * np.sin(psi + theta)**4)))
    else:
        def e_avg(theta):
            return ((He / a) * np.cos(theta)
                    - 0.5 * Kan / (Ms * a * MU0)
                    * (np.sin(psi - theta)**2 + np.sin(psi + theta)**2))

    theta_probe = np.linspace(0.0, np.pi, 21)
    e_probe = e_avg(theta_probe)
    e_max = float(np.max(e_probe))
    if not np.isfinite(e_max):
        e_max = 0.0

    def F1(theta):
        e = e_avg(theta) - e_max
        e = np.where(e < -700.0, -700.0, e)
        return np.exp(e) * np.sin(theta) * np.cos(theta)

    def F2(theta):
        e = e_avg(theta) - e_max
        e = np.where(e < -700.0, -700.0, e)
        return np.exp(e) * np.sin(theta)

    return F1, F2


def man_anisotropic(a, Ms, Kan, psi, He, aniso_type='uniaxial',
                    int_method='quad'):
    """Anisotropic anhysteretic magnetization.

    Falls back to isotropic Langevin when Kan=0.
    """
    scalar_input = np.ndim(He) == 0
    He = np.atleast_1d(np.asarray(He, dtype=float))
    if He.ndim > 1 and He.shape[0] > 1 and He.shape[1] > 1:
        raise ValueError("He must be a scalar or vector, not a matrix")
    if Ms == 0 or a == 0:
        result = np.zeros_like(He)
        return float(result[0]) if scalar_input else result

    singular = He == 0
    He_safe = He.copy()
    He_safe[singular] = 1.0

    if Kan == 0:
        result = Ms * (1.0 / np.tanh(He_safe / a) - a / He_safe)
    else:
        He_flat = He_safe.ravel()
        result = np.empty_like(He_flat)
        for j in range(len(He_flat)):
            F1, F2 = _anisotropy_integrands(He_flat[j], a, Ms, Kan, psi,
                                            aniso_type)
            if int_method == 'trapz':
                p1 = quad_trapz(F1, 0.0, np.pi, 90)
                p2 = quad_trapz(F2, 0.0, np.pi, 90)
            else:
                p1, _ = scipy_quad(F1, 0.0, np.pi)
                p2, _ = scipy_quad(F2, 0.0, np.pi)

            if p2 == 0 or not np.isfinite(p1) or not np.isfinite(p2):
                result[j] = 0.0
            else:
                result[j] = Ms * p1 / p2
        result = result.reshape(He_safe.shape)

    result[singular] = 0.0
    return float(result[0]) if scalar_input else result


def man_mixed(a, Ms, Kan, psi, t, He, aniso_type='uniaxial',
              int_method='quad'):
    """Mixed anhysteretic magnetization: t*Man_aniso + (1-t)*Man_iso."""
    aniso_part = man_anisotropic(a, Ms, Kan, psi, He, aniso_type, int_method)
    iso_part = man_isotropic(a, Ms, He)
    return t * aniso_part + (1.0 - t) * iso_part


def man(a, Ms, He, Kan=0.0, psi=0.0, t=None, aniso_type='uniaxial',
        int_method='quad'):
    """Unified anhysteretic magnetization dispatcher."""
    if Kan == 0 and t is None:
        return man_isotropic(a, Ms, He)
    if t is not None:
        return man_mixed(a, Ms, Kan, psi, t, He, aniso_type, int_method)
    return man_anisotropic(a, Ms, Kan, psi, He, aniso_type, int_method)


# ---------------------------------------------------------------------------
# Derivatives of Man (numerical central difference)
# ---------------------------------------------------------------------------

_DH = 1e-6


def dman_isotropic(a, Ms, He):
    return (man_isotropic(a, Ms, He + _DH)
            - man_isotropic(a, Ms, He - _DH)) / (2.0 * _DH)


def dman_anisotropic(a, Ms, Kan, psi, He, aniso_type='uniaxial',
                     int_method='quad'):
    return (man_anisotropic(a, Ms, Kan, psi, He + _DH, aniso_type, int_method)
            - man_anisotropic(a, Ms, Kan, psi, He - _DH,
                              aniso_type, int_method)) / (2.0 * _DH)


def dman_mixed(a, Ms, Kan, psi, t, He, aniso_type='uniaxial',
               int_method='quad'):
    return (man_mixed(a, Ms, Kan, psi, t, He + _DH, aniso_type, int_method)
            - man_mixed(a, Ms, Kan, psi, t, He - _DH,
                        aniso_type, int_method)) / (2.0 * _DH)


def dman(a, Ms, He, Kan=0.0, psi=0.0, t=None, aniso_type='uniaxial',
         int_method='quad'):
    if Kan == 0 and t is None:
        return dman_isotropic(a, Ms, He)
    if t is not None:
        return dman_mixed(a, Ms, Kan, psi, t, He, aniso_type, int_method)
    return dman_anisotropic(a, Ms, Kan, psi, He, aniso_type, int_method)


# ---------------------------------------------------------------------------
# Core ODE right-hand side
# ---------------------------------------------------------------------------

def dMdH(a, k, c, Ms, alpha, M, H, Hstart, Hend, model_type=0,
         Kan=0.0, psi=0.0, t=None, aniso_type='uniaxial', int_method='quad'):
    """Right-hand side of the JA ODE: dM/dH."""
    He = H + alpha * M
    Malpha = man(a, Ms, He, Kan, psi, t, aniso_type, int_method)

    dM1 = Malpha - M
    delta = 1.0 if Hend >= Hstart else -1.0

    if Hend > Hstart:
        dM1 = max(dM1, 0.0)
    elif Hend < Hstart:
        dM1 = min(dM1, 0.0)

    dMan_val = dman(a, Ms, He, Kan, psi, t, aniso_type, int_method)
    k_eff = _eval_k(k, M, Ms)

    if model_type == 0:
        dM2 = (1.0 + c) * (delta * k_eff - alpha * (Malpha - M))
        if abs(dM2) < 1e-70:
            dM2 = 1e-70
        dM3 = c / (1.0 + c) * dMan_val
        return dM1 / dM2 + dM3

    elif model_type == 1:
        dM1_full = Malpha - M
        dM2_num = dM1 / (delta * k_eff - alpha * dM1_full) + c * dMan_val
        dM2_den = 1.0 + c - c * alpha * dMan_val
        if abs(dM2_den) < 1e-70:
            dM2_den = 1e-70
        return dM2_num / dM2_den

    elif model_type == 2:
        dM2_num = delta * k_eff * c * dMan_val + dM1
        dM2_den = (delta * k_eff - alpha * dM1
                   - delta * k_eff * c * alpha * dMan_val)
        if abs(dM2_den) < 1e-70:
            dM2_den = 1e-70
        return dM2_num / dM2_den

    elif model_type == 3:
        dM2_den = 1.0 - c * alpha * dMan_val
        if abs(dM2_den) < 1e-70:
            dM2_den = 1e-70
        return (dM1 / (delta * k_eff) + c * dMan_val) / dM2_den

    else:
        raise ValueError("Unknown model_type: " + str(model_type))


# ---------------------------------------------------------------------------
# ODE solvers
# ---------------------------------------------------------------------------

def rk4(fun, t_span, y0, n_steps=50):
    """Fixed-step 4th-order Runge-Kutta solver."""
    t0, t1 = t_span
    step = (t1 - t0) / n_steps
    t_res = np.linspace(t0, t1, n_steps + 1)
    y_res = np.zeros(n_steps + 1)
    y_res[0] = y0

    for i in range(n_steps):
        a1 = step * fun(t_res[i], y_res[i])
        a2 = step * fun(t_res[i] + step / 2.0, y_res[i] + a1 / 2.0)
        a3 = step * fun(t_res[i] + step / 2.0, y_res[i] + a2 / 2.0)
        a4 = step * fun(t_res[i] + step, y_res[i] + a3)
        y_res[i + 1] = y_res[i] + (a1 + 2.0 * a2 + 2.0 * a3 + a4) / 6.0

    return t_res, y_res


def solve_ode(a, k, c, Ms, alpha, Hstart, Hend, M0,
              solver='rk4', model_type=0,
              Kan=0.0, psi=0.0, t=None,
              aniso_type='uniaxial', int_method='quad',
              n_steps=50):
    """Solve the JA ODE over one monotonic field segment."""
    if Hend == Hstart:
        return np.array([Hend, Hstart]), np.array([M0, M0])

    def rhs(H_val, M_val):
        return dMdH(a, k, c, Ms, alpha, M_val, H_val, Hstart, Hend,
                    model_type, Kan, psi, t, aniso_type, int_method)

    span_abs = abs(Hend - Hstart)

    if solver == 'rk4':
        return rk4(rhs, (Hstart, Hend), M0, n_steps)

    ivp_methods = {'RK23': 'RK23', 'RK45': 'RK45', 'Radau': 'Radau'}
    method = ivp_methods.get(solver, 'RK45')
    opts = dict(rtol=1e-4, atol=1e-6,
                max_step=span_abs / 10.0,
                first_step=span_abs / 10.0)
    sol = solve_ivp(rhs, (Hstart, Hend), [M0], method=method,
                    dense_output=True, **opts)
    return sol.t, sol.y[0]


# ---------------------------------------------------------------------------
# Hysteresis loop computation
# ---------------------------------------------------------------------------

def _interp_cubic(Hi, Mi, H_points):
    """Cubic interpolation of (Hi, Mi) onto H_points."""
    Hi = np.asarray(Hi, dtype=float)
    Mi = np.asarray(Mi, dtype=float)
    H_points = np.asarray(H_points, dtype=float)

    Hi[np.isnan(Hi)] = 1.0
    Mi[np.isnan(Mi)] = 1.0

    if len(Hi) > 2:
        order = np.argsort(Hi)
        Hi_s = Hi[order]
        Mi_s = Mi[order]
        mask = np.diff(Hi_s, prepend=-np.inf) > 0
        Hi_u = Hi_s[mask]
        Mi_u = Mi_s[mask]
        if len(Hi_u) > 2:
            cs = CubicSpline(Hi_u, Mi_u)
            return cs(H_points)
        else:
            return np.full_like(H_points, Mi_u[-1] if len(Mi_u) > 0 else 0.0)
    else:
        return np.full_like(H_points, Mi[-1] if len(Mi) > 0 else 0.0)


def single_loop(a, k, c, Ms, alpha, H, M0=0.0,
                solver='rk4', model_type=0,
                Kan=0.0, psi=0.0, t=None,
                aniso_type='uniaxial', int_method='quad',
                Hperm=0.0, n_cycles=1, n_steps=50):
    """Compute a single hysteresis loop B(H).

    Note on n_cycles: re-tracing the same H array with a non-zero
    starting M does not converge to a closed major loop. Use n_cycles=1.
    """
    H_orig = np.asarray(H, dtype=float).ravel()
    if H_orig.ndim != 1:
        raise ValueError("H must be a 1-D vector")
    if len(H_orig) < 2:
        raise ValueError("H must have at least 2 elements")

    H = H_orig - Hperm
    M0_current = M0

    for _ in range(n_cycles):
        Mw = np.zeros(len(H))
        Mw[0] = M0_current

        if len(H) == 2:
            Hi, Mi = solve_ode(a, k, c, Ms, alpha, H[0], H[1], M0_current,
                               solver, model_type, Kan, psi, t, aniso_type,
                               int_method, n_steps)
            Hi = np.asarray(Hi, dtype=float)
            Mi = np.asarray(Mi, dtype=float)
            Hi[np.isnan(Hi)] = 1.0
            Mi[np.isnan(Mi)] = 1.0
            Mw = np.array([M0_current, Mi[-1]])
            M0_current = Mw[-1]
            continue

        ip = 0
        ik = 1
        m0 = M0_current

        while ik < len(H) - 1:
            if H[ik] > H[ip]:
                if H[ik + 1] >= H[ik]:
                    ik += 1
                else:
                    Hi, Mi = solve_ode(a, k, c, Ms, alpha, H[ip], H[ik], m0,
                                       solver, model_type, Kan, psi, t,
                                       aniso_type, int_method, n_steps)
                    Hi = np.asarray(Hi, dtype=float)
                    Mi = np.asarray(Mi, dtype=float)
                    if ip + 1 <= ik:
                        Mw[ip + 1:ik + 1] = _interp_cubic(Hi, Mi,
                                                          H[ip + 1:ik + 1])
                    m0 = Mi[-1]
                    ip = ik
                    ik = ip + 1

            elif H[ik] < H[ip]:
                if H[ik + 1] <= H[ik]:
                    ik += 1
                else:
                    Hi, Mi = solve_ode(a, k, c, Ms, alpha, H[ip], H[ik], m0,
                                       solver, model_type, Kan, psi, t,
                                       aniso_type, int_method, n_steps)
                    Hi = np.asarray(Hi, dtype=float)
                    Mi = np.asarray(Mi, dtype=float)
                    if ip + 1 <= ik:
                        Mw[ip + 1:ik + 1] = _interp_cubic(Hi, Mi,
                                                          H[ip + 1:ik + 1])
                    m0 = Mi[-1]
                    ip = ik
                    ik = ip + 1

            else:
                ik += 1

        Hi, Mi = solve_ode(a, k, c, Ms, alpha, H[ip], H[ik], m0,
                           solver, model_type, Kan, psi, t,
                           aniso_type, int_method, n_steps)
        Hi = np.asarray(Hi, dtype=float)
        Mi = np.asarray(Mi, dtype=float)
        if ip + 1 <= ik:
            Mw[ip + 1:ik + 1] = _interp_cubic(Hi, Mi, H[ip + 1:ik + 1])

        M0_current = Mw[-1]

    Bw = MU0 * (Mw + H_orig)
    return H_orig.copy(), Bw


def n_loops(a, k, c, Ms, alpha, HmeasT,
            solver='rk4', model_type=0,
            Kan=0.0, psi=0.0, t=None,
            aniso_type='uniaxial', int_method='quad',
            Hperm=0.0, n_cycles=1, n_steps=50):
    """Compute multiple hysteresis loops."""
    if a < 0 or not _k_is_valid(k) or c < 0 or c > 1 or alpha < 0 or Kan < 0:
        return np.zeros_like(HmeasT)
    if t is not None and (t < 0 or t > 1):
        return np.zeros_like(HmeasT)

    HmeasT = np.asarray(HmeasT, dtype=float)
    if HmeasT.ndim == 1:
        HmeasT = HmeasT.reshape(-1, 1)

    BsimT = np.zeros_like(HmeasT)
    initial_curve = np.all(HmeasT[0, :] == 0)
    M0 = 0.0

    for col in range(HmeasT.shape[1]):
        H = HmeasT[:, col].copy()
        if not initial_curve:
            H = np.concatenate([[0.0], H])

        _, Bw = single_loop(a, k, c, Ms, alpha, H, M0, solver, model_type,
                            Kan, psi, t, aniso_type, int_method,
                            Hperm=Hperm, n_cycles=n_cycles, n_steps=n_steps)

        if not initial_curve:
            Bw = Bw[1:]
            n = len(Bw)
            Bw = Bw + np.linspace(0, Bw[0] - Bw[-1], n)
            if abs(Hperm) < 1e-10:
                Bw = Bw - (np.max(Bw) + np.min(Bw)) / 2.0

        BsimT[:, col] = Bw

    return BsimT


# ---------------------------------------------------------------------------
# Anhysteretic curve (continuity-preserving root finder)
# ---------------------------------------------------------------------------

def anhysteretic_curve(H, a, Ms, alpha, Kan=0.0, psi=0.0,
                       t=None, aniso_type='uniaxial', int_method='quad'):
    """Compute anhysteretic magnetization curve M_anh(H).

    Solves M = Man(H + alpha*M) for each H. For materials with strong
    anisotropy (e.g. easy axis with large Kan), the implicit equation
    can have three roots. The continuous branch is selected by sweeping
    H from negative to positive and using the previous M as a local
    bracket starting point.
    """
    H = np.asarray(H, dtype=float).ravel()
    n = len(H)
    MahT = np.zeros(n)

    order = np.argsort(H)
    M_prev = -Ms

    for idx in order:
        h = H[idx]

        def func(M_val):
            return M_val - man(a, Ms, h + alpha * M_val,
                               Kan, psi, t, aniso_type, int_method)

        delta = max(0.05 * Ms, abs(M_prev) * 0.1, 1.0)
        Mlo = M_prev - delta
        Mhi = M_prev + delta
        f_lo = func(Mlo)
        f_hi = func(Mhi)

        for _expand in range(8):
            if f_lo * f_hi < 0:
                break
            Mlo = max(-Ms * 1.05, Mlo - delta)
            Mhi = min(Ms * 1.05, Mhi + delta)
            f_lo = func(Mlo)
            f_hi = func(Mhi)
            delta *= 1.5

        if f_lo * f_hi < 0:
            try:
                M_sol = brentq(func, Mlo, Mhi, xtol=1e-3, rtol=1e-6)
            except ValueError:
                M_sol = M_prev
        else:
            try:
                M_sol = brentq(func, -Ms, Ms, xtol=1e-3, rtol=1e-6)
            except ValueError:
                M_sol = M_prev

        MahT[idx] = M_sol
        M_prev = M_sol

    return MahT


# ---------------------------------------------------------------------------
# Numerical integration
# ---------------------------------------------------------------------------

def quad_trapz(f, xstart, xend, n_points=90):
    """Trapezoidal numerical integration."""
    x = np.linspace(xstart, xend, n_points)
    y = f(x)
    return np.trapezoid(y, x)


def calc_a_from_initial_permeability_isotropic(Ms, mu_i):
    """Estimate parameter a from initial relative permeability.

    From the Langevin limit Ms/(3*a) = mu_i, so a = Ms / (3 * mu_i).
    """
    return Ms / (3.0 * mu_i)
