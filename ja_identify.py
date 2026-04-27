"""
Parameter identification for the Jiles-Atherton model from experimental data.

Implements multiple optimization strategies: Nelder-Mead, differential
evolution, gradient descent, DE+Powell cascade, and two-step identification.
"""

import numpy as np
from scipy.io import loadmat
from scipy.optimize import minimize, differential_evolution

from ja_model import (
    MU0, n_loops, anhysteretic_curve, man,
)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_mat_data(h_path, b_path):
    """Load measured H and B data from .mat files.

    Parameters
    ----------
    h_path : str
        Path to H data .mat file (variable name is auto-detected).
    b_path : str
        Path to B data .mat file.

    Returns
    -------
    HmeasT : ndarray
    BmeasT : ndarray
    """
    h_data = loadmat(h_path)
    b_data = loadmat(b_path)

    # Remove metadata keys
    h_keys = [k for k in h_data if not k.startswith('__')]
    b_keys = [k for k in b_data if not k.startswith('__')]

    HmeasT = np.asarray(h_data[h_keys[0]], dtype=float)
    BmeasT = np.asarray(b_data[b_keys[0]], dtype=float)

    return HmeasT, BmeasT


# ---------------------------------------------------------------------------
# Parameter name handling
# ---------------------------------------------------------------------------

_PARAM_ORDER = ['a', 'k', 'c', 'Ms', 'alpha', 'Kan', 'psi', 't', 'Hperm']


def _params_to_dict(params, param_names):
    """Convert parameter vector to dict of named parameters."""
    return dict(zip(param_names, params))


def _get_model_kwargs(param_dict, extra_kwargs):
    """Build keyword arguments for model functions from parameter dict."""
    kw = {}
    for key in ('Kan', 'psi', 't', 'aniso_type', 'int_method',
                'model_type', 'solver'):
        if key in param_dict:
            kw[key] = param_dict[key]
        elif key in extra_kwargs:
            kw[key] = extra_kwargs[key]
    return kw


# ---------------------------------------------------------------------------
# Target functions
# ---------------------------------------------------------------------------

def target_sse(params, param_names, HmeasT, BmeasT,
               solver='rk4', model_type=0, n_cycles=1, **model_kwargs):
    """Sum of squared errors between measured and simulated B.

    Parameters
    ----------
    params : array_like
        Parameter values in the order given by param_names.
    param_names : list of str
        Names matching params, subset of ['a','k','c','Ms','alpha',
        'Kan','psi','t','Hperm'].
    HmeasT, BmeasT : ndarray
        Measured data.
    solver, model_type, n_cycles : forwarded to n_loops.

    Returns
    -------
    float
        SSE, or large penalty for unphysical/failed cases.
    """
    if HmeasT.shape != BmeasT.shape:
        return 1e30

    pd = _params_to_dict(params, param_names)

    # Physical checks
    for name in ('a', 'Ms', 'alpha', 'Kan'):
        if name in pd and pd[name] < 0:
            return 1e30
    # k can be scalar or (k0, k1, k2) vector
    if 'k' in pd:
        k_val = pd['k']
        try:
            k_arr = np.asarray(k_val, dtype=float)
            if k_arr.ndim == 1 and k_arr.size == 3:
                if k_arr[0] < 0 or k_arr[1] < 0:
                    return 1e30
            elif float(k_val) < 0:
                return 1e30
        except (TypeError, ValueError):
            return 1e30
    if 'c' in pd and (pd['c'] < 0 or pd['c'] > 1):
        return 1e30
    if 't' in pd and (pd['t'] < 0 or pd['t'] > 1):
        return 1e30

    kw = _get_model_kwargs(pd, model_kwargs)
    Hperm = pd.get('Hperm', 0.0)

    try:
        BsimT = n_loops(
            pd.get('a', 0), pd.get('k', 0), pd.get('c', 0),
            pd.get('Ms', 0), pd.get('alpha', 0),
            HmeasT, solver=solver, model_type=model_type,
            Hperm=Hperm, n_cycles=n_cycles,
            **{k: v for k, v in kw.items()
               if k in ('Kan', 'psi', 't', 'aniso_type', 'int_method')},
        )
    except Exception:
        return 1e30

    result = np.sum((BmeasT - BsimT) ** 2)
    if np.isnan(result):
        return 1e30
    return result


def target_relative_sse(params, param_names, HmeasT, BmeasT,
                        solver='rk4', model_type=0, n_cycles=1, **model_kwargs):
    """Sum of squared relative errors: sum(((Bmeas-Bsim)/Bmeas)^2)."""
    if HmeasT.shape != BmeasT.shape:
        return 1e30

    pd = _params_to_dict(params, param_names)

    for name in ('a', 'Ms', 'alpha', 'Kan'):
        if name in pd and pd[name] < 0:
            return 1e30
    # k can be scalar or (k0, k1, k2) vector
    if 'k' in pd:
        k_val = pd['k']
        try:
            k_arr = np.asarray(k_val, dtype=float)
            if k_arr.ndim == 1 and k_arr.size == 3:
                if k_arr[0] < 0 or k_arr[1] < 0:
                    return 1e30
            elif float(k_val) < 0:
                return 1e30
        except (TypeError, ValueError):
            return 1e30
    if 'c' in pd and (pd['c'] < 0 or pd['c'] > 1):
        return 1e30
    if 't' in pd and (pd['t'] < 0 or pd['t'] > 1):
        return 1e30

    kw = _get_model_kwargs(pd, model_kwargs)
    Hperm = pd.get('Hperm', 0.0)

    try:
        BsimT = n_loops(
            pd.get('a', 0), pd.get('k', 0), pd.get('c', 0),
            pd.get('Ms', 0), pd.get('alpha', 0),
            HmeasT, solver=solver, model_type=model_type,
            Hperm=Hperm, n_cycles=n_cycles,
            **{k: v for k, v in kw.items()
               if k in ('Kan', 'psi', 't', 'aniso_type', 'int_method')},
        )
    except Exception:
        return 1e30

    with np.errstate(divide='ignore', invalid='ignore'):
        rel = (BmeasT - BsimT) / BmeasT
    rel = np.where(np.isfinite(rel), rel, 0.0)
    result = np.sum(rel ** 2)
    if np.isnan(result):
        return 1e30
    return result


def target_anhysteretic(params, H, B, Hperm=0.0, **model_kwargs):
    """SSE between measured B and anhysteretic B = mu0*(Man + H).

    Parameters
    ----------
    params : array_like
        [a, Ms, alpha] or [a, Ms, alpha, Kan, psi].
    H, B : ndarray
        Single-loop measured data (column vectors).
    Hperm : float
        Permanent magnetization field (A/m).
    """
    a = params[0]
    Ms = params[1]
    alpha = params[2]
    if a < 0 or Ms < 0 or alpha < 0:
        return 1e30

    H_orig = np.asarray(H, dtype=float).ravel()
    H_shifted = H_orig - Hperm
    B = np.asarray(B, dtype=float).ravel()

    try:
        MahT = anhysteretic_curve(H_shifted, a, Ms, alpha, **model_kwargs)
    except Exception:
        return 1e30

    BahT = (MahT + H_orig) * MU0
    result = np.sum((B - BahT) ** 2)
    if np.isnan(result):
        return 1e30
    return result


# ---------------------------------------------------------------------------
# Data preprocessing
# ---------------------------------------------------------------------------

def estimate_initial_guess(HmeasT, BmeasT):
    """Estimate initial JA parameters from measurement data.

    Returns
    -------
    dict with keys 'a', 'k', 'c', 'Ms', 'alpha'.
    """
    HmeasT = np.asarray(HmeasT, dtype=float)
    BmeasT = np.asarray(BmeasT, dtype=float)

    Bmax = np.max(BmeasT)
    Mmax = Bmax / MU0
    Hc = estimate_coercivity(HmeasT, BmeasT)

    return {
        'a': Hc,
        'k': Hc,
        'c': 0.2,
        'Ms': Mmax,
        'alpha': 1e-6,
    }


def estimate_coercivity(H, B):
    """Estimate coercivity Hc from zero-crossings of B.

    Parameters
    ----------
    H, B : ndarray
        Field and flux density (can be multi-column matrices).

    Returns
    -------
    float
        Mean absolute coercivity (A/m).
    """
    H = np.asarray(H, dtype=float)
    B = np.asarray(B, dtype=float)

    Hc_list = []
    for col in range(H.shape[1] if H.ndim > 1 else 1):
        h = H[:, col] if H.ndim > 1 else H.ravel()
        b = B[:, col] if B.ndim > 1 else B.ravel()
        for i in range(1, len(b)):
            if (b[i - 1] > 0 and b[i] < 0) or (b[i - 1] < 0 and b[i] > 0):
                slope = (b[i] - b[i - 1]) / (h[i] - h[i - 1])
                intercept = b[i - 1] - slope * h[i - 1]
                Hc_list.append(-intercept / slope)

    if not Hc_list:
        return 0.0
    return float(np.mean(np.abs(Hc_list)))


# ---------------------------------------------------------------------------
# Identification methods
# ---------------------------------------------------------------------------

def identify_nelder_mead(HmeasT, BmeasT, x0, bounds=None,
                         param_names=None, relative_error=False,
                         solver='rk4', model_type=0, maxfun=500,
                         n_cycles=1, **model_kwargs):
    """Nelder-Mead simplex optimization (replaces Octave fminsearch).

    Parameters
    ----------
    x0 : ndarray
        Initial parameter values.
    bounds : list of (lo, hi) or None
        Parameter bounds.
    param_names : list of str or None
        Names for x0 elements.
    n_cycles : int
        Number of magnetization cycles for simulation.

    Returns
    -------
    dict with 'params', 'param_names', 'target_value', 'result'.
    """
    if param_names is None:
        param_names = _PARAM_ORDER[:len(x0)]

    target = target_relative_sse if relative_error else target_sse
    func = lambda p: target(p, param_names, HmeasT, BmeasT,
                            solver, model_type, n_cycles, **model_kwargs)

    options = {'maxfev': maxfun, 'disp': False}
    result = minimize(func, np.asarray(x0, dtype=float), method='Nelder-Mead',
                      options=options)

    return {
        'params': dict(zip(param_names, result.x)),
        'param_names': param_names,
        'target_value': result.fun,
        'result': result,
    }


def identify_differential_evolution(HmeasT, BmeasT, bounds,
                                    param_names=None,
                                    relative_error=False,
                                    solver='rk4', model_type=0,
                                    maxiter=1000, popsize=15,
                                    n_cycles=1, **model_kwargs):
    """Differential evolution optimization (replaces Octave de_min).

    Parameters
    ----------
    bounds : list of (lo, hi)
        Parameter bounds.
    n_cycles : int
        Number of magnetization cycles for simulation.

    Returns
    -------
    dict
    """
    if param_names is None:
        param_names = _PARAM_ORDER[:len(bounds)]

    target = target_relative_sse if relative_error else target_sse
    func = lambda p: target(p, param_names, HmeasT, BmeasT,
                            solver, model_type, n_cycles, **model_kwargs)

    result = differential_evolution(func, bounds, maxiter=maxiter,
                                    popsize=popsize, tol=1e-8)

    return {
        'params': dict(zip(param_names, result.x)),
        'param_names': param_names,
        'target_value': result.fun,
        'result': result,
    }


def identify_gradient_descent(HmeasT, BmeasT, x0,
                              param_names=None,
                              theta=1e-4, max_iter=100, min_grad=1e-6,
                              solver='rk4', model_type=0,
                              **model_kwargs):
    """Custom gradient descent with central difference gradients.

    Reimplements GradDescSolver.m with gradient clipping at +/-100.

    Parameters
    ----------
    theta : float
        Step size multiplier.
    max_iter : int
    min_grad : float
        Convergence threshold on max gradient component.

    Returns
    -------
    dict
    """
    if param_names is None:
        param_names = _PARAM_ORDER[:len(x0)]

    target = target_sse
    x = np.asarray(x0, dtype=float).copy()
    f_old = 1e99
    f_new = target(x, param_names, HmeasT, BmeasT, solver, model_type,
                   **model_kwargs)

    for iteration in range(max_iter):
        if f_new >= f_old:
            break

        g = np.zeros(len(x))
        for i in range(len(x)):
            x1 = x.copy()
            x2 = x.copy()
            x1[i] += 1e-8 * abs(x1[i]) if x1[i] != 0 else 1e-8
            x2[i] -= 1e-8 * abs(x2[i]) if x2[i] != 0 else 1e-8
            g[i] = (target(x1, param_names, HmeasT, BmeasT, solver,
                           model_type, **model_kwargs)
                    - target(x2, param_names, HmeasT, BmeasT, solver,
                             model_type, **model_kwargs)) / (x1[i] - x2[i])
            g[i] = np.clip(g[i], -100, 100)

        if np.max(np.abs(g)) < min_grad:
            break

        x_opt = x + x * theta * g
        f_old = f_new
        f_new = target(x_opt, param_names, HmeasT, BmeasT, solver,
                       model_type, **model_kwargs)
        if f_new < f_old:
            x = x_opt

    return {
        'params': dict(zip(param_names, x)),
        'param_names': param_names,
        'target_value': f_new,
        'iterations': iteration + 1,
    }


def identify_de_powell(HmeasT, BmeasT, bounds,
                       param_names=None,
                       solver='rk4', model_type=0,
                       maxiter=1000, popsize=15,
                       **model_kwargs):
    """DE followed by Powell refinement (replaces demo07 cascade).

    Returns
    -------
    dict with 'de_result' and 'powell_result' sub-dicts.
    """
    de_result = identify_differential_evolution(
        HmeasT, BmeasT, bounds, param_names,
        solver=solver, model_type=model_type,
        maxiter=maxiter, popsize=popsize, **model_kwargs)

    # Powell refinement from DE result
    if param_names is None:
        param_names = _PARAM_ORDER[:len(bounds)]
    x0 = np.array([de_result['params'][n] for n in param_names])

    target = lambda p: target_sse(p, param_names, HmeasT, BmeasT,
                                  solver, model_type, **model_kwargs)
    powell_opt = minimize(target, x0, method='Powell',
                          options={'maxiter': 500})
    powell_result = {
        'params': dict(zip(param_names, powell_opt.x)),
        'param_names': param_names,
        'target_value': powell_opt.fun,
        'result': powell_opt,
    }

    return {
        'de_result': de_result,
        'powell_result': powell_result,
    }


# ---------------------------------------------------------------------------
# Two-step identification
# ---------------------------------------------------------------------------

def identify_two_step(HmeasT, BmeasT,
                      bounds_anhyst=None, bounds_hyst=None,
                      solver='rk4', aniso_type='uniaxial',
                      int_method='quad', maxiter=1000,
                      **model_kwargs):
    """Two-step DE identification.

    Step 1: fit anhysteretic parameters (a, Ms, alpha) to major loop tips.
    Step 2: fix anhyst params, fit hysteresis parameters (k, c).

    Parameters
    ----------
    HmeasT, BmeasT : ndarray
        Measurement data.
    bounds_anhyst : list of 3 (lo, hi) tuples or None
        Bounds for (a, Ms, alpha).
    bounds_hyst : list of 2 (lo, hi) tuples or None
        Bounds for (k, c).
    maxiter : int
        Maximum DE iterations for both steps (default 1000).

    Returns
    -------
    dict with 'step1' and 'step2' sub-dicts, plus 'params'.
    """
    HmeasT = np.asarray(HmeasT, dtype=float)
    BmeasT = np.asarray(BmeasT, dtype=float)

    # Find major loop (column with largest B range)
    b_ranges = np.ptp(BmeasT, axis=0)
    major_col = np.argmax(b_ranges)
    H_major = HmeasT[:, major_col]
    B_major = BmeasT[:, major_col]

    # Default bounds
    if bounds_anhyst is None:
        Bmax = np.max(B_major)
        Mmax = Bmax / MU0
        Hc = estimate_coercivity(H_major.reshape(-1, 1),
                                 B_major.reshape(-1, 1))
        bounds_anhyst = [(0.2 * Hc, 5.0 * Hc),
                         (Mmax, 2.0 * Mmax),
                         (1e-8, 1e-3)]

    # Step 1: fit anhysteretic
    anhyst_names = ['a', 'Ms', 'alpha']
    func1 = lambda p: target_anhysteretic(
        p, H_major, B_major,
        aniso_type=aniso_type, int_method=int_method)

    res1 = differential_evolution(func1, bounds_anhyst, maxiter=maxiter,
                                  popsize=15, tol=1e-8)
    a_opt, Ms_opt, alpha_opt = res1.x

    # Step 2: fit hysteresis (k, c) with anhyst params fixed
    if bounds_hyst is None:
        Hc = estimate_coercivity(H_major.reshape(-1, 1),
                                 B_major.reshape(-1, 1))
        bounds_hyst = [(0.2 * Hc, 5.0 * Hc),
                       (1e-6, 1.0)]

    hyst_names = ['k', 'c']
    all_names_5 = ['a', 'k', 'c', 'Ms', 'alpha']

    def func2(p):
        full_params = [a_opt, p[0], p[1], Ms_opt, alpha_opt]
        return target_sse(full_params, all_names_5, HmeasT, BmeasT,
                          solver=solver, **model_kwargs)

    res2 = differential_evolution(func2, bounds_hyst, maxiter=maxiter,
                                  popsize=30, tol=1e-8)
    k_opt, c_opt = res2.x

    all_params = {
        'a': a_opt, 'k': k_opt, 'c': c_opt,
        'Ms': Ms_opt, 'alpha': alpha_opt,
    }

    return {
        'step1': {'params': dict(zip(anhyst_names, res1.x)),
                  'target_value': res1.fun, 'result': res1},
        'step2': {'params': {'k': k_opt, 'c': c_opt},
                  'target_value': res2.fun, 'result': res2},
        'params': all_params,
    }


# ---------------------------------------------------------------------------
# Goodness-of-fit metrics
# ---------------------------------------------------------------------------

def calc_metrics(Bmeas, Bsim, n_params):
    """Calculate RMSE, R² and adjusted R².

    Parameters
    ----------
    Bmeas, Bsim : ndarray
        Measured and simulated B values (flattened).
    n_params : int
        Number of fitted parameters.

    Returns
    -------
    dict with 'rmse', 'r2', 'r2_adj', 'sse', 'sst', 'n_points'.
    """
    Bmeas = np.asarray(Bmeas, dtype=float).ravel()
    Bsim = np.asarray(Bsim, dtype=float).ravel()
    n = len(Bmeas)

    sse = np.sum((Bmeas - Bsim) ** 2)
    sst = np.sum((Bmeas - np.mean(Bmeas)) ** 2)
    rmse = np.sqrt(sse / n)
    r2 = 1.0 - sse / sst if sst > 0 else 0.0
    r2_adj = 1.0 - (sse / (n - n_params)) / (sst / (n - 1)) if n > n_params and sst > 0 else 0.0

    return {
        'rmse': rmse,
        'r2': r2,
        'r2_adj': r2_adj,
        'sse': sse,
        'sst': sst,
        'n_points': n,
        'n_params': n_params,
    }


# ---------------------------------------------------------------------------
# Joint two-step identification (shared alloy parameters)
# ---------------------------------------------------------------------------

def identify_joint_two_step(HmeasT_1, BmeasT_1, HmeasT_2, BmeasT_2,
                            bounds_anhyst=None, bounds_hyst=None,
                            aniso=False,
                            solver='rk4', aniso_type='uniaxial',
                            int_method='quad', maxiter=1000,
                            n_cycles=1, **model_kwargs):
    """Joint two-step identification for two samples from the same alloy.

    Step 1: Fit shared anhysteretic parameters (a, Ms, alpha) — and Kan
    when aniso=True — on the combined anhysteretic curves of both
    major loops.
    Step 2: Fix shared params, fit per-variant hysteresis parameters
    (k, c, Hperm) — and psi when aniso=True — independently.

    Parameters
    ----------
    HmeasT_1, BmeasT_1 : ndarray
        First sample measurement data.
    HmeasT_2, BmeasT_2 : ndarray
        Second sample measurement data.
    bounds_anhyst : list of (lo, hi) or None
        Bounds for (a, Ms, alpha) or (a, Ms, alpha, Kan).
    bounds_hyst : list of (lo, hi) or None
        Bounds for (k, c, Hperm) or (k, c, Hperm, psi).
    aniso : bool
        If True, include anisotropic parameters (Kan, psi).
    n_cycles : int
        Number of magnetization cycles for simulation.

    Returns
    -------
    dict with 'shared', 'variant_1', 'variant_2', 'metrics_1', 'metrics_2'.
    """
    HmeasT_1 = np.asarray(HmeasT_1, dtype=float)
    BmeasT_1 = np.asarray(BmeasT_1, dtype=float)
    HmeasT_2 = np.asarray(HmeasT_2, dtype=float)
    BmeasT_2 = np.asarray(BmeasT_2, dtype=float)

    # Find major loops
    major_col_1 = np.argmax(np.ptp(BmeasT_1, axis=0))
    major_col_2 = np.argmax(np.ptp(BmeasT_2, axis=0))
    H_maj1 = HmeasT_1[:, major_col_1]
    B_maj1 = BmeasT_1[:, major_col_1]
    H_maj2 = HmeasT_2[:, major_col_2]
    B_maj2 = BmeasT_2[:, major_col_2]

    # Default bounds for anhysteretic step
    if bounds_anhyst is None:
        Bmax = max(np.max(B_maj1), np.max(B_maj2))
        Mmax = Bmax / MU0
        Hc1 = estimate_coercivity(H_maj1.reshape(-1, 1), B_maj1.reshape(-1, 1))
        Hc2 = estimate_coercivity(H_maj2.reshape(-1, 1), B_maj2.reshape(-1, 1))
        Hc = max(Hc1, Hc2)
        if aniso:
            bounds_anhyst = [(0.2 * Hc, 5.0 * Hc),
                             (0.8 * Mmax, 2.0 * Mmax),
                             (1e-12, 1e-3),
                             (1.0, 5000.0)]
        else:
            bounds_anhyst = [(0.2 * Hc, 5.0 * Hc),
                             (0.8 * Mmax, 2.0 * Mmax),
                             (1e-12, 1e-3)]

    # Step 1: fit shared anhysteretic parameters on both major loops
    if aniso:
        anhyst_names = ['a', 'Ms', 'alpha', 'Kan']

        def func1(p):
            a, Ms, alpha, Kan = p
            sse1 = target_anhysteretic(
                [a, Ms, alpha], H_maj1, B_maj1,
                aniso_type=aniso_type, int_method=int_method,
                Kan=Kan, psi=0.0)
            sse2 = target_anhysteretic(
                [a, Ms, alpha], H_maj2, B_maj2,
                aniso_type=aniso_type, int_method=int_method,
                Kan=Kan, psi=0.0)
            return sse1 + sse2
    else:
        anhyst_names = ['a', 'Ms', 'alpha']

        def func1(p):
            return (target_anhysteretic(p, H_maj1, B_maj1) +
                    target_anhysteretic(p, H_maj2, B_maj2))

    res1 = differential_evolution(func1, bounds_anhyst, maxiter=maxiter,
                                  popsize=15, tol=1e-8)
    shared = dict(zip(anhyst_names, res1.x))

    # Step 2: fit per-variant hysteresis parameters with shared params fixed
    if bounds_hyst is None:
        Hc1 = estimate_coercivity(H_maj1.reshape(-1, 1), B_maj1.reshape(-1, 1))
        Hc2 = estimate_coercivity(H_maj2.reshape(-1, 1), B_maj2.reshape(-1, 1))
        if aniso:
            bounds_hyst = [(0.2 * min(Hc1, Hc2), 5.0 * max(Hc1, Hc2)),
                           (1e-6, 1.0),
                           (-2.0, 2.0),
                           (-np.pi, np.pi)]
        else:
            bounds_hyst = [(0.2 * min(Hc1, Hc2), 5.0 * max(Hc1, Hc2)),
                           (1e-6, 1.0),
                           (-2.0, 2.0)]

    if aniso:
        hyst_names = ['k', 'c', 'Hperm', 'psi']
        all_names = ['a', 'k', 'c', 'Ms', 'alpha', 'Kan', 'psi', 'Hperm']
    else:
        hyst_names = ['k', 'c', 'Hperm']
        all_names = ['a', 'k', 'c', 'Ms', 'alpha', 'Hperm']

    def make_func2(HmeasT, BmeasT):
        def func2(p):
            if aniso:
                full = [shared['a'], p[0], p[1], shared['Ms'],
                        shared['alpha'], shared['Kan'], p[3], p[2]]
            else:
                full = [shared['a'], p[0], p[1], shared['Ms'],
                        shared['alpha'], p[2]]
            return target_sse(full, all_names, HmeasT, BmeasT,
                              solver=solver, n_cycles=n_cycles,
                              **model_kwargs)
        return func2

    res2_1 = differential_evolution(make_func2(HmeasT_1, BmeasT_1),
                                    bounds_hyst, maxiter=maxiter,
                                    popsize=30, tol=1e-8)
    res2_2 = differential_evolution(make_func2(HmeasT_2, BmeasT_2),
                                    bounds_hyst, maxiter=maxiter,
                                    popsize=30, tol=1e-8)

    variant_1 = dict(zip(hyst_names, res2_1.x))
    variant_2 = dict(zip(hyst_names, res2_2.x))

    # Build full parameter dicts for metrics
    params_1 = {**shared, **variant_1}
    params_2 = {**shared, **variant_2}

    # Compute simulated B and metrics
    n_shared = len(anhyst_names)
    n_hyst = len(hyst_names)

    def simulate(params, HmeasT):
        return n_loops(
            params.get('a', 0), params.get('k', 0), params.get('c', 0),
            params.get('Ms', 0), params.get('alpha', 0),
            HmeasT, solver=solver,
            Hperm=params.get('Hperm', 0.0), n_cycles=n_cycles,
            Kan=params.get('Kan', 0.0), psi=params.get('psi', 0.0),
            aniso_type=aniso_type, int_method=int_method,
        )

    Bsim_1 = simulate(params_1, HmeasT_1)
    Bsim_2 = simulate(params_2, HmeasT_2)

    metrics_1 = calc_metrics(BmeasT_1, Bsim_1, n_shared + n_hyst)
    metrics_2 = calc_metrics(BmeasT_2, Bsim_2, n_shared + n_hyst)

    return {
        'shared': shared,
        'variant_1': variant_1,
        'variant_2': variant_2,
        'params_1': params_1,
        'params_2': params_2,
        'metrics_1': metrics_1,
        'metrics_2': metrics_2,
        'step1': {'params': shared, 'target_value': res1.fun, 'result': res1},
        'step2_1': {'params': variant_1, 'target_value': res2_1.fun, 'result': res2_1},
        'step2_2': {'params': variant_2, 'target_value': res2_2.fun, 'result': res2_2},
    }
