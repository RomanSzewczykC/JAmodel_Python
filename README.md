# JAmodel_Python

Python implementation of the Jiles-Atherton model of magnetic hysteresis, ported from the original Octave/MATLAB repository by Roman Szewczyk.

Converted automaticaly from the repo: github.com/romanszewczyk

## Features

- **Isotropic model** — Langevin anhysteretic magnetization
- **Anisotropic model** — Uniaxial and grain-oriented (GO) anisotropy
- **Mixed model** — Weighted combination of isotropic and anisotropic phases
- **k(M) extension** — Magnetization-dependent pinning parameter [Szewczyk 2007]
- **Multiple ODE solvers** — RK4 (fixed step), RK45, RK23, Radau (adaptive)
- **Parameter identification** — Differential Evolution, Nelder-Mead, gradient descent
- **Test data included** — MnZn ferrite, amorphous alloy, M130-27s electric steel

## Quick Start

```bash
# Run validation tests
python3 tests/test_validation.py

# Run demos
python3 demo_isotropic.py
python3 demo_anisotropic.py
python3 demo_identification.py
```

## Files

| File | Description |
|------|-------------|
| `ja_model.py` | Core physics: anhysteretic curves, ODE solvers, k(M) |
| `ja_identify.py` | Parameter identification methods and metrics |
| `demo_*.py` | Demonstration scripts for each model variant |
| `tests/test_validation.py` | Validation against original Octave results |
| `documentation.md` | Complete technical documentation |
| `validation_report.md` | Validation results and known limitations |

## Data

Four B(H) characteristic datasets from the original repository:

| Dataset | Material | Type | Shape |
|---------|----------|------|-------|
| `isotropic_MnZn_ferrite` | Soft ferrite | Isotropic | 129 × 4 |
| `isotropic_MnZn_HP_ferrite` | High-perm ferrite | Isotropic | 129 × 4 |
| `anisotropic_amorphous` | Metallic glass | Anisotropic | 322 × 1 |
| `mixed_M130_27s` | Grain-oriented steel | Mixed | 256 × 3 |

Data provided in MATLAB v7 `.mat` format and plain `.txt` format.

## Requirements

- Python 3.8+
- numpy
- scipy
- matplotlib

## References

1. D.C. Jiles, D.L. Atherton, "Theory of ferromagnetic hysteresis," *JMMM* **61** (1986) 48.
2. A. Ramesh et al., "A model of anisotropic anhysteretic magnetization," *IEEE Trans. Magn.* **32** (1996) 4234.
3. R. Szewczyk, "Extension of the model of the magnetic characteristics of anisotropic metallic glasses," *J. Phys. D* **40** (2007) 4109.
4. R. Storn, K. Price, "Differential Evolution," *J. Global Optim.* **11** (1997) 341.
