"""Symmetry energy and its density derivatives for unpolarized uniform matter.

The density exponent is ``alpha`` in the t3/6 interaction convention.  These
expressions assume equal neutron and proton bare masses.  Units are MeV for S
and MeV fm^(3*n) for the n-th derivative with respect to rho in fm^-3.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

from .parameters import SkyrmeParameters


def _density_array(rho: object) -> np.ndarray:
    """Validate a positive scalar or array without clipping its entries."""
    if np.iscomplexobj(rho):
        raise ValueError("Density must be real, finite, and strictly positive.")
    try:
        raw = np.asarray(rho)
        if raw.dtype.kind == "b":
            raise ValueError("Boolean values are not densities.")
        density = np.asarray(rho, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Density must be a numeric scalar or array.") from exc
    if density.size == 0:
        raise ValueError("An empty density array has no EOS values.")
    if not np.all(np.isfinite(density)) or np.any(density <= 0):
        raise ValueError(
            "Density must be finite and strictly positive; per-particle energy "
            "and its derivatives are not defined at vacuum."
        )
    return density


def _power_derivatives(
    rho: object, terms: Iterable[tuple[float, float]], name: str
) -> dict:
    """Evaluate a finite power sum and its first three analytic derivatives."""
    density = _density_array(rho)
    terms = tuple(terms)
    result: dict = {}
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            for order, key in enumerate((name, "d1", "d2", "d3")):
                value = np.zeros_like(density)
                for coefficient, power in terms:
                    prefactor = coefficient
                    for shift in range(order):
                        prefactor *= power - shift
                    # Skip an exactly vanishing derivative before taking a
                    # negative power: e.g. the third derivative of rho**2.
                    if prefactor != 0:
                        value = value + prefactor * density ** (power - order)
                if not np.all(np.isfinite(value)):
                    raise FloatingPointError("non-finite power-series value")
                result[key] = float(value) if value.ndim == 0 else value
    except (FloatingPointError, OverflowError) as exc:
        raise ValueError(
            "The requested density/parameters overflow double precision; "
            "no value has been clipped or replaced."
        ) from exc
    result["derivative_method"] = "analytic_power_rule"
    result["units"] = {
        name: "MeV",
        "d1": "MeV fm^3",
        "d2": "MeV fm^6",
        "d3": "MeV fm^9",
        "rho": "fm^-3",
    }
    return result


def _symmetry_power_terms(p: SkyrmeParameters) -> tuple[tuple[float, float], ...]:
    k_factor = (3.0 * np.pi**2 / 2.0) ** (2.0 / 3.0)
    return (
        (p.C * k_factor / 3.0, 2.0 / 3.0),
        (-p.t0 * (2.0 * p.x0 + 1.0) / 8.0, 1.0),
        (-p.t3 * (2.0 * p.x3 + 1.0) / 48.0, p.alpha + 1.0),
        (
            (-3.0 * p.t1 * p.x1 + p.t2 * (4.0 + 5.0 * p.x2))
            * k_factor
            / 24.0,
            5.0 / 3.0,
        ),
    )


def symmetry_energy(p: SkyrmeParameters, rho: object) -> dict:
    """Return S and its first three density derivatives.

    S is the coefficient of delta**2 in e(rho,delta), not the difference
    e_PNM-e_SNM.  The latter contains kinetic and momentum higher powers of
    delta and must be calculated independently when needed.
    """
    return _power_derivatives(rho, _symmetry_power_terms(p), "S")
