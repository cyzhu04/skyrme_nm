"""Independent symmetric-matter EOS, stationary-point search, and properties."""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np
from scipy.optimize import brentq

from .parameters import SkyrmeParameters
from .symmetry import _power_derivatives, symmetry_energy
from .uniform import effective_masses


class SaturationError(ValueError):
    """No unique suitable minimum; ``diagnostics`` retains all candidates."""

    def __init__(self, message: str, diagnostics: dict):
        super().__init__(message)
        self.diagnostics = diagnostics
        self.stationary_points = diagnostics.get("stationary_points", [])


def _snm_power_terms(p: SkyrmeParameters) -> tuple[tuple[float, float], ...]:
    # This is the dedicated SNM formula, not energy_density(rho/2,rho/2).
    k_factor = (3.0 * np.pi**2 / 2.0) ** (2.0 / 3.0)
    return (
        (3.0 * p.C * k_factor / 5.0, 2.0 / 3.0),
        (3.0 * p.t0 / 8.0, 1.0),
        (p.t3 / 16.0, p.alpha + 1.0),
        (3.0 * (3.0 * p.t1 + p.t2 * (5.0 + 4.0 * p.x2)) * k_factor / 80.0, 5.0 / 3.0),
    )


def symmetric_eos(p: SkyrmeParameters, rho: object) -> dict:
    """Return e0 and d1/d2/d3 at strictly positive scalar or array density."""
    return _power_derivatives(rho, _snm_power_terms(p), "e0")


def _combine_power_terms(terms: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    coefficients: dict[float, list[float]] = {}
    for coefficient, power in terms:
        coefficients.setdefault(float(power), []).append(float(coefficient))
    return [
        (coefficient, power)
        for power, values in sorted(coefficients.items())
        if (coefficient := math.fsum(values)) != 0.0
    ]


def _unique_roots(values: Iterable[float]) -> list[float]:
    roots: list[float] = []
    for value in sorted(values):
        if not roots or abs(value - roots[-1]) > 5e-12 * max(1.0, abs(value)):
            roots.append(float(value))
    return roots


def _isolate_power_roots(
    terms: Iterable[tuple[float, float]], lower: float, upper: float
) -> list[float]:
    """Bracket roots on monotone pieces of a generalized power polynomial.

    Dividing by the smallest positive-domain power changes no zeros.  Its
    derivative has one fewer term.  Recursion therefore terminates and finds
    extrema that a finite scan could otherwise miss.  Candidate boundary and
    tangency zeros are subsequently checked against the original derivative.
    """
    terms = _combine_power_terms(terms)
    if len(terms) <= 1:
        return []
    minimum_power = terms[0][1]
    scale = max(abs(coefficient) for coefficient, _ in terms)
    normalized = [(coefficient / scale, power - minimum_power) for coefficient, power in terms]

    def evaluate(x: float) -> float:
        return math.fsum(c * x**power for c, power in normalized)

    derivative_terms = [(c * power, power - 1.0) for c, power in normalized if power != 0.0]
    turning_points = _isolate_power_roots(derivative_terms, lower, upper)
    boundaries = _unique_roots([lower, *turning_points, upper])
    values = [evaluate(x) for x in boundaries]
    result = []
    for x, value in zip(boundaries, values):
        magnitude = math.fsum(abs(c * x**power) for c, power in normalized)
        if abs(value) <= 32.0 * np.finfo(float).eps * max(magnitude, np.finfo(float).tiny):
            result.append(x)
    for left, right, f_left, f_right in zip(boundaries[:-1], boundaries[1:], values[:-1], values[1:]):
        if f_left * f_right < 0.0:
            result.append(brentq(evaluate, left, right, xtol=5e-15, rtol=8.0 * np.finfo(float).eps))
    return _unique_roots(result)


def _search_arguments(rho_min: object, rho_max: object, scan_points: object) -> tuple[float, float, int]:
    if isinstance(rho_min, (bool, np.bool_)) or isinstance(rho_max, (bool, np.bool_)):
        raise ValueError("Saturation search bounds must be positive numeric densities.")
    try:
        lower, upper = float(rho_min), float(rho_max)
    except (TypeError, ValueError) as exc:
        raise ValueError("Saturation search bounds must be numeric.") from exc
    if not math.isfinite(lower) or not math.isfinite(upper) or not 0 < lower < upper:
        raise ValueError("Require finite 0 < rho_min < rho_max.")
    if isinstance(scan_points, (bool, np.bool_)) or not isinstance(scan_points, (int, np.integer)) or scan_points < 5:
        raise ValueError("scan_points must be an integer of at least 5.")
    return lower, upper, int(scan_points)


def find_saturation(
    p: SkyrmeParameters,
    rho_min: float = 0.08,
    rho_max: float = 0.24,
    scan_points: int = 1001,
) -> dict:
    """Find all stationary points and require one interior strict minimum.

    A minimum at a search boundary is reported, not silently accepted.  The
    interval can then be widened explicitly by the caller.  More than one
    minimum raises SaturationError with every candidate preserved.
    """
    lower, upper, count = _search_arguments(rho_min, rho_max, scan_points)
    grid = np.unique(np.concatenate((np.linspace(lower, upper, count), np.geomspace(lower, upper, count))))
    sampled = symmetric_eos(p, grid)["d1"]

    def derivative(x: float) -> float:
        return symmetric_eos(p, x)["d1"]

    bracket_roots = []
    for left, right, f_left, f_right in zip(grid[:-1], grid[1:], sampled[:-1], sampled[1:]):
        if f_left * f_right < 0.0:
            bracket_roots.append(brentq(derivative, left, right, xtol=5e-15, rtol=8.0 * np.finfo(float).eps))
    bracket_roots.extend(float(grid[i]) for i in np.flatnonzero(sampled == 0.0))
    derivative_terms = [(coefficient * power, power - 1.0) for coefficient, power in _snm_power_terms(p)]
    isolated_roots = _isolate_power_roots(derivative_terms, lower, upper)
    stationary = []
    for root in _unique_roots([*bracket_roots, *isolated_roots]):
        values = symmetric_eos(p, root)
        derivative_scale = math.fsum(abs(c * root**power) for c, power in derivative_terms)
        # Reject a spurious near-zero found only by a scaled cancellation test.
        if abs(values["d1"]) > max(2e-9, 256 * np.finfo(float).eps * derivative_scale):
            continue
        curvature_scale = math.fsum(abs(c * power * root ** (power - 1)) for c, power in derivative_terms if power != 0)
        curvature_tol = 256 * np.finfo(float).eps * max(curvature_scale, 1.0)
        kind = "minimum" if values["d2"] > curvature_tol else "maximum" if values["d2"] < -curvature_tol else "degenerate_stationary"
        at_boundary = root <= lower + 5e-12 * max(1.0, lower) or root >= upper - 5e-12 * max(1.0, upper)
        stationary.append({
            "rho": root, "e0": values["e0"], "d1": values["d1"], "d2": values["d2"],
            "kind": kind, "at_search_boundary": bool(at_boundary),
            "strict_interior_minimum": bool(kind == "minimum" and not at_boundary),
        })
    minima = [point for point in stationary if point["strict_interior_minimum"]]
    diagnostics = {
        "rho_min": lower, "rho_max": upper,
        "scan_points_per_spacing": count, "actual_scan_points": int(grid.size),
        "scan_spacing": "union_of_linear_and_logarithmic",
        "search_method": "scan_plus_power_sum_root_isolation_and_brentq",
        "stationary_points": stationary,
        "interior_minimum_count": len(minima),
        "units": {"rho": "fm^-3", "e0": "MeV", "d1": "MeV fm^3", "d2": "MeV fm^6"},
        "scope": "This configurable density interval only; no global high-density stability claim.",
    }
    if len(minima) == 0:
        diagnostics.update({"rho0": None, "selection_reason": "no_strict_interior_minimum"})
        raise SaturationError("No strict interior saturation minimum in the requested interval.", diagnostics)
    if len(minima) != 1:
        diagnostics.update({"rho0": None, "selection_reason": "multiple_minima_require_explicit_choice"})
        raise SaturationError("Multiple interior minima; none has been selected implicitly.", diagnostics)
    diagnostics["rho0"] = minima[0]["rho"]
    diagnostics["selection_reason"] = "unique_strict_interior_minimum_in_requested_interval"
    return diagnostics


def nuclear_matter_properties(p: SkyrmeParameters, **search: object) -> dict:
    """Recalculate bulk properties at the uniquely located SNM minimum."""
    saturation = find_saturation(p, **search)
    density = saturation["rho0"]
    eos = symmetric_eos(p, density)
    symmetry = symmetry_energy(p, density)
    masses = effective_masses(p, density)
    q0 = 27.0 * density**3 * eos["d3"]
    return {
        "force_id": p.force_id,
        "rho0": density,
        "E0": eos["e0"],
        "K0": 9.0 * density**2 * eos["d2"],
        "Q0": q0,
        "Kprime_minus_Q0": -q0,
        "J": symmetry["S"],
        "L": 3.0 * density * symmetry["d1"],
        "Ksym": 9.0 * density**2 * symmetry["d2"],
        "Qsym": 27.0 * density**3 * symmetry["d3"],
        "mstar_isoscalar_over_m": masses["mstar_isoscalar_over_m"],
        "mstar_isovector_over_m": masses["mstar_isovector_over_m"],
        "kappa_TRK": masses["kappa_TRK"],
        "mass_diagnostics": masses,
        "saturation_search": saturation,
        "derivative_method": "analytic_power_rule",
        "definitions": {
            "Q0": "27*rho0**3*d3(e0)/d(rho)**3; e0 is energy per particle, excluding rest mass",
            "Kprime_minus_Q0": "Kprime = -Q0, reported separately to avoid a sign-convention ambiguity",
            "S": "0.5*d2(e(rho,delta))/d(delta)**2 at delta=0, equal bare masses",
            "kappa_TRK": "A_tau*rho0/C for uniform matter; not an exact finite-nucleus integral",
        },
        "units": {
            "rho0": "fm^-3", "E0": "MeV", "K0": "MeV", "Q0": "MeV",
            "Kprime_minus_Q0": "MeV", "J": "MeV", "L": "MeV", "Ksym": "MeV", "Qsym": "MeV",
            "mstar_isoscalar_over_m": "dimensionless", "mstar_isovector_over_m": "dimensionless", "kappa_TRK": "dimensionless",
        },
    }
