"""Analytic fixed-J/fixed-SNM L families of a frozen Skyrme baseline.

Only x0 and x3 change.  A generated member is a *baseline-based variant*, not
the published original force and not a global finite-nucleus refit.
"""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Iterable

import numpy as np

from .parameters import SkyrmeParameters
from .saturation import nuclear_matter_properties, symmetric_eos
from .symmetry import symmetry_energy
from .uniform import effective_masses, momentum_coefficients, uniform_state


def gradient_coefficients(p: SkyrmeParameters) -> dict:
    """Coefficients of (grad rho)^2 and sum_q(grad rho_q)^2, respectively."""
    return {
        "g_a": (3.0 * p.t1 * (2.0 + p.x1) - p.t2 * (2.0 + p.x2)) / 32.0,
        "g_b": -(3.0 * p.t1 * (2.0 * p.x1 + 1.0) + p.t2 * (2.0 * p.x2 + 1.0)) / 32.0,
        "unit": "MeV fm^5",
        "definition": "g_a*(grad rho)^2 + g_b*sum_q(grad rho_q)^2",
        "scope": "Coupling coefficients only; no self-consistent surface calculation.",
    }


def _values(values: Iterable[float], name: str) -> list[float]:
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a nonempty iterable of finite real numbers.")
    try:
        given = list(values)
    except TypeError as exc:
        raise ValueError(f"{name} must be a nonempty iterable of finite real numbers.") from exc
    if not given:
        raise ValueError(f"{name} must contain at least one value.")
    result = []
    for value in given:
        if isinstance(value, (bool, np.bool_)) or np.iscomplexobj(value):
            raise ValueError(f"{name} entries must be finite real numbers, not booleans/complex values.")
        try:
            converted = float(value)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid {name} entry: {value!r}.") from exc
        if not math.isfinite(converted):
            raise ValueError(f"All {name} entries must be finite.")
        result.append(converted)
    return result


def _check_supported(base: SkyrmeParameters) -> None:
    for name in ("alpha", "t0", "t3"):
        if getattr(base, name) == 0.0:
            raise ValueError(f"The fixed-J L-family construction requires nonzero {name}.")


def _member_id(base_id: str, delta_L: float) -> str:
    sign = "m" if delta_L < 0 else "p" if delta_L > 0 else ""
    # Python's shortest round-trip representation preserves the identity of a
    # supplied float; this string is never parsed back for the calculation.
    magnitude = repr(abs(delta_L))
    if magnitude.endswith(".0"):
        magnitude = magnitude[:-2]
    magnitude = magnitude.replace(".", "p").replace("-", "m").replace("+", "p")
    return f"{base_id}base_dL_{sign}{magnitude}"


def _constraint_report(
    base: SkyrmeParameters,
    member: SkyrmeParameters,
    baseline_properties: dict,
    properties: dict,
    delta_L: float,
    L_target: float,
    V_L: float,
) -> dict:
    rho0 = baseline_properties["rho0"]
    grid = np.unique(np.concatenate((
        np.geomspace(1e-5, 0.03, 25),
        np.linspace(0.03, 0.20, 45),
        np.linspace(0.20, 0.30, 16),
        [rho0],
    )))
    deltas = (0.0, 0.2, 0.5, 0.8, 1.0, -0.4)
    residuals = {key: abs(properties[key] - baseline_properties[key]) for key in ("rho0", "E0", "K0", "Q0", "J")}
    residuals.update({
        "L_target": abs(properties["L"] - L_target),
        "Ksym_link": abs(properties["Ksym"] - baseline_properties["Ksym"] - 3.0 * (base.alpha + 1.0) * delta_L),
        "Qsym_link": abs(properties["Qsym"] - baseline_properties["Qsym"] - 9.0 * (base.alpha + 1.0) * (base.alpha - 1.0) * delta_L),
        "SNM_analytic_grid_max": float(np.max(np.abs(symmetric_eos(member, grid)["e0"] - symmetric_eos(base, grid)["e0"]))),
        "SNM_general_grid_max": 0.0,
        "symmetry_path_grid_max": 0.0,
        "arbitrary_composition_path_grid_max": 0.0,
        "higher_order_delta_cancellation_grid_max": 0.0,
        "mass_coefficients_grid_max": 0.0,
        "mass_ratios_grid_max": 0.0,
        "isoscalar_isovector_mass_grid_max": 0.0,
    })
    maxima_locations: dict = {}

    def accumulate(key: str, value: float, rho: float, delta: float | None = None) -> None:
        magnitude = abs(float(value))
        if magnitude > residuals[key]:
            residuals[key] = magnitude
            maxima_locations[key] = {"rho": float(rho), "delta": delta}

    mass_ratios_defined = True
    ratio_metrics = ("mass_ratios_grid_max", "isoscalar_isovector_mass_grid_max")
    ratio_coverage = {
        key: {"defined_comparisons": 0, "undefined_comparisons": 0, "first_undefined": None}
        for key in ratio_metrics
    }

    def record_ratio_coverage(metric: str, field: str, before: object, after: object, rho: float, delta: float | None = None) -> bool:
        defined = before is not None and after is not None
        coverage = ratio_coverage[metric]
        coverage["defined_comparisons" if defined else "undefined_comparisons"] += 1
        if not defined and coverage["first_undefined"] is None:
            coverage["first_undefined"] = {"rho": float(rho), "delta": delta, "field": field}
        return defined

    for density in grid:
        u = float(density / rho0)
        expected_s = delta_L * (u ** (base.alpha + 1.0) - u) / (3.0 * base.alpha)
        observed_s = symmetry_energy(member, density)["S"] - symmetry_energy(base, density)["S"]
        accumulate("symmetry_path_grid_max", observed_s - expected_s, density)
        base_snm = uniform_state(base, density, 0.0)["e"]
        member_snm = uniform_state(member, density, 0.0)["e"]
        accumulate("SNM_general_grid_max", member_snm - base_snm, density)
        pnm_difference = uniform_state(member, density, 1.0)["e"] - uniform_state(base, density, 1.0)["e"]
        base_mass = effective_masses(base, density)
        member_mass = effective_masses(member, density)
        for key in ("mstar_isoscalar_over_m", "mstar_isovector_over_m"):
            if not record_ratio_coverage("isoscalar_isovector_mass_grid_max", key, base_mass[key], member_mass[key], density):
                mass_ratios_defined = False
            else:
                accumulate("isoscalar_isovector_mass_grid_max", member_mass[key] - base_mass[key], density)
        for delta in deltas:
            before = uniform_state(base, density, delta)
            after = uniform_state(member, density, delta)
            observed_e = after["e"] - before["e"]
            accumulate("arbitrary_composition_path_grid_max", observed_e - delta**2 * expected_s, density, delta)
            # The PNM *difference between functionals* provides a second
            # quadratic coefficient.  This does not assume either original
            # functional is exactly parabolic in delta.
            accumulate("higher_order_delta_cancellation_grid_max", observed_e - delta**2 * pnm_difference, density, delta)
            for key in ("C_n", "C_p"):
                accumulate("mass_coefficients_grid_max", after[key] - before[key], density, delta)
            for key in ("mstar_n_over_m", "mstar_p_over_m"):
                if not record_ratio_coverage("mass_ratios_grid_max", key, before[key], after[key], density, delta):
                    mass_ratios_defined = False
                else:
                    accumulate("mass_ratios_grid_max", after[key] - before[key], density, delta)
    for metric, coverage in ratio_coverage.items():
        coverage["complete"] = coverage["undefined_comparisons"] == 0
        coverage["max_residual_over_defined_comparisons"] = residuals[metric] if coverage["defined_comparisons"] else None
        if not coverage["complete"]:
            # Identical invalid coefficients do not define a mass ratio.
            # Preserve the partial result separately, never advertise a
            # skipped comparison as a zero-error successful full-grid test.
            residuals[metric] = None
    before_A, before_B = momentum_coefficients(base)
    after_A, after_B = momentum_coefficients(member)
    residuals["A_tau"] = abs(after_A - before_A)
    residuals["B_tau"] = abs(after_B - before_B)
    base_gradient, member_gradient = gradient_coefficients(base), gradient_coefficients(member)
    residuals["gradient_g_a"] = abs(member_gradient["g_a"] - base_gradient["g_a"])
    residuals["gradient_g_b"] = abs(member_gradient["g_b"] - base_gradient["g_b"])
    residuals["delta_x0_VL_relation"] = abs((member.x0 - base.x0) - V_L * rho0**base.alpha / base.t0)
    residuals["delta_x3_VL_relation"] = abs((member.x3 - base.x3) + 6.0 * V_L / base.t3)
    fixed = ("t0", "t1", "t2", "t3", "x1", "x2", "alpha", "W0", "C", "c4", "density_term_convention")
    residuals["fixed_parameter_changes"] = sum(getattr(member, key) != getattr(base, key) for key in fixed)
    checks = []
    for key, residual in residuals.items():
        if key == "rho0":
            tolerance, unit = 1e-12, "fm^-3"
        elif key in ("L_target", "Ksym_link", "Qsym_link"):
            tolerance, unit = 1e-6, "MeV"
        elif key in ("mass_ratios_grid_max", "isoscalar_isovector_mass_grid_max", "delta_x0_VL_relation", "delta_x3_VL_relation"):
            tolerance, unit = 1e-12, "dimensionless"
        elif key == "mass_coefficients_grid_max":
            tolerance, unit = 1e-12, "MeV fm^2"
        elif key in ("A_tau", "B_tau", "gradient_g_a", "gradient_g_b"):
            tolerance, unit = 0.0, "MeV fm^5"
        elif key == "fixed_parameter_changes":
            tolerance, unit = 0.0, "count"
        else:
            tolerance, unit = 1e-9, "MeV"
        defined = residual is not None
        check = {
            "name": key, "actual": float(residual) if defined else None, "reference": 0.0,
            "absolute_error": float(residual) if defined else None, "tolerance": tolerance, "unit": unit,
            "passed": bool(math.isfinite(residual) and residual <= tolerance) if defined else None,
            "status": "evaluated" if defined else "not_evaluable",
            "source": "handoff_v1 sections 5.1/5.2; direct algebra and recomputed EOS",
        }
        if not defined:
            check["reason"] = "Some grid points have a nonpositive kinetic coefficient; their mass ratios are undefined. Coefficient invariance is checked separately."
            check["coverage"] = ratio_coverage[key]
        checks.append(check)
    physical = (*fixed, "x0", "x3")
    all_evaluable = all(check["passed"] is not None for check in checks)
    all_evaluated_passed = all(check["passed"] is True for check in checks if check["passed"] is not None)
    return {
        "invariant_residuals": residuals,
        "constraint_checks": checks,
        "family_constraints_passed": all_evaluable and all_evaluated_passed,
        "family_constraints_complete": all_evaluable,
        "family_constraint_status": "complete_passed" if all_evaluable and all_evaluated_passed else "complete_failed" if all_evaluable else "incomplete" if all_evaluated_passed else "incomplete_with_failed_checks",
        "algebraic_constraints_passed": all(check["passed"] is True for check in checks if check["name"] not in ratio_metrics),
        "evaluated_constraints_passed": all_evaluated_passed,
        "constraint_grid": {
            "rho_min": float(grid[0]), "rho_max": float(grid[-1]), "rho_points": int(grid.size),
            "deltas": list(deltas), "maxima_locations": maxima_locations,
        },
        "mass_ratios_defined_on_constraint_grid": mass_ratios_defined,
        "mass_ratio_comparison_coverage": ratio_coverage,
        "zero_member_parameters_exact": all(getattr(member, key) == getattr(base, key) for key in physical) if delta_L == 0 else None,
        "zero_member_note": "Checks all physical parameter fields; force_id/source intentionally identify the variant." if delta_L == 0 else "Not a zero-shift member.",
    }


def generate_L_family(
    base: SkyrmeParameters,
    delta_L_values: Iterable[float] | None = None,
    target_L_values: Iterable[float] | None = None,
    **search: object,
) -> list[dict]:
    """Generate every member directly from ``base`` and recalculate its L.

    Exactly one of delta_L_values / target_L_values is required.  Algebraic
    constraint status and physical stability status remain distinct.  No
    member is removed for an undesired EOS trend or a failed constraint.
    """
    if (delta_L_values is None) == (target_L_values is None):
        raise ValueError("Provide exactly one of delta_L_values or target_L_values.")
    _check_supported(base)
    given = _values(delta_L_values if delta_L_values is not None else target_L_values, "delta_L_values" if delta_L_values is not None else "target_L_values")
    baseline = nuclear_matter_properties(base, **search)
    rho0, L_base = baseline["rho0"], baseline["L"]
    if delta_L_values is not None:
        shifts = given
        targets = [L_base + shift for shift in shifts]
    else:
        targets = given
        shifts = [target - L_base for target in targets]
    result = []
    for shift, target in zip(shifts, targets):
        delta_x0 = 4.0 * shift / (3.0 * base.alpha * base.t0 * rho0)
        delta_x3 = -8.0 * shift / (base.alpha * base.t3 * rho0 ** (base.alpha + 1.0))
        V_L = 4.0 * shift / (3.0 * base.alpha * rho0 ** (base.alpha + 1.0))
        member = replace(
            base,
            force_id=_member_id(base.force_id, shift),
            x0=base.x0 if shift == 0 else base.x0 + delta_x0,
            x3=base.x3 if shift == 0 else base.x3 + delta_x3,
            source=f"Analytic fixed-J L-family of {base.force_id}; baseline source: {base.source}",
        )
        properties = nuclear_matter_properties(member, **search)
        constraints = _constraint_report(base, member, baseline, properties, shift, target, V_L)
        result.append({
            "base_force_id": base.force_id,
            "parameters": member,
            "properties": properties,
            "delta_L": shift,
            "L_target": target,
            "L_base": L_base,
            "L_calc": properties["L"],
            "V_L": V_L,
            "V_L_unit": "MeV fm^(3+3*alpha)",
            "delta_x0": delta_x0,
            "delta_x3": delta_x3,
            "baseline_rho0": rho0,
            "gradient_coefficients": gradient_coefficients(member),
            "stability_status": "not_assessed_by_algebraic_family_checks",
            "not_assessed": ["spin_channels", "finite_q_response", "finite_nucleus_self_consistency"],
            **constraints,
        })
    return result


def generate_VL_family(
    base: SkyrmeParameters, V_L_values: Iterable[float], **search: object
) -> list[dict]:
    """Convenience conversion for the Inakura--Nakada example V_L values."""
    _check_supported(base)
    given = _values(V_L_values, "V_L_values")
    baseline = nuclear_matter_properties(base, **search)
    conversion = 0.75 * base.alpha * baseline["rho0"] ** (base.alpha + 1.0)
    members = generate_L_family(base, delta_L_values=[conversion * value for value in given], **search)
    for member, requested_VL in zip(members, given):
        member["V_L_input"] = requested_VL
        member["V_L_roundtrip_error"] = abs(member["V_L"] - requested_VL)
    return members
