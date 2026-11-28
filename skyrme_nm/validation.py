"""独立公式、热力学、文献与有限密度范围诊断。

生产公式采用组分密度/动能密度；本模块的参考能量独立采用
H_nu(delta)=[(1+delta)^nu+(1-delta)^nu]/2 的组成幂形式。
有限差分以60位运算降低抵消误差，不将参考表送入生产求解器。
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

import mpmath as mp
import numpy as np
from scipy.optimize import brentq

from .parameters import SkyrmeParameters, load_force
from .uniform import energy_density, uniform_state, effective_masses
from .saturation import nuclear_matter_properties, symmetric_eos
from .symmetry import symmetry_energy


_PHYSICS_FIELDS = (
    "t0", "t1", "t2", "t3", "x0", "x1", "x2", "x3", "alpha", "W0",
    "C", "c4", "density_term_convention",
)
_REFERENCE_DIRS = (
    Path(__file__).resolve().parent.parent / "data" / "references",
    Path(__file__).resolve().parent / "data" / "references",
)
_MP_DPS = 60
_REL_STEPS = (0.08, 0.04, 0.02, 0.01, 0.005, 0.0025, 0.00125)


def _read_reference(name: str) -> dict:
    for directory in _REFERENCE_DIRS:
        path = directory / name
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"缺少验证靶表 {name}；不会把缺失来源标为通过。")


def _mp_number(value: Any) -> mp.mpf:
    # Use input decimal values, never a reference-table target.
    return mp.mpf(str(value))


def reference_energy_mp(p: SkyrmeParameters, rho: Any, delta: Any) -> mp.mpf:
    """Dutra Eq.(1) standard special case, independently evaluated per particle.

    Caller owns mpmath precision. rho must be positive. This function does not
    call any production energy, derivative, momentum, or symmetry routine.
    """
    r, d = _mp_number(rho), _mp_number(delta)
    if r <= 0 or abs(d) > 1:
        raise ValueError("参考每粒子能量要求 rho>0, |delta|<=1")
    h2 = 1 + d * d
    f53 = ((1 + d) ** (mp.mpf(5) / 3) + (1 - d) ** (mp.mpf(5) / 3)) / 2
    f83 = ((1 + d) ** (mp.mpf(8) / 3) + (1 - d) ** (mp.mpf(8) / 3)) / 2
    k2 = (3 * mp.pi**2 * r / 2) ** (mp.mpf(2) / 3)
    t0, t1, t2, t3 = (_mp_number(getattr(p, k)) for k in ("t0", "t1", "t2", "t3"))
    x0, x1, x2, x3 = (_mp_number(getattr(p, k)) for k in ("x0", "x1", "x2", "x3"))
    a = t1 * (x1 + 2) + t2 * (x2 + 2)
    b = (t2 * (2 * x2 + 1) - t1 * (2 * x1 + 1)) / 2
    return (
        mp.mpf(3) / 5 * _mp_number(p.C) * k2 * f53
        + t0 * r / 8 * (2 * (x0 + 2) - (2 * x0 + 1) * h2)
        + t3 * r ** (_mp_number(p.alpha) + 1) / 48
        * (2 * (x3 + 2) - (2 * x3 + 1) * h2)
        + mp.mpf(3) / 40 * k2 * r * (a * f53 + b * f83)
    )


def reference_pnm(p: SkyrmeParameters, rho: float) -> float:
    """独立单组分极限，不调用生产的A_tau/B_tau或任意组分能量。"""
    k2 = (3 * math.pi**2 * rho) ** (2 / 3)
    return (
        3 / 5 * p.C * k2
        + p.t0 * (1 - p.x0) * rho / 4
        + p.t3 * (1 - p.x3) * rho ** (p.alpha + 1) / 24
        + 3 / 40 * (p.t1 * (1 - p.x1) + 3 * p.t2 * (1 + p.x2)) * rho * k2
    )


def _reference_epsilon(p: SkyrmeParameters, rn: mp.mpf, rp: mp.mpf) -> mp.mpf:
    total = rn + rp
    return total * reference_energy_mp(p, total, (rn - rp) / total)


def _reference_symmetry(p: SkyrmeParameters, rho: Any) -> mp.mpf:
    # Numerical delta differentiation of an independent complete energy.
    return mp.diff(lambda d: reference_energy_mp(p, rho, d), mp.mpf(0), 2) / 2


def _fd(f: Callable, x: mp.mpf, h: mp.mpf, order: int) -> mp.mpf:
    """4阶精度的中心差分；三阶导数使用7点而非差分生产导数。"""
    if order == 1:
        return (f(x - 2*h) - 8*f(x - h) + 8*f(x + h) - f(x + 2*h)) / (12*h)
    if order == 2:
        return (-f(x - 2*h) + 16*f(x - h) - 30*f(x)
                + 16*f(x + h) - f(x + 2*h)) / (12*h*h)
    if order == 3:
        return (f(x - 3*h) - 8*f(x - 2*h) + 13*f(x - h)
                - 13*f(x + h) + 8*f(x + 2*h) - f(x + 3*h)) / (8*h**3)
    raise ValueError("只实现1—3阶独立差分")


def _check(tier: str, name: str, actual: Any, reference: Any,
           tolerance: float, source: str, unit: str = "dimensionless",
           **details: Any) -> dict:
    valid = actual is not None and reference is not None
    if valid:
        valid = math.isfinite(float(actual)) and math.isfinite(float(reference))
    error = abs(float(actual) - float(reference)) if valid else None
    return {
        "tier": tier, "name": name,
        "actual": float(actual) if valid else actual,
        "reference": float(reference) if valid else reference,
        "absolute_error": error, "tolerance": tolerance,
        "passed": bool(valid and error <= tolerance),
        "source": source, "unit": unit, "details": details,
    }


def _boolean(tier: str, name: str, actual: bool, source: str, **details: Any) -> dict:
    item = _check(tier, name, int(actual), 1, 0, source, **details)
    item["actual"], item["reference"] = bool(actual), True
    return item


def _aggregate(tier: str, name: str, cases: list[dict], atol: float,
               rtol: float, source: str, unit: str) -> dict:
    """Check every sample before choosing a diagnostic worst point."""
    def fail(reason: str, index: int | None = None, case: Any = None) -> dict:
        # Keep invalid numbers as text, not NaN/Inf JSON numeric values.
        return _check(
            tier, name, None, None, 0.0, source, unit,
            sample_count=len(cases), failure_reason=reason,
            invalid_case_index=index,
            invalid_case_repr=repr(case) if case is not None else None,
            atol_repr=repr(atol), rtol_repr=repr(rtol),
        )

    if not cases:
        return fail("empty cases")
    try:
        absolute_tol, relative_tol = float(atol), float(rtol)
    except (TypeError, ValueError, OverflowError):
        return fail("invalid tolerance")
    if not all(math.isfinite(value) and value >= 0.0
               for value in (absolute_tol, relative_tol)):
        return fail("tolerances must be finite and nonnegative")

    rows = []
    for index, case in enumerate(cases):
        try:
            actual = float(case["actual"])
            reference = float(case["reference"])
            finite_case = _all_numbers_finite(case)
        except (KeyError, TypeError, ValueError, OverflowError):
            return fail("invalid sample", index, case)
        if not finite_case or not all(map(math.isfinite, (actual, reference))):
            return fail("nonfinite sample", index, case)

        error = abs(actual - reference)
        tolerance = absolute_tol + relative_tol * abs(reference)
        if not all(map(math.isfinite, (error, tolerance))):
            return fail("nonfinite error or tolerance", index, case)
        if tolerance == 0.0:
            # Exact comparisons must not divide by zero.
            if error != 0.0:
                return fail("nonzero error with zero tolerance", index, case)
            normalized_error = 0.0
        else:
            normalized_error = error / tolerance
            if not math.isfinite(normalized_error):
                return fail("nonfinite normalized error", index, case)

        # Do not add diagnostics to the caller's input dictionaries.
        rows.append({
            **case, "actual": actual, "reference": reference,
            "absolute_error": error, "tolerance": tolerance,
            "normalized_error": normalized_error,
        })

    worst = max(rows, key=lambda row: row["normalized_error"])
    result = _check(
        tier, name, worst["actual"], worst["reference"], worst["tolerance"],
        source, unit, sample_count=len(rows), worst_point=worst,
        max_absolute_error=max(row["absolute_error"] for row in rows),
        atol=absolute_tol, rtol=relative_tol,
    )
    # The worst point is diagnostic; every sample must satisfy its tolerance.
    result["passed"] = all(
        row["absolute_error"] <= row["tolerance"] for row in rows
    )
    return result


def _fd_check(tier: str, name: str, analytic: float,
              estimates: list[tuple[float, Any]], tolerance: float,
              source: str, unit: str = "MeV", **details: Any) -> dict:
    steps = [
        {"h": float(h), "estimate": float(value),
         "absolute_error": abs(float(value) - float(analytic))}
        for h, value in estimates
    ]
    best = min(steps, key=lambda row: row["absolute_error"])
    windows = [
        [row["h"] for row in steps[i:i+3]]
        for i in range(len(steps) - 2)
        if all(row["absolute_error"] <= tolerance for row in steps[i:i+3])
    ]
    result = _check(tier, name, analytic, best["estimate"], tolerance, source, unit,
                    step_records=steps, best_h=best["h"],
                    stable_window_steps=windows[-1] if windows else [],
                    minimum_passing_consecutive_steps=3,
                    precision_decimal_digits=_MP_DPS, **details)
    result["passed"] = bool(result["passed"] and windows)
    return result


def _base_match(p: SkyrmeParameters, allow_family: bool = False) -> str | None:
    fields = [f for f in _PHYSICS_FIELDS if not (allow_family and f in ("x0", "x3"))]
    for name in ("SIII", "SkMstar", "SLy4"):
        base = load_force(name)
        if all(getattr(p, f) == getattr(base, f) for f in fields):
            return name
    return None


def _all_numbers_finite(value: Any) -> bool:
    if isinstance(value, dict):
        return all(_all_numbers_finite(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return all(_all_numbers_finite(v) for v in value)
    if isinstance(value, (int, float, np.number)):
        return math.isfinite(float(value))
    return True


def _input_checks(p: SkyrmeParameters) -> list[dict]:
    checks = []
    src = "handoff_v1 §3/4/8; explicit boundary contract"
    vacuum = uniform_state(p, 0.0, 0.4)
    ok = (vacuum["epsilon"] == 0 and vacuum["pressure"] == 0
          and vacuum["e"] is None and vacuum["delta"] is None
          and _all_numbers_finite(vacuum))
    checks.append(_boolean("T0", "vacuum_semantics", ok, src,
                           actual_fields={k: vacuum[k] for k in ("epsilon", "pressure", "e", "delta")}))
    for delta, unoccupied in ((1, "p"), (-1, "n")):
        state = uniform_state(p, 0.16, delta)
        checks.append(_boolean("T0", f"pure_component_{delta:+d}",
                               _all_numbers_finite(state) and not state[f"occupied_{unoccupied}"], src,
                               delta=delta, unoccupied_species=unoccupied,
                               impurity_mu=state[f"mu_{unoccupied}"]))
    invalid = {
        "negative_neutron_density": lambda: energy_density(p, -0.01, 0.02),
        "negative_proton_density": lambda: energy_density(p, 0.02, -0.01),
        "negative_total_density": lambda: uniform_state(p, -0.01, 0),
        "delta_outside_range": lambda: uniform_state(p, 0.16, 1.0001),
        "nonfinite_density": lambda: uniform_state(p, math.inf, 0),
        "nonpositive_C": lambda: replace(p, C=0),
        "nonfinite_parameter": lambda: replace(p, t0=math.nan),
        "unsupported_convention": lambda: replace(p, density_term_convention="other"),
    }
    for name, call in invalid.items():
        rejected, exception = False, None
        try:
            call()
        except (ValueError, TypeError) as exc:
            rejected, exception = True, str(exc)
        checks.append(_boolean("T0", name, rejected, src, rejection=exception))
    bad_mass = uniform_state(replace(p, C=20.0, t1=-2000, t2=-2000, x1=0, x2=0), 0.16, 0)
    checks.append(_boolean("T0", "nonpositive_mass_is_explicitly_flagged",
                           bad_mass["C_n"] < 0 and bad_mass["mstar_n_over_m"] is None
                           and bool(bad_mass.get("anomalies")), src,
                           C_n=bad_mass["C_n"], mstar_n_over_m=bad_mass["mstar_n_over_m"]))
    return checks


def _free_gas_checks(p: SkyrmeParameters) -> list[dict]:
    free = replace(p, force_id="independent_free_gas", t0=0, t1=0, t2=0, t3=0)
    cases: dict[str, list] = {k: [] for k in ("epsilon", "e", "mu_n", "mu_p", "pressure",
                                            "mstar_n_over_m", "mstar_p_over_m")}
    for rho in (1e-5, 0.03, 0.16, 0.30):
        for delta in (-1, -0.5, 0, 0.7, 1):
            rn, rp = rho * (1 + delta) / 2, rho * (1 - delta) / 2
            kn2, kp2 = (3*math.pi**2*rn)**(2/3), (3*math.pi**2*rp)**(2/3)
            eps = 3/5 * p.C * (rn*kn2 + rp*kp2)
            expected = {"epsilon": eps, "e": eps/rho, "mu_n": p.C*kn2,
                        "mu_p": p.C*kp2, "pressure": 2*eps/3,
                        "mstar_n_over_m": 1, "mstar_p_over_m": 1}
            actual = uniform_state(free, rho, delta)
            for field in cases:
                cases[field].append({"rho": rho, "delta": delta,
                                     "actual": actual[field], "reference": expected[field]})
    return [_aggregate("T1", f"free_gas_{k}", rows, 1e-12, 1e-11,
                       "independent analytic zero-temperature free Fermi gas",
                       "MeV fm^-3" if k in ("epsilon", "pressure") else
                       "dimensionless" if "mstar" in k else "MeV") for k, rows in cases.items()]


def _formula_checks(p: SkyrmeParameters) -> list[dict]:
    cases: dict[str, list] = {k: [] for k in ("composition_energy", "SNM_limit", "PNM_limit",
                                            "exchange_energy", "exchange_mu", "exchange_mass",
                                            "pressure_identity", "isoscalar_mass", "isovector_mass",
                                            "isoscalar_mass_coefficient", "isovector_mass_coefficient",
                                            "parabolic_approximation_error")}
    mass_undefined = {"isoscalar_mass": [], "isovector_mass": []}
    exchange_undefined = []
    for rho in (1e-5, 0.001, 0.03, 0.08, 0.16, 0.30):
        snm, pnm = uniform_state(p, rho, 0), uniform_state(p, rho, 1)
        cases["SNM_limit"].append({"rho": rho, "actual": snm["e"],
                                    "reference": float(symmetric_eos(p, rho)["e0"])})
        cases["PNM_limit"].append({"rho": rho, "actual": pnm["e"], "reference": reference_pnm(p, rho)})
        cases["parabolic_approximation_error"].append({
            "rho": rho, "actual": pnm["e"] - snm["e"] - float(symmetry_energy(p, rho)["S"]),
            "reference": float(reference_energy_mp(p, rho, 1) - reference_energy_mp(p, rho, 0)
                               - _reference_symmetry(p, rho)),
        })
        mass = effective_masses(p, rho)
        ts = 3*p.t1 + (5 + 4*p.x2)*p.t2
        tv = p.t1*(2 + p.x1) + p.t2*(2 + p.x2)
        for key, field, denominator in (
            ("isoscalar_mass", "mstar_isoscalar_over_m", p.C + ts*rho/16),
            ("isovector_mass", "mstar_isovector_over_m", p.C + tv*rho/8),
        ):
            coefficient_field = "C_isoscalar" if key == "isoscalar_mass" else "C_isovector"
            cases[key + "_coefficient"].append({"rho": rho, "actual": mass[coefficient_field],
                                                "reference": denominator})
            if denominator > 0:
                cases[key].append({"rho": rho, "actual": mass[field], "reference": p.C/denominator})
            else:
                mass_undefined[key].append({"rho": rho, "coefficient": denominator,
                                            "actual_ratio": mass[field],
                                            "correct_null_and_flag": mass[field] is None and bool(mass.get("anomalies")),
                                            "reason": "nonpositive kinetic coefficient: physical ratio not defined"})
        for delta in (-1, -0.8, -0.2, 0, 0.5, 1):
            state, reversed_state = uniform_state(p, rho, delta), uniform_state(p, rho, -delta)
            cases["composition_energy"].append({"rho": rho, "delta": delta, "actual": state["e"],
                                                 "reference": float(reference_energy_mp(p, rho, delta))})
            for key, field, other in (("exchange_energy", "e", "e"),
                                      ("exchange_mu", "mu_n", "mu_p"),
                                      ("exchange_mass", "mstar_n_over_m", "mstar_p_over_m")):
                if state[field] is not None and reversed_state[other] is not None:
                    cases[key].append({"rho": rho, "delta": delta, "actual": state[field],
                                        "reference": reversed_state[other]})
                elif key == "exchange_mass":
                    exchange_undefined.append({"rho": rho, "delta": delta,
                                               "both_undefined": state[field] is None and reversed_state[other] is None})
            cases["pressure_identity"].append({"rho": rho, "delta": delta, "actual": state["pressure"],
                                                 "reference": state["pressure_from_mu"]})
    out = []
    for key, rows in cases.items():
        if not rows:
            undefined = mass_undefined.get(key, exchange_undefined if key == "exchange_mass" else [])
            if undefined:
                valid_nulls = all(row.get("correct_null_and_flag", row.get("both_undefined", False)) for row in undefined)
                out.append(_boolean("T2", key + "_undefined_semantics", valid_nulls,
                                    "explicit null/flag contract, no physical mass-ratio evaluation claimed",
                                    evaluated_ratio_points=0, undefined_points=undefined))
            else:
                out.append(_boolean("T2", key, False, "no evaluable or explicitly undefined samples"))
            continue
        entry = _aggregate("T3" if key == "pressure_identity" else "T2", key, rows,
                           1e-11, 1e-12,
                           "independent Hnu expression / dedicated pure-neutron limit / parameter-combination identities",
                           "MeV fm^2" if key.endswith("_coefficient") else
                           "dimensionless" if "mass" in key else
                           "MeV fm^-3" if key == "pressure_identity" else "MeV")
        if key in mass_undefined:
            entry["details"]["expected_density_points"] = 6
            entry["details"]["evaluated_ratio_points"] = len(rows)
            entry["details"]["undefined_points"] = mass_undefined[key]
        elif key == "exchange_mass":
            entry["details"]["expected_state_points"] = 36
            entry["details"]["evaluated_ratio_points"] = len(rows)
            entry["details"]["undefined_points"] = exchange_undefined
        out.append(entry)
    for key, undefined in mass_undefined.items():
        if undefined and cases[key]:
            out.append(_boolean("T2", key + "_undefined_semantics",
                                all(row["correct_null_and_flag"] for row in undefined),
                                "explicit null/flag contract, separate from numeric ratio evaluation",
                                undefined_points=undefined))
    if exchange_undefined and cases["exchange_mass"]:
        out.append(_boolean("T2", "exchange_mass_undefined_semantics",
                            all(row["both_undefined"] for row in exchange_undefined),
                            "exchange symmetry of undefined mass-ratio semantics",
                            undefined_points=exchange_undefined))
    changed = replace(p, W0=p.W0 + 37.5)
    out.append(_check("T2", "W0_absent_in_uniform_energy", uniform_state(changed, 0.16, 0.6)["e"],
                      uniform_state(p, 0.16, 0.6)["e"], 0,
                      "zero gradients and spin current in the model", "MeV",
                      scope="不构成有限核自旋轨道耦合验证"))
    return out


def _thermodynamic_checks(p: SkyrmeParameters) -> list[dict]:
    checks = []
    source = "independent Hnu energy; 60-digit 5-point number/density finite differences"
    for rho, delta in ((1e-4, 0.2), (0.03, 0.8), (0.16, 0), (0.30, 0.5)):
        state = uniform_state(p, rho, delta)
        rn, rp = _mp_number(rho)*(1 + _mp_number(delta))/2, _mp_number(rho)*(1 - _mp_number(delta))/2
        for species, x in (("n", rn), ("p", rp)):
            f = ((lambda y: _reference_epsilon(p, y, rp)) if species == "n"
                 else (lambda y: _reference_epsilon(p, rn, y)))
            estimates = [(float(x*_mp_number(s)), _fd(f, x, x*_mp_number(s), 1)) for s in _REL_STEPS]
            checks.append(_fd_check("T3", f"mu_{species}_number_difference", state[f"mu_{species}"],
                                     estimates, 1e-5, source, rho=rho, delta=delta,
                                     held_fixed="rho_p" if species == "n" else "rho_n"))
    for rho in (0.001, 0.03, 0.16, 0.30):
        for delta in (0, 0.5, 1):
            r = _mp_number(rho)
            f = lambda x: reference_energy_mp(p, x, delta)
            estimates = [(float(r*_mp_number(s)), r*r*_fd(f, r, r*_mp_number(s), 1)) for s in _REL_STEPS]
            checks.append(_fd_check("T3", "pressure_density_difference", uniform_state(p, rho, delta)["pressure"],
                                     estimates, 1e-7, source, "MeV fm^-3", rho=rho, delta=delta))
    # The absent species has a one-sided impurity limit. Do not use central
    # density differences that would request negative densities.
    for absent in ("n", "p"):
        rho = mp.mpf("0.16")
        f = ((lambda x: _reference_epsilon(p, x, rho)) if absent == "n"
             else (lambda x: _reference_epsilon(p, rho, x)))
        estimates = []
        for j in range(7):
            h = rho * mp.mpf("1e-10") / 2**j
            estimates.append((float(h), (-3*f(mp.mpf(0)) + 4*f(h) - f(2*h)) / (2*h)))
        state = uniform_state(p, float(rho), -1 if absent == "n" else 1)
        checks.append(_fd_check("T3", f"mu_{absent}_impurity_forward_difference", state[f"mu_{absent}"],
                                 estimates, 1e-5, "independent Hnu energy; one-sided forward difference",
                                 rho=float(rho), boundary_species_unoccupied=True,
                                 interpretation="单边杂质极限，无该物种占据费米海"))
    return checks


def _derivative_checks(p: SkyrmeParameters, properties: dict) -> list[dict]:
    checks = []
    rho0 = properties["rho0"]
    checks.append(_check("T4", "saturation_pressure", uniform_state(p, rho0, 0)["pressure"], 0, 1e-9,
                         "stationary e0 implies P=rho^2 e0prime=0", "MeV fm^-3"))
    checks.append(_boolean("T4", "saturation_is_minimum", properties["K0"] > 0,
                           "positive e0 second derivative at returned interior stationary point",
                           rho0=rho0, K0=properties["K0"]))
    for rho in (0.03, 0.08, rho0, 0.30):
        exact = symmetry_energy(p, rho)["S"]
        e0 = reference_energy_mp(p, rho, 0)
        estimates = []
        for h in (0.08, 0.04, 0.02, 0.01, 0.005, 0.0025, 0.00125, 0.000625, 0.0003125):
            d = _mp_number(h)
            estimates.append((h, (reference_energy_mp(p, rho, d) - 2*e0
                                    + reference_energy_mp(p, rho, -d)) / (2*d*d)))
        checks.append(_fd_check("T4", "symmetry_small_delta", exact, estimates, 1e-5,
                                 "independent complete energy, raw central delta curvature /2",
                                 rho=rho, truncation_order=2))
    for rho in (0.03, rho0, 0.30):
        r = _mp_number(rho)
        for label, production, reference in (
            ("e0", symmetric_eos(p, rho), lambda x: reference_energy_mp(p, x, 0)),
            ("S", symmetry_energy(p, rho), lambda x: _reference_symmetry(p, x)),
        ):
            for order in (1, 2, 3):
                factor = (3*r)**order
                estimates = [(float(r*_mp_number(s)), factor*_fd(reference, r, r*_mp_number(s), order))
                             for s in _REL_STEPS]
                checks.append(_fd_check("T4", f"{label}_density_order{order}",
                                         production[f"d{order}"]*float(factor), estimates,
                                         0.1 if order == 3 else 0.01,
                                         "independent complete Hnu energy, numerical delta derivative then density stencil"
                                         if label == "S" else "independent complete Hnu energy, density stencil",
                                         rho=rho, density_derivative_order=order,
                                         scaling=f"(3*rho)^{order}", truncation_order=4))
    return checks


def _literature_checks(p: SkyrmeParameters, properties: dict) -> tuple[list[dict], dict]:
    name = _base_match(p)
    if name is None:
        return [], {"literature_checked": False, "local_regression_passed": None,
                    "literature_status": "not_applicable_nonoriginal_parameter_set",
                    "reason": "完整物理参数与三套原始输入不相同，不能套用原始力靶值；应使用参数族约束验证。"}
    external, local = _read_reference("dutra_2012.json"), _read_reference("handoff_regression.json")
    row = external["forces"][name]
    checks = []
    for key, expected in row["values"].items():
        actual = properties[key]
        half = external["printed_resolution"][key]/2
        error = abs(actual - expected)
        checks.append(_check("T5_external", key, actual, expected, external["comparison_tolerance"][key],
                             external["reference_id"] + "; " + row["locator"], external["units"][key],
                             source_url=external["url"], printed_resolution=external["printed_resolution"][key],
                             within_printed_half_step=error <= half,
                             comparison_status="agrees_at_printed_precision" if error <= half
                             else "needs_convention_review",
                             interpretation="超打印半格时仅认为在声明的参数版本定位范围内，不称逐打印位复现"))
    local_checks = []
    for key, expected in local["forces"][name].items():
        diagnostics = {}
        if key == "J":
            d = mp.mpf("0.001")
            r = properties["rho0"]
            j_legacy_style = (reference_energy_mp(p, r, d) - 2*reference_energy_mp(p, r, 0)
                              + reference_energy_mp(p, r, -d)) / (2*d*d)
            diagnostics = {"central_delta_0p001_value": float(j_legacy_style),
                           "central_delta_0p001_error_to_printed_reference": abs(float(j_legacy_style)-expected),
                           "diagnostic_interpretation": local["J_diagnostic_note"]}
        local_checks.append(_check("T5_regression", key, properties[key], expected, local["tolerances"][key],
                                   local["reference_id"], "fm^-3" if key == "rho0" else
                                   "dimensionless" if "mstar" in key else "MeV",
                                   source_limit=local["provenance_limit"],
                                   tolerance_reason=local["tolerance_reason"],
                                   printed_resolution=local["printed_resolution"][key],
                                   within_printed_half_step=abs(properties[key]-expected) <= local["printed_resolution"][key]/2,
                                   **diagnostics))
    checks.extend(local_checks)
    return checks, {"literature_checked": True,
                    "literature_comparison_passed": all(c["passed"] for c in checks if c["tier"] == "T5_external"),
                    "literature_all_at_printed_precision": all(c["details"].get("within_printed_half_step", True)
                                                               for c in checks if c["tier"] == "T5_external"),
                    "literature_status": "checked_with_explicit_version_tolerances",
                    "local_regression_passed": all(c["passed"] for c in local_checks)}


def _screen_grid() -> np.ndarray:
    return np.unique(np.concatenate((np.geomspace(1e-5, 0.03, 65),
                                     np.linspace(0.03, 0.20, 86), np.linspace(0.20, 0.30, 31))))


def _pnm_pressure_slope(p: SkyrmeParameters, rho: float) -> float:
    k = (3*math.pi**2)**(2/3)
    terms = ((3/5*p.C*k, 2/3), (p.t0*(1-p.x0)/4, 1),
             (p.t3*(1-p.x3)/24, p.alpha+1),
             (3/40*(p.t1*(1-p.x1)+3*p.t2*(1+p.x2))*k, 5/3))
    return sum(c*a*(a+1)*rho**a for c, a in terms)


def _scan_raw(p: SkyrmeParameters, grid: np.ndarray) -> dict:
    deltas = (0, 0.2, 0.5, 0.8, 1)
    conditions: dict[str, set] = {
        k: set() for k in ("nonfinite_state", "nonpositive_Cq", "nonpositive_S",
                          "negative_PNM_energy", "negative_PNM_pressure", "negative_PNM_compressibility")
    }
    minima = {"C_n": math.inf, "C_p": math.inf, "S": math.inf,
              "PNM_e": math.inf, "PNM_pressure": math.inf, "PNM_dP_drho": math.inf}
    spinodal, smooth, symmetry_slopes, symmetry_values = [], [], [], []
    for i, value in enumerate(grid):
        rho = float(value)
        sym = symmetry_energy(p, rho)
        snm = symmetric_eos(p, rho)
        s = float(sym["S"])
        symmetry_slopes.append(float(sym["d1"]))
        symmetry_values.append(s)
        minima["S"] = min(minima["S"], s)
        if not math.isfinite(s):
            conditions["nonfinite_state"].add((i, -1))
        elif s <= 0:
            conditions["nonpositive_S"].add((i, -1))
        dp = 2*rho*snm["d1"] + rho*rho*snm["d2"]
        if dp < 0:
            spinodal.append(rho)
        for j, delta in enumerate(deltas):
            state = uniform_state(p, rho, delta)
            if not _all_numbers_finite(state):
                conditions["nonfinite_state"].add((i, j))
            if state["C_n"] <= 0 or state["C_p"] <= 0:
                conditions["nonpositive_Cq"].add((i, j))
            minima["C_n"] = min(minima["C_n"], state["C_n"])
            minima["C_p"] = min(minima["C_p"], state["C_p"])
            if delta == 1:
                pdp = _pnm_pressure_slope(p, rho)
                for key, actual in (("PNM_e", state["e"]), ("PNM_pressure", state["pressure"]),
                                    ("PNM_dP_drho", pdp)):
                    minima[key] = min(minima[key], actual)
                for code, actual in (("negative_PNM_energy", state["e"]),
                                     ("negative_PNM_pressure", state["pressure"]),
                                     ("negative_PNM_compressibility", pdp)):
                    if actual < 0:
                        conditions[code].add((i, j))
            # Smoothness is assessed on declared samples, not certified between
            # them. The centered neighbourhood is tiny and strictly positive.
            if i % 18 == 0 or i == len(grid) - 1:
                h = rho*0.001
                f = lambda x: uniform_state(p, x, delta)["e"]
                numeric = rho*rho*(f(rho-2*h)-8*f(rho-h)+8*f(rho+h)-f(rho+2*h))/(12*h)
                smooth.append({"rho": rho, "delta": delta,
                               "pressure_error": abs(numeric-state["pressure"])})
    turning_points = []
    for i in range(len(grid)-1):
        if symmetry_slopes[i]*symmetry_slopes[i+1] < 0:
            root = brentq(lambda r: symmetry_energy(p, r)["d1"], float(grid[i]), float(grid[i+1]),
                          xtol=1e-14, rtol=1e-14)
            turning_points.append({"rho_fm3": root, "S_MeV": symmetry_energy(p, root)["S"],
                                   "kind": "local_maximum" if symmetry_slopes[i] > 0 else "local_minimum"})
    return {"conditions": conditions, "minima": minima, "spinodal": spinodal,
            "smooth": smooth, "deltas": deltas,
            "symmetry_declining_indices": {i for i, slope in enumerate(symmetry_slopes) if slope < 0},
            "symmetry_turning_points": turning_points,
            "symmetry_max_sample_value": max(symmetry_values),
            "symmetry_at_upper_density": symmetry_values[-1]}


def screen_stability(p: SkyrmeParameters) -> dict:
    """样本范围诊断；不返回名为stable的完整稳定性认证。"""
    grid = _screen_grid()
    raw = _scan_raw(p, grid)
    base_name = _base_match(p, allow_family=True)
    base = _scan_raw(load_force(base_name), grid) if base_name else None
    findings = []
    for code, samples in raw["conditions"].items():
        if not samples:
            continue
        existing = base["conditions"][code] if base else set()
        comparison = None if base is None else {
            "new_samples_relative_to_baseline": len(samples - existing),
            "shared_flagged_samples": len(samples & existing),
            "resolved_baseline_samples": len(existing - samples),
        }
        findings.append({"code": code, "severity": "software_or_numeric_failure" if code == "nonfinite_state"
                         else "physical_diagnostic_flag", "sample_count": len(samples),
                         "rho_range": [float(grid[min(i for i, _ in samples)]),
                                       float(grid[max(i for i, _ in samples)])],
                         "example_points": [{"rho": float(grid[i]), "delta": raw["deltas"][j] if j >= 0 else None}
                                            for i, j in sorted(samples)[:8]],
                         "baseline_comparison": comparison})
    worst_smooth = max(raw["smooth"], key=lambda x: x["pressure_error"])
    if worst_smooth["pressure_error"] > 1e-7:
        findings.append({"code": "sampled_smoothness_consistency", "severity": "software_or_numeric_failure",
                         "worst_point": worst_smooth, "tolerance_MeV_fm3": 1e-7})
    spinodal = raw["spinodal"]
    declining = raw["symmetry_declining_indices"]
    base_declining = base["symmetry_declining_indices"] if base else set()
    return {
        "status": "screened_with_diagnostic_flags" if findings else "screened_no_flag_in_declared_samples",
        "complete_stability_claim": False,
        "scope": {"rho_min_fm3": float(grid[0]), "rho_max_fm3": float(grid[-1]),
                  "density_points": len(grid), "delta_values": list(raw["deltas"]),
                  "model": "zero-temperature, homogeneous, unpolarized matter"},
        "sample_count": len(grid)*len(raw["deltas"]),
        "minima": {k: float(v) for k, v in raw["minima"].items()},
        "minima_units": {"C_n": "MeV fm^2", "C_p": "MeV fm^2", "S": "MeV",
                         "PNM_e": "MeV", "PNM_pressure": "MeV fm^-3", "PNM_dP_drho": "MeV"},
        "findings": findings,
        "baseline_for_comparison": base_name,
        "baseline_rule": "匹配所有固定物理参数；仅x0/x3可变化，不凭force_id文字认定基准。",
        "smoothness": {"method": "5-point local density derivative of e compared with pressure",
                       "sample_count": len(raw["smooth"]), "worst_point": worst_smooth,
                       "tolerance_MeV_fm3": 1e-7,
                       "passed": worst_smooth["pressure_error"] <= 1e-7,
                       "scope_limit": "采样邻域一致性；不是无穷密度网格上的证明。"},
        "SNM_negative_compressibility": {
            "sample_count": len(spinodal),
            "rho_range": [min(spinodal), max(spinodal)] if spinodal else None,
            "interpretation": "记录可能的液气spinodal，不把低于饱和密度的该现象当作程序错误；未解两相共存。"
        },
        "symmetry_density_trend": {
            "turning_points": raw["symmetry_turning_points"],
            "declining_sample_count": len(declining),
            "declining_rho_range_fm3": [float(grid[min(declining)]), float(grid[max(declining)])] if declining else None,
            "S_at_upper_density_MeV": raw["symmetry_at_upper_density"],
            "new_declining_samples_relative_to_baseline": len(declining-base_declining) if base else None,
            "shared_declining_samples": len(declining & base_declining) if base else None,
            "interpretation": "S下降或转折属于范围与路径诊断，不自动判作软件错误或自旋/有限q不稳定。"
        },
        "unassessed": ["spin_polarized_channels", "Landau_spin_parameters", "finite_q_response",
                       "finite_nuclei", "neutron_star_equilibrium_composition", "densities_outside_declared_range"],
        "interpretation": "筛查通过仅表示声明样本没有列出的异常，不等于相互作用已具备全部稳定性或有限核可靠性。"
    }


def validate(p: SkyrmeParameters, **search: Any) -> dict:
    """执行T0—T5和限定范围诊断，逐项返回误差、门槛及来源。

    search参数直接传核物质性质入口。未发现饱和点时保留失败而不
    退回rho=0.16，也不从文献表读取任何计算性质。
    """
    started = time.perf_counter()
    with mp.workdps(_MP_DPS):
        checks = _input_checks(p) + _free_gas_checks(p) + _formula_checks(p) + _thermodynamic_checks(p)
        properties, saturation_error = None, None
        try:
            properties = nuclear_matter_properties(p, **search)
        except (ValueError, RuntimeError) as exc:
            saturation_error = str(exc)
            checks.append(_boolean("T4", "saturation_found", False, "configured stationary-point search",
                                   error=str(exc), diagnostics=getattr(exc, "diagnostics", None)))
        literature_status = {"literature_checked": False, "local_regression_passed": None,
                             "literature_status": "not_evaluated_missing_saturation"}
        if properties is not None:
            checks.extend(_derivative_checks(p, properties))
            literature_checks, literature_status = _literature_checks(p, properties)
            checks.extend(literature_checks)
        screening = screen_stability(p)
    formula_checks = [c for c in checks if c["tier"] in ("T0", "T1", "T2", "T3", "T4")]
    result = {
        "schema_version": 1, "force_id": p.force_id,
        "formula_verified": all(c["passed"] for c in formula_checks),
        **literature_status,
        "family_constraints_passed": None,
        "family_constraints_note": "参数族T6/T7由generate_L_family逐点输出；本单参数验证不代替路径约束。",
        "checks": checks, "check_count": len(checks),
        "failed_checks": [{"tier": c["tier"], "name": c["name"], "absolute_error": c["absolute_error"],
                           "tolerance": c["tolerance"], "details": c["details"]}
                          for c in checks if not c["passed"]],
        "stability_screening": screening,
        "saturation_error": saturation_error,
        "independent_method": {"energy": "composition Hnu, independently coded from standard Dutra Eq.(1)",
                               "precision_decimal_digits": _MP_DPS,
                               "density_difference": "5-point first/second derivative, 7-point third derivative",
                               "convergence_rule": "at least three consecutive halved steps below the declared tolerance"},
        "limitations": ["T8_existing_solver_bridge_not_run_no_production_sources",
                        "finite_nuclei_and_nine_cells_not_run",
                        "spin_and_finite_q_stability_not_assessed",
                        "SV_refit_not_reproduced_missing_complete_parameters"],
        "elapsed_seconds": time.perf_counter() - started,
    }
    # No caller should silently serialize NaN or infinity into a result file.
    json.dumps(result, allow_nan=False)
    return result


run_validation = validate
