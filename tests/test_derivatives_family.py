"""Derivative/search boundaries and fixed-J family identities (unittest)."""

from dataclasses import fields, replace
import math
import unittest
from unittest.mock import patch

import numpy as np

from skyrme_nm.family import generate_L_family, generate_VL_family, gradient_coefficients
from skyrme_nm.parameters import force_to_dict, load_force
from skyrme_nm.saturation import (
    SaturationError,
    find_saturation,
    nuclear_matter_properties,
    symmetric_eos,
)
from skyrme_nm.symmetry import symmetry_energy
from skyrme_nm.uniform import uniform_state


class DerivativeAndSaturationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.forces = {name: load_force(name) for name in ("SIII", "SkMstar", "SLy4")}

    def test_snm_formula_against_full_composition_eos(self):
        for name, p in self.forces.items():
            for rho in np.geomspace(1e-5, 0.30, 31):
                with self.subTest(force=name, rho=rho):
                    self.assertAlmostEqual(symmetric_eos(p, rho)["e0"], uniform_state(p, rho, 0.0)["e"], delta=3e-12)

    def test_array_shapes_and_scalar_evaluation(self):
        density = np.array([[0.001, 0.03], [0.16, 0.3]])
        for evaluator, value_key in ((symmetric_eos, "e0"), (symmetry_energy, "S")):
            result = evaluator(self.forces["SLy4"], density)
            for key in (value_key, "d1", "d2", "d3"):
                self.assertEqual(result[key].shape, density.shape)
                for index in np.ndindex(density.shape):
                    self.assertAlmostEqual(result[key][index], evaluator(self.forces["SLy4"], density[index])[key])

    def test_reject_undefined_or_nonfinite_density(self):
        for value in (0, -0.1, float("nan"), float("inf"), [], [0.1, 0.0], True, [True, False], 1 + 1j):
            for evaluator in (symmetric_eos, symmetry_energy):
                with self.subTest(evaluator=evaluator.__name__, rho=value):
                    with self.assertRaises(ValueError):
                        evaluator(self.forces["SLy4"], value)

    def test_independent_small_delta_expansion(self):
        for name, p in self.forces.items():
            for rho in (0.001, 0.03, 0.10, 0.16, 0.30):
                at_zero = uniform_state(p, rho, 0.0)["e"]
                estimates = []
                for step in (0.02, 0.01, 0.005):
                    estimates.append((uniform_state(p, rho, step)["e"] + uniform_state(p, rho, -step)["e"] - 2 * at_zero) / (2 * step**2))
                extrapolated = (4 * estimates[-1] - estimates[-2]) / 3
                with self.subTest(force=name, rho=rho):
                    self.assertAlmostEqual(extrapolated, symmetry_energy(p, rho)["S"], delta=2e-6)

    def test_saturation_is_interior_minimum_and_pressure_zero(self):
        for name, p in self.forces.items():
            result = nuclear_matter_properties(p)
            rho0 = result["rho0"]
            with self.subTest(force=name):
                self.assertGreater(symmetric_eos(p, rho0)["d2"], 0.0)
                self.assertLess(abs(uniform_state(p, rho0, 0.0)["pressure"]), 1e-10)
                self.assertEqual(result["Kprime_minus_Q0"], -result["Q0"])
                self.assertTrue(0.08 < rho0 < 0.24)

    def test_scan_retains_maximum_and_minimum(self):
        result = find_saturation(self.forces["SLy4"], rho_min=1e-5, rho_max=0.30)
        kinds = [candidate["kind"] for candidate in result["stationary_points"]]
        self.assertIn("maximum", kinds)
        self.assertIn("minimum", kinds)

    def test_no_saturation_is_explicit(self):
        gas = replace(self.forces["SLy4"], t0=0.0, t1=0.0, t2=0.0, t3=0.0)
        with self.assertRaises(SaturationError) as context:
            find_saturation(gas)
        self.assertEqual(context.exception.diagnostics["selection_reason"], "no_strict_interior_minimum")
        self.assertIsNone(context.exception.diagnostics["rho0"])
        self.assertEqual(context.exception.stationary_points, [])

    def test_boundary_minimum_is_not_silently_selected(self):
        p = self.forces["SLy4"]
        rho0 = find_saturation(p)["rho0"]
        with self.assertRaises(SaturationError) as context:
            find_saturation(p, rho_min=rho0, rho_max=0.30)
        self.assertTrue(any(candidate["at_search_boundary"] for candidate in context.exception.stationary_points))

    def test_bad_search_inputs(self):
        for arguments in ({"rho_min": 0}, {"rho_min": 0.3, "rho_max": 0.2}, {"rho_max": float("nan")}, {"scan_points": 4}, {"scan_points": 100.5}, {"scan_points": True}):
            with self.subTest(arguments=arguments):
                with self.assertRaises(ValueError):
                    find_saturation(self.forces["SLy4"], **arguments)

    def test_multiple_minima_guard_with_independent_polynomial(self):
        # A synthetic polynomial tests the generic search guard.  It is not
        # asserted to be a physical standard-force parameterization.
        roots = (0.1, 0.15, 0.2)
        derivative_coefficients = np.poly(roots)
        terms = tuple((float(coefficient) / (4 - index), float(4 - index)) for index, coefficient in enumerate(derivative_coefficients))
        with patch("skyrme_nm.saturation._snm_power_terms", return_value=terms):
            with self.assertRaises(SaturationError) as context:
                find_saturation(self.forces["SLy4"], rho_min=0.08, rho_max=0.24, scan_points=5)
        data = context.exception.diagnostics
        self.assertEqual(data["selection_reason"], "multiple_minima_require_explicit_choice")
        self.assertEqual(data["interior_minimum_count"], 2)
        np.testing.assert_allclose([candidate["rho"] for candidate in data["stationary_points"]], roots, atol=1e-11, rtol=0)

    def test_root_isolation_resolves_nearby_extrema_on_coarse_scan(self):
        roots = (0.15, 0.15001, 0.2)
        derivative_coefficients = np.poly(roots)
        terms = tuple((float(coefficient) / (4 - index), float(4 - index)) for index, coefficient in enumerate(derivative_coefficients))
        with patch("skyrme_nm.saturation._snm_power_terms", return_value=terms):
            with self.assertRaises(SaturationError) as context:
                find_saturation(self.forces["SLy4"], rho_min=0.08, rho_max=0.24, scan_points=5)
        np.testing.assert_allclose([candidate["rho"] for candidate in context.exception.stationary_points], roots, atol=2e-9, rtol=0)
        self.assertEqual(context.exception.diagnostics["interior_minimum_count"], 2)

    def test_tangent_stationary_point_is_reported_without_minimum(self):
        root = 0.1512345
        # e'=(rho-root)^2; its zero is a stationary inflection, not saturation.
        terms = ((1 / 3, 3.0), (-root, 2.0), (root**2, 1.0))
        with patch("skyrme_nm.saturation._snm_power_terms", return_value=terms):
            with self.assertRaises(SaturationError) as context:
                find_saturation(self.forces["SLy4"], rho_min=0.08, rho_max=0.24, scan_points=5)
        self.assertEqual(context.exception.stationary_points[0]["kind"], "degenerate_stationary")
        self.assertAlmostEqual(context.exception.stationary_points[0]["rho"], root, delta=1e-10)


class FixedJFamilyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = load_force("SLy4")
        cls.shifts = [-20.0, -10.0, -5.0, 0.0, 5.0, 10.0, 20.0]
        cls.family = generate_L_family(cls.base, delta_L_values=cls.shifts)
        cls.baseline = nuclear_matter_properties(cls.base)

    def test_sly4_full_grid_constraints(self):
        self.assertEqual([member["delta_L"] for member in self.family], self.shifts)
        for member in self.family:
            with self.subTest(delta_L=member["delta_L"]):
                self.assertTrue(member["family_constraints_passed"])
                self.assertTrue(all(check["passed"] for check in member["constraint_checks"]))
                self.assertAlmostEqual(member["L_calc"], self.baseline["L"] + member["delta_L"], delta=1e-10)
                self.assertAlmostEqual(member["properties"]["Ksym"] - self.baseline["Ksym"], 3.5 * member["delta_L"], delta=1e-10)
                self.assertAlmostEqual(member["properties"]["Qsym"] - self.baseline["Qsym"], -8.75 * member["delta_L"], delta=1e-10)

    def test_zero_shift_exact_physical_recovery(self):
        member = self.family[3]
        self.assertTrue(member["zero_member_parameters_exact"])
        for field in fields(self.base):
            if field.name not in ("force_id", "source"):
                self.assertEqual(getattr(member["parameters"], field.name), getattr(self.base, field.name))
        self.assertEqual(member["V_L"], 0.0)
        self.assertEqual(max(member["invariant_residuals"].values()), 0.0)

    def test_baseline_is_immutable_and_order_independent(self):
        before = force_to_dict(self.base)
        reverse_family = generate_L_family(self.base, delta_L_values=list(reversed(self.shifts)))
        self.assertEqual(before, force_to_dict(self.base))
        for forward, backward in zip(self.family, reversed(reverse_family)):
            self.assertEqual(forward["parameters"].x0, backward["parameters"].x0)
            self.assertEqual(forward["parameters"].x3, backward["parameters"].x3)

    def test_direct_target_input_uses_full_precision(self):
        targets = [32.12345678901234, self.baseline["L"], 58.98765432109876]
        for member, target in zip(generate_L_family(self.base, target_L_values=targets), targets):
            self.assertEqual(member["L_target"], target)
            self.assertAlmostEqual(member["L_calc"], target, delta=1e-10)

    def test_siii_curvature_and_skewness_links(self):
        base = load_force("SIII")
        properties = nuclear_matter_properties(base)
        for member in generate_L_family(base, delta_L_values=[-10, 0, 10]):
            self.assertTrue(member["family_constraints_passed"])
            self.assertAlmostEqual(member["properties"]["Ksym"] - properties["Ksym"], 6 * member["delta_L"], delta=1e-10)
            self.assertEqual(member["properties"]["Qsym"], properties["Qsym"])

    def test_no_false_parabolic_approximation(self):
        rho = self.baseline["rho0"]
        error = uniform_state(self.base, rho, 1.0)["e"] - uniform_state(self.base, rho, 0.0)["e"] - symmetry_energy(self.base, rho)["S"]
        self.assertGreater(abs(error), 0.01)
        for member in self.family:
            self.assertLess(member["invariant_residuals"]["higher_order_delta_cancellation_grid_max"], 1e-9)

    def test_gradient_coefficients_are_unchanged(self):
        expected = gradient_coefficients(self.base)
        for member in self.family:
            self.assertEqual(gradient_coefficients(member["parameters"]), expected)

    def test_invalid_and_ambiguous_inputs(self):
        bad_arguments = (
            {}, {"delta_L_values": [0], "target_L_values": [45]},
            {"delta_L_values": []}, {"delta_L_values": [float("nan")]},
            {"delta_L_values": [float("inf")]}, {"delta_L_values": [True]},
            {"delta_L_values": [1j]}, {"delta_L_values": 10},
        )
        for arguments in bad_arguments:
            with self.subTest(arguments=arguments):
                with self.assertRaises(ValueError):
                    generate_L_family(self.base, **arguments)
        for field in ("alpha", "t0", "t3"):
            with self.subTest(zero_field=field):
                with self.assertRaisesRegex(ValueError, field):
                    generate_L_family(replace(self.base, **{field: 0.0}), delta_L_values=[0])

    def test_inakura_nakada_VL_conversion_and_approximate_endpoints(self):
        given = [-2000, -1000, 0, 1000, 2000]
        members = generate_VL_family(self.base, given)
        self.assertEqual(len(members), 5)
        self.assertAlmostEqual(members[0]["L_calc"], 17, delta=0.6)
        self.assertAlmostEqual(members[-1]["L_calc"], 75, delta=0.6)
        for member, value in zip(members, given):
            self.assertAlmostEqual(member["V_L"], value, delta=1e-9)
            self.assertTrue(member["family_constraints_passed"])
            self.assertEqual(member["V_L_input"], value)

    def test_all_finite_extreme_shifts_are_preserved_for_screening(self):
        members = generate_L_family(self.base, delta_L_values=[-200, 0, 200])
        self.assertEqual([member["delta_L"] for member in members], [-200, 0, 200])
        self.assertTrue(all(member["stability_status"] == "not_assessed_by_algebraic_family_checks" for member in members))
        self.assertLess(symmetry_energy(members[-1]["parameters"], 0.05)["S"], 0)

    def test_undefined_mass_ratios_are_incomplete_not_zero_error_passes(self):
        # x1 does not alter the SNM EOS, so a valid saturation minimum can
        # coexist with undefined isovector / minority-species mass ratios.
        pathological_base = replace(self.base, x1=-10.0)
        member = generate_L_family(pathological_base, delta_L_values=[0.0])[0]
        self.assertIsNone(member["properties"]["mstar_isovector_over_m"])
        self.assertFalse(member["mass_ratios_defined_on_constraint_grid"])
        self.assertFalse(member["family_constraints_passed"])
        self.assertFalse(member["family_constraints_complete"])
        self.assertEqual(member["family_constraint_status"], "incomplete")
        self.assertTrue(member["algebraic_constraints_passed"])
        checks = {check["name"]: check for check in member["constraint_checks"]}
        self.assertTrue(checks["mass_coefficients_grid_max"]["passed"])
        for metric in ("mass_ratios_grid_max", "isoscalar_isovector_mass_grid_max"):
            self.assertIsNone(member["invariant_residuals"][metric])
            self.assertIsNone(checks[metric]["actual"])
            self.assertIsNone(checks[metric]["passed"])
            self.assertEqual(checks[metric]["status"], "not_evaluable")
            self.assertIn("undefined", checks[metric]["reason"])
            self.assertGreater(checks[metric]["coverage"]["undefined_comparisons"], 0)


if __name__ == "__main__":
    unittest.main()
