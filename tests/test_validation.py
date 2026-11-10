"""Independent-validation behavior and failure classification tests."""
import json
import unittest
from dataclasses import replace

import mpmath as mp

from skyrme_nm.parameters import load_force
from skyrme_nm.saturation import nuclear_matter_properties
from skyrme_nm.validation import (
    _fd, _fd_check, _formula_checks, _literature_checks, reference_energy_mp,
    screen_stability, validate,
)


class ValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = {name: validate(load_force(name)) for name in ("SIII", "SkMstar", "SLy4")}

    def test_reference_free_gas_is_independent_analytic_limit(self):
        p = replace(load_force("SLy4"), t0=0, t1=0, t2=0, t3=0)
        with mp.workdps(60):
            rho = mp.mpf("0.16")
            for delta in (mp.mpf(-1), mp.mpf("0.37"), mp.mpf(1)):
                rn, rp = rho*(1+delta)/2, rho*(1-delta)/2
                expected = (mp.mpf(3)/5*mp.mpf(str(p.C))*(3*mp.pi**2)**(mp.mpf(2)/3)
                            *(rn**(mp.mpf(5)/3)+rp**(mp.mpf(5)/3))/rho)
                self.assertLess(abs(reference_energy_mp(p, rho, delta)-expected), mp.mpf("1e-50"))

    def test_first_second_third_stencils_have_correct_sign_and_normalization(self):
        with mp.workdps(60):
            x, h = mp.mpf("0.2"), mp.mpf("0.001")
            for order, power in ((1, 4), (2, 5), (3, 6)):
                expected = mp.factorial(power)/mp.factorial(power-order)*x**(power-order)
                actual = _fd(lambda z: z**power, x, h, order)
                self.assertLess(abs(actual-expected), mp.mpf("1e-40"))

    def test_original_forces_pass_formula_and_declared_comparison_tolerances(self):
        for name, result in self.results.items():
            with self.subTest(force=name):
                self.assertTrue(result["formula_verified"], result["failed_checks"])
                self.assertTrue(result["literature_checked"])
                self.assertTrue(result["literature_comparison_passed"])
                self.assertTrue(result["local_regression_passed"])
                self.assertEqual(result["failed_checks"], [])

    def test_every_difference_check_keeps_a_three_step_window(self):
        for name, result in self.results.items():
            for check in result["checks"]:
                details = check["details"]
                if "step_records" in details:
                    with self.subTest(force=name, check=check["name"]):
                        self.assertGreaterEqual(len(details["step_records"]), 3)
                        self.assertEqual(len(details["stable_window_steps"]), 3)
                        self.assertIn(details["best_h"], [row["h"] for row in details["step_records"]])

    def test_one_small_error_does_not_forge_a_convergence_window(self):
        check = _fd_check("test", "one_good_step", 1, [(0.2, 1.2), (0.1, 1.1), (0.05, 1.000001)],
                          1e-5, "synthetic convergence sequence")
        self.assertFalse(check["passed"])
        self.assertEqual(check["details"]["stable_window_steps"], [])

    def test_printed_precision_is_not_conflated_with_version_tolerance(self):
        for result in self.results.values():
            table_checks = [c for c in result["checks"] if c["tier"] == "T5_external"]
            self.assertTrue(any(not c["details"]["within_printed_half_step"] for c in table_checks))
            self.assertTrue(all(c["passed"] for c in table_checks))
        j_check = next(c for c in self.results["SIII"]["checks"]
                       if c["tier"] == "T5_regression" and c["name"] == "J")
        self.assertFalse(j_check["details"]["within_printed_half_step"])
        self.assertIn("central_delta_0p001_value", j_check["details"])

    def test_force_name_does_not_grant_original_literature_targets(self):
        base = load_force("SLy4")
        modified_same_name = replace(base, x0=base.x0+0.1)
        checks, status = _literature_checks(modified_same_name, nuclear_matter_properties(modified_same_name))
        self.assertEqual(checks, [])
        self.assertFalse(status["literature_checked"])
        self.assertEqual(status["literature_status"], "not_applicable_nonoriginal_parameter_set")

    def test_subsaturation_spinodal_is_preserved_without_being_software_failure(self):
        screen = self.results["SLy4"]["stability_screening"]
        self.assertGreater(screen["SNM_negative_compressibility"]["sample_count"], 0)
        self.assertEqual(screen["status"], "screened_no_flag_in_declared_samples")
        self.assertFalse(screen["complete_stability_claim"])
        self.assertIn("finite_q_response", screen["unassessed"])
        self.assertIn("spin_polarized_channels", screen["unassessed"])

    def test_unphysical_mass_is_retained_as_a_screening_flag(self):
        bad = replace(load_force("SLy4"), t1=-2000, t2=-2000, x1=0, x2=0)
        screen = screen_stability(bad)
        self.assertLess(screen["minima"]["C_n"], 0)
        self.assertTrue(any(f["code"] == "nonpositive_Cq" for f in screen["findings"]))
        self.assertEqual(screen["status"], "screened_with_diagnostic_flags")
        json.dumps(screen, allow_nan=False)

    def test_partial_mass_ratio_domain_keeps_explicit_coverage(self):
        p = replace(load_force("SLy4"), x1=-10)
        with mp.workdps(60):
            checks = _formula_checks(p)
        mass = next(c for c in checks if c["name"] == "isovector_mass")
        coverage = mass["details"]
        self.assertGreater(len(coverage["undefined_points"]), 0)
        self.assertEqual(coverage["evaluated_ratio_points"] + len(coverage["undefined_points"]),
                         coverage["expected_density_points"])
        semantics = next(c for c in checks if c["name"] == "isovector_mass_undefined_semantics")
        self.assertTrue(semantics["passed"])
        self.assertTrue(all(c["passed"] for c in checks))

    def test_inherited_symmetry_softening_is_an_information_record(self):
        screen = self.results["SIII"]["stability_screening"]
        trend = screen["symmetry_density_trend"]
        self.assertGreater(trend["declining_sample_count"], 0)
        self.assertEqual(trend["new_declining_samples_relative_to_baseline"], 0)
        self.assertEqual(trend["turning_points"][0]["kind"], "local_maximum")
        self.assertGreater(trend["turning_points"][0]["rho_fm3"], 0.15)
        self.assertLess(trend["turning_points"][0]["rho_fm3"], 0.16)

    def test_no_saturation_does_not_fall_back_to_canonical_density(self):
        free = replace(load_force("SLy4"), t0=0, t1=0, t2=0, t3=0)
        result = validate(free)
        self.assertFalse(result["formula_verified"])
        self.assertIsNotNone(result["saturation_error"])
        self.assertTrue(any(c["name"] == "saturation_found" for c in result["failed_checks"]))
        self.assertFalse(result["literature_checked"])

    def test_reports_are_finite_json(self):
        for result in self.results.values():
            text = json.dumps(result, ensure_ascii=False, allow_nan=False)
            self.assertNotIn('NaN', text)
            self.assertNotIn('Infinity', text)


if __name__ == "__main__":
    unittest.main()
