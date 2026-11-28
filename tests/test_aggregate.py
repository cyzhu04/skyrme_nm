"""Fault-injection and boundary tests for validation aggregation."""
import copy
import json
import unittest

from skyrme_nm.validation import _aggregate


class AggregateTests(unittest.TestCase):
    def check_report(self, cases, atol=1e-9, rtol=0.0):
        result = _aggregate(
            "test", "aggregate", cases, atol, rtol,
            "synthetic regression test", "dimensionless",
        )
        # Failed checks must also remain strict-JSON serializable.
        json.dumps(result, allow_nan=False)
        return result

    def test_nonfinite_samples_fail_in_every_position(self):
        for field in ("actual", "reference"):
            for bad in (float("nan"), float("inf"), float("-inf")):
                for index in range(3):
                    with self.subTest(field=field, bad=bad, index=index):
                        cases = [
                            {"actual": 1.0, "reference": 1.0}
                            for _ in range(3)
                        ]
                        cases[index][field] = bad
                        result = self.check_report(cases)
                        self.assertFalse(result["passed"])
                        self.assertEqual(
                            result["details"]["invalid_case_index"], index
                        )

    def test_empty_cases_fail(self):
        result = self.check_report([])
        self.assertFalse(result["passed"])
        self.assertEqual(result["details"]["sample_count"], 0)
        self.assertEqual(result["details"]["failure_reason"], "empty cases")

    def test_invalid_tolerances_fail(self):
        for bad in (-1.0, float("nan"), float("inf"), float("-inf"),
                    None, "invalid", 10**400):
            for key in ("atol", "rtol"):
                with self.subTest(key=key, bad=bad):
                    result = self.check_report(
                        [{"actual": 1.0, "reference": 1.0}], **{key: bad}
                    )
                    self.assertFalse(result["passed"])

    def test_zero_tolerance(self):
        equal = self.check_report(
            [{"actual": 1.0, "reference": 1.0}], atol=0.0, rtol=0.0
        )
        unequal = self.check_report(
            [{"actual": 1.1, "reference": 1.0}], atol=0.0, rtol=0.0
        )
        self.assertTrue(equal["passed"])
        self.assertEqual(equal["details"]["worst_point"]["normalized_error"], 0.0)
        self.assertFalse(unequal["passed"])
        self.assertEqual(unequal["details"]["invalid_case_index"], 0)

    def test_finite_errors_and_no_input_mutation(self):
        cases = [
            {"rho": 0.1, "actual": 1.0, "reference": 1.0},
            {"rho": 0.2, "actual": 1.001, "reference": 1.0},
        ]
        before = copy.deepcopy(cases)
        result = self.check_report(cases, atol=1e-4)
        self.assertFalse(result["passed"])
        self.assertEqual(result["details"]["worst_point"]["rho"], 0.2)
        self.assertAlmostEqual(result["details"]["max_absolute_error"], 0.001)
        self.assertEqual(cases, before)
        self.assertTrue(self.check_report(cases, atol=0.01)["passed"])
        self.assertEqual(cases, before)

    def test_worst_normalized_and_max_absolute_error_are_distinct(self):
        result = self.check_report([
            {"point": "large_absolute", "actual": 1001.0, "reference": 1000.0},
            {"point": "large_relative", "actual": 1.02, "reference": 1.0},
        ], atol=0.0, rtol=0.01)
        self.assertFalse(result["passed"])
        self.assertEqual(
            result["details"]["worst_point"]["point"], "large_relative"
        )
        self.assertEqual(result["details"]["max_absolute_error"], 1.0)

    def test_finite_failure_is_not_hidden_by_sample_order(self):
        for index in range(3):
            with self.subTest(index=index):
                cases = [{"actual": 1.0, "reference": 1.0} for _ in range(3)]
                cases[index]["actual"] = 1.1
                result = self.check_report(cases, atol=0.01)
                self.assertFalse(result["passed"])
                self.assertAlmostEqual(result["details"]["max_absolute_error"], 0.1)

    def test_overflows_and_invalid_fields_fail(self):
        examples = [
            # Finite operands can overflow in the error, tolerance, or ratio.
            ([{"actual": 1e308, "reference": -1e308}], 1e-9, 0.0),
            ([{"actual": 1e308, "reference": 1e308}], 0.0, 2.0),
            ([{"actual": 1e308, "reference": 0.0}], 1e-308, 0.0),
            ([{"actual": 1.0, "reference": 1.0,
               "rho": float("nan")}], 1e-9, 0.0),
            ([{"actual": 1.0, "reference": 1.0,
               "point": {"coordinates": [0.1, float("inf")]}}], 1e-9, 0.0),
            ([{"actual": None, "reference": 1.0}], 1e-9, 0.0),
            ([{"actual": 1.0}], 1e-9, 0.0),
            ([None], 1e-9, 0.0),
            ([{"actual": 10**400, "reference": 1.0}], 1e-9, 0.0),
        ]
        for cases, atol, rtol in examples:
            with self.subTest(cases=cases, atol=atol, rtol=rtol):
                self.assertFalse(self.check_report(cases, atol, rtol)["passed"])

    def test_tolerance_boundary_is_inclusive(self):
        result = self.check_report(
            [{"actual": 0.25, "reference": 0.0}], atol=0.25, rtol=0.0
        )
        self.assertTrue(result["passed"])
        self.assertEqual(result["absolute_error"], result["tolerance"])


if __name__ == "__main__":
    unittest.main()
