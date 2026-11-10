"""独立极限、数目差分和输入语义；只依赖标准库 unittest。"""

from dataclasses import FrozenInstanceError, replace
import json
import math
from pathlib import Path
import tempfile
import unittest

from skyrme_nm.parameters import SkyrmeParameters, force_from_dict, force_to_dict, load_force
from skyrme_nm.uniform import energy_density, effective_masses, uniform_state


class MixedToleranceMixin:
    def assertMixed(self, actual, expected, atol=1e-11, rtol=1e-11):
        self.assertLessEqual(abs(actual - expected), atol + rtol * abs(expected),
                             f"actual={actual!r}, expected={expected!r}")


class ParametersTests(MixedToleranceMixin, unittest.TestCase):
    def test_exact_snapshot_and_roundtrip(self):
        # 原始输入快照检查，与文献核物质靶值无关。
        expected = {
            "SIII": (-1128.75, 395.0, -95.0, 14000.0, .45, 0.0, 0.0, 1.0, 1.0, 120.0, 20.73),
            "SkMstar": (-2645.0, 410.0, -135.0, 15595.0, .09, 0.0, 0.0, 0.0, 1 / 6, 130.0, 20.73),
            "SLy4": (-2488.91, 486.82, -546.39, 13777.0, .834, -.344, -1.0, 1.354, 1 / 6, 123.0, 20.73553),
        }
        for name, values in expected.items():
            with self.subTest(name=name):
                p = load_force(name)
                self.assertEqual(tuple(getattr(p, k) for k in
                                 ("t0", "t1", "t2", "t3", "x0", "x1", "x2", "x3", "alpha", "W0", "C")), values)
                self.assertEqual(force_from_dict(json.loads(json.dumps(force_to_dict(p), allow_nan=False))), p)
                with self.assertRaises(FrozenInstanceError):
                    p.x0 = 0.0
        self.assertEqual(load_force("SkM*"), load_force("SkMstar"))

    def test_invalid_parameters_and_unsupported_physics(self):
        p = load_force("SLy4")
        for field, value in (("C", 0.0), ("C", -1.0), ("t1", float("nan")),
                             ("t0", float("inf")), ("x0", "0.834"), ("alpha", -1.0),
                             ("c4", 2.0), ("C", True), ("density_term_convention", "t3")):
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                replace(p, **{field: value})
        self.assertEqual(replace(p, alpha=0).alpha, 0.0)
        for flag in ("spin_polarized", "pairing", "coulomb", "electrons", "finite_A_cm_correction"):
            record = force_to_dict(p)
            record["model"][flag] = True
            with self.subTest(flag=flag), self.assertRaises(ValueError):
                force_from_dict(record)
        record = force_to_dict(p)
        record["model"]["temperature_MeV"] = .1
        with self.assertRaises(ValueError):
            force_from_dict(record)

    def test_convention_and_mass_conflicts_are_not_guessed(self):
        p = load_force("SLy4")
        record = force_to_dict(p)
        del record["density_term_convention"]
        del record["convention"]
        with self.assertRaises(ValueError):
            force_from_dict(record)
        for mutation in (lambda d: d["parameters"].update(hbar2m_p=20.7),
                         lambda d: d["parameters"].update(C=20.7),
                         lambda d: d.update(convention="alternate_t3"),
                         lambda d: d["parameters"].update(gaminv=6)):
            record = force_to_dict(p)
            mutation(record)
            with self.assertRaises(ValueError):
                force_from_dict(record)

    def test_json_duplicate_fields_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "duplicate.json"
            path.write_text('{"force_id":"A", "force_id":"B"}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "重复字段"):
                load_force(path)


class UniformTests(MixedToleranceMixin, unittest.TestCase):
    def test_vacuum_and_invalid_inputs(self):
        for name in ("SIII", "SkMstar", "SLy4"):
            p = load_force(name)
            for d in (None, -1.0, 0.0, 1.0):
                state = uniform_state(p, 0, d)
                self.assertIsNone(state["e"])
                self.assertIsNone(state["delta"])
                self.assertEqual(state["epsilon"], 0.0)
                self.assertEqual(state["pressure"], 0.0)
                self.assertEqual(state["pressure_from_mu"], 0.0)
                self.assertEqual(state["mu_n"], 0.0)
                self.assertFalse(state["occupied_n"])
                self.assertFalse(state["occupied_p"])
                json.dumps(state, allow_nan=False)
            for rho, delta in ((-.1, 0), (float("nan"), 0), (.16, 1.01), (.16, None),
                               (.16, float("inf")), (0, 2.0), (True, 0.0), (.16, True)):
                with self.subTest(name=name, rho=rho, delta=delta), self.assertRaises(ValueError):
                    uniform_state(p, rho, delta)
            with self.assertRaises(ValueError):
                energy_density(p, -.1, .2)

    def test_free_fermi_gas_by_momentum_integrals(self):
        p = replace(load_force("SLy4"), force_id="free", t0=0., t1=0., t2=0., t3=0.)
        for rho in (1e-8, 1e-5, .01, .16, .3):
            for d in (-1., -.8, -.2, 0., .2, .8, 1.):
                with self.subTest(rho=rho, delta=d):
                    state = uniform_state(p, rho, d)
                    # 独立动量球积分：epsilon_q=C k_F^5/(5*pi^2)。
                    kn = (3.0 * math.pi**2 * rho * (1 + d) / 2)**(1 / 3)
                    kp = (3.0 * math.pi**2 * rho * (1 - d) / 2)**(1 / 3)
                    epsilon = p.C * (kn**5 + kp**5) / (5.0 * math.pi**2)
                    self.assertMixed(state["epsilon"], epsilon)
                    self.assertMixed(state["e"], epsilon / rho)
                    self.assertMixed(state["mu_n"], p.C * kn**2)
                    self.assertMixed(state["mu_p"], p.C * kp**2)
                    self.assertMixed(state["pressure"], 2 * epsilon / 3)
                    self.assertMixed(state["pressure_from_mu"], 2 * epsilon / 3)
                    self.assertEqual(state["mstar_n_over_m"], 1.0)
                    self.assertEqual(state["mstar_p_over_m"], 1.0)

    def test_independent_symmetric_and_neutron_limits(self):
        for name in ("SIII", "SkMstar", "SLy4"):
            p = load_force(name)
            for rho in (1e-5, .005, .03, .1, .16, .3):
                k2s = (1.5 * math.pi**2 * rho)**(2 / 3)
                snm = (3 / 5 * p.C * k2s + 3 / 8 * p.t0 * rho
                       + p.t3 / 16 * rho**(p.alpha + 1)
                       + 3 / 80 * (3 * p.t1 + p.t2 * (5 + 4 * p.x2)) * rho * k2s)
                k2n = (3 * math.pi**2 * rho)**(2 / 3)
                pnm = (3 / 5 * p.C * k2n + p.t0 / 4 * (1 - p.x0) * rho
                       + p.t3 / 24 * (1 - p.x3) * rho**(p.alpha + 1)
                       + 3 / 40 * (p.t1 * (1 - p.x1) + 3 * p.t2 * (1 + p.x2)) * rho * k2n)
                self.assertMixed(uniform_state(p, rho, 0)["e"], snm)
                self.assertMixed(uniform_state(p, rho, 1)["e"], pnm)
                self.assertMixed(uniform_state(p, rho, -1)["e"], pnm)

    def test_isospin_exchange_and_spin_orbit_independence(self):
        for name in ("SIII", "SkMstar", "SLy4"):
            p = load_force(name)
            for rho in (1e-5, .02, .16, .3):
                for d in (.2, .5, .8, 1.):
                    first, second = uniform_state(p, rho, d), uniform_state(p, rho, -d)
                    for key in ("e", "epsilon", "pressure"):
                        self.assertMixed(first[key], second[key])
                    self.assertMixed(first["mu_n"], second["mu_p"])
                    self.assertMixed(first["C_n"], second["C_p"])
                    self.assertEqual(first, uniform_state(replace(p, W0=10000), rho, d))

    def test_two_independent_analytic_pressures(self):
        for name in ("SIII", "SkMstar", "SLy4"):
            for rho in (1e-5, .005, .03, .08, .16, .24, .3):
                for d in (-1., -.8, 0., .2, .5, .8, 1.):
                    state = uniform_state(load_force(name), rho, d)
                    self.assertMixed(state["pressure"], state["pressure_from_mu"], 1e-10, 1e-11)

    def test_chemical_potentials_from_number_differences(self):
        # 数目差分的变化方向不同于固定delta密度导数；可检出漏重排项。
        for name in ("SIII", "SkMstar", "SLy4"):
            p = load_force(name)
            for rho, d in ((.01, .2), (.08, .5), (.16, .2), (.25, .8)):
                state = uniform_state(p, rho, d)
                rn, rp = state["rho_n"], state["rho_p"]
                for species, density in (("n", rn), ("p", rp)):
                    errors = []
                    for fraction in (.002, .001, .0005, .00025):
                        h = density * fraction
                        if species == "n":
                            upper = energy_density(p, rn + h, rp)["total"]
                            lower = energy_density(p, rn - h, rp)["total"]
                        else:
                            upper = energy_density(p, rn, rp + h)["total"]
                            lower = energy_density(p, rn, rp - h)["total"]
                        errors.append(abs((upper - lower) / (2 * h) - state["mu_" + species]))
                    self.assertLess(errors[-1], 1e-5, (name, rho, d, species, errors))
                    self.assertLess(errors[-1], errors[0], (name, rho, d, species, errors))

    def test_impurity_limit_is_one_sided_and_labelled(self):
        for name in ("SIII", "SkMstar", "SLy4"):
            p = load_force(name)
            state = uniform_state(p, .16, 1)
            self.assertFalse(state["occupied_p"])
            self.assertEqual(state["mu_p_definition"], "impurity_one_sided_limit")
            self.assertEqual(state["kF_p"], 0)
            e0 = energy_density(p, .16, 0)["total"]
            errors = []
            for h in (1e-5, 1e-6, 1e-7):
                derivative = (energy_density(p, .16, h)["total"] - e0) / h
                errors.append(abs(derivative - state["mu_p"]))
            self.assertLess(errors[-1], errors[0])
            self.assertLess(errors[-1], .02)
            json.dumps(state, allow_nan=False)

    def test_nonpositive_mass_is_recorded_without_clipping(self):
        p = replace(load_force("SLy4"), t1=-4000., t2=0., x1=0., x2=0.)
        state = uniform_state(p, .2, 0.)
        self.assertLess(state["C_n"], 0.)
        self.assertIsNone(state["mstar_n_over_m"])
        self.assertFalse(state["effective_mass_positive"])
        self.assertTrue(state["anomalies"])
        self.assertEqual(state["epsilon"], energy_density(p, .1, .1)["total"])
        masses = effective_masses(p, .2)
        self.assertFalse(masses["effective_mass_positive"])
        self.assertIsNone(masses["mstar_isoscalar_over_m"])
        self.assertIsNone(masses["mstar_isovector_over_m"])
        # 精确C_v=0也不能产生JSON Infinity。
        zero_v = replace(p, C=1., t1=-4., t2=0., x1=0.)
        masses = effective_masses(zero_v, 1.)
        self.assertEqual(masses["C_isovector"], 0.)
        self.assertIsNone(masses["mstar_isovector_over_m"])
        json.dumps(masses, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
