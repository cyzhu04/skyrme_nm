"""文件格式/命令行保护：不替代独立物理核验。"""
import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from dataclasses import replace

from skyrme_nm.cli import main, new_output, safe_component, write_json, save_force_bundle
from skyrme_nm.parameters import load_force, force_from_dict, force_to_dict
from skyrme_nm.uniform import uniform_state


class FileAndCliTests(unittest.TestCase):
    def test_existing_run_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            destination = new_output(Path(folder)/"run")
            marker = destination/"retained.txt"
            marker.write_text("preserve me", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                new_output(destination)
            self.assertEqual(marker.read_text(encoding="utf-8"), "preserve me")

    def test_json_rejects_nonfinite_values(self):
        with tempfile.TemporaryDirectory() as folder:
            for bad in (float("nan"), float("inf"), float("-inf")):
                with self.assertRaises(ValueError):
                    write_json(Path(folder)/"bad.json", {"nested": [bad]})
            self.assertFalse((Path(folder)/"bad.json").exists())

    def test_force_names_cannot_escape_output_directory(self):
        for name in ("../source", "a/b", "a\\b", ".", "..", ""):
            with self.assertRaises(ValueError):
                safe_component(name)

    def test_cli_machine_readable_properties_and_error(self):
        good = io.StringIO()
        with contextlib.redirect_stdout(good):
            status = main(["properties", "--force", "SLy4"])
        self.assertEqual(status, 0)
        values = json.loads(good.getvalue())
        self.assertTrue(.15 < values["rho0"] < .17)
        failure = io.StringIO()
        with contextlib.redirect_stderr(failure):
            status = main(["state", "--rho", "-0.1", "--delta", "0"])
        self.assertEqual(status, 2)
        self.assertIn("error", json.loads(failure.getvalue()))

    def test_written_parameters_and_eos_remain_recomputable(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)/"SLy4"
            # 此检查仅针对序列化；完整验证由独立validation测试执行。
            save_force_bundle(load_force("SLy4"), directory,
                              validation={"formula_verified": True, "test_fixture": "serialization_only"})
            p = force_from_dict(json.loads((directory/"parameters.json").read_text(encoding="utf-8")))
            with (directory/"eos.csv").open(encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual({float(r["delta"]) for r in rows}, {0., .2, .5, .8, 1.})
            for row in (rows[0], rows[len(rows)//2], rows[-1]):
                actual = uniform_state(p, float(row["rho"]), float(row["delta"]))
                for key in ("e", "epsilon", "pressure", "mu_n", "mu_p"):
                    self.assertAlmostEqual(float(row[key]), actual[key], places=10)
            with (directory/"symmetry.csv").open(encoding="utf-8") as handle:
                symmetry = list(csv.DictReader(handle))
            self.assertTrue(any(abs(float(s["parabolic_approximation_error"])) > 1e-3 for s in symmetry))
            self.assertNotIn("units", symmetry[0])

    def test_failed_saturation_retains_input_and_diagnostics(self):
        with tempfile.TemporaryDirectory() as folder:
            p = replace(load_force("SLy4"), force_id="free_gas", t0=0., t1=0., t2=0., t3=0.)
            source = Path(folder)/"free.json"
            write_json(source, force_to_dict(p))
            destination = Path(folder)/"failed_run"
            failure = io.StringIO()
            with contextlib.redirect_stderr(failure):
                result = main(["validate", "--force", str(source), "--output", str(destination)])
            self.assertEqual(result, 2)
            error = json.loads(failure.getvalue())
            self.assertEqual(error["diagnostics"]["selection_reason"], "no_strict_interior_minimum")
            self.assertTrue((destination/"free_gas"/"parameters.json").exists())
            self.assertTrue((destination/"free_gas"/"failure.json").exists())
            self.assertFalse(json.loads((destination/"free_gas"/"validation.json").read_text())["formula_verified"])
            self.assertEqual(json.loads((destination/"manifest.json").read_text())["status"], "calculation_failed")


if __name__ == "__main__":
    unittest.main()
