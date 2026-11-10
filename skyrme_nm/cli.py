"""可追溯的命令行入口；每次输出使用新目录，不覆盖已有运行。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import platform
from pathlib import Path
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np

from . import __version__
from .parameters import load_force, force_to_dict
from .uniform import uniform_state
from .saturation import nuclear_matter_properties
from .symmetry import symmetry_energy
from .family import generate_L_family
from .validation import validate

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STATE_FIELDS = ["rho", "delta", "rho_n", "rho_p", "epsilon", "e", "pressure",
                "pressure_from_mu", "mu_n", "mu_p", "C_n", "C_p",
                "mstar_n_over_m", "mstar_p_over_m", "occupied_n", "occupied_p",
                "mu_n_definition", "mu_p_definition", "effective_mass_positive",
                "kinetic", "t0", "t3", "momentum_A", "momentum_B"]
PROPERTY_FIELDS = ["rho0", "E0", "K0", "Q0", "J", "L", "Ksym", "Qsym",
                   "mstar_isoscalar_over_m", "mstar_isovector_over_m", "kappa_TRK"]


def timestamp():
    try:
        return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()
    except ZoneInfoNotFoundError:
        from datetime import timedelta, timezone
        return datetime.now(timezone(timedelta(hours=8))).isoformat()


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("输出遇到非有限数值；拒绝生成JSON NaN/Infinity。")
    return value


def write_json(path, value):
    path = Path(path)
    path.write_text(json.dumps(jsonable(value), ensure_ascii=False, indent=2,
                               allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows, fields=None):
    rows = list(rows)
    fields = fields or list(rows[0]) if rows else fields or []
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: jsonable(row.get(k)) for k in fields})


def new_output(path):
    out = Path(path) if path else Path("outputs") / timestamp().replace(":", "").replace("+", "_")
    out.mkdir(parents=True, exist_ok=False)
    return out.resolve()


def safe_component(name):
    if not isinstance(name, str) or name in ("", ".", "..") or any(c in name for c in "/\\\0"):
        raise ValueError("force_id用于输出目录时必须是单个非空名称，不能含路径分隔符。")
    return name


def software_checks_passed(validation):
    numerical_failure = any(f.get("severity") == "software_or_numeric_failure"
                            for f in validation.get("stability_screening", {}).get("findings", []))
    return validation.get("formula_verified", False) and not numerical_failure


def validation_gate_passed(validation):
    return (software_checks_passed(validation)
            and validation.get("literature_comparison_passed") is not False
            and validation.get("local_regression_passed") is not False)


def density_grid(rho0=None):
    grid = np.unique(np.r_[np.geomspace(1e-5, 0.03, 41),
                           np.linspace(0.03, 0.20, 86), np.linspace(0.20, 0.30, 26)])
    return np.unique(np.r_[grid, rho0]) if rho0 is not None else grid


def save_force_bundle(p, directory, properties=None, validation=None, search=None):
    directory.mkdir(parents=True, exist_ok=False)
    search = search or {}
    write_json(directory / "parameters.json", force_to_dict(p))
    try:
        properties = properties or nuclear_matter_properties(p, **search)
        validation = validation or validate(p, **search)
    except (ValueError, TypeError, FloatingPointError, OverflowError) as exc:
        failure = {"force_id": p.force_id, "status": "calculation_failed", "error": type(exc).__name__,
                   "reason": str(exc), "diagnostics": getattr(exc, "diagnostics", None)}
        write_json(directory / "failure.json", failure)
        write_json(directory / "validation.json", {"force_id": p.force_id, "formula_verified": False,
                   "literature_checked": False, "stability_screening": {"status": "not_assessed"},
                   "status": "calculation_failed", "failure": failure,
                   "checks": [], "limitations": ["未完成；不可将空检查列表解释为通过。"]})
        raise
    write_json(directory / "properties.json", properties)
    write_json(directory / "validation.json", validation)
    grid = density_grid(properties["rho0"])
    states = []
    for r in grid:
        for d in (0., .2, .5, .8, 1.):
            state = uniform_state(p, float(r), d)
            state.update({k: state["energy_terms"][k] for k in ("kinetic", "t0", "t3", "momentum_A", "momentum_B")})
            states.append(state)
    write_csv(directory / "eos.csv", states, STATE_FIELDS)
    symmetry_rows = []
    for rho in grid:
        result = symmetry_energy(p, float(rho))
        difference = uniform_state(p, float(rho), 1.)["e"] - uniform_state(p, float(rho), 0.)["e"]
        symmetry_rows.append({"rho": float(rho), **{k: result[k] for k in ("S", "d1", "d2", "d3")}, "PNM_minus_SNM": difference,
                              "parabolic_approximation_error": difference-result["S"]})
    write_csv(directory / "symmetry.csv", symmetry_rows)
    return {"force_id": p.force_id, "path": directory.name, "properties": properties,
            "validation": validation, "rho_points": len(grid), "eos_rows": len(states)}


def source_hashes():
    result = {}
    source_tree = (PROJECT_ROOT/"pyproject.toml").is_file() and (PROJECT_ROOT/"data"/"forces"/"SLy4.json").is_file()
    for sub in (("skyrme_nm", "data", "docs", "tests", "examples") if source_tree else ("skyrme_nm",)):
        folder = PROJECT_ROOT / sub
        if folder.exists():
            for path in sorted(folder.rglob("*")):
                if path.is_file() and path.suffix in (".py", ".json", ".md") and "__pycache__" not in path.parts:
                    result[str(path.relative_to(PROJECT_ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    for name in (("pyproject.toml", "setup.py", "README.md", "MANIFEST.in") if source_tree else ()):
        path = PROJECT_ROOT / name
        if path.exists():
            result[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def save_manifest(out, elapsed, command, status):
    packages = {}
    for name in ("numpy", "scipy", "matplotlib", "mpmath"):
        packages[name] = importlib.metadata.version(name)
    hashes = source_hashes()
    tree_hash = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    result = {"schema_version": 1, "software_version": __version__, "created_at": timestamp(),
              "timezone": "Asia/Shanghai", "python": sys.version, "platform": platform.platform(),
              "dependencies": packages, "command": command, "elapsed_seconds": elapsed,
              "status": status, "source_tree_sha256": tree_hash, "source_files_sha256": hashes,
              "physical_conventions": {"temperature_MeV": 0, "spin_polarized": False,
                  "density_term_convention": "t3_over_6", "equal_bare_masses": True,
                  "rest_mass_in_energy": False, "finite_A_cm_correction": False,
                  "pairing": False, "coulomb": False, "electrons": False,
                  "density_unit": "fm^-3", "energy_per_particle_unit": "MeV",
                  "pressure_unit": "MeV fm^-3", "Q0_definition": "27*rho0^3*d^3(e0)/d(rho)^3"},
              "not_run": ["finite_nuclei", "ST_GF_TF", "nine_cells", "HPC", "SV_refit",
                          "spin_stability", "finite_q_response", "T8_production_bridge"]}
    result["input_files_sha256"] = {
        name: digest for name, digest in hashes.items()
        if name.startswith("data/") or name.startswith("skyrme_nm/data/") or name == "docs/handoff_20261108.md"
    }
    if "--force" in command:
        supplied = Path(command[command.index("--force")+1]).expanduser()
        if supplied.is_file():
            result["input_files_sha256"][str(supplied.resolve())] = hashlib.sha256(supplied.read_bytes()).hexdigest()
    handoff = PROJECT_ROOT / "docs" / "handoff_20261108.md"
    if handoff.exists():
        result["input_handoff_sha256"] = hashlib.sha256(handoff.read_bytes()).hexdigest()
    result["outputs_sha256"] = {
        str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(out.rglob("*")) if p.is_file() and p.name != "manifest.json"
    }
    write_json(out / "manifest.json", result)
    return result


def family_rows(members):
    rows = []
    for member in members:
        p = member["parameters"]
        props = member["properties"]
        row = {"base_force_id": member.get("base_force_id"), "force_id": p.force_id, "delta_L": member["delta_L"], "L_target": member["L_target"],
               "L_calc": props["L"], "x0": p.x0, "x3": p.x3, "V_L": member["V_L"],
               "Ksym": props["Ksym"], "Qsym": props["Qsym"],
               "family_constraints_passed": member["family_constraints_passed"]}
        for key, value in member.get("invariant_residuals", {}).items():
            if isinstance(value, (int, float, np.number)):
                row["residual_"+key] = value
        rows.append(row)
    return rows


def save_family(base, members, out, search):
    folder = out / "family"
    folder.mkdir()
    bundles = []
    for member in members:
        member_name = safe_component(member["parameters"].force_id)
        bundle = save_force_bundle(member["parameters"], folder/member_name,
                                   properties=member["properties"], search=search)
        bundle["delta_L"] = member["delta_L"]
        bundle["path"] = "family/" + bundle["path"]
        bundles.append(bundle)
        record = {k: force_to_dict(v) if k == "parameters" else v for k, v in member.items()}
        write_json(folder/member_name/"family_constraints.json", record)
    rows = family_rows(members)
    for row, bundle in zip(rows, bundles):
        row["formula_verified"] = bundle["validation"].get("formula_verified", False)
        row["literature_checked"] = bundle["validation"].get("literature_checked", False)
        row["stability_screening"] = bundle["validation"].get("stability_screening", {}).get("status", "not_assessed")
    fields = list(dict.fromkeys(k for row in rows for k in row))
    write_csv(out/"family_summary.csv", rows, fields)
    return bundles, rows


def path_response(base, member):
    """把路径的纯中子压力/化学势联动与完整状态复算相互核对。"""
    r0, a, shift = member["baseline_rho0"], base.alpha, member["delta_L"]
    rho_P_zero = r0*(1/(a+1))**(1/a)
    rho_mu_zero = r0*(2/(a+2))**(1/a)
    rows = []
    for rho in (.03, rho_P_zero, .08, rho_mu_zero, .12, r0):
        before = uniform_state(base, rho, 1.)
        after = uniform_state(member["parameters"], rho, 1.)
        u, pref = rho/r0, shift/(3*a)
        actual = {"delta_S": symmetry_energy(member["parameters"], rho)["S"]-symmetry_energy(base, rho)["S"],
                  "delta_P_PNM": after["pressure"]-before["pressure"],
                  "delta_mu_PNM": after["mu_n"]-before["mu_n"]}
        expected = {"delta_S": pref*(u**(a+1)-u),
                    "delta_P_PNM": rho*pref*((a+1)*u**(a+1)-u),
                    "delta_mu_PNM": pref*((a+2)*u**(a+1)-2*u)}
        rows.append({"rho": rho, **actual,
                     **{key+"_formula_residual": abs(actual[key]-expected[key]) for key in actual}})
    errors = {key: max(row[key+"_formula_residual"] for row in rows) for key in actual}
    return {"base_force_id": base.force_id, "member_force_id": member["parameters"].force_id,
            "delta_L_MeV": shift, "rho0_fm3": r0, "alpha": a,
            "PNM_pressure_response_zero_fm3": rho_P_zero,
            "PNM_mu_response_zero_fm3": rho_mu_zero,
            "rows": rows, "max_formula_residuals": errors,
            "passed": all(error <= 1e-9 for error in errors.values()),
            "units": {"rho": "fm^-3", "delta_S": "MeV", "delta_P_PNM": "MeV fm^-3", "delta_mu_PNM": "MeV"},
            "derivation": "With A=delta_L/(3*alpha), u=rho/rho0: delta_P=rho*A*((alpha+1)*u**(alpha+1)-u); delta_mu=A*((alpha+2)*u**(alpha+1)-2*u).",
            "scope": "Exact fixed-density PNM functional difference on this path; no prediction of self-consistent finite-cell density."}


def run_demo(args, command, out):
    started = time.perf_counter()
    search = {"rho_min": args.rho_min, "rho_max": args.rho_max}
    run = {"created_at": timestamp(), "scope": "M0-M4", "baselines": [], "family": [],
           "family_summary": [], "VL_examples": [], "status": "running"}
    for name in ("SIII", "SkMstar", "SLy4"):
        print("核验原始参数：" + name, flush=True)
        b = save_force_bundle(load_force(name), out/name, search=search)
        run["baselines"].append(b)
    if not all(software_checks_passed(b["validation"]) for b in run["baselines"]):
        run["status"] = "stopped_formula_validation_failed"
    elif not all(validation_gate_passed(b["validation"]) for b in run["baselines"]):
        run["status"] = "stopped_external_comparison_requires_review"
    else:
        base = load_force("SLy4")
        print("生成并核验七点SLy4-based参数族", flush=True)
        members = generate_L_family(base, delta_L_values=[-20., -10., -5., 0., 5., 10., 20.], **search)
        run["family"], run["family_summary"] = save_family(base, members, out, search)
        run["path_response"] = path_response(base, next(m for m in members if m["delta_L"] == 10.))
        write_json(out/"path_response.json", run["path_response"])
        write_csv(out/"path_response.csv", run["path_response"]["rows"])
        bp = nuclear_matter_properties(base, **search)
        for VL in (-2000., -1000., 0., 1000., 2000.):
            dL = 0.75*base.alpha*VL*bp["rho0"]**(base.alpha+1)
            member = generate_L_family(base, delta_L_values=[dL], **search)[0]
            record = {"V_L": VL, "delta_L": dL, "L_calc": member["properties"]["L"],
                      "J": member["properties"]["J"], "x0": member["parameters"].x0,
                      "x3": member["parameters"].x3,
                      "family_constraints_passed": member["family_constraints_passed"]}
            run["VL_examples"].append(record)
            label = "m"+str(int(abs(VL))) if VL < 0 else "p"+str(int(VL))
            directory = out/"VL_examples"/label
            directory.parent.mkdir(exist_ok=True)
            bundle = save_force_bundle(member["parameters"], directory, properties=member["properties"], search=search)
            record["path"] = str(directory.relative_to(out))
            record["formula_verified"] = bundle["validation"].get("formula_verified", False)
            record["software_checks_passed"] = software_checks_passed(bundle["validation"])
            write_json(directory/"family_constraints.json", {k: force_to_dict(v) if k == "parameters" else v for k,v in member.items()})
        write_csv(out/"VL_examples.csv", run["VL_examples"])
        passed = all(m["family_constraints_passed"] for m in members)
        passed = passed and all(software_checks_passed(b["validation"]) for b in run["family"])
        passed = passed and all(v["family_constraints_passed"] and v["software_checks_passed"] for v in run["VL_examples"])
        passed = passed and run["path_response"]["passed"]
        run["status"] = "completed_with_declared_scope_limits" if passed else "validation_failed"
    run["elapsed_seconds_before_report"] = time.perf_counter()-started
    write_json(out/"run_summary.json", run)
    from .reporting import generate_report
    generate_report(out)
    manifest = save_manifest(out, time.perf_counter()-started, command, run["status"])
    print(json.dumps({"output": str(out), "status": run["status"],
                      "elapsed_seconds": manifest["elapsed_seconds"]}, ensure_ascii=False))
    return 0 if run["status"] == "completed_with_declared_scope_limits" else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description="独立Skyrme核物质程序；标准t3/6，零温等裸质量。")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("properties", "validate", "state", "family", "demo"):
        p = sub.add_parser(action)
        if action != "demo":
            p.add_argument("--force", default="SLy4", help="SIII/SkMstar/SLy4或参数JSON路径")
        p.add_argument("--rho-min", type=float, default=.08)
        p.add_argument("--rho-max", type=float, default=.24)
        if action in ("demo", "family", "validate"):
            p.add_argument("--output", help="新建输出目录；已有目录会拒绝覆盖")
        if action == "state":
            p.add_argument("--rho", type=float, required=True)
            p.add_argument("--delta", type=float, required=True)
        if action == "family":
            group = p.add_mutually_exclusive_group()
            group.add_argument("--delta-L", type=float, nargs="+", dest="delta_L")
            group.add_argument("--target-L", type=float, nargs="+", dest="target_L")
    args = parser.parse_args(argv)
    command = [sys.executable, "-m", "skyrme_nm"] + (sys.argv[1:] if argv is None else argv)
    out = None
    started = time.perf_counter()
    try:
        if args.action == "demo":
            out = new_output(args.output)
            return run_demo(args, command, out)
        force = load_force(args.force)
        search = {"rho_min": args.rho_min, "rho_max": args.rho_max}
        if args.action == "state":
            result = uniform_state(force, args.rho, args.delta)
        elif args.action == "properties":
            result = nuclear_matter_properties(force, **search)
        elif args.action == "validate":
            started = time.perf_counter()
            out = new_output(args.output)
            result = save_force_bundle(force, out/safe_component(force.force_id), search=search)
            write_json(out/"validation.json", result["validation"])
            save_manifest(out, time.perf_counter()-started, command, "validation_complete")
            print(json.dumps({"output": str(out), "formula_verified": result["validation"].get("formula_verified", False)}, ensure_ascii=False))
            return 0 if validation_gate_passed(result["validation"]) else 2
        else:
            started = time.perf_counter()
            out = new_output(args.output)
            baseline_bundle = save_force_bundle(force, out/"baseline", search=search)
            validation = baseline_bundle["validation"]
            if not validation_gate_passed(validation):
                raise ValueError("基准数值验证或已有参考对照未通过；保留报告，停止参数族生成。")
            dLs = args.delta_L if args.delta_L is not None or args.target_L is not None else [-10., 0., 10.]
            members = generate_L_family(force, delta_L_values=dLs, target_L_values=args.target_L, **search)
            bundles, rows = save_family(force, members, out, search)
            write_json(out/"run_summary.json", {"baseline": force.force_id, "family_summary": rows,
                                                "family": bundles, "created_at": timestamp()})
            good = all(m["family_constraints_passed"] for m in members)
            good = good and all(software_checks_passed(b["validation"]) for b in bundles)
            save_manifest(out, time.perf_counter()-started, command, "family_complete" if good else "validation_failed")
            print(json.dumps({"output": str(out), "family_constraints_passed": good}, ensure_ascii=False))
            return 0 if good else 2
        print(json.dumps(jsonable(result), ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except (ValueError, TypeError, FileExistsError, FileNotFoundError, FloatingPointError, OverflowError) as exc:
        failure = {"error": type(exc).__name__, "message": str(exc),
                   "diagnostics": getattr(exc, "diagnostics", None)}
        if out is not None:
            write_json(out/"failure.json", failure)
            save_manifest(out, time.perf_counter()-started, command, "calculation_failed")
            failure["output"] = str(out)
        print(json.dumps(failure, ensure_ascii=False, allow_nan=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
