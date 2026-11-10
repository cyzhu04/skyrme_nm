"""零温、无自旋极化均匀核物质的独立中心 Skyrme EDF。

能量密度与化学势使用任意组分公式。主压力按齐次幂独立计算，
pressure_from_mu 则由显式化学势重算；二者不互相赋值。
本模块没有参考表读取，也没有有限 A 质心、库仑或配对修正。
"""

from __future__ import annotations

import math
from numbers import Real
from typing import Any

from .parameters import SkyrmeParameters, validate_parameters


def _density(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} 必须为有限非负实数")
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} 必须为有限非负实数，收到 {value!r}")
    return value


def _delta(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("delta 必须为 [-1,1] 内的有限实数")
    value = float(value)
    if not math.isfinite(value) or not -1.0 <= value <= 1.0:
        raise ValueError(f"delta 必须为 [-1,1] 内的有限实数，收到 {value!r}")
    return value


def _ensure_finite(values: dict[str, Any]) -> dict[str, Any]:
    for name, value in values.items():
        if isinstance(value, Real) and not math.isfinite(value):
            raise FloatingPointError(f"{name} 超出浮点范围；不能输出 NaN/Infinity")
    return values


def momentum_coefficients(p: SkyrmeParameters) -> tuple[float, float]:
    """返回 A_tau、B_tau，单位 MeV fm^5。"""
    validate_parameters(p)
    a = (p.t1 * (2.0 + p.x1) + p.t2 * (2.0 + p.x2)) / 8.0
    b = (p.t2 * (2.0 * p.x2 + 1.0) - p.t1 * (2.0 * p.x1 + 1.0)) / 8.0
    _ensure_finite({"A_tau": a, "B_tau": b})
    return a, b


def _fermi_data(rho_q: float) -> tuple[float, float, float]:
    if rho_q == 0.0:
        return 0.0, 0.0, 0.0
    k2 = (3.0 * math.pi**2 * rho_q) ** (2.0 / 3.0)
    k = math.sqrt(k2)
    tau = (3.0 / 5.0) * k2 * rho_q
    return k, k2, tau


def energy_density(p: SkyrmeParameters, rho_n: float, rho_p: float) -> dict[str, Any]:
    """任意组分的分项能量密度，单位 MeV fm^-3。

    真空所有项为0；此函数不以能量除以密度。合法但非物理的
    非正有效质量不通过修改 EDF 隐藏，状态接口会另外标记。
    """
    validate_parameters(p)
    rn = _density(rho_n, "rho_n")
    rp = _density(rho_p, "rho_p")
    rho = rn + rp
    if not math.isfinite(rho):
        raise ValueError("总密度超出有限浮点范围")
    if rho == 0.0:
        return {
            "kinetic": 0.0, "t0": 0.0, "t3": 0.0,
            "momentum_A": 0.0, "momentum_B": 0.0,
            "total": 0.0, "unit": "MeV fm^-3",
        }
    _, _, tn = _fermi_data(rn)
    _, _, tp = _fermi_data(rp)
    tau = tn + tp
    q = rn * rn + rp * rp
    a, b = momentum_coefficients(p)
    pieces = {
        "kinetic": p.C * tau,
        "t0": p.t0 / 4.0 * ((2.0 + p.x0) * rho * rho - (2.0 * p.x0 + 1.0) * q),
        "t3": p.t3 / 24.0 * rho**p.alpha * ((2.0 + p.x3) * rho * rho - (2.0 * p.x3 + 1.0) * q),
        "momentum_A": a * rho * tau,
        "momentum_B": b * (rn * tn + rp * tp),
    }
    _ensure_finite(pieces)
    pieces["total"] = math.fsum(pieces.values())
    pieces["unit"] = "MeV fm^-3"
    return _ensure_finite(pieces)


def effective_masses(p: SkyrmeParameters, rho: float) -> dict[str, Any]:
    """等标量/等矢量有效质量及均匀物质 TRK 增强因子。

    C 系数非正时保留其原值，质量比为 null，并明确记录异常。
    kappa_TRK 只对应本模块的均匀物质定义。
    """
    validate_parameters(p)
    rho = _density(rho, "rho")
    a, b = momentum_coefficients(p)
    cs = p.C + (a + b / 2.0) * rho
    cv = p.C + a * rho
    _ensure_finite({"C_isoscalar": cs, "C_isovector": cv})
    anomalies = []
    for label, coefficient in (("isoscalar", cs), ("isovector", cv)):
        if coefficient <= 0.0:
            anomalies.append({
                "kind": "nonpositive_kinetic_coefficient", "channel": label,
                "value": coefficient, "unit": "MeV fm^2",
                "reason": "质量比未定义为可接受的正有效质量；没有裁剪或取绝对值",
            })
    return _ensure_finite({
        "mstar_isoscalar_over_m": p.C / cs if cs > 0.0 else None,
        "mstar_isovector_over_m": p.C / cv if cv > 0.0 else None,
        "kappa_TRK": a * rho / p.C,
        "C_isoscalar": cs, "C_isovector": cv,
        "effective_mass_positive": not anomalies,
        "anomalies": anomalies,
        "units": {"C_isoscalar": "MeV fm^2", "C_isovector": "MeV fm^2",
                  "mstar_isoscalar_over_m": "dimensionless",
                  "mstar_isovector_over_m": "dimensionless", "kappa_TRK": "dimensionless"},
    })


def uniform_state(p: SkyrmeParameters, rho: float, delta: float | None = 0.0) -> dict[str, Any]:
    """返回标量均匀物质状态，保留分项、平均场及两种解析压力。

    mu_q 是代入费米气 tau 后的完整数目导数；U_q 是固定 tau 的
    显式密度偏导，包括密度依赖项重排。无费米海物种标为 impurity
    单边极限。真空允许 delta=None 或任一合法delta，返回delta/e=null。
    """
    validate_parameters(p)
    rho = _density(rho, "rho")
    if delta is None and rho == 0.0:
        d = 0.0
    else:
        d = _delta(delta)
    rn = rho * (0.5 * (1.0 + d))
    rp = rho * (0.5 * (1.0 - d))
    # 用同一对组分的实际总和保持热力学恒等式；只可能与输入rho差最后一位。
    rho = rn + rp
    terms = energy_density(p, rn, rp)
    kn, kn2, tn = _fermi_data(rn)
    kp, kp2, tp = _fermi_data(rp)
    a, b = momentum_coefficients(p)
    tau = tn + tp
    cn = p.C + a * rho + b * rn
    cp = p.C + a * rho + b * rp
    _ensure_finite({"C_n": cn, "C_p": cp})

    if rho == 0.0:
        rearrangement = 0.0
        un = up = 0.0
    else:
        q = rn * rn + rp * rp
        rho_alpha = rho**p.alpha
        f3 = (2.0 + p.x3) * rho * rho - (2.0 * p.x3 + 1.0) * q
        # 先在rho>0分支化简，避免真空的0^(alpha-1)*0。
        rearrangement = p.t3 / 24.0 * rho_alpha * p.alpha * (f3 / rho)

        def mean_field(rq: float, tq: float) -> float:
            return math.fsum((
                p.t0 / 2.0 * ((2.0 + p.x0) * rho - (2.0 * p.x0 + 1.0) * rq),
                rearrangement,
                p.t3 / 12.0 * rho_alpha * ((2.0 + p.x3) * rho - (2.0 * p.x3 + 1.0) * rq),
                a * tau, b * tq,
            ))

        un = mean_field(rn, tn)
        up = mean_field(rp, tp)

    mun = cn * kn2 + un
    mup = cp * kp2 + up
    pressure = math.fsum((
        (2.0 / 3.0) * terms["kinetic"], terms["t0"],
        (p.alpha + 1.0) * terms["t3"],
        (5.0 / 3.0) * terms["momentum_A"], (5.0 / 3.0) * terms["momentum_B"],
    ))
    pressure_from_mu = math.fsum((rn * mun, rp * mup, -terms["total"]))
    anomalies = []
    for label, coefficient in (("n", cn), ("p", cp)):
        if coefficient <= 0.0:
            anomalies.append({
                "kind": "nonpositive_kinetic_coefficient", "species": label,
                "value": coefficient, "unit": "MeV fm^2",
                "reason": "质量比为null，保留异常Cq与未修改的EDF",
            })
    chemical_type_n = "occupied_fermi_surface" if rn > 0.0 else "impurity_one_sided_limit"
    chemical_type_p = "occupied_fermi_surface" if rp > 0.0 else "impurity_one_sided_limit"
    if rho == 0.0:
        chemical_type_n = chemical_type_p = "vacuum_one_sided_limit"
    return _ensure_finite({
        "rho": rho, "delta": d if rho > 0.0 else None,
        "rho_n": rn, "rho_p": rp,
        "epsilon": terms["total"], "e": terms["total"] / rho if rho > 0.0 else None,
        "mu_n": mun, "mu_p": mup, "U_n": un, "U_p": up,
        "rearrangement_t3": rearrangement,
        "pressure": pressure, "pressure_from_mu": pressure_from_mu,
        "C_n": cn, "C_p": cp,
        "mstar_n_over_m": p.C / cn if cn > 0.0 else None,
        "mstar_p_over_m": p.C / cp if cp > 0.0 else None,
        "kF_n": kn, "kF_p": kp, "tau_n": tn, "tau_p": tp,
        "occupied_n": rn > 0.0, "occupied_p": rp > 0.0,
        "mu_n_definition": chemical_type_n, "mu_p_definition": chemical_type_p,
        "energy_terms": terms,
        "effective_mass_positive": not anomalies,
        "anomalies": anomalies,
        "undefined_quantities": ({"e": "真空中每粒子能量不定义", "delta": "真空中组成不定义"}
                                 if rho == 0.0 else {}),
        "units": {
            "rho": "fm^-3", "rho_n": "fm^-3", "rho_p": "fm^-3", "delta": "dimensionless",
            "epsilon": "MeV fm^-3", "e": "MeV", "mu_n": "MeV", "mu_p": "MeV",
            "U_n": "MeV", "U_p": "MeV", "rearrangement_t3": "MeV",
            "pressure": "MeV fm^-3", "pressure_from_mu": "MeV fm^-3",
            "C_n": "MeV fm^2", "C_p": "MeV fm^2",
            "mstar_n_over_m": "dimensionless", "mstar_p_over_m": "dimensionless",
            "kF_n": "fm^-1", "kF_p": "fm^-1", "tau_n": "fm^-5", "tau_p": "fm^-5",
        },
    })


__all__ = ["momentum_coefficients", "energy_density", "effective_masses", "uniform_state"]
