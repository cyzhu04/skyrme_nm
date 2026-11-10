"""不可变的标准 Skyrme 参数及显式约定的 JSON 输入。

本模块只保存相互作用输入；不含任何核物质性质靶值。
单位：t0 为 MeV fm^3，t1/t2/W0 为 MeV fm^5，
t3 为 MeV fm^(3+3*alpha)，C=hbar^2/(2m) 为 MeV fm^2。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import math
from numbers import Real
from pathlib import Path
from typing import Any


_NUMERIC_FIELDS = (
    "t0", "t1", "t2", "t3", "x0", "x1", "x2", "x3", "alpha", "W0", "C", "c4"
)
_MODEL_DEFAULTS = {
    "temperature_MeV": 0.0,
    "spin_polarized": False,
    "pairing": False,
    "coulomb": False,
    "electrons": False,
    "finite_A_cm_correction": False,
}
_CONVENTIONS = {"t3_over_6", "standard_Skyrme_t3_over_6"}


def _finite_real(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} 必须是有限实数，不能是字符串或布尔值")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} 必须有限，收到 {value!r}")
    return result


@dataclass(frozen=True, slots=True)
class SkyrmeParameters:
    """冻结参数；本版支持等中子/质子裸质量和 alpha >= 0。

    直接构造类时采用类签名所声明的 t3/6 标准约定；JSON 导入仍要求
    文件明确写出 density_term_convention 或 convention，不隐式猜测。
    """

    force_id: str
    t0: float
    t1: float
    t2: float
    t3: float
    x0: float
    x1: float
    x2: float
    x3: float
    alpha: float
    W0: float
    C: float
    c4: float = 1.0
    density_term_convention: str = "t3_over_6"
    source: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.force_id, str) or not self.force_id.strip():
            raise ValueError("force_id 必须是非空字符串")
        if not isinstance(self.source, str):
            raise ValueError("source 必须是来源说明字符串")
        if self.density_term_convention != "t3_over_6":
            raise ValueError("本版只支持 density_term_convention='t3_over_6'")
        for name in _NUMERIC_FIELDS:
            object.__setattr__(self, name, _finite_real(getattr(self, name), name))
        if self.C <= 0:
            raise ValueError("C=hbar^2/(2m) 必须严格为正")
        if self.alpha < 0:
            raise ValueError("本版仅支持 alpha >= 0；负指数的真空极限需另行定义")
        if self.c4 != 1.0:
            raise ValueError("本版只支持 c4=1，不推测其他 c4 值的物理含义")


def validate_parameters(p: SkyrmeParameters) -> None:
    """检查类型；物理字段在冻结 dataclass 构造时已逐项验证。"""
    if not isinstance(p, SkyrmeParameters):
        raise TypeError("参数必须是 SkyrmeParameters 实例")


def _validate_model(model: Any) -> None:
    if model is None:
        raise ValueError("model 必须为对象，不能是 null")
    if not isinstance(model, Mapping):
        raise ValueError("model 必须为 JSON 对象")
    unknown = set(model) - set(_MODEL_DEFAULTS)
    if unknown:
        raise ValueError(f"不支持的 model 字段：{sorted(unknown)}")
    for name, default in _MODEL_DEFAULTS.items():
        value = model.get(name, default)
        if name == "temperature_MeV":
            if _finite_real(value, "temperature_MeV") != 0.0:
                raise ValueError("本版只支持零温，temperature_MeV 必须为0")
        elif not isinstance(value, bool) or value is not False:
            raise ValueError(f"本版只支持 model.{name}=false")


def force_from_dict(data: Mapping[str, Any]) -> SkyrmeParameters:
    """从 schema_version=1 的输入读取参数，拒绝冲突或未声明的约定。

    可在完整运行配置中附带 saturation_search、family 等运行信息；
    本函数只解析 parameters、物理约定与 model。
    """
    if not isinstance(data, Mapping):
        raise ValueError("相互作用输入必须为 JSON 对象")
    version = data.get("schema_version", 1)
    if isinstance(version, bool) or not isinstance(version, int) or version != 1:
        raise ValueError("仅支持 schema_version=1")
    raw = data.get("parameters")
    if not isinstance(raw, Mapping):
        raise ValueError("输入必须包含 parameters 对象")
    known = set(_NUMERIC_FIELDS) | {"hbar2m_n", "hbar2m_p", "density_term_convention"}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"不支持的参数字段：{sorted(unknown)}；alpha 不能用 gaminv 直接代替")

    conventions = [
        value for value in (
            data.get("density_term_convention"), data.get("convention"),
            raw.get("density_term_convention"),
        ) if value is not None
    ]
    if not conventions:
        raise ValueError("输入必须显式声明 density_term_convention='t3_over_6'")
    if any(not isinstance(value, str) or value not in _CONVENTIONS for value in conventions):
        raise ValueError("只支持显式的 t3_over_6 / standard_Skyrme_t3_over_6 约定")
    _validate_model(data.get("model", {}))

    required = ("t0", "t1", "t2", "t3", "x0", "x1", "x2", "x3", "alpha", "W0")
    missing = [name for name in required if name not in raw]
    if missing:
        raise ValueError(f"缺少完整相互作用参数：{missing}")
    values = {name: raw[name] for name in required}

    mass_pair_present = "hbar2m_n" in raw or "hbar2m_p" in raw
    if mass_pair_present:
        if not ("hbar2m_n" in raw and "hbar2m_p" in raw):
            raise ValueError("hbar2m_n 与 hbar2m_p 必须同时给出")
        cn = _finite_real(raw["hbar2m_n"], "hbar2m_n")
        cp = _finite_real(raw["hbar2m_p"], "hbar2m_p")
        if cn != cp:
            raise ValueError("本版要求相同的中子/质子裸质量：hbar2m_n 必须等于 hbar2m_p")
        if "C" in raw and _finite_real(raw["C"], "C") != cn:
            raise ValueError("C 与 hbar2m_n/hbar2m_p 不一致")
        values["C"] = cn
    elif "C" in raw:
        values["C"] = raw["C"]
    else:
        raise ValueError("必须提供 C 或相等的 hbar2m_n/hbar2m_p")

    if "c4" in data and "c4" in raw:
        if _finite_real(data["c4"], "c4") != _finite_real(raw["c4"], "c4"):
            raise ValueError("顶层与 parameters.c4 不一致")
    values["c4"] = raw.get("c4", data.get("c4", 1.0))
    return SkyrmeParameters(
        force_id=data.get("force_id"),
        density_term_convention="t3_over_6",
        source=data.get("source", ""),
        **values,
    )


def force_to_dict(p: SkyrmeParameters) -> dict[str, Any]:
    """输出可无损重读的完整物理参数；所有浮点量保证有限。"""
    validate_parameters(p)
    parameters = {name: getattr(p, name) for name in _NUMERIC_FIELDS}
    parameters.update(hbar2m_n=p.C, hbar2m_p=p.C)
    return {
        "schema_version": 1,
        "force_id": p.force_id,
        "convention": "standard_Skyrme_t3_over_6",
        "density_term_convention": p.density_term_convention,
        "parameters": parameters,
        "model": dict(_MODEL_DEFAULTS),
        "source": p.source,
        "units": {
            "t0": "MeV fm^3", "t1": "MeV fm^5", "t2": "MeV fm^5",
            "t3": "MeV fm^(3+3*alpha)", "W0": "MeV fm^5",
            "C": "MeV fm^2", "hbar2m_n": "MeV fm^2", "hbar2m_p": "MeV fm^2",
            "x0_x1_x2_x3_alpha_c4": "dimensionless",
        },
    }


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"JSON 中出现重复字段：{key}")
        obj[key] = value
    return obj


def load_force(name_or_path: str | Path) -> SkyrmeParameters:
    """读取 SIII、SkMstar/SkM*、SLy4 或完整 JSON 文件。

    内附输入存放于工程的 data/forces；支持任意当前工作目录，不依赖
    原 Windows 来源路径。打包时也支持包内 data/forces 资源目录。
    """
    name = str(name_or_path)
    aliases = {"siii": "SIII", "skmstar": "SkMstar", "skm*": "SkMstar", "sly4": "SLy4"}
    if name.lower() in aliases:
        basename = aliases[name.lower()] + ".json"
        module_dir = Path(__file__).resolve().parent
        candidates = [module_dir.parent / "data" / "forces" / basename,
                      module_dir / "data" / "forces" / basename]
        path = next((candidate for candidate in candidates if candidate.is_file()), None)
        if path is None:
            raise FileNotFoundError(f"安装中缺少内附参数文件 {basename}；请保留 data/forces 目录")
    else:
        path = Path(name_or_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"找不到相互作用 JSON：{path}")
    with path.open("r", encoding="utf-8-sig") as stream:
        data = json.load(stream, object_pairs_hook=_unique_json_object)
    return force_from_dict(data)


__all__ = ["SkyrmeParameters", "load_force", "force_from_dict", "force_to_dict", "validate_parameters"]
