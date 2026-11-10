# Skyrme 均匀核物质与受约束 L 参数族

独立 Python 程序，依据 `docs/handoff_20261108.md` 实施 M0—M4。物理范围为零温、均匀、无自旋极化、等中子/质子裸质量的标准 Skyrme 中心EDF。没有配对、库仑、电子、有限A质心因子；能量不包含核子静质量。

本工程提供核物质程序与独立检验，不含有限核/ST/GF/TF求解器。新的 `SLy4base_dL_*` 是SLy4-based变体，不是文献原始SLy4，也不是SV约束重拟合族。自旋/有限q稳定性和有限核可靠性尚未验证。

## 运行

需要 Python 3.10+。本次实际测试环境为Linux/Python3.12；命令及源码无原Windows绝对路径依赖，但未实测Windows机器。

在解压后的项目根目录运行：

```bash
python -m pip install .
python -m unittest discover -s tests -v
python -m skyrme_nm properties --force SLy4
python -m skyrme_nm demo --output outputs/my_first_run
```

如果NumPy、SciPy、Matplotlib和mpmath已经安装，可直接在项目根目录运行 `python -m skyrme_nm ...`，无需安装项目本身。测试采用Python标准库unittest，不需要pytest。

`demo`依次复算三套原始参数、独立验证、生成七点SLy4-based参数族、复算文献五个VL点，并生成机器可读输出和自动报告。输出目录必须是新目录；程序拒绝覆盖。`--help`可查看各子命令。

```bash
# 任意组分：rho单位fm^-3，delta=(rho_n-rho_p)/rho。
python -m skyrme_nm state --force SLy4 --rho 0.10 --delta 0.8

# 单独核验一套参数，并输出EOS表。
python -m skyrme_nm validate --force SIII --output outputs/check_SIII

# 首轮三点。
python -m skyrme_nm family --force SLy4 --delta-L -10 0 10 --output outputs/L_three

# 以目标L输入，与--delta-L互斥。
python -m skyrme_nm family --force SLy4 --target-L 30 40 50 --output outputs/L_targets

# 显式扩大饱和搜索区间；无极小或多极小不会自动选择边界。
python -m skyrme_nm properties --force SLy4 --rho-min 0.01 --rho-max 0.40
```

`--force`可用 `SIII`、`SkMstar`（也接受 `SkM*`）、`SLy4`，或完整参数JSON路径。JSON导入只解析物理参数与模型开关；搜索区间和族网格由上述命令行选项指定，不从附加配置字段隐式启动计算。依赖版本为可运行下限，实际使用版本见每次运行manifest.json。

## Python 接口

```python
from skyrme_nm.parameters import load_force
from skyrme_nm.uniform import energy_density, uniform_state
from skyrme_nm.saturation import nuclear_matter_properties, symmetric_eos
from skyrme_nm.symmetry import symmetry_energy
from skyrme_nm.family import generate_L_family, generate_VL_family

p = load_force("SLy4")
parts = energy_density(p, rho_n=0.08, rho_p=0.02)
state = uniform_state(p, rho=0.10, delta=0.6)
bulk = nuclear_matter_properties(p)
S = symmetry_energy(p, [0.01, 0.08, 0.16])
members = generate_L_family(p, delta_L_values=[-10, 0, 10])
literature_examples = generate_VL_family(p, [-2000, -1000, 0, 1000, 2000])
```

`SkyrmeParameters`是冻结对象；族生成只改变x0/x3，每一点都从同一个基准构造。目标值和复算值分别保留，不把Ltarget直接写入Lcalc。

## 约定和单位

| 对象 | 约定 |
|---|---|
| 密度项 | 势为 `(t3/6)(1+x3 Pσ)ρ^alpha δ(r)`；JSON显式声明`t3_over_6` |
| alpha | 密度指数，第一版支持alpha≥0；旧gaminv=1/alpha，SLy4/SkMstar为6 |
| t0 | MeV fm³ |
| t1,t2,W0 | MeV fm⁵ |
| t3,VL | MeV fm^(3+3alpha) |
| C=ℏ²/(2m) | MeV fm²；不同中子/质子裸质量输入被明确拒绝 |
| e、epsilon | 分别是MeV/粒子与MeV fm⁻³，能量不含静质量 |
| 压力 | MeV fm⁻³；分别由齐次幂与Σρqμq−epsilon求得 |
| Uq、μq | 前者是固定τ偏导，后者包含τ密度依赖的完整数目导数；均含应有重排 |
| 质量比 | m*/m=C/Cq；返回命名字段，不能把质量比当作动能系数 |
| Q0、K′ | Q0=27ρ0³e0‴；另报告Kprime_minus_Q0=−Q0 |
| 对称能S | δ=0处二阶系数，一般不等于PNM−SNM |

真空epsilon/P为0，e/delta为null并说明；无费米海物种的μ标记为单边杂质极限。负密度、越界delta、非有限参数、非法约定、非法模型开关等明确拒绝。Cq≤0保留系数原值并标记异常，质量比为null；不会取绝对值、截断或修改EDF来掩盖问题。

## 参数族

设ΔL相对原始基准的解析复算值：

`Δx0 = 4ΔL/(3 alpha t0 rho0)`

`Δx3 = -8ΔL/(alpha t3 rho0^(alpha+1))`

保持SNM完整EOS、rho0/E0/K0/Q0/J以及同密度同组成有效质量和显式梯度耦合。SLy4满足ΔKsym=3.5ΔL、ΔQsym=−8.75ΔL。SIII的对应关系为6ΔL和0。alpha/t0/t3为0时该路径明确拒绝。

差式 `Δe=delta² ΔS` 对这两套泛函之差精确成立；不代表单个泛函没有delta四阶等贡献。`symmetry.csv`保留PNM−SNM与抛物近似误差，不会强制清零。

## 独立验证及状态

验证分开保存：`formula_verified`、`literature_checked`、`family_constraints_passed`、`stability_screening`。一个标志不能替代全部物理验证。

| 层级 | 独立内容 |
|---|---|
| T0/T1 | 输入边界、真空/纯组分、解析自由气 |
| T2 | 独立专用SNM/PNM式、n↔p交换、W0无关、质量 |
| T3 | 两套解析压力、任意组分数目差分与固定delta密度差分，多次减半步长 |
| T4 | 饱和极小与P=0；小delta展开S及密度前三阶导数收敛 |
| T5 | 本地回归与外部Dutra数表分开；保存打印精度、版本与误差 |
| T6/T7 | 参数族不变量、L实际值、K/Q联动及多rho/delta精确差 |
| T8 | 未运行；需要生产EDF源码与同约定非均匀测试剖面 |

验证模块用独立的组成幂函数表达式和高精度数值差分作对照，生产模块采用双精度。参考表只由验证模块读取。JSON严格禁止NaN/Infinity。原始力自己的物理局限保留，不能归咎于族生成器，也不能删掉异常点。

筛查只覆盖所列的密度/组分采样；SNM低密度液气spinodal与软件故障分开。完整自旋、Landau通道与有限q稳定性没有实现。

## 输出

- 原始力及每个变体：`parameters.json`、`properties.json`、`validation.json`、`eos.csv`、`symmetry.csv`。
- 族成员另含`family_constraints.json`；全族汇总`family_summary.csv`。
- 文献构造：`VL_examples.csv`及各点完整文件。
- 自动报告：`report.md`、可离线打开的`report.html`、`family_overview.png/svg`。
- 追溯：`manifest.json`包括命令、环境、运行时间、源码/输入/输出SHA256；`run_summary.json`保留各阶段状态。

数表的密度范围为10⁻⁵—0.30 fm⁻³，低密度采用对数采样；delta至少含0/0.2/0.5/0.8/1。输出范围不是稳定性证明。公式约定见`docs/formula_map.md`，文献定位修正见`docs/literature_design.md`，生产对接映射见`docs/fortran_mapping.md`。

## 后续停止点

M0—M4通过后，按原交接文档另行确定运行范围，再做40Ca/48Ca/208Pb的同约定有限核检验及代表胞。当前程序不修改生产输入，不启动九原胞，不提交收费作业。SV-L缺少已核对的完整参数与约定，状态为`not_reproduced_missing_parameters`；本轮没有RPA、TDHF或有限核优化器。
