# skyrme_nm · 固定 J 的 Skyrme L 参数调节工具

**在保留对称核物质完整 EOS 和饱和点对称能 J 的条件下，通过调整 x₀、x₃，生成指定 L 的 Skyrme 参数族。**

这是一个可独立使用的 Python 核物质程序，也提供任意中子/质子组分的均匀物质计算、饱和性质、对称能导数与分层验证。不需要下载原九原胞工程，不依赖 Fortran 或 Slurm。

> **研究边界：** 生成的是某套原始力的 *baseline-based variant*，不是文献原始参数，也不是全面重拟合的新相互作用。“约束通过”不等于完整稳定性或有限核可靠性已经验证。

## 1. 它解决什么问题？

研究对称能斜率 L 的影响时，直接任意改一个 Skyrme 参数往往会同时改变对称核物质性质。本程序实现一条解析受约束路径：

- 输入基准力：内置 **SLy4、SkMstar、SIII**，或符合约定的完整参数 JSON。
- 输入目标 `L`（MeV），或相对基准的 `ΔL`。
- 只改变 `x0`、`x3`；其余物理参数固定。
- 逐点重新计算 `L_calc`，并与 `L_target` 比较；不是把目标数直接当作计算结果。
- 输出新参数、EOS、对称能表、约束残差、验证状态和追溯清单。

## 2. 调节 L 的原理

采用标准密度项约定 `t3_over_6`，令 `ρ=ρn+ρp`、`δ=(ρn−ρp)/ρ`。在 δ=0 附近，能量每粒子的展开为：

$$e(\rho,\delta)=e_0(\rho)+S(\rho)\delta^2+O(\delta^4).$$

基准饱和密度为 $\rho_0$，定义：

$$J=S(\rho_0),\qquad L=3\rho_0 S'(\rho_0),\qquad \Delta L=L_{\mathrm{target}}-L_{\mathrm{base}}.$$

由基准力分别构造每个成员，不累计前一个成员的修改：

$$\Delta x_0=\frac{4\Delta L}{3\alpha t_0\rho_0},\qquad
\Delta x_3=-\frac{8\Delta L}{\alpha t_3\rho_0^{\alpha+1}}.$$

令 $u=\rho/\rho_0$，沿这条路径有：

$$\Delta S(\rho)=\frac{\Delta L}{3\alpha}\left(u^{\alpha+1}-u\right).$$

因此饱和点 `ΔS(ρ₀)=0`，保持 J，而 L 按指定幅度改变。`alpha`、`t0`、`t3` 为零时此构造不适用，程序明确拒绝。

| 保持的量 | 随路径联动的量 / 未作的保证 |
|---|---|
| 对称核物质完整 EOS、ρ₀、E₀、K₀、Q₀ | 对称能曲线、PNM EOS、非对称物质压力/化学势会改变 |
| 饱和点 J | Ksym、Qsym 一般会改变，不能称“只有 L 改变” |
| 同密度同组分的有效质量系数与有定义的质量比 | 不保证所有密度上有效质量物理有效或所有通道稳定 |
| 显式梯度耦合系数 | 不保证有限核表面性质或自洽密度不变 |

高阶对称能导数的解析联动为：

$$\Delta K_{\mathrm{sym}}=3(\alpha+1)\Delta L,\qquad
\Delta Q_{\mathrm{sym}}=9(\alpha+1)(\alpha-1)\Delta L.$$

例如 SLy4 的 `α=1/6`，所以 `ΔKsym=3.5ΔL`、`ΔQsym=−8.75ΔL`。对**两套泛函之差**，`Δe=δ²ΔS` 精确成立；这不意味着单个泛函没有 δ 的高阶项，也不意味着 `S=PNM−SNM`。

实现见 [family.py](<skyrme_nm/family.py>)，详细约定见 [公式映射](<docs/formula_map.md>)。

## 3. 安装与快速开始

Python **3.10+**；依赖 NumPy≥1.24、SciPy≥1.10、Matplotlib≥3.7、mpmath≥1.3。构建依赖 setuptools≥68。测试使用标准库 `unittest`，不需要 pytest。

```bash
git clone https://github.com/cyzhu04/skyrme_nm.git
cd skyrme_nm
python -m pip install .
python -B -m skyrme_nm --help
python -B -m skyrme_nm properties --force SLy4
```

私有仓库需要你有访问权限。建议在独立虚拟环境安装；如依赖已安装，也可直接在项目根目录运行而不安装项目。原始实现曾记录 Linux/Python 3.12 测试；此次独立发布的实际检查结果另见 [发布检查](<RELEASE_CHECKS.md>)，两者不要混同。

### 按目标 L 生成参数族

```bash
python -B -m skyrme_nm family --force SLy4 --target-L 5 10 20 40 60 80 --output outputs/SLy4_L_targets
```

这是命令用法示例，不代表这些目标点已获全面物理稳定性认可。低 L 等变体可能出现 EOS 告警，应读取每个成员的 `validation.json`。

### 按 ΔL 生成参数族

```bash
python -B -m skyrme_nm family --force SLy4 --delta-L -10 0 10 --output outputs/SLy4_dL_three
```

`--target-L` 与 `--delta-L` 互斥。不填两者时，CLI 默认 `ΔL=[−10,0,10]`。每个输出目录必须是**尚不存在的新目录**；程序拒绝覆盖，不要重复使用示例输出路径。

### 其他常用命令

```bash
# 指定密度和组分：rho 单位 fm^-3。
python -B -m skyrme_nm state --force SLy4 --rho 0.10 --delta 0.8

# 单独验证一套力并写出 EOS 表。
python -B -m skyrme_nm validate --force SIII --output outputs/check_SIII

# 自定义力：用完整参数 JSON，不是任意 Slurm/Fortran 输入。
python -B -m skyrme_nm properties --force data/forces/SLy4.json

# 可显式设置饱和点搜索范围；无极小或多极小不会静默选择边界。
python -B -m skyrme_nm properties --force SLy4 --rho-min 0.01 --rho-max 0.40

# 完整示范与自动报告：计算量比单个 properties 命令大。
python -B -m skyrme_nm demo --output outputs/my_first_demo

# 独立测试。
python -B -m unittest discover -s tests -v
```

`properties/state` 将结果打印为 JSON；`validate/family/demo` 会创建输出。`demo` 提供报告与图；普通 `family` 不自动生成同一套 demo 图文报告。验证命令可能因数值/参考对照未通过而退出非零，不应只看文件存在与否。

## 4. Python API

```python
from skyrme_nm.parameters import load_force
from skyrme_nm.saturation import nuclear_matter_properties
from skyrme_nm.family import generate_L_family

base = load_force("SLy4")
print(nuclear_matter_properties(base))

members = generate_L_family(base, target_L_values=[20, 40, 60, 80])
for item in members:
    p = item["parameters"]
    print(item["L_target"], item["L_calc"], p.x0, p.x3,
          item["family_constraints_passed"], item["stability_status"])
```

`SkyrmeParameters` 是冻结对象；API 返回新成员，不改原基准。API 的代数约束检查不等于 CLI 的完整验证步骤；直接调用者若需数值/文献检查，应另调用 [validation.py](<skyrme_nm/validation.py>) 的验证接口。

## 5. 如何阅读输出

`family --output outputs/<新名字>` 的主要结构：

```text
outputs/<新名字>/
├── baseline/                      # 基准参数、性质、验证与数表
├── family/<成员ID>/
│   ├── parameters.json            # 真正生成的新参数
│   ├── properties.json            # 重新计算的核物质性质
│   ├── family_constraints.json    # 目标值、复算值、不变量残差
│   ├── validation.json            # 数值、参考对照与有限范围筛查
│   ├── eos.csv
│   └── symmetry.csv
├── family_summary.csv             # L_target/L_calc、x0/x3、Ksym/Qsym等
├── run_summary.json
└── manifest.json                  # 命令、环境、时间与SHA256
```

- `formula_verified`：实现/数值核查状态；不是完整稳定性认证。
- `literature_checked`：参考对照是否开展；需同时读具体检查及通过状态。
- `family_constraints_passed`：所声明不变量与目标 L 的检查状态。
- `stability_screening`：只覆盖实现的采样；液气 spinodal、软件故障与完整稳定性问题要区分。
- 若计算失败，程序可保留 `failure.json` 和诊断；不能把残留输出当作成功结果。

## 6. 程序结构与开发文档

```text
skyrme_nm/         Python 包：parameters / uniform / saturation / symmetry /
                   family / validation / reporting / cli
data/forces/       SIII、SkMstar、SLy4 原始参数
data/references/   外部参考定位和独立回归数据
tests/             输入、EOS、导数、参数族、验证与CLI测试
examples/          Python 使用示例
docs/              原理、约定、核查和对接说明
```

- [实现约定](<docs/implementation_contract.md>)：接口、单位与适用范围。
- [公式映射](<docs/formula_map.md>)：EDF、核物质量及公式对应。
- [文献与构造说明](<docs/literature_design.md>)：参数族的文献定位及修正记录。
- [Fortran 对接映射](<docs/fortran_mapping.md>)：未来生产对接，不代表已经完成生产核验。
- [原始工程说明（保留原文）](<docs/ORIGINAL_README_20261110.md>)。
- [独立审查](<docs/independent_review.md>)、[审查处理记录](<docs/review_resolutions.md>)。
- [来源清单](<SOURCE_MANIFEST.json>)：原文件到新仓库文件的路径、大小和 SHA256。

## 7. 适用范围、来源与许可证

物理范围为零温、均匀、无自旋极化、等中子/质子裸质量的标准 Skyrme 中心 EDF；能量不含核子静质量。没有配对、库仑、电子或有限 A 质心因子。本项目**不含有限核、ST/GF/TF 求解器，不启动九原胞或收费集群作业**。

完整自旋/Landau 通道、有限 q 响应、自洽有限核/原胞可靠性尚未验证；不能将新参数族称作 SV 约束重拟合族。可疑参数和失败点不应为了得到漂亮曲线而删除。

本仓库独立摘录自 [ZrSnWS](<https://github.com/cyzhu04/ZrSnWS>) 工程中的 `skyrme_nm` 模块；原源码、数据、测试和原技术文档按字节保留，原 README 存为上面的存档文档。新首页与发布检查为本次整理新增。未搬入原 `outputs/` 历史结果、缓存或父工程大体积数据。仓库创建为私有，尚未指定开源许可证，也未擅自附加授权条款。
