# 本轮接口约定

依据随附 handoff_v1，范围 M0—M4。独立 Python 工程，不修改生产 Fortran，不执行有限核、九原胞或云端作业。所有密度 fm^-3，能量 MeV，压力/能量密度 MeV fm^-3；标准 t3/6，等裸质量，零温无自旋极化。

## 核心接口

- `parameters.SkyrmeParameters`: frozen dataclass，物理字段 `force_id,t0,t1,t2,t3,x0,x1,x2,x3,alpha,W0,C,c4=1,density_term_convention='t3_over_6'`；可有来源字符串。`load_force(name_or_path)`, `force_from_dict(data)`, `force_to_dict(p)`。三套 JSON 保留交接文件原值。第一版明确拒绝不等中子/质子裸质量。
- `uniform.momentum_coefficients(p) -> (A_tau, B_tau)`。
- `uniform.energy_density(p,rho_n,rho_p) -> dict`：`kinetic,t0,t3,momentum_A,momentum_B,total,unit`。
- `uniform.uniform_state(p,rho,delta) -> dict`：`rho,delta,rho_n,rho_p,epsilon,e,mu_n,mu_p,pressure,pressure_from_mu,C_n,C_p,mstar_n_over_m,mstar_p_over_m,occupied_n,occupied_p`；可加字段/单位/异常说明。真空 e/delta=null，压力为0；无费米海物种显式标注；Cq<=0必须异常/标记，禁止截断。
- `uniform.effective_masses(p,rho) -> dict`：`mstar_isoscalar_over_m,mstar_isovector_over_m,kappa_TRK`，可加 C 系数。
- `saturation.symmetric_eos(p,rho) -> dict`：`e0,d1,d2,d3`；rho 可标量或 NumPy 数组，rho>0；独立专用幂表达式。
- `symmetry.symmetry_energy(p,rho) -> dict`：`S,d1,d2,d3`；rho 同上。
- `saturation.find_saturation(p,rho_min=0.08,rho_max=0.24,scan_points=1001) -> dict`：所有驻点 `stationary_points`、`rho0`、`selection_reason`；没有极小值或多个极小值时显式异常，异常保留候选，不默认挑选。
- `saturation.nuclear_matter_properties(p,**search) -> dict`：`rho0,E0,K0,Q0,J,L,Ksym,Qsym,mstar_isoscalar_over_m,mstar_isovector_over_m,kappa_TRK,saturation_search` 及单位/导数约定。
- `family.generate_L_family(base,delta_L_values=None,target_L_values=None,**search) -> list[dict]`：只允许一种输入；每成员 `parameters` (SkyrmeParameters)、`properties`、`delta_L`,`L_target`,`V_L`,`invariant_residuals`,`family_constraints_passed`，基准不可逐次累加；可增加字段。
- `family.gradient_coefficients(p) -> dict`：`g_a,g_b`。
- `validation.validate(p,**search) -> dict`：分层 `checks` 和 `formula_verified,literature_checked,stability_screening`；每检查带名称、actual/reference/absolute_error/tolerance/passed/source，差分验证有多步长记录。允许增加 `run_validation` 等入口但告知主控。

## 责任分工

- 核心实现者：parameters.py、uniform.py、data/forces/。
- 导数与参数族实现者：saturation.py、symmetry.py、family.py。
- 独立核验者：validation.py、data/references/、独立测试和科学复核备注。
- 主控：CLI/报告、打包、README、公式映射、整体测试和最终交付。

测试用标准库 unittest（当前环境无 pytest）；NumPy/SciPy/Matplotlib/mpmath 已可用。核心不得读参考表来计算返回值。失败与未覆盖范围保留，不把稳定性筛查标为完整稳定性证明。
