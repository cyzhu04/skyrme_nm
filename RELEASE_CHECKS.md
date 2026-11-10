# 独立发布检查（2026-11-10）

本记录仅对应本次独立副本，不替代完整物理稳定性验证。

- 环境：Windows / Python 3.13.5。
- numpy：2.1.3。
- scipy：1.15.3。
- matplotlib：3.10.0。
- mpmath：1.3.0。

命令：`python -B -m unittest discover -s tests -v`（由同等 unittest runner 在独立副本执行）。

运行 54 项；失败 0、错误 0、跳过 0；整体成功：True。

- 32份原始源码/数据/文档按 SHA256 核对一致；原README仅在新仓库映射到存档文档。
- 未安装或构建 wheel，安装命令属于现有构建配置的使用说明，并非本次安装验证记录。
- 未重跑完整 demo、六目标L批量族或原历史输出；未运行有限核、九原胞、ST/GF/TF或集群提交。
- 测试通过不代表完整自旋、有限q、有限核/原胞可靠性已验证。

<details>
<summary>单元测试日志</summary>

```text
test_convention_and_mass_conflicts_are_not_guessed (test_core.ParametersTests.test_convention_and_mass_conflicts_are_not_guessed) ... ok
test_exact_snapshot_and_roundtrip (test_core.ParametersTests.test_exact_snapshot_and_roundtrip) ... ok
test_invalid_parameters_and_unsupported_physics (test_core.ParametersTests.test_invalid_parameters_and_unsupported_physics) ... ok
test_json_duplicate_fields_are_rejected (test_core.ParametersTests.test_json_duplicate_fields_are_rejected) ... ok
test_chemical_potentials_from_number_differences (test_core.UniformTests.test_chemical_potentials_from_number_differences) ... ok
test_free_fermi_gas_by_momentum_integrals (test_core.UniformTests.test_free_fermi_gas_by_momentum_integrals) ... ok
test_impurity_limit_is_one_sided_and_labelled (test_core.UniformTests.test_impurity_limit_is_one_sided_and_labelled) ... ok
test_independent_symmetric_and_neutron_limits (test_core.UniformTests.test_independent_symmetric_and_neutron_limits) ... ok
test_isospin_exchange_and_spin_orbit_independence (test_core.UniformTests.test_isospin_exchange_and_spin_orbit_independence) ... ok
test_nonpositive_mass_is_recorded_without_clipping (test_core.UniformTests.test_nonpositive_mass_is_recorded_without_clipping) ... ok
test_two_independent_analytic_pressures (test_core.UniformTests.test_two_independent_analytic_pressures) ... ok
test_vacuum_and_invalid_inputs (test_core.UniformTests.test_vacuum_and_invalid_inputs) ... ok
test_array_shapes_and_scalar_evaluation (test_derivatives_family.DerivativeAndSaturationTests.test_array_shapes_and_scalar_evaluation) ... ok
test_bad_search_inputs (test_derivatives_family.DerivativeAndSaturationTests.test_bad_search_inputs) ... ok
test_boundary_minimum_is_not_silently_selected (test_derivatives_family.DerivativeAndSaturationTests.test_boundary_minimum_is_not_silently_selected) ... ok
test_independent_small_delta_expansion (test_derivatives_family.DerivativeAndSaturationTests.test_independent_small_delta_expansion) ... ok
test_multiple_minima_guard_with_independent_polynomial (test_derivatives_family.DerivativeAndSaturationTests.test_multiple_minima_guard_with_independent_polynomial) ... ok
test_no_saturation_is_explicit (test_derivatives_family.DerivativeAndSaturationTests.test_no_saturation_is_explicit) ... ok
test_reject_undefined_or_nonfinite_density (test_derivatives_family.DerivativeAndSaturationTests.test_reject_undefined_or_nonfinite_density) ... ok
test_root_isolation_resolves_nearby_extrema_on_coarse_scan (test_derivatives_family.DerivativeAndSaturationTests.test_root_isolation_resolves_nearby_extrema_on_coarse_scan) ... ok
test_saturation_is_interior_minimum_and_pressure_zero (test_derivatives_family.DerivativeAndSaturationTests.test_saturation_is_interior_minimum_and_pressure_zero) ... ok
test_scan_retains_maximum_and_minimum (test_derivatives_family.DerivativeAndSaturationTests.test_scan_retains_maximum_and_minimum) ... ok
test_snm_formula_against_full_composition_eos (test_derivatives_family.DerivativeAndSaturationTests.test_snm_formula_against_full_composition_eos) ... ok
test_tangent_stationary_point_is_reported_without_minimum (test_derivatives_family.DerivativeAndSaturationTests.test_tangent_stationary_point_is_reported_without_minimum) ... ok
test_all_finite_extreme_shifts_are_preserved_for_screening (test_derivatives_family.FixedJFamilyTests.test_all_finite_extreme_shifts_are_preserved_for_screening) ... ok
test_baseline_is_immutable_and_order_independent (test_derivatives_family.FixedJFamilyTests.test_baseline_is_immutable_and_order_independent) ... ok
test_direct_target_input_uses_full_precision (test_derivatives_family.FixedJFamilyTests.test_direct_target_input_uses_full_precision) ... ok
test_gradient_coefficients_are_unchanged (test_derivatives_family.FixedJFamilyTests.test_gradient_coefficients_are_unchanged) ... ok
test_inakura_nakada_VL_conversion_and_approximate_endpoints (test_derivatives_family.FixedJFamilyTests.test_inakura_nakada_VL_conversion_and_approximate_endpoints) ... ok
test_invalid_and_ambiguous_inputs (test_derivatives_family.FixedJFamilyTests.test_invalid_and_ambiguous_inputs) ... ok
test_no_false_parabolic_approximation (test_derivatives_family.FixedJFamilyTests.test_no_false_parabolic_approximation) ... ok
test_siii_curvature_and_skewness_links (test_derivatives_family.FixedJFamilyTests.test_siii_curvature_and_skewness_links) ... ok
test_sly4_full_grid_constraints (test_derivatives_family.FixedJFamilyTests.test_sly4_full_grid_constraints) ... ok
test_undefined_mass_ratios_are_incomplete_not_zero_error_passes (test_derivatives_family.FixedJFamilyTests.test_undefined_mass_ratios_are_incomplete_not_zero_error_passes) ... ok
test_zero_shift_exact_physical_recovery (test_derivatives_family.FixedJFamilyTests.test_zero_shift_exact_physical_recovery) ... ok
test_cli_machine_readable_properties_and_error (test_integration.FileAndCliTests.test_cli_machine_readable_properties_and_error) ... ok
test_existing_run_is_not_overwritten (test_integration.FileAndCliTests.test_existing_run_is_not_overwritten) ... ok
test_failed_saturation_retains_input_and_diagnostics (test_integration.FileAndCliTests.test_failed_saturation_retains_input_and_diagnostics) ... ok
test_force_names_cannot_escape_output_directory (test_integration.FileAndCliTests.test_force_names_cannot_escape_output_directory) ... ok
test_json_rejects_nonfinite_values (test_integration.FileAndCliTests.test_json_rejects_nonfinite_values) ... ok
test_written_parameters_and_eos_remain_recomputable (test_integration.FileAndCliTests.test_written_parameters_and_eos_remain_recomputable) ... ok
test_every_difference_check_keeps_a_three_step_window (test_validation.ValidationTests.test_every_difference_check_keeps_a_three_step_window) ... ok
test_first_second_third_stencils_have_correct_sign_and_normalization (test_validation.ValidationTests.test_first_second_third_stencils_have_correct_sign_and_normalization) ... ok
test_force_name_does_not_grant_original_literature_targets (test_validation.ValidationTests.test_force_name_does_not_grant_original_literature_targets) ... ok
test_inherited_symmetry_softening_is_an_information_record (test_validation.ValidationTests.test_inherited_symmetry_softening_is_an_information_record) ... ok
test_no_saturation_does_not_fall_back_to_canonical_density (test_validation.ValidationTests.test_no_saturation_does_not_fall_back_to_canonical_density) ... ok
test_one_small_error_does_not_forge_a_convergence_window (test_validation.ValidationTests.test_one_small_error_does_not_forge_a_convergence_window) ... ok
test_original_forces_pass_formula_and_declared_comparison_tolerances (test_validation.ValidationTests.test_original_forces_pass_formula_and_declared_comparison_tolerances) ... ok
test_partial_mass_ratio_domain_keeps_explicit_coverage (test_validation.ValidationTests.test_partial_mass_ratio_domain_keeps_explicit_coverage) ... ok
test_printed_precision_is_not_conflated_with_version_tolerance (test_validation.ValidationTests.test_printed_precision_is_not_conflated_with_version_tolerance) ... ok
test_reference_free_gas_is_independent_analytic_limit (test_validation.ValidationTests.test_reference_free_gas_is_independent_analytic_limit) ... ok
test_reports_are_finite_json (test_validation.ValidationTests.test_reports_are_finite_json) ... ok
test_subsaturation_spinodal_is_preserved_without_being_software_failure (test_validation.ValidationTests.test_subsaturation_spinodal_is_preserved_without_being_software_failure) ... ok
test_unphysical_mass_is_retained_as_a_screening_flag (test_validation.ValidationTests.test_unphysical_mass_is_retained_as_a_screening_flag) ... ok

----------------------------------------------------------------------
Ran 54 tests in 5.052s

OK
```

</details>
