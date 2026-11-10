"""安装本项目后运行：python examples/inspect_Sly4.py。"""
from skyrme_nm.parameters import load_force
from skyrme_nm.saturation import nuclear_matter_properties
from skyrme_nm.family import generate_L_family

baseline = load_force("SLy4")
print(nuclear_matter_properties(baseline))
for member in generate_L_family(baseline, delta_L_values=[-10, 0, 10]):
    print(member["parameters"].force_id, member["L_target"], member["properties"]["L"],
          member["family_constraints_passed"])
