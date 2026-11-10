"""只读取已写出的JSON/CSV生成报告；不手工填入计算值。"""
from __future__ import annotations

import csv
import html
import json
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def fmt(value, digits=8):
    if value is None:
        return "未定义/未覆盖"
    if isinstance(value, bool):
        return "通过" if value else "未通过/不适用"
    if isinstance(value, (int, float)):
        return f"{value:.{digits}g}"
    return str(value)


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |",
                       "| " + " | ".join(["---"]*len(headers)) + " |"] +
                      ["| " + " | ".join(fmt(v).replace("|", "/").replace("\n", " ") for v in row)+" |" for row in rows])


def figure(out, summary):
    if not summary.get("family"):
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 150, "savefig.dpi": 180, "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5), constrained_layout=True)
    members = summary["family"]
    colors = plt.colormaps["viridis"](np.linspace(.08, .92, len(members)))
    handles = []
    for i, bundle in enumerate(members):
        with (out/bundle["path"]/"eos.csv").open(encoding="utf-8") as handle:
            states = list(csv.DictReader(handle))
        pnm = [s for s in states if float(s["delta"]) == 1]
        rho = np.array([float(s["rho"]) for s in pnm])
        if bundle["delta_L"] == 0:
            snm = [s for s in states if float(s["delta"]) == 0]
            axes[0, 0].plot(rho, [float(s["e"]) for s in snm], color="#20252c", ls="--", lw=1.8)
        line, = axes[0, 0].plot(rho, [float(s["e"]) for s in pnm], color=colors[i], lw=1.6,
                                label=rf"$\Delta L={bundle['delta_L']:+g}$")
        handles.append(line)
        with (out/bundle["path"]/"symmetry.csv").open(encoding="utf-8") as handle:
            syms = list(csv.DictReader(handle))
        axes[0, 1].plot(rho, [float(s["S"]) for s in syms], color=colors[i], lw=1.6)
        axes[1, 0].plot(rho, [float(s["pressure"]) for s in pnm], color=colors[i], lw=1.6)
        axes[1, 1].plot(rho, [float(s["mu_n"]) for s in pnm], color=colors[i], lw=1.6)
    axes[0, 0].set(title="(a) SNM (dashed) and PNM (solid)", ylabel=r"$e$ [MeV]")
    axes[0, 1].set(title="(b) Symmetry energy", ylabel=r"$S(\rho)$ [MeV]")
    axes[1, 0].set(title="(c) PNM pressure", ylabel=r"$P_n$ [MeV fm$^{-3}$]")
    axes[1, 1].set(title="(d) PNM neutron chemical potential", ylabel=r"$\mu_n$ [MeV]")
    rho0 = summary["baselines"][-1]["properties"]["rho0"]
    for ax in axes.flat:
        ax.axvline(rho0, color="0.6", ls=":", lw=1)
        ax.set(xlabel=r"$\rho$ [fm$^{-3}$]", xlim=(0, .30))
        ax.grid(alpha=.18)
    fig.suptitle("SLy4-based constrained L family | fixed J and SNM EOS", fontsize=14)
    axes[0, 1].legend(handles=handles, loc="upper left", fontsize=8, ncol=2, frameon=False)
    fig.savefig(out/"family_overview.png")
    fig.savefig(out/"family_overview.svg")
    plt.close(fig)
    return (out/"family_overview.svg").read_text(encoding="utf-8")


def markdown_to_html(text):
    """本项目固定报告格式的轻量转换器，无网络资源或运行时JS。"""
    lines, result, i = text.splitlines(), [], 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                parts = [s.strip() for s in lines[i].strip("|").split("|")]
                if not all(set(s) <= set(":- ") for s in parts):
                    rows.append(parts)
                i += 1
            result.append("<div class='table-wrap'><table>")
            for j, row in enumerate(rows):
                tag = "th" if j == 0 else "td"
                result.append("<tr>"+"".join(f"<{tag}>{html.escape(x)}</{tag}>" for x in row)+"</tr>")
            result.append("</table></div>")
            continue
        if line.startswith("#"):
            level = len(line)-len(line.lstrip("#"))
            result.append(f"<h{level}>{html.escape(line[level:].strip())}</h{level}>")
        elif line.startswith("- "):
            result.append("<p class='bullet'>• "+html.escape(line[2:])+"</p>")
        elif line.startswith("!["):
            result.append("<!--FAMILY_FIGURE-->")
        elif line:
            result.append("<p>"+html.escape(line)+"</p>")
        i += 1
    return "\n".join(result)


def generate_report(directory):
    out = Path(directory)
    summary = read_json(out/"run_summary.json")
    rows = []
    for b in summary["baselines"]:
        p = read_json(out/b["path"]/"properties.json")
        rows.append([b["force_id"]]+[p[k] for k in ("rho0", "E0", "K0", "J", "L", "mstar_isoscalar_over_m")])
    text = ["# Skyrme核物质程序：开发与独立验证报告", "",
            f"生成时间：{summary['created_at']}（Asia/Shanghai）。版本0.1.0。", "",
            f"运行状态：{summary['status']}。当前范围为M0—M4。", "",
            "本报告从本次输出的JSON/CSV自动生成。核心独立实现标准Skyrme中心EDF；未调用现有TF求解器。",
            "", "## 1．三套原始参数复算", "",
            "来源字段：各原始力目录properties.json中的rho0/E0/K0/J/L/mstar_isoscalar_over_m。密度fm^-3，其余有量纲列为MeV。",
            "", table(["参数", "ρ0", "E0", "K0", "J", "L", "ms*/m"], rows), "",
            "原始物理参数来自交接快照，未为匹配文献舍入值修改。解析导数与旧差分值的差异在validation.json逐项列出。",
            "", "## 2．分层核验", ""]
    stats = []
    all_bundles = summary["baselines"]+summary.get("family", [])
    for b in all_bundles:
        v = read_json(out/b["path"]/"validation.json")
        checks = v.get("checks", [])
        stats.append([b["force_id"], v.get("formula_verified"), "已执行" if v.get("literature_checked") else "不适用/未执行",
                      v.get("literature_comparison_passed"), v.get("local_regression_passed"),
                      sum(c.get("passed") is True for c in checks),
                      sum(c.get("passed") is False for c in checks),
                      v.get("stability_screening", {}).get("status", "未覆盖")])
    text += [table(["参数", "公式核验", "外表核对执行", "外表版本容差", "本地回归", "通过项", "失败项", "有限范围筛查状态"], stats), "",
             "非零变体不套用原始力靶值，其外表核对为不适用；零偏移成员的完整物理参数与原始力相同，可继续核对原表。匹配依据是参数内容，不是名称。完整通过项、失败点、靶值、误差、门槛、来源和步长记录在各validation.json。", ""]
    for b in summary["baselines"]:
        v = read_json(out/b["path"]/"validation.json")
        # 不混合单位取一个虚假的全局最大误差，逐项报告。
        checks = [c for c in v.get("checks", []) if c.get("tier") in ("T3", "T4") or c.get("tier", "").startswith("T5")]
        text += ["### "+b["force_id"]+"：热力学、导数与外部核验", "",
                 table(["层级", "检查", "绝对误差", "门槛", "单位", "结论", "打印半格内"],
                       [[c.get("tier"), c.get("name"), c.get("absolute_error"), c.get("tolerance"), c.get("unit", ""), c.get("passed"), ("是" if c["details"]["within_printed_half_step"] else "否") if "within_printed_half_step" in c.get("details", {}) else "—"] for c in checks]), "",
                 "外表状态："+v.get("literature_status", "未核对")+"；全部达到打印精度："+("是" if v.get("literature_all_at_printed_precision") else "否")+"。版本定位容差内通过不等于逐打印位复现。", ""]
    text += ["## 3．SLy4-based参数族", "",
             "每个变体直接从同一原始SLy4生成，目标L与复算L分开保存。首轮为ΔL=−10,0,+10 MeV；扩展点−20,−5,+5,+20也全部保留。",
             "", table(["ΔL", "L目标", "L复算", "x0", "x3", "Ksym", "Qsym", "约束"],
                        [[r[k] for k in ("delta_L", "L_target", "L_calc", "x0", "x3", "Ksym", "Qsym", "family_constraints_passed")] for r in summary.get("family_summary", [])]), "",
             "来源：family_summary.csv；各点完整参数见parameters.json，逐密度不变量与精确差检验见family_constraints.json。",
             "",
             "保持SNM完整EOS、ρ0/E0/K0/Q0/J、同密度有效质量和显式梯度耦合。检验ΔKsym=3.5ΔL、ΔQsym=−8.75ΔL；任意组分的两泛函能量差满足Δe=δ²ΔS。各泛函本身的PNM−SNM−S仍非零。", ""]
    residue_fields = [("J", "MeV"), ("L_target", "MeV"), ("SNM_general_grid_max", "MeV"),
                      ("arbitrary_composition_path_grid_max", "MeV"), ("Ksym_link", "MeV"),
                      ("Qsym_link", "MeV"), ("mass_coefficients_grid_max", "MeV fm^2"),
                      ("mass_ratios_grid_max", "无量纲"), ("rho0", "fm^-3")]
    if summary.get("family_summary"):
        text += ["### 参数族约束的实际最大残差", "",
                 table(["检查字段", "七点最大绝对残差", "单位"],
                       [[name, max(row.get("residual_"+name, 0.) for row in summary["family_summary"]), unit]
                        for name, unit in residue_fields]), ""]
    if summary.get("family"):
        text += ["![参数族核物质曲线](family_overview.png)", "",
                 "图中虚线为共同SNM曲线；垂直点线为共同ρ0。曲线来自eos.csv和symmetry.csv的采样结果。低密度S的下降是该参数路径的性质，不能直接推断有限核半径或中子气密度的单调变化。", ""]
    response = summary.get("path_response")
    if response:
        text += ["### 固定密度下：S、纯中子压力与化学势的响应并不同步", "",
                 "正ΔL在全部亚饱和密度降低S；但压力和化学势还取决于密度导数。本程序由完整状态差复算，并核对独立路径导数式。",
                 f"SLy4路径的ΔP_PNM换号密度为{response['PNM_pressure_response_zero_fm3']:.9f} fm^-3，Δμ_PNM换号密度为{response['PNM_mu_response_zero_fm3']:.9f} fm^-3。它们不是相变点，只是两条参数曲线的响应零点。", "",
                 f"以下固定ΔL={response['delta_L_MeV']:g} MeV，来自path_response.json/csv：", "",
                 table(["ρ/fm^-3", "ΔS/MeV", "ΔP_PNM/MeV fm^-3", "Δμ_PNM/MeV"],
                       [[r[k] for k in ("rho", "delta_S", "delta_P_PNM", "delta_mu_PNM")] for r in response["rows"]]), "",
                 "这说明不能仅由S下降推断中子气压力、化学势或实际自洽气体密度都下降；有限原胞还需重新求解密度与粒子分配。", ""]
    text += ["## 4．文献VL示例构造", "",
             table(["VL / MeV fm^(3+3α)", "ΔL / MeV", "L复算 / MeV", "J / MeV", "约束"],
                   [[r[k] for k in ("V_L", "delta_L", "L_calc", "J", "family_constraints_passed")] for r in summary.get("VL_examples", [])]), "",
             "Inakura–Nakada 2015 §II式(2)/图1给出的L端点是约17/75 MeV；本轮仅核对构造、EOS及该近似锚点。未数字化原图、未复现208Pb/RPA。", "",
             "## 5．适用范围与异常记录", ""]
    for b in all_bundles:
        s = read_json(out/b["path"]/"validation.json").get("stability_screening", {})
        text += ["### "+b["force_id"], "",
                 "筛查结果（原始字段stability_screening）："+json.dumps(s, ensure_ascii=False, allow_nan=False), ""]
    text += ["只对采样的密度与组分检查Cq、S、PNM与平滑性；未完成自旋通道、Landau或有限q线性响应。低密度SNM液气spinodal单列，不能视为软件故障或据此删除参数。",
             "", "## 6．文献定位修正与后续接口", "",
             "实际读取Inakura–Nakada arXiv:1509.02982v1的表I为相关系数表；Dutra arXiv:1202.3902v2的原始力NMP表是表II。已按实际版本纠正交接中的表号。Reinhard arXiv:1603.01319v1表II核对了SV-bas和SV-L25/32/40/47；仅列NMP不能唯一构造完整有限核EDF。出版版PDF此次未直接获得，未宣称完成出版版逐页核对。",
             "SV-L状态为not_reproduced_missing_parameters。T8生产EDF桥接未运行；未修改生产Fortran/TF、未运行有限核或九原胞、未提交云端任务。下阶段需完整生产源码/约定与同约定基准，按交接文档另行授权后开始40Ca/48Ca/208Pb检查。",
             "", "## 7．运行与追溯", "",
             "命令：python -m skyrme_nm demo --output outputs/一个新的目录", "",
             "单点性质：python -m skyrme_nm properties --force SLy4", "",
             "测试：python -m unittest discover -s tests -v", "",
             f"本次计算阶段耗时（不含报告图形生成）：{summary.get('elapsed_seconds_before_report', 0):.6f}秒。完整运行耗时、Python/依赖版本、源码与输入SHA256及命令见manifest.json。未对Windows实机作运行声明。",
             "", "## 8．参考文献", "",
             "1. Inakura & Nakada, PRC92,064302 (2015). DOI: https://doi.org/10.1103/PhysRevC.92.064302 ; 实读 https://arxiv.org/pdf/1509.02982v1 ，§II式(2)、图1。",
             "2. Reinhard等, PRC93,044618 (2016). DOI: https://doi.org/10.1103/PhysRevC.93.044618 ; 实读 https://arxiv.org/pdf/1603.01319v1 ，§II、附录A表II。",
             "3. Chen等, PRC82,024321 (2010). DOI: https://doi.org/10.1103/PhysRevC.82.024321 ; 实读 https://arxiv.org/pdf/1004.4672v2 ，§II式(2)—(7)。",
             "4. Dutra等, PRC85,035201 (2012). DOI: https://doi.org/10.1103/PhysRevC.85.035201 ; 实读 https://arxiv.org/pdf/1202.3902v2 ，表II。", ""]
    md = "\n".join(text)
    (out/"report.md").write_text(md, encoding="utf-8")
    svg = figure(out, summary)
    body = markdown_to_html(md)
    if svg:
        svg = svg[svg.index("<svg"):]
        body = body.replace("<!--FAMILY_FIGURE-->", "<figure>"+svg+"</figure>")
    document = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Skyrme核物质开发验证</title>
<style>body{font:16px/1.7 system-ui,'Microsoft YaHei',sans-serif;color:#202a37;background:#f4f6f9;margin:0}main{max-width:1100px;margin:32px auto;padding:34px 42px;background:white;box-shadow:0 2px 16px #14283b12}h1{font-size:30px;border-bottom:3px solid #23766f;padding-bottom:16px}h2{margin-top:38px;color:#135c59}h3{font-size:18px}p{overflow-wrap:anywhere}.table-wrap{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:13px;margin:16px 0}td,th{padding:9px 11px;border-bottom:1px solid #dce3e9;text-align:right;vertical-align:top}td:first-child,th:first-child{text-align:left}th{background:#eaf3f2}tr:nth-child(even){background:#f8fafc}figure{margin:20px 0}svg{width:100%;height:auto}footer{color:#667;font-size:12px}@media(max-width:600px){main{margin:0;padding:22px 16px}h1{font-size:24px}}@media print{main{margin:0;box-shadow:none;padding:0}body{background:white}h2,h3{break-after:avoid}table,figure{break-inside:avoid}}</style></head><body><main>"""+body+"<footer>数值来自本包机器可读输出；范围与未覆盖项以验证记录为准。</footer></main></body></html>"
    (out/"report.html").write_text(document, encoding="utf-8")
