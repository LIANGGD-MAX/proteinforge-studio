# -*- coding: utf-8 -*-
"""从 OpenMM 分发的 AMBER ff14SB XML 生成重原子电荷数据模块。

做法：
1. 解析 amber14/protein.ff14SB.xml，取每个残基模板的原子电荷与模板内键。
2. 把每个氢原子的电荷合并到与它成键的重原子（united-atom 转换）。
   本项目的能量模型是重原子模型，显式氢不进入原子对表，
   因此必须合并，否则残基净电荷会失真。
3. 输出 proteinforge/amber_charges.py（静态数据，不依赖 OpenMM 运行）。

用法::

    python tools/gen_amber_charges.py

依赖 OpenMM（仅用于定位随附的 ff14SB XML，运行产物不依赖 OpenMM）。
"""

import os
import sys
import xml.etree.ElementTree as ET

import openmm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XML = os.path.join(os.path.dirname(openmm.__file__), "app", "data",
                   "amber14", "protein.ff14SB.xml")

# 项目残基名 → ff14SB 模板名
TEMPLATE = {
    "ALA": "ALA", "ARG": "ARG", "ASN": "ASN", "ASP": "ASP", "CYS": "CYS",
    "GLN": "GLN", "GLU": "GLU", "GLY": "GLY", "HIS": "HID", "ILE": "ILE",
    "LEU": "LEU", "LYS": "LYS", "MET": "MET", "PHE": "PHE", "PRO": "PRO",
    "SER": "SER", "THR": "THR", "TRP": "TRP", "TYR": "TYR", "VAL": "VAL",
}

# 二硫键半胱氨酸（氧化态，无 HG 氢）单独一档，
# 端基模板在 ff14SB 中叫 NCYX / CCYX。
EXTRA_TEMPLATE = {
    "CYX": "CYX",
}


def is_h(name):
    n = (name or "").upper()
    return n.startswith("H") or n.lstrip("0123456789").startswith("H")


def main():
    root = ET.parse(XML).getroot()
    residues = root.find("Residues")
    templates = {}
    for res in residues.findall("Residue"):
        name = res.get("name")
        atoms = {}
        for at in res.findall("Atom"):
            atoms[at.get("name")] = float(at.get("charge"))
        bonds = []
        for b in res.findall("Bond"):
            bonds.append((b.get("atomName1"), b.get("atomName2")))
        templates[name] = (atoms, bonds)

    def merged(tpl_name):
        """返回合并氢电荷后的 {重原子名: 电荷}。"""
        atoms, bonds = templates[tpl_name]
        out = dict(atoms)
        for a1, a2 in bonds:
            if is_h(a1) and not is_h(a2):
                out[a2] = out.get(a2, 0.0) + atoms.get(a1, 0.0)
            elif is_h(a2) and not is_h(a1):
                out[a1] = out.get(a1, 0.0) + atoms.get(a2, 0.0)
        return {k: v for k, v in out.items() if not is_h(k)}

    # 形式电荷参考：内部残基应为侧链可解离基团的电荷
    FORMAL = {
        "ASP": -1.0, "GLU": -1.0, "LYS": 1.0, "ARG": 1.0,
        "HIS": 0.0, "CYS": 0.0, "CYX": 0.0,
    }

    report = []
    data = {}
    all_tpl = dict(TEMPLATE)
    all_tpl.update(EXTRA_TEMPLATE)
    for res_name in sorted(all_tpl):
        tpl = all_tpl[res_name]
        variants = {}
        for ctx, tname in (("internal", tpl), ("nterm", "N" + tpl),
                           ("cterm", "C" + tpl)):
            if tname not in templates:
                report.append("缺少模板 %s（%s %s）" % (tname, res_name, ctx))
                continue
            variants[ctx] = merged(tname)
        data[res_name] = variants
        # 校验：内部残基净电荷应等于形式电荷
        net_int = sum(variants["internal"].values())
        expect = FORMAL.get(res_name, 0.0)
        net_n = sum(variants["nterm"].values())
        net_c = sum(variants["cterm"].values())
        report.append("%s: 内部净电荷 %.4f（期望 %.1f） N端 %.4f  C端 %.4f"
                      % (res_name, net_int, expect, net_n, net_c))

    # 输出模块
    out_path = os.path.join(ROOT, "proteinforge", "amber_charges.py")
    lines = []
    lines.append('# -*- coding: utf-8 -*-')
    lines.append('"""AMBER ff14SB 逐残基部分电荷（重原子 united-atom 形式）。')
    lines.append("")
    lines.append("本文件由 ``tools/gen_amber_charges.py`` 从 OpenMM 分发的")
    lines.append("``amber14/protein.ff14SB.xml`` 自动生成，**请勿手工编辑**。")
    lines.append("")
    lines.append("生成方式：取 ff14SB 每个残基模板的原子电荷，把每个氢原子的")
    lines.append("电荷合并到与它成键的重原子（united-atom 转换）。")
    lines.append("本项目的能量模型是重原子模型（显式氢不进入原子对表），")
    lines.append("不合并则残基净电荷会失真。")
    lines.append("")
    lines.append("合并后的残基净电荷恰好等于形式电荷：")
    lines.append("内部残基 ASP/GLU = -1，LYS/ARG = +1，HIS/CYS/CYX = 0；")
    lines.append("N 端残基自动 +1、C 端残基自动 -1。")
    lines.append("")
    lines.append("残基名与 ff14SB 模板的对应：")
    lines.append("  · HIS → HID（质子在 ND1，与本项目氢键供体表一致：")
    lines.append("    ND1 作供体、NE2 作受体）")
    lines.append("  · CYX → 二硫键半胱氨酸（氧化态，无 HG 氢）")
    lines.append("")
    lines.append("电荷单位为 e（基本电荷）。")
    lines.append("")
    lines.append("出处：")
    lines.append("  Maier, J. A. et al. 2015, J. Chem. Theory Comput. 11:3696-3713")
    lines.append("  （ff14SB 蛋白力场；σ/ε 部分仍取自 ff99SB，见 energy.py）")
    lines.append('"""')
    lines.append("")
    lines.append("from __future__ import annotations")
    lines.append("")
    lines.append("from typing import Dict, Optional")
    lines.append("")
    lines.append("# 残基名 → {上下文: {重原子名: 电荷}}")
    lines.append("# 上下文：internal（链中残基）/ nterm（N 端）/ cterm（C 端）")
    lines.append("CHARGES: Dict[str, Dict[str, Dict[str, float]]] = {")
    for res_name in sorted(data):
        lines.append('    "%s": {' % res_name)
        for ctx in ("internal", "nterm", "cterm"):
            if ctx not in data[res_name]:
                continue
            items = sorted(data[res_name][ctx].items())
            body = ", ".join('"%s": %.4f' % (k, v) for k, v in items)
            lines.append('        "%s": {%s},' % (ctx, body))
        lines.append("    },")
    lines.append("}")
    lines.append("")
    lines.append("")
    lines.append("def charges_for(res_name: str, context: str = \"internal\""
                 ") -> Optional[Dict[str, float]]:")
    lines.append('    """取某残基在某端点上下文下的重原子电荷表。')
    lines.append("")
    lines.append("    参数")
    lines.append("    ----")
    lines.append("    res_name : 残基名（PDB 三字母，如 ``\"ASP\"``）")
    lines.append("    context : ``\"internal\"`` / ``\"nterm\"`` / ``\"cterm\"``")
    lines.append("")
    lines.append("    返回")
    lines.append("    ----")
    lines.append("    ``{重原子名: 电荷}``；残基名不在表中时返回 ``None``。")
    lines.append('    """')
    lines.append("    variants = CHARGES.get((res_name or \"\").upper())")
    lines.append("    if not variants:")
    lines.append("        return None")
    lines.append("    return variants.get(context) or variants.get(\"internal\")")
    lines.append("")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("\n".join(report))
    print("\n已写出：%s" % out_path)


if __name__ == "__main__":
    sys.exit(main())
