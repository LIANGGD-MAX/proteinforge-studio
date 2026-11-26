# -*- coding: utf-8 -*-
"""力场参数出处校验：确认 ``energy._ELEMENT_PARAMS`` 与 AMBER ff99SB 一致。

做法：直接读取 OpenMM 分发的 ``amber99sb.xml``（源自 AmberTools 的
``parm99.dat``），按原子类型取出 σ/ε，与项目参数表逐项比对。

若 OpenMM 不可用（未安装），测试跳过而不是失败——参数表本身是硬编码的，
不依赖 OpenMM 才能运行。

参考文献：
  Cornell, W. D. et al. 1995, J. Am. Chem. Soc. 117:5179-5189.
  Maier, J. A. et al. 1995, J. Chem. Theory Comput. 11:3696-3721.
"""

import os
import sys
import unittest
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from proteinforge import energy as EN

NM_TO_ANG = 10.0
KJ_TO_KCAL = 1.0 / 4.184

# 项目元素 → AMBER ff99SB 中对应的原子类型名（按元素取该类型族的代表值）
# C 取羰基碳 C（σ 3.3997 / ε 0.086），与项目参数表一致。
AMBER_ATOM_NAME = {"C": "C", "N": "N", "O": "O", "S": "SG"}
TOL_SIGMA = 5e-3
TOL_EPS = 5e-4


def _amber_params():
    """返回 {元素: (sigma, epsilon_kcal)}，取自 OpenMM 的 amber99sb.xml。"""
    import openmm
    path = os.path.join(os.path.dirname(openmm.__file__), "app", "data", "amber99sb.xml")
    root = ET.parse(path).getroot()

    types = {}
    for t in root.find("AtomTypes").findall("Type"):
        types[t.get("name")] = {"element": t.get("element")}
    for p in root.find("NonbondedForce").findall("Atom"):
        t = types.get(p.get("type"))
        if t is None:
            continue
        if p.get("sigma"):
            t["sigma"] = float(p.get("sigma")) * NM_TO_ANG
        if p.get("epsilon"):
            t["epsilon"] = float(p.get("epsilon")) * KJ_TO_KCAL

    # 原子名 → 该原子在各残基中出现过的 (sigma, epsilon) 集合
    by_name = {}
    for res in root.find("Residues").findall("Residue"):
        for at in res.findall("Atom"):
            an, tn = at.get("name"), at.get("type")
            if not an or tn not in types:
                continue
            t = types[tn]
            if t.get("sigma") is None or t.get("epsilon") is None:
                continue
            by_name.setdefault(an, set()).add(
                (round(t["sigma"], 4), round(t["epsilon"], 5)))
    return by_name


class TestForceFieldProvenance(unittest.TestCase):
    """σ / ε 必须与 AMBER ff99SB 对得上。"""

    @classmethod
    def setUpClass(cls):
        try:
            cls.amber = _amber_params()
        except Exception as exc:            # OpenMM 未安装
            raise unittest.SkipTest("OpenMM 不可用，无法核对 AMBER 参数：%s" % exc)

    def test_sigma_matches_amber(self):
        for el, amber_name in AMBER_ATOM_NAME.items():
            recs = self.amber.get(amber_name)
            self.assertTrue(recs, "AMBER 参数文件中找不到原子 %s" % amber_name)
            sigma_proj = EN._ELEMENT_PARAMS[el][0]
            for sig_amber, _eps in recs:
                self.assertAlmostEqual(
                    sigma_proj, sig_amber, delta=TOL_SIGMA,
                    msg="元素 %s 的 σ 应为 AMBER ff99SB 的 %.4f Å，实测 %.4f"
                        % (el, sig_amber, sigma_proj))

    def test_epsilon_matches_amber(self):
        for el, amber_name in AMBER_ATOM_NAME.items():
            recs = self.amber.get(amber_name)
            self.assertTrue(recs, "AMBER 参数文件中找不到原子 %s" % amber_name)
            eps_proj = EN._ELEMENT_PARAMS[el][1]
            for _sig, eps_amber in recs:
                self.assertAlmostEqual(
                    eps_proj, eps_amber, delta=TOL_EPS,
                    msg="元素 %s 的 ε 应为 AMBER ff99SB 的 %.5f kcal/mol，实测 %.5f"
                        % (el, eps_amber, eps_proj))

    def test_sulfur_uses_amber_thiol_and_thioether(self):
        """硫的 σ/ε 取自 AMBER 原子类型 S/SH（3.5636 / 0.25）。"""
        recs = self.amber.get("SG")
        self.assertTrue(recs)
        sig_proj = EN._ELEMENT_PARAMS["S"][0]
        eps_proj = EN._ELEMENT_PARAMS["S"][1]
        for sig, eps in recs:
            self.assertAlmostEqual(sig_proj, sig, delta=TOL_SIGMA)
            self.assertAlmostEqual(eps_proj, eps, delta=TOL_EPS)

    def test_unit_conversion_constant(self):
        """Rosetta REU 换算因子：1 REU ≈ 0.443 kcal/mol。"""
        self.assertAlmostEqual(EN.REU_PER_KCAL, 2.26, places=2)
        # 1 kcal/mol 应等于 2.26 REU，倒过来也成立
        self.assertAlmostEqual(1.0 / EN.REU_PER_KCAL, 0.442, places=3)

    def test_charges_come_from_amber_ff14sb(self):
        """原子电荷必须来自 AMBER ff14SB 逐残基表（不是 GROMOS 风格近似）。

        这条测试锁住「逐残基参数化改造」的结果：
        - 电荷表覆盖全部 20 种标准氨基酸 + 二硫键半胱氨酸 CYX；
        - 内部残基净电荷等于形式电荷（ASP/GLU −1、LYS/ARG +1、其余 0）；
        - N 端残基净电荷 +1、C 端残基净电荷 −1；
        - 粗粒化回退常量保留但不再参与标准残基的电荷分配。
        """
        from proteinforge import amber_charges as AC

        # 1) 覆盖范围（键是 PDB 三字母残基名）
        for name in ("ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY",
                     "HIS", "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER",
                     "THR", "TRP", "TYR", "VAL"):
            self.assertIn(name, AC.CHARGES, "缺少残基 %s 的 ff14SB 电荷" % name)
        self.assertIn("CYX", AC.CHARGES)

        # 2) 净电荷 = 形式电荷
        formal = {"ASP": -1.0, "GLU": -1.0, "LYS": 1.0, "ARG": 1.0}
        for name, variants in AC.CHARGES.items():
            for ctx, expect in (("internal", formal.get(name, 0.0)),
                                ("nterm", formal.get(name, 0.0) + 1.0),
                                ("cterm", formal.get(name, 0.0) - 1.0)):
                net = sum(variants[ctx].values())
                self.assertAlmostEqual(
                    net, expect, places=3,
                    msg="%s %s 净电荷应为 %.1f，实测 %.4f" % (name, ctx, expect, net))

        # 3) 标准残基不再走粗粒化回退：抽查 ALA 骨架
        ala = AC.CHARGES["ALA"]["internal"]
        self.assertNotAlmostEqual(ala["N"], EN._BACKBONE_CHG["N"], places=2)
        self.assertAlmostEqual(ala["N"], -0.1438, places=3)
        self.assertAlmostEqual(ala["O"], -0.5679, places=3)

    def test_charge_lookup_uses_terminal_context(self):
        """端点上下文必须生效：N 端残基取 +1、C 端残基取 −1 的模板。"""
        st = {"residues": [
            {"index": 1, "resname": "ALA", "code": "A",
             "atoms": {"N": [0.0, 0.0, 0.0], "CA": [1.458, 0.0, 0.0],
                       "C": [2.009, 1.420, 0.0], "O": [1.251, 2.390, 0.0]}},
            {"index": 2, "resname": "ALA", "code": "A",
             "atoms": {"N": [3.0, 0.0, 0.0], "CA": [4.458, 0.0, 0.0],
                       "C": [5.009, 1.420, 0.0], "O": [4.251, 2.390, 0.0]}},
        ]}
        atoms = EN._collect_atoms(st)
        net_first = sum(a.charge for a in atoms if a.res_idx == 1)
        net_second = sum(a.charge for a in atoms if a.res_idx == 2)
        self.assertAlmostEqual(net_first, 1.0, places=3)
        self.assertAlmostEqual(net_second, -1.0, places=3)

    def test_nonstandard_residue_falls_back(self):
        """ff14SB 未收录的残基回退到粗粒化电荷，不应报错。"""
        st = {"residues": [
            {"index": 1, "resname": "SEC", "code": "U",
             "atoms": {"N": [0.0, 0.0, 0.0], "CA": [1.458, 0.0, 0.0],
                       "C": [2.009, 1.420, 0.0], "O": [1.251, 2.390, 0.0],
                       "CB": [1.99, -0.75, 1.22]}},
        ]}
        atoms = EN._collect_atoms(st)
        self.assertTrue(atoms)
        self.assertAlmostEqual(atoms[0].charge, EN._BACKBONE_CHG["N"], places=6)


class TestEnergyUnitIsKcalPerMol(unittest.TestCase):
    """对外单位标注必须是 kcal/mol，不得再标 REU。"""

    def test_no_reu_in_user_facing_strings(self):
        path = os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), "proteinforge", "energy.py")
        with open(path, encoding="utf-8") as f:
            src = f.read()
        # 允许出现 REU 的行：只在 Rosetta 换算说明里
        for i, line in enumerate(src.splitlines(), 1):
            if "REU" not in line:
                continue
            self.assertTrue(
                "Rosetta" in line or "REU_PER_KCAL" in line,
                "energy.py:%d 仍以 REU 作为能量单位：%s" % (i, line.strip()))

    def test_energy_markdown_header(self):
        """能量报告表头应标 kcal/mol。"""
        st = {"residues": [{
            "index": 1, "resname": "ALA", "code": "A",
            "atoms": {"N": [0.0, 0.0, 0.0], "CA": [1.458, 0.0, 0.0],
                      "C": [2.009, 1.420, 0.0], "O": [1.251, 2.390, 0.0],
                      "CB": [1.99, -0.75, 1.22]}}]}
        text = EN.energy_markdown(st)
        self.assertIn("kcal/mol", text)
        self.assertNotIn("REU", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
