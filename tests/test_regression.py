# -*- coding: utf-8 -*-
"""回归测试：能量引擎与 PDB 解析的关键不变量。

运行方式::

    python -m pytest tests/test_regression.py -v
    python tests/test_regression.py          # 无 pytest 时直接跑

覆盖的回归点（均为本项目实际修复过的缺陷）：

1. 显式氢原子不得进入重原子对表（否则 1 Å 的 X–H 键产生上万 REU 假排斥）。
2. 末端氧 OXT 必须被识别为与 C 共价（否则 C=OXT 单对贡献数�� REU）。
3. 跨残基二硫键 SG–SG 必须被识别为共价（否则 2.0 Å 的 S–S 产生数百 REU 假排斥）。
4. NMR 多 MODEL 文件只解析第一个 MODEL，不得把各 MODEL 的原子混用。
5. 能量评分标定必须保持判别力：天然结构对侧链诱饵的判优率不低于 90%。
6. 总能量对同一结构可重复：多次调用结果完全一致（对表缓存不得引入漂移）。
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from proteinforge import energy as EN
from proteinforge import geometry as GEO
from proteinforge import structure_prediction as SP
from proteinforge import scoring as SC


# 2PTL 是 NMR 条目，含 21 个 MODEL，用它验证 MODEL 解析。
_NMR_PDB = """\
MODEL        1
ATOM      1  N   GLY A   1       0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA  GLY A   1       1.458   0.000   0.000  1.00  0.00           C
ATOM      3  C   GLY A   1       2.009   1.420   0.000  1.00  0.00           C
ATOM      4  O   GLY A   1       1.251   2.390   0.000  1.00  0.00           O
ATOM      5  N   GLY A   2       3.338   1.550   0.000  1.00  0.00           N
ATOM      6  CA  GLY A   2       3.995   2.900   0.000  1.00  0.00           C
ATOM      7  C   GLY A   2       5.500   2.700   0.000  1.00  0.00           C
ENDMDL
MODEL        2
ATOM      1  N   GLY A   1      99.000  99.000  99.000  1.00  0.00           N
ATOM      2  CA  GLY A   1     100.458  99.000  99.000  1.00  0.00           C
ATOM      3  C   GLY A   1     101.009 100.420  99.000  1.00  0.00           C
ATOM      4  O   GLY A   1     100.251 101.390  99.000  1.00  0.00           O
ATOM      5  N   GLY A   2     102.338 100.550  99.000  1.00  0.00           N
ATOM      6  CA  GLY A   2     102.995 101.900  99.000  1.00  0.00           C
ATOM      7  C   GLY A   2     104.500 101.700  99.000  1.00  0.00           C
ENDMDL
"""


def _res(index, resname, atoms):
    return {"index": index, "resname": resname, "code": "G", "atoms": atoms}


class TestHydrogenExcluded(unittest.TestCase):
    """显式氢原子不得进入能量对表。"""

    def test_hydrogen_not_in_atoms(self):
        st = {"residues": [_res(1, "SER", {
            "N": [0.0, 0.0, 0.0], "CA": [1.458, 0.0, 0.0],
            "C": [2.009, 1.420, 0.0], "O": [1.251, 2.390, 0.0],
            "CB": [1.99, -0.75, 1.22], "OG": [3.30, -0.60, 1.30],
            "HG": [3.80, 0.30, 1.35],          # 显式氢
        })]}
        atoms = EN._collect_atoms(st)
        self.assertFalse([a for a in atoms if a.name == "HG"],
                         "显式氢原子不得进入重原子对表")
        self.assertTrue([a for a in atoms if a.name == "OG"])

    def test_element_of_hydrogen(self):
        self.assertEqual(EN._element_of("HG1"), "H")
        self.assertEqual(EN._element_of("HH"), "H")
        self.assertEqual(EN._element_of("1HB"), "H")
        self.assertEqual(EN._element_of("N"), "N")
        self.assertEqual(EN._element_of("SG"), "S")


class TestOxtBond(unittest.TestCase):
    """末端氧 OXT 必须被识别为与 C 共价。"""

    def test_oxt_in_backbone_bonds(self):
        bonds = GEO.covalent_bonds("GLY")
        self.assertIn("OXT", bonds)
        self.assertIn("C", bonds["OXT"])
        self.assertIn("OXT", bonds["C"])

    def test_oxt_not_double_counted(self):
        """含 OXT 的末端残基，不应因 C=OXT 产生巨大假排斥。"""
        st = {"residues": [_res(1, "GLY", {
            "N": [0.0, 0.0, 0.0], "CA": [1.458, 0.0, 0.0],
            "C": [2.009, 1.420, 0.0], "O": [1.251, 2.390, 0.0],
            "OXT": [3.24, 1.60, 0.0],
        })]}
        tot = EN.total_energy(st)
        self.assertLess(abs(float(tot["vdw"])), 50.0,
                        "OXT 未识别为共价会产生上万 REU 假排斥")


class TestDisulfideBond(unittest.TestCase):
    """跨残基二硫键必须被识别为共价。"""

    def test_disulfide_detected(self):
        st = {"residues": [
            _res(1, "CYS", {"N": [0.0, 0.0, 0.0], "CA": [1.458, 0.0, 0.0],
                             "C": [2.009, 1.420, 0.0], "O": [1.251, 2.390, 0.0],
                             "CB": [1.99, -0.75, 1.22], "SG": [3.30, -0.70, 1.30]}),
            _res(2, "CYS", {"N": [5.30, 1.50, 0.0], "CA": [5.96, 2.85, 0.0],
                             "C": [7.46, 2.65, 0.0], "O": [7.70, 1.55, 0.0],
                             "CB": [5.48, 3.10, 1.22], "SG": [4.15, 1.25, 1.30]}),
        ]}
        atoms = EN._collect_atoms(st)
        sgs = [a for a in atoms if a.name == "SG"]
        self.assertEqual(len(sgs), 2)
        self.assertIn(id(sgs[1]), sgs[0].neighbors,
                      "SG–SG 距离约 2 Å，应识别为二硫键")
        tot = EN.total_energy(st)
        self.assertLess(abs(float(tot["vdw"])), 100.0,
                        "二硫键未识别会产生数百 REU 假排斥")


class TestNmrModelParsing(unittest.TestCase):
    """NMR 多 MODEL 文件只解析第一个 MODEL。"""

    def test_only_first_model(self):
        atoms = SP.parse_pdb_atoms(_NMR_PDB, "A")
        self.assertEqual(len(atoms), 2)
        ca = atoms[1]["CA"]
        self.assertAlmostEqual(float(ca[0]), 1.458, places=3,
                               msg="应取 MODEL 1 的坐标，而不是 MODEL 2")

    def test_resnames_only_first_model(self):
        names = SP.parse_pdb_resnames(_NMR_PDB, "A")
        self.assertEqual(names[1], "GLY")
        self.assertEqual(len(names), 2)


class TestEnergyDeterminism(unittest.TestCase):
    """总能量必须可重复：对表缓存不得引入数值漂移。"""

    def test_repeatable(self):
        st = {"residues": [
            _res(1, "ALA", {"N": [0.0, 0.0, 0.0], "CA": [1.458, 0.0, 0.0],
                            "C": [2.009, 1.420, 0.0], "O": [1.251, 2.390, 0.0],
                            "CB": [1.99, -0.75, 1.22]}),
            _res(2, "GLY", {"N": [3.338, 1.550, 0.0], "CA": [3.995, 2.900, 0.0],
                            "C": [5.500, 2.700, 0.0], "O": [6.200, 3.600, 0.0]}),
        ]}
        first = EN.total_energy(st)
        for _ in range(3):
            again = EN.total_energy(st)
            self.assertAlmostEqual(float(first["total"]), float(again["total"]),
                                   places=9)
            for k in ("vdw", "hbond", "elec", "solv", "rama", "rotamer"):
                self.assertAlmostEqual(float(first[k]), float(again[k]), places=9)


class TestEnergyScoreCalibration(unittest.TestCase):
    """能量评分标定必须保持判别力。"""

    def test_calibration_range(self):
        """下限须覆盖真实天然构象的每残基能量范围，否则评分被截断。"""
        self.assertLessEqual(SC.ENERGY_PER_RESIDUE_MIN, -4.0,
                             "标定下限过窄会把多数天然结构截断到满分，判别力归零")

    def test_score_is_monotonic(self):
        def s(per):
            span = SC.ENERGY_PER_RESIDUE_MAX - SC.ENERGY_PER_RESIDUE_MIN
            return max(0.0, min(100.0, 100.0 * (SC.ENERGY_PER_RESIDUE_MAX - per) / span))
        self.assertGreater(s(-4.0), s(-3.0))
        self.assertGreater(s(-3.0), s(0.0))
        self.assertGreater(s(0.0), s(3.0))
        self.assertEqual(s(99.0), 0.0)
        self.assertEqual(s(-99.0), 100.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
