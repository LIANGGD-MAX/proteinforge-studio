"""氨基酸基础数据库。

模块一的数据层：20 种标准氨基酸 + 常见非标准氨基酸的完整理化/几何数据。
- 化学式、分子量、等电点(pI)、疏水性指数(Kyte-Doolittle)
- 侧链分类（极性/非极性/酸性/碱性/芳香族/含硫）
- 允许的旋转异构体(Rotamer)库
- Ramachandran 允许区域(φ/ψ角范围)
- 三维原子坐标模板（理想化几何，非实测 PDB）
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# 侧链分类常量
# ---------------------------------------------------------------------------
CLASS_NONPOLAR = "nonpolar"      # 非极性
CLASS_POLAR = "polar"            # 极性不带电
CLASS_ACIDIC = "acidic"          # 酸性
CLASS_BASIC = "basic"            # 碱性
CLASS_AROMATIC = "aromatic"      # 芳香族
CLASS_SULFUR = "sulfur"          # 含硫
CLASS_SPECIAL = "special"        # 特殊（Pro/Gly）

CLASS_LABELS_ZH = {
    CLASS_NONPOLAR: "非极性",
    CLASS_POLAR: "极性",
    CLASS_ACIDIC: "酸性",
    CLASS_BASIC: "碱性",
    CLASS_AROMATIC: "芳香族",
    CLASS_SULFUR: "含硫",
    CLASS_SPECIAL: "特殊",
}

# 3Dmol / 常用配色（按侧链性质）
COLOR_BY_CLASS = {
    CLASS_NONPOLAR: "#E8E8E8",
    CLASS_POLAR: "#4CAF50",
    CLASS_ACIDIC: "#E53935",
    CLASS_BASIC: "#1E88E5",
    CLASS_AROMATIC: "#8E24AA",
    CLASS_SULFUR: "#F9A825",
    CLASS_SPECIAL: "#BDBDBD",
}

# ---------------------------------------------------------------------------
# Ramachandran 通用允许区域（度）
# 每个区域: (phi_min, phi_max, psi_min, psi_max)
# ---------------------------------------------------------------------------
RAMA_GENERAL = {
    "alpha_R": (-100.0, -20.0, -70.0, 50.0),
    "alpha_L": (-120.0, 20.0, 50.0, 100.0),
    "beta": (-180.0, -40.0, 90.0, 180.0),
    "beta_2": (-180.0, -150.0, 60.0, 90.0),
    "PPII": (-150.0, -60.0, 120.0, 180.0),
    "coil": (-180.0, 180.0, -180.0, 180.0),
}

# 甘氨酸/脯氨酸的特殊放宽区域
RAMA_GLY = {
    "alpha_R": (-120.0, 60.0, -180.0, 180.0),
    "beta": (-180.0, 80.0, -180.0, 180.0),
    "PPII": (-180.0, 80.0, 120.0, 180.0),
    "coil": (-180.0, 180.0, -180.0, 180.0),
}

RAMA_PRO = {
    "alpha_R": (-90.0, -20.0, -70.0, 60.0),
    "beta": (-180.0, -40.0, 90.0, 180.0),
    "PPII": (-160.0, -50.0, 120.0, 180.0),
    "coil": (-180.0, 180.0, -180.0, 180.0),
}

# ---------------------------------------------------------------------------
# 旋转异构体库 (Rotamer)
# 每个旋扭子给出 chi1..chiN 角度（度），名称按 Rosetta 惯例
# ---------------------------------------------------------------------------
ROTAMER_LIBRARY: Dict[str, List[Dict[str, object]]] = {
    "A": [{"name": "g+", "chi": {}}],
    "G": [{"name": "g+", "chi": {}}],
    "S": [
        {"name": "g-", "chi": {"chi1": -60.0}},
        {"name": "t", "chi": {"chi1": 180.0}},
        {"name": "g+", "chi": {"chi1": 60.0}},
    ],
    "C": [
        {"name": "g-", "chi": {"chi1": -60.0}},
        {"name": "t", "chi": {"chi1": 180.0}},
        {"name": "g+", "chi": {"chi1": 60.0}},
    ],
    "T": [
        {"name": "g-", "chi": {"chi1": -60.0}},
        {"name": "g+", "chi": {"chi1": 60.0}},
        {"name": "t", "chi": {"chi1": 180.0}},
    ],
    "V": [
        {"name": "g+", "chi": {"chi1": 60.0}},
        {"name": "t", "chi": {"chi1": 180.0}},
        {"name": "g-", "chi": {"chi1": -60.0}},
    ],
    "L": [
        {"name": "g- g-", "chi": {"chi1": -60.0, "chi2": -60.0}},
        {"name": "t g-", "chi": {"chi1": 180.0, "chi2": -60.0}},
        {"name": "g- t", "chi": {"chi1": -60.0, "chi2": 180.0}},
        {"name": "g+ t", "chi": {"chi1": 60.0, "chi2": 180.0}},
        {"name": "g- g+", "chi": {"chi1": -60.0, "chi2": 60.0}},
        {"name": "t t", "chi": {"chi1": 180.0, "chi2": 180.0}},
    ],
    "I": [
        {"name": "g- g-", "chi": {"chi1": -60.0, "chi2": -60.0}},
        {"name": "g- t", "chi": {"chi1": -60.0, "chi2": 180.0}},
        {"name": "g+ t", "chi": {"chi1": 60.0, "chi2": 180.0}},
        {"name": "t g-", "chi": {"chi1": 180.0, "chi2": -60.0}},
        {"name": "g- g+", "chi": {"chi1": -60.0, "chi2": 60.0}},
        {"name": "g+ g-", "chi": {"chi1": 60.0, "chi2": -60.0}},
    ],
    "M": [
        {"name": "g- g-", "chi": {"chi1": -60.0, "chi2": -60.0}},
        {"name": "g- t", "chi": {"chi1": -60.0, "chi2": 180.0}},
        {"name": "g- g+", "chi": {"chi1": -60.0, "chi2": 60.0}},
        {"name": "t g-", "chi": {"chi1": 180.0, "chi2": -60.0}},
    ],
    "P": [{"name": "PPII", "chi": {"chi1": 20.0, "chi2": 150.0}}],
    "F": [
        {"name": "g-", "chi": {"chi1": -60.0, "chi2": 90.0}},
        {"name": "t", "chi": {"chi1": 180.0, "chi2": 90.0}},
        {"name": "g+", "chi": {"chi1": 60.0, "chi2": 90.0}},
        {"name": "g- g+", "chi": {"chi1": -60.0, "chi2": 0.0}},
    ],
    "Y": [
        {"name": "g-", "chi": {"chi1": -60.0, "chi2": 90.0}},
        {"name": "t", "chi": {"chi1": 180.0, "chi2": 90.0}},
        {"name": "g+", "chi": {"chi1": 60.0, "chi2": 90.0}},
    ],
    "W": [
        {"name": "g-", "chi": {"chi1": -60.0, "chi2": 90.0}},
        {"name": "t", "chi": {"chi1": 180.0, "chi2": 90.0}},
        {"name": "g+", "chi": {"chi1": 60.0, "chi2": 90.0}},
    ],
    "H": [
        {"name": "g- t", "chi": {"chi1": -60.0, "chi2": 180.0}},
        {"name": "t t", "chi": {"chi1": 180.0, "chi2": 180.0}},
        {"name": "g- g+", "chi": {"chi1": -60.0, "chi2": 60.0}},
    ],
    "D": [
        {"name": "g- g-", "chi": {"chi1": -60.0, "chi2": -60.0}},
        {"name": "g- t", "chi": {"chi1": -60.0, "chi2": 180.0}},
        {"name": "g+ g+", "chi": {"chi1": 60.0, "chi2": 60.0}},
        {"name": "t g-", "chi": {"chi1": 180.0, "chi2": -60.0}},
        {"name": "t t", "chi": {"chi1": 180.0, "chi2": 180.0}},
    ],
    "N": [
        {"name": "g- g-", "chi": {"chi1": -60.0, "chi2": -60.0}},
        {"name": "g- t", "chi": {"chi1": -60.0, "chi2": 180.0}},
        {"name": "g+ g+", "chi": {"chi1": 60.0, "chi2": 60.0}},
        {"name": "t g-", "chi": {"chi1": 180.0, "chi2": -60.0}},
    ],
    "E": [
        {"name": "g- g-", "chi": {"chi1": -60.0, "chi2": -60.0}},
        {"name": "g- t", "chi": {"chi1": -60.0, "chi2": 180.0}},
        {"name": "g+ g+", "chi": {"chi1": 60.0, "chi2": 60.0}},
        {"name": "t g-", "chi": {"chi1": 180.0, "chi2": -60.0}},
        {"name": "t t", "chi": {"chi1": 180.0, "chi2": 180.0}},
    ],
    "Q": [
        {"name": "g- g-", "chi": {"chi1": -60.0, "chi2": -60.0}},
        {"name": "g- t", "chi": {"chi1": -60.0, "chi2": 180.0}},
        {"name": "g+ g+", "chi": {"chi1": 60.0, "chi2": 60.0}},
        {"name": "t g-", "chi": {"chi1": 180.0, "chi2": -60.0}},
    ],
    "K": [
        {"name": "g- g- g-", "chi": {"chi1": -60.0, "chi2": -60.0, "chi3": -60.0}},
        {"name": "g- g- t", "chi": {"chi1": -60.0, "chi2": -60.0, "chi3": 180.0}},
        {"name": "g- g- g+", "chi": {"chi1": -60.0, "chi2": -60.0, "chi3": 60.0}},
        {"name": "t g- g-", "chi": {"chi1": 180.0, "chi2": -60.0, "chi3": -60.0}},
        {"name": "g- t g-", "chi": {"chi1": -60.0, "chi2": 180.0, "chi3": -60.0}},
    ],
    "R": [
        {"name": "g- g- g- g-", "chi": {"chi1": -60.0, "chi2": -60.0, "chi3": -60.0, "chi4": -60.0}},
        {"name": "g- g- g- t", "chi": {"chi1": -60.0, "chi2": -60.0, "chi3": -60.0, "chi4": 180.0}},
        {"name": "g- g- t g-", "chi": {"chi1": -60.0, "chi2": -60.0, "chi3": 180.0, "chi4": -60.0}},
        {"name": "g- t g- g-", "chi": {"chi1": -60.0, "chi2": 180.0, "chi3": -60.0, "chi4": -60.0}},
        {"name": "t g- g- g-", "chi": {"chi1": 180.0, "chi2": -60.0, "chi3": -60.0, "chi4": -60.0}},
    ],
}

# ---------------------------------------------------------------------------
# 理想化几何参数（键长 Å，键角 度）
# ---------------------------------------------------------------------------
IDEAL_BOND = {
    "N-CA": 1.458, "CA-C": 1.525, "C-N": 1.329, "C-O": 1.231, "CA-CB": 1.530,
    "C-OXT": 1.250,
}
IDEAL_ANGLE = {
    "N-CA-C": 111.2, "CA-C-N": 116.2, "CA-C-O": 120.8, "O-C-N": 123.0,
    "C-N-CA": 121.7, "N-CA-CB": 110.5, "C-CA-CB": 110.1,
}
IDEAL_OMEGA = 180.0

# 标准 phi/psi：α-螺旋、β-折叠、PP-II
PHI_PSI_ALPHA = (-57.0, -47.0)
PHI_PSI_BETA = (-139.0, 135.0)
PHI_PSI_PPII = (-75.0, 145.0)


@dataclass
class AminoAcid:
    """单个氨基酸的完整档案。"""

    code: str                      # 单字母
    three: str                    # 三字母
    name: str                     # 全名（英文）
    name_zh: str                  # 全名（中文）
    formula: str                  # 化学式（游离氨基酸）
    molecular_weight: float       # 平均分子量
    pI: float                     # 等电点
    hydropathy: float             # Kyte-Doolittle 疏水性指数
    side_chain_class: str         # 侧链分类
    charge: Dict[str, float]      # 各 pH 下的净电荷近似
    rotamers: List[Dict[str, object]] = field(default_factory=list)
    rama: Dict[str, Tuple[float, float, float, float]] = field(default_factory=dict)
    nonstandard: bool = False
    smiles: str = ""
    notes: str = ""

    # ---- 便捷属性 ----
    @property
    def is_aromatic(self) -> bool:
        return self.side_chain_class == CLASS_AROMATIC

    @property
    def color(self) -> str:
        return COLOR_BY_CLASS.get(self.side_chain_class, "#CCCCCC")

    @property
    def class_label(self) -> str:
        return CLASS_LABELS_ZH.get(self.side_chain_class, self.side_chain_class)

    @property
    def residue_mass(self) -> float:
        """多肽中残基质量（游离氨基酸 - H2O）。"""
        return self.molecular_weight - 18.01528

    @property
    def extinction(self) -> Tuple[int, int]:
        """(消光系数, 还原态消光系数) 消光系数：Trp=5500, Tyr=1490, Cys(成二硫)=125。"""
        trp = 5500 if self.code == "W" else 0
        tyr = 1490 if self.code == "Y" else 0
        return trp + tyr + 125, trp + tyr

    def rotamer_chi_sets(self) -> List[Dict[str, float]]:
        return [dict(r["chi"]) for r in self.rotamers]  # type: ignore[arg-type]

    def rama_regions(self) -> List[str]:
        return list(self.rama.keys())


# ---------------------------------------------------------------------------
# 数据表
# ---------------------------------------------------------------------------
def _aa(code, three, name, name_zh, formula, mw, pi, hyd, cls, charge, rot, rama,
        nonstandard=False, smiles="", notes=""):
    return AminoAcid(
        code=code, three=three, name=name, name_zh=name_zh, formula=formula,
        molecular_weight=mw, pI=pi, hydropathy=hyd, side_chain_class=cls,
        charge=charge, rotamers=rot, rama=rama, nonstandard=nonstandard,
        smiles=smiles, notes=notes,
    )


_STD_RAMA = RAMA_GENERAL

STANDARD_AMINO_ACIDS: List[AminoAcid] = [
    _aa("A", "ALA", "Alanine", "丙氨酸", "C3H7NO2", 89.09, 6.00, 1.8, CLASS_NONPOLAR,
        {"1.0": 0.0, "7.0": -0.02, "12.0": -0.99}, ROTAMER_LIBRARY["A"], _STD_RAMA,
        smiles="CC(N)C(=O)O"),
    _aa("R", "ARG", "Arginine", "精氨酸", "C6H14N4O2", 174.20, 10.76, -4.5, CLASS_BASIC,
        {"1.0": 1.00, "7.0": 0.99, "12.0": 0.00}, ROTAMER_LIBRARY["R"], _STD_RAMA,
        smiles="NC(=[NH2+])NCCC[C@H](N)C(=O)O"),
    _aa("N", "ASN", "Asparagine", "天冬酰胺", "C4H8N2O3", 132.12, 5.41, -3.5, CLASS_POLAR,
        {"1.0": 0.00, "7.0": -0.01, "12.0": -1.00}, ROTAMER_LIBRARY["N"], _STD_RAMA,
        smiles="NC(=O)C[C@H](N)C(=O)O"),
    _aa("D", "ASP", "Aspartic acid", "天冬氨酸", "C4H7NO4", 133.10, 2.77, -3.5, CLASS_ACIDIC,
        {"1.0": -0.02, "7.0": -1.00, "12.0": -2.00}, ROTAMER_LIBRARY["D"], _STD_RAMA,
        smiles="OC(=O)C[C@H](N)C(=O)O"),
    _aa("C", "CYS", "Cysteine", "半胱氨酸", "C3H7NO2S", 121.16, 5.07, 2.5, CLASS_SULFUR,
        {"1.0": 0.00, "7.0": -0.02, "12.0": -1.00}, ROTAMER_LIBRARY["C"], _STD_RAMA,
        smiles="NC(CS)C(=O)O"),
    _aa("Q", "GLN", "Glutamine", "谷氨酰胺", "C5H10N2O3", 146.15, 5.65, -3.5, CLASS_POLAR,
        {"1.0": 0.00, "7.0": -0.01, "12.0": -1.00}, ROTAMER_LIBRARY["Q"], _STD_RAMA,
        smiles="NC(=O)CC[C@H](N)C(=O)O"),
    _aa("E", "GLU", "Glutamic acid", "谷氨酸", "C5H9NO4", 147.13, 3.22, -3.5, CLASS_ACIDIC,
        {"1.0": -0.02, "7.0": -1.00, "12.0": -2.00}, ROTAMER_LIBRARY["E"], _STD_RAMA,
        smiles="OC(=O)CC[C@H](N)C(=O)O"),
    _aa("G", "GLY", "Glycine", "甘氨酸", "C2H5NO2", 75.07, 5.97, -0.4, CLASS_SPECIAL,
        {"1.0": 0.00, "7.0": 0.00, "12.0": -0.99}, ROTAMER_LIBRARY["G"], RAMA_GLY,
        smiles="NCC(=O)O", notes="无手性中心，Ramachandran 区域显著放宽"),
    _aa("H", "HIS", "Histidine", "组氨酸", "C6H9N3O2", 155.16, 7.59, -3.2, CLASS_BASIC,
        {"1.0": 0.02, "7.0": 0.25, "12.0": -0.35}, ROTAMER_LIBRARY["H"], _STD_RAMA,
        smiles="OC(Cn1ccnc1)C(N)C(=O)O"),
    _aa("I", "ILE", "Isoleucine", "异亮氨酸", "C6H13NO2", 131.17, 6.02, 4.5, CLASS_NONPOLAR,
        {"1.0": 0.00, "7.0": -0.02, "12.0": -0.99}, ROTAMER_LIBRARY["I"], _STD_RAMA,
        smiles="CC[C@H](C)[C@H](N)C(=O)O"),
    _aa("L", "LEU", "Leucine", "亮氨酸", "C6H13NO2", 131.17, 5.98, 3.8, CLASS_NONPOLAR,
        {"1.0": 0.00, "7.0": -0.02, "12.0": -0.99}, ROTAMER_LIBRARY["L"], _STD_RAMA,
        smiles="CC(C)C[C@H](N)C(=O)O"),
    _aa("K", "LYS", "Lysine", "赖氨酸", "C6H14N2O2", 146.19, 9.74, -3.9, CLASS_BASIC,
        {"1.0": 1.00, "7.0": 0.99, "12.0": 0.00}, ROTAMER_LIBRARY["K"], _STD_RAMA,
        smiles="NCCCC[C@H](N)C(=O)O"),
    _aa("M", "MET", "Methionine", "甲硫氨酸", "C5H11NO2S", 149.21, 5.74, 1.9, CLASS_SULFUR,
        {"1.0": 0.00, "7.0": -0.02, "12.0": -1.00}, ROTAMER_LIBRARY["M"], _STD_RAMA,
        smiles="CSCC[C@H](N)C(=O)O"),
    _aa("F", "PHE", "Phenylalanine", "苯丙氨酸", "C9H11NO2", 165.19, 5.48, 2.8, CLASS_AROMATIC,
        {"1.0": 0.00, "7.0": -0.02, "12.0": -0.99}, ROTAMER_LIBRARY["F"], _STD_RAMA,
        smiles="OC(Cc1ccccc1)C(N)C(=O)O"),
    _aa("P", "PRO", "Proline", "脯氨酸", "C5H9NO2", 115.13, 8.36, -1.6, CLASS_SPECIAL,
        {"1.0": 0.00, "7.0": -0.01, "12.0": -1.00}, ROTAMER_LIBRARY["P"], RAMA_PRO,
        smiles="OC(C1CCCN1)C(=O)O", notes="亚氨基酸，侧链与主链成环，phi 被限制在 -60±25"),
    _aa("S", "SER", "Serine", "丝氨酸", "C3H7NO3", 105.09, 5.68, -0.8, CLASS_POLAR,
        {"1.0": 0.00, "7.0": -0.02, "12.0": -1.00}, ROTAMER_LIBRARY["S"], _STD_RAMA,
        smiles="NC(CO)C(=O)O"),
    _aa("T", "THR", "Threonine", "苏氨酸", "C4H9NO3", 119.12, 5.60, -0.7, CLASS_POLAR,
        {"1.0": 0.00, "7.0": -0.02, "12.0": -1.00}, ROTAMER_LIBRARY["T"], _STD_RAMA,
        smiles="C[C@H](O)[C@H](N)C(=O)O"),
    _aa("W", "TRP", "Tryptophan", "色氨酸", "C11H12N2O2", 204.23, 5.89, -0.9, CLASS_AROMATIC,
        {"1.0": 0.00, "7.0": -0.02, "12.0": -0.99}, ROTAMER_LIBRARY["W"], _STD_RAMA,
        smiles="OC(Cc1c[nH]c2ccccc12)C(N)C(=O)O"),
    _aa("Y", "TYR", "Tyrosine", "酪氨酸", "C9H11NO3", 181.19, 5.66, -1.3, CLASS_AROMATIC,
        {"1.0": 0.00, "7.0": -0.02, "12.0": -1.00}, ROTAMER_LIBRARY["Y"], _STD_RAMA,
        smiles="OC(Cc1ccc(O)cc1)C(N)C(=O)O"),
    _aa("V", "VAL", "Valine", "缬氨酸", "C5H11NO2", 117.15, 5.96, 4.2, CLASS_NONPOLAR,
        {"1.0": 0.00, "7.0": -0.02, "12.0": -0.99}, ROTAMER_LIBRARY["V"], _STD_RAMA,
        smiles="CC(C)[C@H](N)C(=O)O"),
]

NONSTANDARD_AMINO_ACIDS: List[AminoAcid] = [
    _aa("U", "SEC", "Selenocysteine", "硒代半胱氨酸", "C3H7NO2Se", 150.04, 5.47, 2.5,
        CLASS_SULFUR, {"1.0": 0.00, "7.0": -0.02, "12.0": -1.00}, ROTAMER_LIBRARY["C"], _STD_RAMA,
        nonstandard=True, smiles="NC(C[Se])C(=O)O",
        notes="第21种氨基酸，UGG 重编码为 Sec，需 SECIS 元结构"),
    _aa("O", "PYL", "Pyrrolysine", "吡咯赖氨酸", "C12H21N3O2", 239.32, 9.90, -1.6,
        CLASS_BASIC, {"1.0": 1.00, "7.0": 1.00, "12.0": 0.00}, ROTAMER_LIBRARY["K"], _STD_RAMA,
        nonstandard=True, smiles="NC(CCCC[NH]C1=CC=CN1)C(=O)O",
        notes="第22种氨基酸，由 UAG 重编码，需 PylRS/tRNA 体系"),
    _aa("X", "UNK", "Unknown", "未知残基", "?", 0.0, 7.00, 0.0, CLASS_SPECIAL,
        {"1.0": 0.0, "7.0": 0.0, "12.0": 0.0}, [], _STD_RAMA,
        nonstandard=True, notes="占位符，不参与理化统计"),
    _aa("B", "ASX", "Asparagine/Aspartic acid", "天冬酰胺/天冬氨酸", "?", 0.0, 5.60, -3.5,
        CLASS_POLAR, {"1.0": 0.0, "7.0": -0.5, "12.0": -1.5}, [], _STD_RAMA,
        nonstandard=True, notes="测序中的歧义残基"),
    _aa("Z", "GLX", "Glutamine/Glutamic acid", "谷氨酰胺/谷氨酸", "?", 0.0, 5.70, -3.5,
        CLASS_POLAR, {"1.0": 0.0, "7.0": -0.5, "12.0": -1.5}, [], _STD_RAMA,
        nonstandard=True, notes="测序中的歧义残基"),
    _aa("J", "LEU/ILE", "Leucine/Isoleucine", "亮氨酸/异亮氨酸", "?", 0.0, 6.00, 4.2,
        CLASS_NONPOLAR, {"1.0": 0.0, "7.0": 0.0, "12.0": -1.0}, [], _STD_RAMA,
        nonstandard=True, notes="同为 131.17 Da，质谱无法区分"),
    _aa("MHO", "MHO", "Methionine sulfoxide", "甲硫氨酸亚砜", "C5H11NO3S", 165.21, 5.70, 1.9,
        CLASS_SULFUR, {"1.0": 0.0, "7.0": -0.02, "12.0": -1.0}, [], _STD_RAMA,
        nonstandard=True, notes="氧化修饰产物（Met-S/O）"),
    _aa("SEP", "SEP", "Phosphoserine", "磷酸丝氨酸", "C3H8NO6P", 185.07, 5.20, -0.8,
        CLASS_POLAR, {"1.0": -1.0, "7.0": -2.0, "12.0": -2.0}, [], _STD_RAMA,
        nonstandard=True, notes="翻译后修饰：磷酸化"),
    _aa("TPO", "TPO", "Phosphothreonine", "磷酸苏氨酸", "C4H10NO6P", 199.10, 5.10, -0.7,
        CLASS_POLAR, {"1.0": -1.0, "7.0": -2.0, "12.0": -2.0}, [], _STD_RAMA,
        nonstandard=True, notes="翻译后修饰：磷酸化"),
    _aa("PTR", "PTR", "Phosphotyrosine", "磷酸酪氨酸", "C9H12NO6P", 261.17, 5.20, -1.3,
        CLASS_AROMATIC, {"1.0": -1.0, "7.0": -2.0, "12.0": -2.0}, [], _STD_RAMA,
        nonstandard=True, notes="翻译后修饰：磷酸化"),
    _aa("MLY", "MLY", "N-dimethyl-lysine", "二甲基赖氨酸", "C8H18N2O2", 174.24, 9.90, -3.9,
        CLASS_BASIC, {"1.0": 1.0, "7.0": 1.0, "12.0": 0.0}, [], _STD_RAMA,
        nonstandard=True, notes="翻译后修饰：甲基化"),
    _aa("ALY", "ALY", "N6-acetyl-lysine", "乙酰化赖氨酸", "C8H16N2O3", 188.22, 9.60, -3.9,
        CLASS_BASIC, {"1.0": 0.0, "7.0": 0.0, "12.0": -1.0}, [], _STD_RAMA,
        nonstandard=True, notes="翻译后修饰：乙酰化"),
]

ALL_AMINO_ACIDS: List[AminoAcid] = STANDARD_AMINO_ACIDS + NONSTANDARD_AMINO_ACIDS

AA_BY_CODE: Dict[str, AminoAcid] = {a.code: a for a in ALL_AMINO_ACIDS}

# 20 种标准氨基酸单字母码。
# 非标准残基（SEC/PYL/磷酸化的 S/T/Y 等）与模糊码（X/B/Z/J/O/U）虽然在本项目
# 内部数据表中合法，但 Biopython 的 ProteinAnalysis 不接受它们
# （X/B/Z 抛 ValueError，U/O 抛 KeyError），因此凡是要交给 Biopython 的
# 序列都必须先过滤为本集合。
STANDARD_CODES: str = "ACDEFGHIKLMNPQRSTVWY"

# 兼容别名（两种拼写均可用）
ROTOMER_LIBRARY = ROTAMER_LIBRARY
AA_BY_THREE: Dict[str, AminoAcid] = {a.three.upper(): a for a in ALL_AMINO_ACIDS}
AA_BY_NAME: Dict[str, AminoAcid] = {a.name.lower(): a for a in ALL_AMINO_ACIDS}

# 密码子表（标准遗传密码）
CODON_TABLE: Dict[str, str] = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}


# ---------------------------------------------------------------------------
# 查询 API
# ---------------------------------------------------------------------------
def get(code: str) -> Optional[AminoAcid]:
    """按单字母/三字母/全名查询氨基酸。"""
    if not code:
        return None
    c = code.strip()
    if c in AA_BY_CODE:
        return AA_BY_CODE[c]
    up = c.upper()
    if up in AA_BY_THREE:
        return AA_BY_THREE[up]
    return AA_BY_NAME.get(c.lower())


def to_three_letter(seq: str) -> str:
    """单字母序列 → 三字母序列（空格分隔）。"""
    out = []
    for ch in seq.upper().replace(" ", ""):
        aa = AA_BY_CODE.get(ch)
        out.append(aa.three if aa else "UNK")
    return " ".join(out)


def to_one_letter(seq: str) -> str:
    """三字母序列（空格/换行分隔）→ 单字母序列。"""
    tokens = seq.replace(",", " ").split()
    out = []
    for t in tokens:
        aa = AA_BY_THREE.get(t.upper())
        if aa:
            out.append(aa.code)
        elif len(t) == 1 and t.upper() in AA_BY_CODE:
            out.append(t.upper())
    return "".join(out)


def validate_sequence(seq: str) -> Tuple[str, List[str]]:
    """校验序列，返回 (合法单字母序列, 警告列表)。"""
    warnings: List[str] = []
    clean = ""
    for ch in seq.upper().replace(" ", "").replace("\n", ""):
        if ch in AA_BY_CODE:
            clean += ch
        elif ch in "-*.":
            continue
        elif ch.isalpha():
            warnings.append(f"未知残基 '{ch}' 已忽略")
    if len(clean) < 2:
        warnings.append("序列过短（<2 残基）")
    if len(clean) > 2000:
        warnings.append("序列过长（>2000 残基），本地几何回退将不可用")
    return clean, warnings


def standard_only(seq: str) -> Tuple[str, List[str]]:
    """过滤出 20 种标准氨基酸，返回 (序列, 被剔除的残基列表)。

    用于把含非标准残基/模糊码的序列交给 Biopython 之前做净化；
    被剔除的残基仍保留在本项目内部数据表中用于渲染与能量计算。
    """
    removed: List[str] = []
    clean = ""
    for ch in seq.upper():
        if ch in STANDARD_CODES:
            clean += ch
        elif ch not in "-*.\n ":
            removed.append(ch)
    return clean, removed


def side_chain_composition(seq: str) -> Dict[str, int]:
    """按侧链分类统计残基数量。"""
    counts = {c: 0 for c in CLASS_LABELS_ZH}
    for ch in seq.upper():
        aa = AA_BY_CODE.get(ch)
        if aa:
            counts[aa.side_chain_class] += 1
    return counts


def summarize(seq: str) -> Dict[str, object]:
    """氨基酸组成摘要。"""
    seq = seq.upper()
    total = len(seq)
    comp: Dict[str, int] = {}
    for ch in seq:
        comp[ch] = comp.get(ch, 0) + 1
    sorted_comp = sorted(comp.items(), key=lambda kv: -kv[1])
    return {
        "length": total,
        "composition": dict(sorted_comp),
        "unique_residues": len(comp),
        "by_class": side_chain_composition(seq),
        "molecular_weight": sum(AA_BY_CODE[c].molecular_weight for c in seq if c in AA_BY_CODE),
        "mean_hydropathy": (sum(AA_BY_CODE[c].hydropathy for c in seq if c in AA_BY_CODE) / total
                            if total else 0.0),
    }


def rotamer_table(code: str) -> List[Dict[str, object]]:
    aa = get(code)
    return list(aa.rotamers) if aa else []


def rama_table(code: str) -> Dict[str, Tuple[float, float, float, float]]:
    aa = get(code)
    return dict(aa.rama) if aa else dict(RAMA_GENERAL)


def allowed_rama(code: str, phi: float, psi: float) -> bool:
    """判断 (phi, psi) 是否落在该残基的允许区域内。"""
    regions = rama_table(code)
    for phi_min, phi_max, psi_min, psi_max in regions.values():
        if phi_min <= phi <= phi_max and psi_min <= psi <= psi_max:
            return True
    return False


def rama_penalty(code: str, phi: float, psi: float) -> float:
    """Ramachandran 统计势的简化实现（无序惩罚，单位 kcal/mol）。

    越接近区域中心惩罚越小；落在核心区域外给出较大惩罚。
    """
    regions = rama_table(code)
    best = 5.0
    for name, (phi_min, phi_max, psi_min, psi_max) in regions.items():
        if name == "coil":
            continue
        phi_c = 0.5 * (phi_min + phi_max)
        psi_c = 0.5 * (psi_min + psi_max)
        d_phi = min(abs(phi - phi_c), 180.0 - abs(phi - phi_c))
        d_psi = min(abs(psi - psi_c), 180.0 - abs(psi - psi_c))
        # 宽度取区域半宽，最小 20°
        w_phi = max(20.0, 0.5 * (phi_max - phi_min))
        w_psi = max(20.0, 0.5 * (psi_max - psi_min))
        e = ((d_phi / w_phi) ** 2 + (d_psi / w_psi) ** 2)
        best = min(best, e)
    return round(best, 4)


def ideal_phi_psi(ss: str) -> Tuple[float, float]:
    """理想二级结构对应的 (phi, psi)。"""
    ss = ss.upper()
    if ss.startswith("H"):
        return PHI_PSI_ALPHA
    if ss.startswith("E"):
        return PHI_PSI_BETA
    if ss.startswith("P"):
        return PHI_PSI_PPII
    return (-90.0, 0.0)


def ideal_geometry() -> Dict[str, float]:
    """返回理想键长键角字典（供几何模块使用）。"""
    return {**IDEAL_BOND, **{f"ANGLE_{k}": v for k, v in IDEAL_ANGLE.items()},
            "OMEGA": IDEAL_OMEGA}


def stats() -> Dict[str, object]:
    """数据库统计。"""
    return {
        "standard_count": len(STANDARD_AMINO_ACIDS),
        "nonstandard_count": len(NONSTANDARD_AMINO_ACIDS),
        "total": len(ALL_AMINO_ACIDS),
        "rotamer_total": sum(len(a.rotamers) for a in ALL_AMINO_ACIDS),
        "codons": len(CODON_TABLE),
    }
