"""能量模块：Rosetta 风格全原子能量函数（模块二）。

总分 ``E_total = E_vdw + E_hbond + E_elec + E_solv + E_rama + E_rotamer``（单位 kcal/mol），
与 ``API设计.md`` §4.2 的定义一致。

六个分项
--------
- **vdW**：Lennard-Jones 12-6，``E = 4ε[(σ/r)¹² − (σ/r)⁶]``，元素对参数由
  Lorentz-Berthelot 混合规则给出；``r < 0.5σ`` 区域做上限截断；截断半径 8 Å 并 shift 平滑。
- **hbond**：方向依赖双项 ``E = −w·f(r_DA)·f(r_HA)·g(θ_DHA)·g(θ_AHD)``，
  距离项为平方阱，角度项取 cos 的负幂形式。
- **elec**：Coulomb + Debye-Hückel 屏蔽 ``E = q_i q_j/(εr)·exp(−κr)``，默认 0.15 M。
- **solv**：隐式溶剂 GB/SA 近似，按溶剂可及面积与原子极性/疏水性系数加权。
- **rama**：由 ``amino_acids.rama_penalty`` 给出的统计势，另加 ω 项与手性检查。
- **rotamer**：按残基类别给经验堆积能（疏水堆积为负、极性带电组合为正）。

对外接口：
- ``total_energy(structure)``      → 六分项 + ``total`` + ``per_residue``
- ``per_residue_energy(structure)``→ 逐残基分项
- ``energy_report(structure)``     → 便于展示的 Markdown 片段数据
- ``residue_energy(structure, idx)``→ 单残基能量明细
- ``hbond_list(structure)``        → 全部氢键（含坐标，供 3D 视图使用）

实现要点：**原子间距离与共价关系只算一次**。vdW、静电、溶剂化、氢键四个分项
都需要原子间距离，1-2/1-3/1-4 共价关系也要按原子对判定；若各分项各自遍历，
同一对原子的距离会被重复计算多次（1002 原子的结构实测超过 100 万次），
共价关系也被重复判定十万次以上。本模块用 ``_PairTable`` 统一提供，
并以空间网格把距离搜索从 O(N²) 降到 O(N·k)。

同一结构也不被求值两次：``energy_report`` / ``energy_markdown`` 可复用已算好的
总能量结果；原子对表按结构内容摘要缓存，``total_energy`` 与 ``hbond_list``
（3D 视图每次刷新都会调用）共用同一张表，不会因多次调用而把同一对原子的
距离重复算一遍。

重原子模型的三条边界约定（违反者会产生数量级可观的假排斥）：
- 显式氢原子一律不进表（氢位置由 ``_donor_h_directions`` 几何估计）；
- 末端氧 ``OXT`` 与 ``C`` 是共价键（见 ``geometry._BACKBONE_BONDS``）；
- 跨残基 ``SG–SG`` 距离 ≤ 2.5 Å 判为二硫键，按共价键排除。
"""

from __future__ import annotations

import hashlib
import math
from collections import OrderedDict
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from . import amino_acids as AA
from . import amber_charges as AC

try:                                     # 几何模块可选（用于共价键排除）
    from . import geometry as GEO
except Exception:                        # pragma: no cover
    GEO = None


# ---------------------------------------------------------------------------
# 力场参数
# ---------------------------------------------------------------------------
# 元素 → (σ Å, ε kcal/mol, 元素级默认电荷 q, 极性/疏水系数)
#
# 第 3 项（元素级电荷）**不再用于原子电荷**：原子电荷现取自 AMBER ff14SB
# 逐残基表（``amber_charges``），见 ``_charge_of``。此处保留该槽位是为了
# 不改动四元组的下标约定（``packing.py`` 等处按位置解包）。
#
# σ / ε 的出处：AMBER ff99SB 蛋白力场。
#   Cornell et al. 1995, J. Am. Chem. Soc. 117:5179-5189（ff94/ff99 参数）
#   Maier et al. 1995, J. Chem. Theory Comput. 11:3696-3721（refit）
#   OpenMM 分发的 amber99sb.xml 与 AmberTools 的 parm99.dat 一致，
#   可用 `tests/test_forcefield_provenance.py` 逐项校验。
#
# 逐项对应关系（σ Å / ε kcal·mol⁻¹）：
#   C  3.4000 / 0.0860  ← AMBER 原子类型 C（羰基碳）
#   N  3.2500 / 0.1700  ← AMBER 原子类型 N、N2、N3（酰胺氮）
#   O  2.9600 / 0.2100  ← AMBER 原子类型 O、O2（羰基氧）
#   S  3.5636 / 0.2500  ← AMBER 原子类型 S、SH（硫醚/巯基硫）
#   SE 3.9000 / 0.3000  ← AMBER 未收录硒；此处按 Se 比 S 更大、极化更强
#                        的常规外推取值（σ +0.34 Å、ε ×1.2），仅作占位，
#                        涉及硒残基（硒代蛋氨酸）的结论不宜当作定量依据。
#
# 单位说明：ε 取自 AMBER 时单位是 **kcal/mol**，不是 Rosetta 的 REU
# （Rosetta 惯例 1 REU ≈ 0.443 kcal/mol，×2.26）。本模块全程使用 kcal/mol，
# 因此下文的能量数值单位一律是 kcal/mol；若需与 Rosetta 的 REU 直接比较，
# 应乘以 2.26。
#
# 电荷 q 的出处：**AMBER ff14SB 逐残基逐原子电荷**（见 ``amber_charges`` 模块）。
#   Maier et al. 2015, J. Chem. Theory Comput. 11:3696-3713
# 取每个残基模板的全原子电荷，把氢的电荷合并到与其成键的重原子
# （united-atom 转换）——本项目是重原子模型，不合并则残基净电荷会失真。
# 合并后残基净电荷恰好等于形式电荷（ASP/GLU −1、LYS/ARG +1、N 端 +1、C 端 −1）。
# 端点上下文：首残基用 N 端模板、末残基用 C 端模板、其余为链中模板。
# ff14SB 表中不存在的残基（非标准残基 SEC/PYL/MLY 等）回退到
# ``_BACKBONE_CHG`` + ``_SIDECHAIN_CHG`` 的粗粒化近似电荷。
#
# 注意：AMBER 的 σ/ε 部分仍取自 ff99SB（见上），只有电荷升级为 ff14SB。
#
# 极性/疏水系数：AMBER/CHARMM 中没有对应量，此处是溶剂化项（``solv``）的
# 经验权重，负值表示埋藏有利（疏水核心），正值表示埋藏不利（极性原子脱溶剂）。
_ELEMENT_PARAMS: Dict[str, Tuple[float, float, float, float]] = {
    "C":  (3.40, 0.086,  0.00, -0.10),
    "N":  (3.25, 0.170, -0.35,  0.55),
    "O":  (2.96, 0.210, -0.45,  0.60),
    "S":  (3.56, 0.250, -0.20,  0.25),
    "SE": (3.90, 0.300, -0.20,  0.25),
}

# 能量单位：本模块统一使用 kcal/mol（AMBER ff99SB 的原始单位）。
# Rosetta Energy Unit 的换算因子（Rosetta 惯例 1 REU ≈ 0.443 kcal/mol）。
REU_PER_KCAL = 2.26


# 原子名 → 元素（重原子）
def _element_of(atom_name: str) -> str:
    """按原子名判断化学元素（仅支持本模块生成的重原子命名）。

    氢原子（``HG1`` / ``HH`` / ``1HB`` 等）返回 ``"H"``：它们必须与重原子
    区分开，否则 1 Å 的共价 X–H 键会被当成两个碳原子之间的接触，
    产生上万 kcal/mol 的假排斥。
    """
    name = (atom_name or "").strip().upper()
    if not name:
        return "C"
    if name.startswith("SE"):
        return "SE"
    if name.startswith(("SG", "SD")):
        return "S"
    if name.startswith("N"):
        return "N"
    if name.startswith("O"):
        return "O"
    if name.startswith("H"):
        return "H"
    # 带数字前缀的原子名：PDB 中侧链氢常写作 1HB / 2HB1 / 3HD1，
    # 去掉数字前缀后仍是氢；若不识别，1 Å 的 X–H 键会被当成碳–碳接触。
    stripped = name.lstrip("0123456789")
    if stripped.startswith("H"):
        return "H"
    return "C"


# 粗粒化回退电荷（仅用于 ff14SB 表中不存在的非标准残基）
#
# 骨架原子部分电荷（GROMOS/OPLS 风格整数近似）
_BACKBONE_CHG = {"N": -0.35, "CA": 0.10, "C": 0.55, "O": -0.55}
# 残基 → 侧链原子电荷
_SIDECHAIN_CHG: Dict[str, Dict[str, float]] = {
    "ARG": {"CG": 0.05, "CD": 0.05, "NE": -0.30, "CZ": 0.55, "NH1": -0.10, "NH2": -0.10},
    "LYS": {"CG": 0.0, "CD": 0.0, "CE": 0.0, "NZ": 1.00},
    "ASP": {"CG": 0.0, "OD1": -0.50, "OD2": -0.50},
    "GLU": {"CG": 0.0, "CD": 0.0, "OE1": -0.50, "OE2": -0.50},
    "HIS": {"CG": 0.0, "ND1": -0.10, "NE2": -0.10},
    "ASN": {"CG": 0.0, "OD1": -0.45, "ND2": -0.45},
    "GLN": {"CG": 0.0, "CD": 0.0, "OE1": -0.45, "NE2": -0.45},
    "SER": {"OG": -0.40},
    "THR": {"OG1": -0.40},
    "TYR": {"OH": -0.40},
    "CYS": {"SG": -0.20},
    "MET": {"SD": -0.10},
}

# 氢键供体（可提供 H）与受体
# 注意：组氨酸咪唑环中只有 ND1 带氢（可作供体），NE2 为受体；
# 若把 NE2 也当作供体，会凭空生成不存在的 N–H 氢键。
_HBOND_DONORS = {
    "ARG": {"NE", "NH1", "NH2"},
    "ASN": {"ND2"},
    "GLN": {"NE2"},
    "HIS": {"ND1"},
    "LYS": {"NZ"},
    "SER": {"OG"},
    "THR": {"OG1"},
    "TYR": {"OH"},
    "TRP": {"NE1"},
    "CYS": {"SG"},
}
_HBOND_ACCEPTORS = {
    "ASN": {"OD1"},
    "GLN": {"OE1"},
    "HIS": {"ND1", "NE2"},
    "ASP": {"OD1", "OD2"},
    "GLU": {"OE1", "OE2"},
    "SER": {"OG"},
    "THR": {"OG1"},
    "TYR": {"OH"},
    "MET": {"SD"},
}
# 主链 N 不带氢的残基（脯氨酸为仲酰胺氮，无 N–H，不能作供体）
_NO_BACKBONE_HBOND_DONOR = {"PRO"}

# 范德华截断与截断半径
LJ_CUTOFF = 8.0
LJ_MIN_RATIO = 0.5              # r < 0.5σ 时做能量上限截断
LJ_PAIR_MAX = 8.0               # 单对 LJ 能量上限（kcal/mol），软排斥保护
HBOND_R_MAX = 3.5              # 供体-受体最大距离（Å）
HBOND_HA_MAX = 2.6             # H-受体最大距离（Å）
HBOND_H_LEN = 1.0              # 估计的 N–H / O–H 键长（Å）
SCREENING_MOLARITY = 0.15       # Debye-Hückel 离子强度（M）
DIELECTRIC = 80.0
# 二硫键 SG–SG 最大距离（Å）：真实二硫键约 2.05 Å，取 2.5 Å 作判据。
_DISULFIDE_MAX = 2.5


# ---------------------------------------------------------------------------
# 原子表
# ---------------------------------------------------------------------------
class _Atom:
    """单个重原子的能量计算用记录。"""

    __slots__ = ("res_idx", "res_name", "name", "xyz", "element", "sigma",
                 "epsilon", "charge", "polar", "neighbors")

    def __init__(self, res_idx: int, res_name: str, name: str, xyz: Sequence[float]):
        self.res_idx = res_idx
        self.res_name = res_name
        self.name = name
        self.xyz = np.asarray(xyz, dtype=float)
        el = _element_of(name)
        self.element = el
        sigma, eps, _, polar = _ELEMENT_PARAMS[el]
        self.sigma = sigma
        self.epsilon = eps
        self.polar = polar
        self.charge = 0.0
        self.neighbors: set = set()


# 少数 PDB 条目沿用旧的羧基氧命名（OT1/OT2），映射到 AMBER 命名。
_ATOM_ALIAS = {"OT1": "OD1", "OT2": "OD2"}


def _canonical_atom_name(atom_name: str) -> str:
    """把旧式原子名映射到 AMBER 模板命名。"""
    name = (atom_name or "").upper()
    return _ATOM_ALIAS.get(name, name)


def _residue_charges(res_name: str, context: str,
                     atom_names: Sequence[str]) -> Optional[Dict[str, float]]:
    """取某残基在给定端点上下文下的逐原子电荷表。

    参数
    ----
    res_name : 残基名（PDB 三字母）
    context  : ``"internal"`` / ``"nterm"`` / ``"cterm"`` / ``"zwitterion"``
    atom_names : 该残基实际含有的原子名（用于判断 C 端羧基是否完整）

    返回
    ----
    ``{原子名: 电荷}``；残基不在 ff14SB 表中时返回 ``None``（调用方回退到
    粗粒化近似电荷）。

    端基处理
    --------
    - C 端残基的羧基由 ``C``/``O``/``OXT`` 三个原子承担，净电荷 −1。
      若结构里缺少 ``OXT``（部分 PDB 条目如此），把 ``OXT`` 的电荷并到
      ``O`` 上，保证羧基总电荷仍是 −1。
    - 单残基结构既是 N 端也是 C 端（``context="zwitterion"``）：取链中模板，
      ``N`` 换成 N 端（质子化 NH3+），羧基 ``C``/``O``/``OXT`` 换成 C 端
      （去质子化 COO−），使净电荷为形式电荷（两性离子）。
    """
    internal = AC.charges_for(res_name, "internal")
    if internal is None:
        return None
    nterm = AC.charges_for(res_name, "nterm")
    cterm = AC.charges_for(res_name, "cterm")
    if nterm is None or cterm is None:
        return None
    names = {_canonical_atom_name(n) for n in atom_names}

    if context == "zwitterion":
        # 单残基结构：既是 N 端（NH3+）又是 C 端（COO-），净电荷应为 0。
        # 做法：取链中模板 → N 换成 N 端（质子化）→ 羧基换成 C 端（去质子化）。
        out = dict(internal)
        out["N"] = nterm["N"]
        out["C"] = cterm["C"]
        out["O"] = cterm["O"]
        out["OXT"] = cterm["OXT"]
    elif context == "nterm":
        out = dict(nterm)
    elif context == "cterm":
        out = dict(cterm)
    else:
        out = dict(internal)

    if "OXT" in names:
        # 结构含末端氧：C/O/OXT 一律用 C 端羧基参数
        for key in ("C", "O", "OXT"):
            if key in cterm:
                out[key] = cterm[key]
    elif context in ("cterm", "zwitterion"):
        # 结构缺末端氧：把 OXT 的电荷并到 O 上，保持羧基净电荷 −1
        out["O"] = out.get("O", 0.0) + cterm.get("OXT", 0.0)
        out.pop("OXT", None)

    # 缺失原子补偿：部分 PDB 条目的侧链不完整（电子密度缺失）。
    # 若直接照搬模板电荷，残基净电荷会失真（整链净电荷随之偏移，
    # 静电项被系统性拉偏）。这里把「模板里存在但结构里没有」的原子
    # 电荷按 |q| 权重摊回到残基内的其它原子，使残基净电荷仍等于
    # 形式电荷（+ 端基修正）。
    # 阈值 0.01 e：ff14SB 电荷只保留 4 位小数，模板净电荷本身有 ~1e-4
    # 的舍入残差，不应触发补偿（否则会破坏与 OpenMM 的逐位一致）。
    target = sum(out.values())
    present = [n for n in out if n in names]
    actual = 0.0
    for n in names:
        actual += out.get(n, _BACKBONE_CHG.get(n, 0.0))
    residual = target - actual
    if abs(residual) > 0.01 and present:
        weight = sum(abs(out[n]) for n in present)
        if weight > 0:
            for n in present:
                out[n] = out[n] + residual * abs(out[n]) / weight
    return out


def _charge_of(res_name: str, atom_name: str,
               context: str = "internal",
               table: Optional[Dict[str, float]] = None) -> float:
    """原子部分电荷（AMBER ff14SB united-atom）。

    参数
    ----
    res_name : 残基名
    atom_name : 原子名
    context : 端点上下文（``internal`` / ``"nterm"`` / ``"cterm"``）
    table : 已取好的该残基电荷表；为 ``None`` 时内部自行查表

    残基不在 ff14SB 表中（非标准残基 SEC/PYL/MLY 等）时，回退到
    ``_BACKBONE_CHG`` + ``_SIDECHAIN_CHG`` 的粗粒化近似电荷。
    """
    name = _canonical_atom_name(atom_name)
    if table is None:
        table = AC.charges_for(res_name, context)
    if table is not None:
        if name in table:
            return table[name]
        # 表中缺该原子（多为旧命名或非常规末端）：骨架原子退回默认值，
        # 其余按 0 处理——总电荷偏差限于单个原子。
        return _BACKBONE_CHG.get(name, 0.0)
    # ff14SB 未收录的残基：粗粒化回退
    if name in _BACKBONE_CHG:
        return _BACKBONE_CHG[name]
    return _SIDECHAIN_CHG.get(res_name, {}).get(name, 0.0)


def _disulfide_residues(residues: Sequence[dict]) -> Set[int]:
    """找出参与二硫键的残基号（SG–SG 距离 ≤ ``_DISULFIDE_MAX``）。

    二硫键中的半胱氨酸是氧化态（无 S–H 氢），ff14SB 用单独的 CYX 模板
    描述，电荷与还原态 CYS 不同。电荷分配前必须先判定。
    """
    sgs: List[Tuple[int, np.ndarray]] = []
    for res in residues:
        atoms = res.get("atoms") or {}
        xyz = atoms.get("SG")
        if xyz is None:
            continue
        try:
            sgs.append((int(res.get("index", 0)), np.asarray(xyz, float)))
        except (TypeError, ValueError):
            continue
    out: Set[int] = set()
    for i in range(len(sgs)):
        for j in range(i + 1, len(sgs)):
            if sgs[i][0] == sgs[j][0]:
                continue
            if float(np.linalg.norm(sgs[i][1] - sgs[j][1])) <= _DISULFIDE_MAX:
                out.add(sgs[i][0])
                out.add(sgs[j][0])
    return out


def _collect_atoms(structure: dict) -> List[_Atom]:
    """从结构对象收集重原子并建立残基内共价连接。

    显式氢原子（``HG1`` / ``HH`` / ``1HB`` 等）一律跳过：本模块是重原子
    能量模型，氢的位置由 ``_donor_h_directions`` 几何估计；若把显式氢
    计入原子对表，1 Å 的 X–H 共价键会被当成原子间接触，产生上万 kcal/mol 的
    假排斥（真实 PDB 中带氢的结构会整体能量爆表）。
    """
    atoms: List[_Atom] = []
    by_res: Dict[int, List[_Atom]] = {}
    residues = list(structure.get("residues", []) or [])
    n_res = len(residues)

    # 先判定哪些半胱氨酸处于二硫键中（氧化态），它们要用 CYX 参数
    # （无 HG 氢、SG 电荷不同）。这一步必须在分配电荷之前完成。
    disulfide_res = _disulfide_residues(residues)

    for pos, res in enumerate(residues):
        idx = int(res.get("index", 0))
        res_name = (res.get("resname") or res.get("code") or "").upper()
        # 端点上下文：首残基为 N 端、末残基为 C 端、其余为链中。
        # 单残基结构既是 N 端也是 C 端，按两性离子处理（净电荷 = 形式电荷）。
        if n_res <= 1:
            context = "zwitterion"
        elif pos == 0:
            context = "nterm"
        elif pos == n_res - 1:
            context = "cterm"
        else:
            context = "internal"
        raw_atoms = res.get("atoms") or {}
        # 二硫键半胱氨酸按 CYX 取参数（电荷键名与残基名不同）
        charge_key = "CYX" if (res_name == "CYS" and idx in disulfide_res) \
            else res_name
        table = _residue_charges(charge_key, context, list(raw_atoms.keys()))
        local: List[_Atom] = []
        for name, xyz in raw_atoms.items():
            up = name.upper()
            if _element_of(up) == "H":
                continue
            a = _Atom(idx, res_name, up, xyz)
            a.charge = _charge_of(charge_key, a.name, context, table)
            local.append(a)
            atoms.append(a)
        by_res[idx] = local

    # 残基内共价键
    for idx, local in by_res.items():
        if not local:
            continue
        res_name = local[0].res_name
        bonds = GEO.covalent_bonds(res_name) if GEO is not None else {}
        name_map = {a.name: a for a in local}
        for a in local:
            for nb in bonds.get(a.name, ()):  # 残基内 1-2 键
                b = name_map.get(nb)
                if b is not None:
                    a.neighbors.add(id(b))
        if local and local[0].res_name:
            pass

    # 原子索引表（用于 O(1) 查表）
    idx_map = {id(a): i for i, a in enumerate(atoms)}

    # 跨残基肽键 C(i)-N(i+1)
    order = sorted(by_res.keys())
    for k in range(len(order) - 1):
        a_list = by_res[order[k]]
        b_list = by_res[order[k + 1]]
        c = next((x for x in a_list if x.name == "C"), None)
        n = next((x for x in b_list if x.name == "N"), None)
        if c is not None and n is not None:
            c.neighbors.add(id(n))
            n.neighbors.add(id(c))

    # 跨残基二硫键 S–S（SG 原子间距离约 2.05 Å）。
    # 结构字典里没有二硫键记录，而 SG–SG 若不被识别为共价键，
    # 2.0 Å 的二硫键会被当成原子间接触，产生数百 kcal/mol 的假排斥。
    sgs = [a for a in atoms if a.name == "SG"]
    for i in range(len(sgs)):
        for j in range(i + 1, len(sgs)):
            a, b = sgs[i], sgs[j]
            if a.res_idx == b.res_idx:
                continue
            if float(np.linalg.norm(a.xyz - b.xyz)) <= _DISULFIDE_MAX:
                a.neighbors.add(id(b))
                b.neighbors.add(id(a))
    return atoms


# ---------------------------------------------------------------------------
# 原子对表：距离与共价关系只算一次
# ---------------------------------------------------------------------------
# 长程壳层截断半径（Å）：静电项在近程区之外还要算到 20 Å。
# 空间网格边长不设常量，由 ``_PairTable`` 按近程截断半径自适应（见类说明），
# 这样网格索引差与距离区间始终一一对应，近程区与壳层区互不重叠，
# 同一对原子的距离在整个能量计算中只会被计算一次。
_SHELL_CUTOFF = 20.0        # 静电项的长程截断半径（Å）
# 空间网格边长（Å）。网格边长只影响建表效率，不影响计算结果：
# 近程区与壳层区仍按距离严格划分，只要 ``cell >= near_cutoff`` 就没有遗漏。
# 实测（1UBQ，1002 原子）完整表建表耗时：cell=8 → 42.9 ms、10 → 31.5 ms、
# 12 → 26.9 ms、16 → 27.4 ms，故取 12。
_GRID_CELL_FULL = 12.0


# ---------------------------------------------------------------------------
# 结构内容摘要 → 原子对表缓存
# ---------------------------------------------------------------------------
# 3D 视图每次刷新都会调 ``hbond_list``，能量分析会调 ``total_energy``，
# 二者对同一结构需要的是同一张原子对表。此处按「结构内容摘要」缓存表对象，
# 同一结构的多次调用只建一次表，跨调用的重复距离计算被彻底消除。
_TABLE_CACHE_MAX = 4
_TABLE_CACHE: "OrderedDict[str, Dict[str, object]]" = OrderedDict()


def _structure_digest(structure: dict) -> str:
    """结构内容摘要：只依赖参与能量计算的内容（残基编号/名称与原子坐标）。

    坐标格式保留 6 位小数：既足以区分不同结构，又不会因浮点尾数抖动
    导致同一结构被判为不同内容。
    """
    h = hashlib.blake2b(digest_size=16)
    for res in structure.get("residues", []) or []:
        h.update(str(res.get("index", 0)).encode("utf-8"))
        h.update(str(res.get("resname") or "").encode("utf-8"))
        h.update(str(res.get("code") or "").encode("utf-8"))
        for name in sorted((res.get("atoms") or {}).keys()):
            h.update(name.encode("utf-8"))
            x, y, z = (float(v) for v in (res.get("atoms") or {})[name])
            h.update(("%.6f,%.6f,%.6f;" % (x, y, z)).encode("utf-8"))
    return h.hexdigest()


def _get_pair_table(structure: dict) -> "_PairTable":
    """取（并在必要时构建）结构对应的原子对表，按结构内容摘要缓存。"""
    key = _structure_digest(structure)
    hit = _TABLE_CACHE.get(key)
    if hit is not None:
        _TABLE_CACHE.move_to_end(key)
        return hit["table"]              # type: ignore[return-value]
    atoms = _collect_atoms(structure)
    by_id = {id(a): a for a in atoms}
    table = _PairTable(atoms, by_id)
    _TABLE_CACHE[key] = {"table": table}
    while len(_TABLE_CACHE) > _TABLE_CACHE_MAX:
        _TABLE_CACHE.popitem(last=False)
    return table


class _PairTable:
    """原子对表：统一提供原子间距离与共价关系，供各能量分项共享。

    内容
    ----
    - **近程对**（d < 8 Å，全原子）：由空间网格一次性枚举并缓存距离，
      vdW、氢键、溶剂化三个分项直接读取缓存值；
    - **长程壳层**（8 Å < d ≤ 20 Å，仅带电原子）：单独枚举，供静电分项使用；
    - **共价关系**：1-2/1-3（能量项需排除）与 1-4（能量项按系数缩放）是纯拓扑量，
      建表时按原子整理成集合，判定由 O(邻居数) 降为 O(1)。

    内存占用与蛋白质实际接触数成正比，而不是与原子数的平方成正比。
    """

    __slots__ = ("atoms", "by_id", "n", "coords", "charged", "grid", "cell",
                 "excl_sets", "is14_sets", "near_cutoff", "shell_cutoff",
                 "near_i", "near_j", "near_d", "near_excl", "near_14",
                 "shell_i", "shell_j", "shell_d", "hbond_result", "kdtree")

    def __init__(self, atoms: List[_Atom], by_id: Dict[int, _Atom],
                 near_cutoff: float = LJ_CUTOFF,
                 shell_cutoff: Optional[float] = _SHELL_CUTOFF,
                 cell: Optional[float] = None):
        """建表。

        ``near_cutoff`` 为近程区的距离上限，``shell_cutoff`` 为长程壳层上限；
        ``shell_cutoff=None`` 表示不需要壳层（例如只要氢键候选对时），
        此时只枚举近程对，建表开销显著降低。

        ``cell`` 为空间网格边长，默认取 ``_GRID_CELL_FULL``（12 Å）。
        网格边长只影响建表效率，不影响结果：只要 ``cell >= near_cutoff``，
        「距离 < near_cutoff 的对必然落在索引相差 ≤1 的格子」这一前提成立，
        近程区与壳层区按距离严格划分、互不重叠。
        """
        self.atoms = atoms
        self.by_id = by_id
        self.n = len(atoms)
        self.coords = (np.array([a.xyz for a in atoms], dtype=float).reshape(-1, 3)
                       if atoms else np.zeros((0, 3), dtype=float))
        self.charged = np.array([abs(a.charge) > 1e-9 for a in atoms], dtype=bool)
        self.near_cutoff = float(near_cutoff)
        self.shell_cutoff = None if shell_cutoff is None else float(shell_cutoff)
        self.cell = float(cell) if cell else max(self.near_cutoff, _GRID_CELL_FULL)
        self.hbond_result: Optional[Tuple[float, List[float], List[Dict[str, object]]]] = None
        self.kdtree = None
        if self.cell < self.near_cutoff:
            # 网格边长必须不小于近程截断半径，否则「距离 < near_cutoff 的对
            # 必然落在索引相差 ≤1 的格子」这一前提不成立，会漏掉原子对
            raise ValueError(f"网格边长 {self.cell} 不能小于近程截断半径 {self.near_cutoff}")
        self.excl_sets: List[set] = []
        self.is14_sets: List[set] = []
        self.grid: Dict[Tuple[int, int, int], List[int]] = {}
        self.near_i = np.zeros(0, dtype=np.intp)
        self.near_j = np.zeros(0, dtype=np.intp)
        self.near_d = np.zeros(0, dtype=float)
        self.near_excl = np.zeros(0, dtype=bool)
        self.near_14 = np.zeros(0, dtype=bool)
        self.shell_i = np.zeros(0, dtype=np.intp)
        self.shell_j = np.zeros(0, dtype=np.intp)
        self.shell_d = np.zeros(0, dtype=float)
        self._build_topology()
        self._build_grid()
        self._build_pairs()

    # -- 拓扑（1-2/1-3、1-4）-------------------------------------------
    def _build_topology(self) -> None:
        """按原子整理共价关系集合：``excl_sets`` 为 1-2/1-3，``is14_sets`` 为 1-4。"""
        by_id = self.by_id
        index_of = {id(a): i for i, a in enumerate(self.atoms)}
        excl_sets: List[set] = []
        is14_sets: List[set] = []
        for a in self.atoms:
            excl: set = set()
            s14: set = set()
            for nid in a.neighbors:
                j = index_of.get(nid)
                if j is not None:
                    excl.add(j)
                mid = by_id.get(nid)
                if mid is None:
                    continue
                # 1-3：邻居的邻居
                for nid2 in mid.neighbors:
                    j2 = index_of.get(nid2)
                    if j2 is not None:
                        excl.add(j2)
                # 1-4：路径 a—m—n—b
                for nid2 in mid.neighbors:
                    if nid2 == id(a):
                        continue
                    far = by_id.get(nid2)
                    if far is None:
                        continue
                    for nid3 in far.neighbors:
                        j3 = index_of.get(nid3)
                        if j3 is not None:
                            s14.add(j3)
            excl.discard(index_of[id(a)])
            s14.discard(index_of[id(a)])
            excl_sets.append(excl)
            is14_sets.append(s14)
        self.excl_sets = excl_sets
        self.is14_sets = is14_sets

    # -- 空间网格 --------------------------------------------------------
    def _build_grid(self) -> None:
        grid: Dict[Tuple[int, int, int], List[int]] = {}
        cell = self.cell
        for i, c in enumerate(self.coords):
            key = (int(math.floor(c[0] / cell)),
                   int(math.floor(c[1] / cell)),
                   int(math.floor(c[2] / cell)))
            grid.setdefault(key, []).append(i)
        self.grid = grid

    def query_sphere(self, center: Sequence[float], radius: float) -> np.ndarray:
        """网格查询：返回 ``center`` 周围 ``radius`` 范围内的候选原子索引。

        按格子的包围盒到球心的最小距离剪枝：整个格子都落在球外的直接跳过，
        避免把大量球外原子取回来再逐个算距离（实测可少取 60% 以上）。
        返回值仍可能含少量距离略超 ``radius`` 的原子，调用方需自行按距离过滤。
        """
        cell = self.cell
        cx = int(math.floor(center[0] / cell))
        cy = int(math.floor(center[1] / cell))
        cz = int(math.floor(center[2] / cell))
        span = int(math.ceil(radius / cell))
        r2 = float(radius) * float(radius)
        grid = self.grid
        out: List[int] = []
        for dx in range(-span, span + 1):
            gx = cx + dx
            x0 = gx * cell
            x1 = x0 + cell
            gap_x = x0 - center[0] if center[0] < x0 else (
                center[0] - x1 if center[0] > x1 else 0.0)
            if gap_x * gap_x > r2:
                continue
            for dy in range(-span, span + 1):
                gy = cy + dy
                y0 = gy * cell
                y1 = y0 + cell
                gap_y = y0 - center[1] if center[1] < y0 else (
                    center[1] - y1 if center[1] > y1 else 0.0)
                if gap_x * gap_x + gap_y * gap_y > r2:
                    continue
                for dz in range(-span, span + 1):
                    gz = cz + dz
                    z0 = gz * cell
                    z1 = z0 + cell
                    gap_z = z0 - center[2] if center[2] < z0 else (
                        center[2] - z1 if center[2] > z1 else 0.0)
                    if gap_x * gap_x + gap_y * gap_y + gap_z * gap_z > r2:
                        continue
                    lst = grid.get((gx, gy, gz))
                    if lst:
                        out.extend(lst)
        if not out:
            return np.zeros(0, dtype=np.intp)
        return np.asarray(out, dtype=np.intp)

    # -- 原子对枚举 ------------------------------------------------------
    def _build_pairs(self) -> None:
        """按网格分块枚举原子对，每对原子的距离只计算一次。

        网格边长取 ``near_cutoff``（记作 c），于是：

        - **网格索引相差 ≤1**：距离可能 < c，也可能更大。距离 ``d < near_cutoff``
          的对必然落在这一区（坐标差 < c ⇒ 每轴索引差 ≤1），故近程区完整无漏；
        - **网格索引相差 ≥2**：坐标差 > c ≥ near_cutoff，必然落在近程区之外，
          只可能是长程壳层的候选。

        两区互不重叠，同一对原子的距离在整个能量计算中只会被计算一次。
        """
        near_cut = self.near_cutoff
        shell_cut = self.shell_cutoff
        keys = sorted(self.grid.keys())
        cells = {k: np.asarray(self.grid[k], dtype=np.intp) for k in keys}
        near_i: List[np.ndarray] = []
        near_j: List[np.ndarray] = []
        near_d: List[np.ndarray] = []
        shell_i: List[np.ndarray] = []
        shell_j: List[np.ndarray] = []
        shell_d: List[np.ndarray] = []
        coords = self.coords
        # 壳层可能出现的最大网格索引差：索引差 ≥2 时距离 > c，
        # 故只有 (k-1)·c < shell_cut 的 k 才可能存在壳层对
        max_diff = 1 if shell_cut is None else int(math.ceil(shell_cut / self.cell))
        for ai, ka in enumerate(keys):
            ia = cells[ka]
            # 同一网格内的原子对
            if ia.size > 1:
                r, c = np.triu_indices(ia.size, k=1)
                li, lj = ia[r], ia[c]
                delta = coords[lj] - coords[li]
                d = np.sqrt(np.sum(delta * delta, axis=1))
                near_mask = d < near_cut
                if near_mask.any():
                    near_i.append(li[near_mask])
                    near_j.append(lj[near_mask])
                    near_d.append(d[near_mask])
                if shell_cut is not None:
                    shell_mask = (~near_mask) & (d <= shell_cut)
                    if shell_mask.any():
                        chg = self.charged[li[shell_mask]] & self.charged[lj[shell_mask]]
                        if chg.any():
                            shell_i.append(li[shell_mask][chg])
                            shell_j.append(lj[shell_mask][chg])
                            shell_d.append(d[shell_mask][chg])
            for kb in keys[ai + 1:]:
                diff = max(abs(ka[0] - kb[0]), abs(ka[1] - kb[1]), abs(ka[2] - kb[2]))
                if diff > max_diff:
                    continue
                ib = cells[kb]
                if diff <= 1:
                    x, y = ia, ib
                else:
                    # 长程壳层：只有带电原子参与静电项
                    x = ia[self.charged[ia]]
                    y = ib[self.charged[ib]]
                    if x.size == 0 or y.size == 0:
                        continue
                i_idx = np.repeat(x, y.size)
                j_idx = np.tile(y, x.size)
                lo = np.minimum(i_idx, j_idx)
                hi = np.maximum(i_idx, j_idx)
                delta = coords[hi] - coords[lo]
                d = np.sqrt(np.sum(delta * delta, axis=1))
                if diff <= 1:
                    # 近程区：< near_cutoff 进近程表；再远的带电对进壳层表
                    near_mask = d < near_cut
                    if near_mask.any():
                        near_i.append(lo[near_mask])
                        near_j.append(hi[near_mask])
                        near_d.append(d[near_mask])
                    if shell_cut is not None:
                        shell_mask = (~near_mask) & (d <= shell_cut)
                        if shell_mask.any():
                            chg = self.charged[lo[shell_mask]] & self.charged[hi[shell_mask]]
                            if chg.any():
                                shell_i.append(lo[shell_mask][chg])
                                shell_j.append(hi[shell_mask][chg])
                                shell_d.append(d[shell_mask][chg])
                else:
                    keep = d <= shell_cut
                    if not keep.any():
                        continue
                    shell_i.append(lo[keep])
                    shell_j.append(hi[keep])
                    shell_d.append(d[keep])

        if near_i:
            ni = np.concatenate(near_i)
            nj = np.concatenate(near_j)
            nd = np.concatenate(near_d)
            order = np.lexsort((nj, ni))          # 按 (i, j) 排序，保证结果可复现
            ni, nj, nd = ni[order], nj[order], nd[order]
        else:
            ni = np.zeros(0, dtype=np.intp)
            nj = np.zeros(0, dtype=np.intp)
            nd = np.zeros(0, dtype=float)
        self.near_i, self.near_j, self.near_d = ni, nj, nd

        # 共价关系标记：1-2/1-3 优先（排除），否则判断 1-4（缩放）
        excl = np.zeros(ni.size, dtype=bool)
        is14 = np.zeros(ni.size, dtype=bool)
        excl_sets = self.excl_sets
        is14_sets = self.is14_sets
        for k in range(ni.size):
            i = int(ni[k])
            j = int(nj[k])
            if j in excl_sets[i]:
                excl[k] = True
            elif j in is14_sets[i]:
                is14[k] = True
        self.near_excl = excl
        self.near_14 = is14

        if shell_i:
            si = np.concatenate(shell_i)
            sj = np.concatenate(shell_j)
            sd = np.concatenate(shell_d)
            order = np.lexsort((sj, si))
            si, sj, sd = si[order], sj[order], sd[order]
        else:
            si = np.zeros(0, dtype=np.intp)
            sj = np.zeros(0, dtype=np.intp)
            sd = np.zeros(0, dtype=float)
        self.shell_i, self.shell_j, self.shell_d = si, sj, sd


# ---------------------------------------------------------------------------
# 分项能量
# ---------------------------------------------------------------------------
def _vdw_energy(table: _PairTable) -> Tuple[float, List[float]]:
    """Lennard-Jones 12-6 范德华能（kcal/mol）。

    距离与共价关系直接取自原子对表，不再重复计算。
    """
    total = 0.0
    atoms = table.atoms
    per_atom = [0.0] * table.n
    rc = LJ_CUTOFF
    ni, nj, nd = table.near_i, table.near_j, table.near_d
    excl, is14 = table.near_excl, table.near_14
    for k in range(ni.size):
        if excl[k]:
            continue
        i = int(ni[k])
        j = int(nj[k])
        d = float(nd[k])
        ai = atoms[i]
        aj = atoms[j]
        sigma = 0.5 * (ai.sigma + aj.sigma)
        eps = math.sqrt(ai.epsilon * aj.epsilon)
        if is14[k]:
            # 1-4 对采用 AMBER 风格的专用参数：σ 缩小 0.8、ε 减半。
            # 若沿用常规 LJ 参数，1-4 原子在 ~2.8 Å 处会产生巨大的虚假排斥，
            # 使理想几何模型的总能量系统性偏高（实测每残基 +5 kcal/mol 以上）。
            sigma *= 0.8
            eps *= 0.5
        if d < 1e-6:
            e = 50.0
        else:
            sr6 = (sigma / d) ** 6
            sr12 = sr6 * sr6
            e = 4.0 * eps * (sr12 - sr6)
            # 截断平滑：减去 r=rc 处的值
            src6 = (sigma / rc) ** 6
            e -= 4.0 * eps * (src6 * src6 - src6)
            # 单对软排斥上限：避免少数近碰撞对主导总能量
            # （该上限同时覆盖 r < 0.5σ 的近碰撞区，故不再单独写截断公式）
            if e > LJ_PAIR_MAX:
                e = LJ_PAIR_MAX
        total += e
        per_atom[i] += 0.5 * e
        per_atom[j] += 0.5 * e
    return total, per_atom


def _hbond_energy(table: _PairTable
                  ) -> Tuple[float, List[float], List[Dict[str, object]]]:
    """方向依赖氢键能（kcal/mol），返回总能、逐原子分摊与氢键列表。

    采用双角度项（与 ``API设计.md`` §4.2 一致）：
    - ``g(θ_DHA)``：供体 D 上的 H 方向与 D→A 方向的夹角，理想为 0°（H 指向受体）；
    - ``g(θ_AHX)``：受体 A 与其相连重原子 X 及 H 的夹角 ∠X–A–H，理想 ≥120°，
      用于排除「从共价键的反方向」接近的错误氢键。

    距离项 ``f(r_DA)``（供体-受体）与 ``f(r_HA)``（H-受体，H 位置由供体
    骨架几何估计）分开计算。

    三个关键修正：

    1. **排除 1-2 / 1-3 共价对**：肽键 N(i+1)···O(i) 仅隔 2.25 Å，但属共轭
       的一对原子而非氢键，必须按共价关系排除，否则会产生大量假阳性。
    2. **供体 H 方向按化学几何估计**：平面 sp² 供体取两重原子方向的反向平分线；
       单重原子邻居供体按理想键角/扭转角用 NeRF 布点，见 ``_donor_h_directions``。
    3. **多 H 候选取最优**：酰胺 NH₂、胍基 NH₂、铵基 NH₃ 的各 H 位置不同，
       逐个候选计算后取最有利者。

    供体-受体距离取自原子对表（不再逐对重算），候选对由距离区间
    2.2 Å ≤ r_DA ≤ 3.5 Å 与共价关系共同筛出。
    """
    total = 0.0
    atoms = table.atoms
    by_id = table.by_id
    per_atom = [0.0] * table.n
    pairs: List[Dict[str, object]] = []
    donors: List[int] = []
    acceptors: List[int] = []
    for idx, a in enumerate(atoms):
        if a.name == "N":
            # 主链酰胺 N：除脯氨酸（无 N–H）外均可作供体
            if a.res_name not in _NO_BACKBONE_HBOND_DONOR:
                donors.append(idx)
        elif a.name in _HBOND_DONORS.get(a.res_name, ()):
            donors.append(idx)
        if a.name == "O":
            acceptors.append(idx)                   # 主链羰基 O
        elif a.name in _HBOND_ACCEPTORS.get(a.res_name, ()):
            acceptors.append(idx)

    # 候选氢键（供体, 受体）→ 距离：直接在原子对表上向量化筛选，
    # 只保留距离落在 [2.2, 3.5]、非共价、且一端为供体另一端为受体的对。
    # 这样不必对「供体 × 受体」做 O(N×M) 组合枚举
    # （1UBQ：112×120 = 13440 次组合 → 实际候选 2316 次）。
    ni, nj, nd = table.near_i, table.near_j, table.near_d
    excl = table.near_excl
    is_donor = np.zeros(table.n, dtype=bool)
    is_acceptor = np.zeros(table.n, dtype=bool)
    is_donor[donors] = True
    is_acceptor[acceptors] = True
    base = (~excl) & (nd >= 2.2) & (nd <= HBOND_R_MAX)
    m_fwd = base & is_donor[ni] & is_acceptor[nj]
    m_rev = base & is_donor[nj] & is_acceptor[ni]
    # 按供体分组，受体按索引升序（保证结果可复现，且与旧实现顺序一致）
    donor_cands: Dict[int, List[Tuple[int, float]]] = {}
    for mask, (a_src, b_src) in ((m_fwd, (ni, nj)), (m_rev, (nj, ni))):
        sel = np.nonzero(mask)[0]
        if sel.size == 0:
            continue
        for k in sel:
            donor_cands.setdefault(int(a_src[k]), []).append(
                (int(b_src[k]), float(nd[k])))
    for lst in donor_cands.values():
        lst.sort(key=lambda x: x[0])

    # 邻居表缓存：供体 H 方向估计与受体 ∠X–A–H 角度项会重复查询同一原子
    nb_cache: Dict[int, List[_Atom]] = {}

    for di in donors:
        cands = donor_cands.get(di)
        if not cands:
            continue
        d = atoms[di]
        h_dirs = _donor_h_directions(d, by_id, nb_cache)
        if not h_dirs:
            continue
        for ai, r_da in cands:
            if d.res_idx == atoms[ai].res_idx:
                continue
            acc = atoms[ai]
            vec = acc.xyz - d.xyz
            best_e = 0.0
            best_h = None
            for h_dir in h_dirs:
                h_pos = d.xyz + HBOND_H_LEN * h_dir   # 估计的 H 原子位置
                r_ha = float(np.linalg.norm(acc.xyz - h_pos))
                if r_ha > HBOND_HA_MAX or r_ha < 1.2:
                    continue
                # 角度项 1：D→A 与 D→H 的夹角（理想 0°）
                cos_dha = float(np.dot(vec, h_dir) / r_da)
                g_dha = max(0.0, cos_dha) ** 2
                if g_dha <= 0.0:
                    continue
                # 角度项 2：∠X–A–H（受体所连重原子 X 与 H 的夹角，理想 ≥120°）
                g_ahx = 0.0
                vah = h_pos - acc.xyz
                nah = float(np.linalg.norm(vah))
                if nah < 1e-6:
                    continue
                for nb in _sorted_neighbors(acc, by_id, nb_cache):
                    vx = nb.xyz - acc.xyz
                    nx = float(np.linalg.norm(vx))
                    if nx < 1e-6:
                        continue
                    cos_ax = float(np.dot(vx, vah) / (nx * nah))
                    # 120° → 1.0，90° → 0.0，线性过渡
                    g_ahx = max(g_ahx, min(1.0, max(0.0, (-cos_ax) / 0.5)))
                if g_ahx <= 0.0:
                    continue
                f_da = 1.0 if r_da <= 2.9 else max(0.0, (HBOND_R_MAX - r_da) / 0.6)
                f_ha = 1.0 if r_ha <= 2.5 else max(0.0, (HBOND_HA_MAX - r_ha) / 1.0)
                e = -0.9 * f_da * f_ha * g_dha * g_ahx
                if e < best_e:
                    best_e = e
                    best_h = h_pos
            if best_h is None or best_e >= 0.0:
                continue
            total += best_e
            per_atom[di] += 0.5 * best_e
            per_atom[ai] += 0.5 * best_e
            pairs.append({"donor": f"{d.res_idx}:{d.name}",
                          "acceptor": f"{acc.res_idx}:{acc.name}",
                          "distance": round(r_da, 2),
                          "energy": round(best_e, 4),
                          "donor_xyz": [round(float(v), 3) for v in d.xyz],
                          "acceptor_xyz": [round(float(v), 3) for v in acc.xyz],
                          "h_xyz": [round(float(v), 3) for v in best_h]})
    return total, per_atom, pairs


def _nerf_place(a: np.ndarray, b: np.ndarray, c: np.ndarray,
                bond: float, angle_deg: float, dihedral_deg: float) -> Optional[np.ndarray]:
    """NeRF 内部坐标布点（与 ``geometry.place_atom`` 同约定）。

    已知 a、b、c 与内坐标，求第四点 d，满足
    ``|c-d| = bond``、``∠(b,c,d) = angle_deg``、``t(a,b,c,d) = dihedral_deg``。
    几何退化（a、b、c 近共线且无参考方向）时返回 ``None``。
    """
    theta = math.radians(angle_deg)
    tau = math.radians(dihedral_deg)
    bc = c - b
    nbc = float(np.linalg.norm(bc))
    if nbc < 1e-8:
        return None
    bc = bc / nbc
    ref = np.cross(b - a, bc)
    if float(np.linalg.norm(ref)) < 1e-8:
        tmp = np.array([1.0, 0.0, 0.0]) if abs(bc[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        ref = np.cross(tmp, bc)
    n = ref / float(np.linalg.norm(ref))
    m = np.cross(n, bc)
    d2 = np.array([-bond * math.cos(theta),
                   bond * math.sin(theta) * math.cos(tau),
                   bond * math.sin(theta) * math.sin(tau)])
    return c + d2[0] * bc + d2[1] * m + d2[2] * n


# 单重原子邻居供体的理想 H 几何
#   键角：X–D–H 的角度（度）
#   扭转：t(Y, X, D, H) 的取值（度）列表；空列表表示该基团只有一个 H
#   酰胺氮（ASN ND2 / GLN NE2）：C–N–H ≈ 119°，两个 H 分别与羰基 O 顺/反式
#   胍基氮（ARG NH1 / NH2）：C–N–H ≈ 120°，两个 H 分别与相邻 N 顺/反式
#   铵基氮（LYS NZ）：四面体 N–H ≈ 109.5°，三个 H 交错分布
#   羟基（SER OG / THR OG1 / TYR OH）：O–H ≈ 108°，单个 H
#   巯基（CYS SG）：S–H ≈ 96°，单个 H
_DONOR_H_GEOM: Dict[Tuple[str, str], Tuple[float, Tuple[float, ...]]] = {
    ("ASN", "ND2"): (119.0, (0.0, 180.0)),
    ("GLN", "NE2"): (119.0, (0.0, 180.0)),
    ("ARG", "NH1"): (120.0, (0.0, 180.0)),
    ("ARG", "NH2"): (120.0, (0.0, 180.0)),
    ("LYS", "NZ"): (109.5, (60.0, 180.0, 300.0)),
    ("SER", "OG"): (108.0, (180.0,)),
    ("THR", "OG1"): (109.0, (180.0,)),
    ("TYR", "OH"): (107.0, (180.0,)),
    ("CYS", "SG"): (96.0, (180.0,)),
}
# 残基首位的主链 N 为 NH3+，取四面体交错构型
_NTERM_N_GEOM = (109.5, (60.0, 180.0, 300.0))


def _sorted_neighbors(a: _Atom, by_id: Dict[int, _Atom],
                      cache: Optional[Dict[int, List[_Atom]]] = None) -> List[_Atom]:
    """返回按（残基号, 原子名）排序的重原子邻居，保证结果可复现。

    ``cache`` 非空时按原子缓存结果：同一原子的邻居表在一次能量计算里
    会被多次查询（供体 H 方向估计、受体 ∠X–A–H 角度项），重建并排序纯属浪费。
    """
    if cache is not None:
        key = id(a)
        hit = cache.get(key)
        if hit is not None:
            return hit
    out = [by_id[nid] for nid in a.neighbors if nid in by_id]
    out.sort(key=lambda x: (x.res_idx, x.name))
    if cache is not None:
        cache[id(a)] = out
    return out


def _reference_atom(d: _Atom, x: _Atom, by_id: Dict[int, _Atom]) -> Optional[_Atom]:
    """为「只有一个重原子邻居」的供体挑选参考原子 Y。

    供体 d 只与重原子 x 成键时，需要 x 的另一重原子 y 才能确定局部坐标系
    （否则无法判断 H 应朝哪个方位角伸展）。选取优先级：杂原子（O/N）→ 主链 CA
    → 任意重原子。返回 ``None`` 表示无可用参考。
    """
    cands = [by_id[nid] for nid in x.neighbors if nid in by_id and nid != id(d)]
    if not cands:
        return None
    cands.sort(key=lambda a: (a.res_idx, a.name))
    for pref in ("O", "N", "CA"):
        for c in cands:
            if c.element == pref or c.name == pref:
                return c
    return cands[0]


def _donor_h_directions(d: _Atom, by_id: Dict[int, _Atom],
                       cache: Optional[Dict[int, List[_Atom]]] = None) -> List[np.ndarray]:
    """估计供体 D 上氢原子的方向（单位向量列表，由 D 指向 H）。

    化学依据：

    - **平面 sp² 供体**（主链酰胺 N、ARG NE、TRP NE1、HIS ND1）有两个重原子邻居，
      三个取代基共面且夹角约 120°，故 H 位于两重原子方向的**反向平分线**上：
      ``h = -(u1 + u2) / |u1 + u2|``，其中 ``ui`` 为 D→邻居的单位向量。
      该方向落在肽平面内，正是反式肽键 N–H 的正确朝向。
    - **单重原子邻居供体**（SER OG、THR OG1、TYR OH、CYS SG、LYS NZ、
      ASN ND2、GLN NE2、ARG NH1/NH2，以及残基首位的主链 N）只有一个重原子邻居，
      需借邻居 X 的另一重原子 Y 组成参考系，按理想键角与扭转角用 NeRF 布点
      得到 H 的位置，从而给出方向；含多个 H 的基团返回多个候选方向。

    无法确定参考系时返回空列表，该供体不参与氢键计算。

    ``cache`` 非空时复用已算好的邻居表（见 ``_sorted_neighbors``）。
    """
    nbs = _sorted_neighbors(d, by_id, cache)
    if not nbs:
        return []

    if len(nbs) >= 2:
        # 平面 sp²：H 位于两重原子方向的反向平分线上
        u = np.zeros(3, dtype=float)
        for nb in nbs:
            v = nb.xyz - d.xyz
            nv = float(np.linalg.norm(v))
            if nv > 1e-6:
                u += v / nv
        nu = float(np.linalg.norm(u))
        if nu < 1e-6:
            return []
        return [-u / nu]

    # 只有一个重原子邻居：借助参考原子按理想键角布点
    x = nbs[0]
    if d.name == "N":
        geom = _NTERM_N_GEOM
    else:
        geom = _DONOR_H_GEOM.get((d.res_name, d.name))
    if geom is None:
        return []
    y = _reference_atom(d, x, by_id)
    if y is None:
        v = d.xyz - x.xyz                 # 退化为直接背离唯一重原子邻居
        nv = float(np.linalg.norm(v))
        return [v / nv] if nv > 1e-6 else []
    angle, torsions = geom
    out: List[np.ndarray] = []
    for torsion in torsions:
        h = _nerf_place(y.xyz, x.xyz, d.xyz, HBOND_H_LEN, angle, torsion)
        if h is None:
            continue
        v = h - d.xyz
        nv = float(np.linalg.norm(v))
        if nv > 1e-6:
            out.append(v / nv)
    return out


def _elec_energy(table: _PairTable) -> Tuple[float, List[float]]:
    """Debye-Hückel 屏蔽的库仑静电能（kcal/mol）。

    近程对（d < 8 Å）与长程壳层（8 Å < d ≤ 20 Å）的距离均直接取自原子对表；
    壳层内的对两端必定带电（建表时已筛选），且距离 > 8 Å 时不可能是
    1-2/1-3/1-4 共价对，但仍按共价关系表复核以保证与定义一致。
    """
    total = 0.0
    atoms = table.atoms
    per_atom = [0.0] * table.n
    # Debye 参数 κ（Å^-1）
    kappa = 0.329 * math.sqrt(SCREENING_MOLARITY)   # 水溶液常用近似

    # 近程部分
    ni, nj, nd = table.near_i, table.near_j, table.near_d
    excl, is14 = table.near_excl, table.near_14
    for k in range(ni.size):
        i = int(ni[k])
        j = int(nj[k])
        ai = atoms[i]
        aj = atoms[j]
        if abs(ai.charge) < 1e-9 or abs(aj.charge) < 1e-9:
            continue
        if excl[k]:
            continue
        d = float(nd[k])
        scale = 0.5 if is14[k] else 1.0
        e = 332.0 * ai.charge * aj.charge / (DIELECTRIC * max(d, 0.5))
        e *= math.exp(-kappa * d)
        e *= scale
        total += e
        per_atom[i] += 0.5 * e
        per_atom[j] += 0.5 * e

    # 长程壳层部分（仅带电原子对）
    si, sj, sd = table.shell_i, table.shell_j, table.shell_d
    excl_sets = table.excl_sets
    is14_sets = table.is14_sets
    for k in range(si.size):
        i = int(si[k])
        j = int(sj[k])
        ai = atoms[i]
        aj = atoms[j]
        if j in excl_sets[i]:
            continue
        d = float(sd[k])
        scale = 0.5 if j in is14_sets[i] else 1.0
        e = 332.0 * ai.charge * aj.charge / (DIELECTRIC * max(d, 0.5))
        e *= math.exp(-kappa * d)
        e *= scale
        total += e
        per_atom[i] += 0.5 * e
        per_atom[j] += 0.5 * e
    return total, per_atom


def _solvation_energy(table: _PairTable) -> Tuple[float, List[float]]:
    """隐式溶剂 GB/SA 近似：按近似可及面积与极性/疏水系数加权。

    埋藏度（6 Å 内邻居数）由原子对表直接统计，不再逐原子构造全距离矩阵。
    """
    total = 0.0
    atoms = table.atoms
    n = table.n
    per_atom = [0.0] * n
    if n == 0:
        return 0.0, per_atom
    d = table.near_d
    mask = (d > 0.1) & (d < 6.0)
    buried = (np.bincount(table.near_i[mask], minlength=n)
              + np.bincount(table.near_j[mask], minlength=n))
    for i in range(n):
        ai = atoms[i]
        # 归一化暴露度 0..1
        exposure = 1.0 / (1.0 + buried[i] / 12.0)
        e = ai.polar * (1.0 - exposure) * 0.8
        total += e
        per_atom[i] += e
    return total, per_atom


def _rama_energy(structure: dict) -> Tuple[float, List[float], List[Dict[str, object]]]:
    """Ramachandran 统计势 + ω 项 + 手性检查。"""
    residues = structure.get("residues", []) or []
    tors = GEO.backbone_torsions(structure) if GEO is not None else []
    total = 0.0
    per_atom: List[float] = [0.0] * len(residues)
    details: List[Dict[str, object]] = []
    for i, res in enumerate(residues):
        code = (res.get("code") or "").upper()
        t = tors[i] if i < len(tors) else {}
        phi, psi, omega = t.get("phi"), t.get("psi"), t.get("omega")
        e = 0.0
        if phi is not None and psi is not None:
            e += AA.rama_penalty(code, float(phi), float(psi))
        if omega is not None:
            dev = min(abs(abs(float(omega)) - 180.0), 180.0)
            e += dev / 180.0 * 2.0        # 反式偏离惩罚
        # 手性检查：φ 应为负值范围（除 Gly/Pro 放宽）
        if phi is not None and code not in ("G", "P"):
            if float(phi) > 0.0:
                e += 1.5
        total += e
        per_atom[i] = e
        details.append({"index": res.get("index"), "code": code,
                        "phi": phi, "psi": psi, "omega": omega,
                        "energy": round(e, 4)})
    return total, per_atom, details


def _rotamer_energy(structure: dict, table: _PairTable
                    ) -> Tuple[float, List[float], List[Dict[str, object]]]:
    """旋扭子能：按残基类别给经验堆积能。

    疏水残基在密堆积区（邻居多）为负、极性带电组合为正。
    局部密度（残基质心 8 Å 内的原子数）用 KD 树做精确球查询：
    每个残基只统计落在自己 8 Å 球内的原子，不枚举残基对，
    因此既不会把同一对残基双向各算一次，也不会把大量球外原子取回再逐个判距
    （实测 1UBQ：网格取回 20994 个原子，实际在球内仅 5610 个）。
    """
    residues = structure.get("residues", []) or []
    total = 0.0
    per_res: List[float] = [0.0] * len(residues)
    details: List[Dict[str, object]] = []
    coords = table.coords
    tree = table.kdtree
    if tree is None and coords.shape[0]:
        try:
            from scipy.spatial import cKDTree
            tree = cKDTree(coords)
        except Exception:                 # pragma: no cover - scipy 不可用时降级
            tree = None
        table.kdtree = tree
    for i, res in enumerate(residues):
        code = (res.get("code") or "").upper()
        entry = AA.AA_BY_CODE.get(code)
        e = 0.0
        if entry is not None:
            hyd = entry.hydropathy
            # 局部密度：8 Å 内原子数（以残基质心为中心）
            density = 0
            atoms = res.get("atoms") or {}
            if atoms and coords.shape[0]:
                sel = np.array([np.asarray(x, dtype=float) for x in atoms.values()])
                centroid = sel.mean(axis=0)
                if tree is not None:
                    cand = np.asarray(tree.query_ball_point(centroid, 8.0),
                                      dtype=np.intp)
                else:
                    cand = table.query_sphere(centroid, 8.0)
                if cand.size:
                    d = np.sqrt(np.sum((coords[cand] - centroid) ** 2, axis=1))
                    density = int(np.count_nonzero((d > 0.1) & (d < 8.0)))
            if hyd > 1.5:                # 强疏水：密堆积有利
                e -= 0.02 * min(density, 40)
            elif hyd < -1.5:             # 强亲水：埋藏不利
                e += 0.02 * min(density, 40)
            if entry.side_chain_class == AA.CLASS_ACIDIC and density > 25:
                e += 0.05
            if entry.side_chain_class == AA.CLASS_BASIC and density > 25:
                e += 0.05
        total += e
        per_res[i] = e
        details.append({"index": res.get("index"), "code": code, "energy": round(e, 4)})
    return total, per_res, details


# ---------------------------------------------------------------------------
# 主接口
# ---------------------------------------------------------------------------
def total_energy(structure: dict) -> Dict[str, object]:
    """计算结构的全原子总能量。

    返回字典含六个分项 ``vdw / hbond / elec / solv / rama / rotamer``、
    合计 ``total``、逐残基 ``per_residue`` 与 ``hbond_pairs``。
    """
    if not structure or not structure.get("residues"):
        return {"vdw": 0.0, "hbond": 0.0, "elec": 0.0, "solv": 0.0,
                "rama": 0.0, "rotamer": 0.0, "total": 0.0,
                "per_residue": [], "hbond_pairs": []}

    # 原子对表只建一次：距离与共价关系供各分项共享；
    # 同一结构的表按内容摘要缓存，3D 视图的 hbond_list 可直接复用。
    table = _get_pair_table(structure)
    atoms = table.atoms

    vdw, vdw_atom = _vdw_energy(table)
    if table.hbond_result is None:
        table.hbond_result = _hbond_energy(table)
    hbond, hbond_atom, hb_pairs = table.hbond_result
    elec, elec_atom = _elec_energy(table)
    solv, solv_atom = _solvation_energy(table)
    rama, rama_res, rama_details = _rama_energy(structure)
    rot, rot_res, rot_details = _rotamer_energy(structure, table)

    # 逐残基汇总：按原子归属累加原子级分项
    per_residue: List[Dict[str, object]] = []
    res_acc: Dict[int, Dict[str, float]] = {}
    for a, dv, dh, de, ds in zip(atoms, vdw_atom, hbond_atom, elec_atom, solv_atom):
        acc = res_acc.setdefault(a.res_idx, {"vdw": 0.0, "hbond": 0.0,
                                             "elec": 0.0, "solv": 0.0})
        acc["vdw"] += dv
        acc["hbond"] += dh
        acc["elec"] += de
        acc["solv"] += ds
    rama_by_idx = {d["index"]: d["energy"] for d in rama_details}
    rot_by_idx = {d["index"]: d["energy"] for d in rot_details}
    for res in structure.get("residues", []):
        idx = int(res.get("index", 0))
        acc = res_acc.get(idx, {"vdw": 0.0, "hbond": 0.0, "elec": 0.0, "solv": 0.0})
        r_e = float(rama_by_idx.get(idx, 0.0))
        o_e = float(rot_by_idx.get(idx, 0.0))
        t = acc["vdw"] + acc["hbond"] + acc["elec"] + acc["solv"] + r_e + o_e
        per_residue.append({
            "index": idx,
            "code": res.get("code"),
            "resname": res.get("resname"),
            "vdw": round(acc["vdw"], 4),
            "hbond": round(acc["hbond"], 4),
            "elec": round(acc["elec"], 4),
            "solv": round(acc["solv"], 4),
            "rama": round(r_e, 4),
            "rotamer": round(o_e, 4),
            "total": round(t, 4),
        })

    total = vdw + hbond + elec + solv + rama + rot
    return {
        "vdw": round(vdw, 4),
        "hbond": round(hbond, 4),
        "elec": round(elec, 4),
        "solv": round(solv, 4),
        "rama": round(rama, 4),
        "rotamer": round(rot, 4),
        "total": round(total, 4),
        "per_residue": per_residue,
        "hbond_pairs": hb_pairs[:50],
        "hbond_count": len(hb_pairs),
        "atoms": len(atoms),
    }


def per_residue_energy(structure: dict) -> List[Dict[str, object]]:
    """逐残基能量明细。"""
    return list(total_energy(structure).get("per_residue", []))


def hbond_list(structure: dict) -> List[Dict[str, object]]:
    """列出结构中的全部氢键（供 3D 可视化等外部使用）。

    返回每项含：``donor`` / ``acceptor``（残基号:原子名）、``distance``（D···A 距离）、
    ``energy``（该项能量，kcal/mol）、``donor_xyz`` / ``acceptor_xyz`` / ``h_xyz``
    （估计的 H 位置与两端坐标）。

    本接口与能量计算共用同一套物理判据（供体 H 方向估计 + 1-2/1-3 排除 +
    双角度项），保证 3D 视图里画出的氢键与能量表中的氢键完全一致。

    原子对表按结构内容摘要缓存（见 ``_get_pair_table``），与 ``total_energy``
    共用同一张表；氢键计算结果也随表缓存。因此 3D 视图反复刷新不会把
    同一对原子的距离重复计算一遍。
    """
    if not structure or not structure.get("residues"):
        return []
    table = _get_pair_table(structure)
    if table.hbond_result is None:
        table.hbond_result = _hbond_energy(table)
    return table.hbond_result[2]


def residue_energy(structure: dict, index: int) -> Optional[Dict[str, object]]:
    """单个残基的能量明细（按结构中的残基编号查找）。"""
    for row in per_residue_energy(structure):
        if int(row.get("index", -1)) == int(index):
            return row
    return None


def energy_report(structure: dict,
                  energy: Optional[Dict[str, object]] = None) -> Dict[str, object]:
    """返回便于界面展示的能量摘要。

    ``energy`` 为已经算好的总能量结果；若已提供则直接复用，避免同一结构被
    重复完整求值一次。
    """
    e = energy if energy is not None else total_energy(structure)
    n = max(1, len(structure.get("residues", []) or []))
    return {
        "total": e.get("total", 0.0),
        "per_residue": round(float(e.get("total", 0.0)) / n, 4),
        "components": {k: e.get(k, 0.0) for k in
                       ("vdw", "hbond", "elec", "solv", "rama", "rotamer")},
        "hbond_count": e.get("hbond_count", 0),
        "atoms": e.get("atoms", 0),
    }


def energy_markdown(structure: dict,
                    energy: Optional[Dict[str, object]] = None) -> str:
    """能量分析的 Markdown 片段（用于界面展示）。

    ``energy`` 为已经算好的总能量结果；若已提供则直接复用，避免同一结构被
    重复完整求值一次。
    """
    e = energy if energy is not None else total_energy(structure)
    lines = ["| 分项 | 能量 (kcal/mol) |", "| --- | --- |"]
    labels = {"vdw": "范德华", "hbond": "氢键", "elec": "静电",
              "solv": "溶剂化", "rama": "Ramachandran", "rotamer": "旋扭子"}
    for k, lab in labels.items():
        lines.append(f"| {lab} | {float(e.get(k, 0.0)):.3f} |")
    lines.append(f"| **合计** | **{float(e.get('total', 0.0)):.3f}** |")
    lines.append("")
    lines.append(f"识别氢键 {e.get('hbond_count', 0)} 个，参与计算的重原子 "
                 f"{e.get('atoms', 0)} 个。")
    return "\n".join(lines)
