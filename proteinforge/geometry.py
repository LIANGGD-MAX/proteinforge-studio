"""几何模块（模块二）：NeRF 内部坐标几何、主链与侧链构建、二级结构预测。

对外接口（与 viewer.py / structure_prediction.py / packing.py 的调用约定一致）：

- ``torsion_angle(p0, p1, p2, p3)``          四点二面角（度，IUPAC 约定）
- ``angle_between(p1, p2, p3)``              三点键角（度）
- ``place_atom(a, b, c, bond, angle, dihedral)``  NeRF 内部坐标布点
- ``secondary_structure_guess(seq)``         Chou-Fasman 二级结构预测，返回 H/E/C 串
- ``build_structure(seq, ss=None)``          按理想几何生成结构对象
- ``build_sidechain(atoms, code, chis=None)``由主链 N/CA/C 生成侧链原子
- ``ideal_phi_psi(ss)``                      理想 φ/ψ 角

几何约定由 1CRN / 1UBQ / 1MBO 实测结构标定：

- 肽键反式：``t(N_i, CA_i, C_i, O_i) = psi_i + 180°``
- ``t(N_i, CA_i, C_i, CB_i) = -120°``（L-型氨基酸）
- sp3 分支原子方位角 = 主分支 - 120°（Val/Thr/Ile）或 + 120°（Leu）
- sp2 分支原子（Asp/Asn/Glu/Gln/Arg 末端两支）方位角相差 180°
- 芳环平面包含 CB-CG 轴，χ2 为芳环绕该轴的旋转角
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

from . import amino_acids as AA

# ---------------------------------------------------------------------------
# 理想几何常量（与 amino_acids.IDEAL_* 保持一致）
# ---------------------------------------------------------------------------
BOND_N_CA = 1.458
BOND_CA_C = 1.525
BOND_C_N = 1.329
BOND_C_O = 1.231
BOND_CA_CB = 1.530

ANG_N_CA_C = 111.2
ANG_CA_C_N = 116.2
ANG_C_N_CA = 121.7
ANG_CA_C_O = 120.8
ANG_N_CA_CB = 110.5

OMEGA = 180.0
CB_DIHEDRAL = -120.0          # t(N, CA, C, CB)，L-型氨基酸
# place_atom 的参考框架为 (C, N, CA) 时，使 t(N, CA, C, CB) = -120° 的等效扭转角
CB_NERF_TAU = -117.16333

# 理想 φ/ψ 角（按二级结构类型）
PHI_PSI_IDEAL = {
    "H": (-57.0, -47.0),      # α 螺旋
    "E": (-139.0, 135.0),     # β 折叠
    "C": (-75.0, 145.0),      # 无规卷曲（PPII 型，避开自碰撞）
}


# ---------------------------------------------------------------------------
# 向量工具
# ---------------------------------------------------------------------------
def _sub(a: Sequence[float], b: Sequence[float]) -> Tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _add(a: Sequence[float], b: Sequence[float]) -> Tuple[float, float, float]:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _scale(a: Sequence[float], s: float) -> Tuple[float, float, float]:
    return (a[0] * s, a[1] * s, a[2] * s)


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Sequence[float], b: Sequence[float]) -> Tuple[float, float, float]:
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _norm(a: Sequence[float]) -> float:
    return math.sqrt(_dot(a, a))


def _unit(a: Sequence[float]) -> Tuple[float, float, float]:
    n = _norm(a)
    if n < 1e-12:
        return (0.0, 0.0, 0.0)
    return (a[0] / n, a[1] / n, a[2] / n)


def distance(p1: Sequence[float], p2: Sequence[float]) -> float:
    """两点欧氏距离（Å）。"""
    return _norm(_sub(p1, p2))


# ---------------------------------------------------------------------------
# 角度与二面角
# ---------------------------------------------------------------------------
def torsion_angle(p0: Sequence[float], p1: Sequence[float],
                  p2: Sequence[float], p3: Sequence[float]) -> float:
    """计算四点二面角（度）。

    采用 IUPAC 约定（与 Biopython 一致）：从 p1→p2 轴方向观察，
    p0→p1 与 p2→p3 之间的夹角，右旋为正。返回值范围 (-180, 180]。
    """
    b0 = _scale(_sub(p1, p0), -1.0)
    b1 = _unit(_sub(p2, p1))
    b2 = _sub(p3, p2)
    if _norm(b1) < 1e-12 or _norm(b2) < 1e-12:
        return 0.0
    v = _sub(b0, _scale(b1, _dot(b0, b1)))
    w = _sub(b2, _scale(b1, _dot(b2, b1)))
    x = _dot(v, w)
    y = _dot(_cross(b1, v), w)
    return math.degrees(math.atan2(y, x))


def angle_between(p1: Sequence[float], p2: Sequence[float],
                  p3: Sequence[float]) -> float:
    """三点夹角 p1-p2-p3（度）。"""
    a = _unit(_sub(p1, p2))
    b = _unit(_sub(p3, p2))
    return math.degrees(math.acos(max(-1.0, min(1.0, _dot(a, b)))))


def place_atom(a: Sequence[float], b: Sequence[float], c: Sequence[float],
               bond: float, angle_deg: float, dihedral_deg: float) -> List[float]:
    """NeRF 内部坐标布点。

    已知三点 a、b、c 与内坐标（键长 bond、键角 angle_deg、二面角 dihedral_deg），
    求第四点 d。结果满足 ``t(a, b, c, d) == dihedral_deg``。
    """
    theta = math.radians(angle_deg)
    tau = math.radians(dihedral_deg)
    bc = _unit(_sub(c, b))
    n = _cross(_sub(b, a), bc)
    if _norm(n) < 1e-8:                       # a、b、c 近共线时的退化处理
        tmp = (1.0, 0.0, 0.0) if abs(bc[0]) < 0.9 else (0.0, 1.0, 0.0)
        n = _cross(tmp, bc)
    n = _unit(n)
    m = _cross(n, bc)
    d2 = (-bond * math.cos(theta),
          bond * math.sin(theta) * math.cos(tau),
          bond * math.sin(theta) * math.sin(tau))
    out = [c[i] + d2[0] * bc[i] + d2[1] * m[i] + d2[2] * n[i] for i in range(3)]
    return out


# ---------------------------------------------------------------------------
# 二级结构预测（Chou-Fasman）
# ---------------------------------------------------------------------------
_CF_HELIX = {
    "A": 1.42, "R": 0.98, "N": 0.67, "D": 1.01, "C": 0.70, "Q": 1.11,
    "E": 1.51, "G": 0.57, "H": 1.00, "I": 1.08, "L": 1.21, "K": 1.16,
    "M": 1.45, "F": 1.13, "P": 0.57, "S": 0.77, "T": 0.83, "W": 1.08,
    "Y": 0.69, "V": 1.06,
}
_CF_SHEET = {
    "A": 0.83, "R": 0.93, "N": 0.89, "D": 0.54, "C": 1.19, "Q": 1.10,
    "E": 0.37, "G": 0.75, "H": 0.87, "I": 1.60, "L": 1.30, "K": 0.74,
    "M": 1.05, "F": 1.38, "P": 0.55, "S": 0.75, "T": 1.19, "W": 1.37,
    "Y": 1.47, "V": 1.70,
}

# Chou–Fasman 经典判据阈值：
#   螺旋成核 —— 连续 4 个残基的 Pα 连乘积 ≥ 1.42
#   折叠成核 —— 连续 3 个残基的 Pβ 连乘积 ≥ 1.42
#   延展/终止 —— 相邻残基倾向值 ≥ 1.0 才继续延伸（< 1.0 者为终止残基，
#               如 Pro、Gly、Asn、Ser、Cys）
_CF_HELIX_NUCLEUS = 1.42
_CF_SHEET_NUCLEUS = 1.42
_CF_EXTEND_MIN = 1.0


def secondary_structure_guess(seq: str) -> str:
    """Chou-Fasman 二级结构预测（经典成核—延展规则）。

    返回与输入序列等长的字符串，``H``=螺旋、``E``=折叠、``C``=卷曲。

    与早期版本的区别：旧判据用「4 个残基 Pα 连乘积 > 1.0」，而 Pα 的平均值
    约为 1.0，该条件几乎恒成立，导致几乎所有序列都被判为螺旋（判据形同虚设）。
    现改用原论文的成核阈值 1.42，并显式区分「成核」与「延展」，
    同时要求螺旋片段 ≥4 残基、折叠片段 ≥3 残基。
    """
    seq = (seq or "").upper()
    n = len(seq)
    if n == 0:
        return ""
    pa = [_CF_HELIX.get(c, 1.0) for c in seq]
    pb = [_CF_SHEET.get(c, 1.0) for c in seq]
    out = ["C"] * n

    # --- 螺旋成核与延展 ---
    for i in range(n - 3):
        prod = pa[i] * pa[i + 1] * pa[i + 2] * pa[i + 3]
        if prod < _CF_HELIX_NUCLEUS:
            continue
        lo, hi = i, i + 3
        while lo - 1 >= 0 and pa[lo - 1] >= _CF_EXTEND_MIN:
            lo -= 1
        while hi + 1 < n and pa[hi + 1] >= _CF_EXTEND_MIN:
            hi += 1
        for k in range(lo, hi + 1):
            out[k] = "H"

    # --- 折叠成核与延展（螺旋优先，冲突处不覆盖） ---
    for i in range(n - 2):
        prod = pb[i] * pb[i + 1] * pb[i + 2]
        if prod < _CF_SHEET_NUCLEUS:
            continue
        # 折叠要求两侧残基也是折叠倾向者（对应 β 折叠的疏水交替模式）
        if pb[i] < _CF_EXTEND_MIN or pb[i + 2] < _CF_EXTEND_MIN:
            continue
        lo, hi = i, i + 2
        while lo - 1 >= 0 and pb[lo - 1] >= _CF_EXTEND_MIN:
            lo -= 1
        while hi + 1 < n and pb[hi + 1] >= _CF_EXTEND_MIN:
            hi += 1
        for k in range(lo, hi + 1):
            if out[k] == "C":
                out[k] = "E"

    # --- 片段长度约束 ---
    i = 0
    while i < n:
        j = i
        while j < n and out[j] == out[i]:
            j += 1
        length = j - i
        if out[i] == "H" and length < 4:
            for k in range(i, j):
                out[k] = "C"
        elif out[i] == "E" and length < 3:
            for k in range(i, j):
                out[k] = "C"
        i = j
    return "".join(out)


def ideal_phi_psi(ss: str) -> Tuple[float, float]:
    """按二级结构类型返回理想 φ/ψ 角。"""
    return PHI_PSI_IDEAL.get((ss or "C").upper()[:1], PHI_PSI_IDEAL["C"])


# ---------------------------------------------------------------------------
# 侧链内坐标规格
# ---------------------------------------------------------------------------
# 每一步： (原子名, 父原子, 框架(A, B, C), 键长, 角度, 扭转类型, 扭转参数)
#   扭转类型 "chi"：使用第 n 个 χ 角；"fixed"：使用固定值
#   扭转参数：χ 角下标对应额外偏移量（度）
_SIDECHAIN_SPECS: Dict[str, List[tuple]] = {
    "SER": [
        ("OG", "CB", ("N", "CA", "CB"), 1.417, 110.8, "chi", 1, 0.0),
    ],
    "CYS": [
        ("SG", "CB", ("N", "CA", "CB"), 1.808, 114.0, "chi", 1, 0.0),
    ],
    "THR": [
        ("OG1", "CB", ("N", "CA", "CB"), 1.433, 109.6, "chi", 1, 0.0),
        ("CG2", "CB", ("N", "CA", "CB"), 1.521, 110.5, "chi", 1, -120.0),
    ],
    "VAL": [
        ("CG1", "CB", ("N", "CA", "CB"), 1.530, 110.5, "chi", 1, 0.0),
        ("CG2", "CB", ("N", "CA", "CB"), 1.530, 110.5, "chi", 1, -120.0),
    ],
    "LEU": [
        ("CG", "CB", ("N", "CA", "CB"), 1.530, 116.3, "chi", 1, 0.0),
        ("CD1", "CG", ("CA", "CB", "CG"), 1.521, 110.7, "chi", 2, 0.0),
        ("CD2", "CG", ("CA", "CB", "CG"), 1.521, 110.7, "chi", 2, 120.0),
    ],
    "ILE": [
        ("CG1", "CB", ("N", "CA", "CB"), 1.530, 110.4, "chi", 1, 0.0),
        ("CG2", "CB", ("N", "CA", "CB"), 1.530, 110.5, "chi", 1, -120.0),
        ("CD1", "CG1", ("CA", "CB", "CG1"), 1.521, 113.8, "chi", 2, 0.0),
    ],
    "MET": [
        ("CG", "CB", ("N", "CA", "CB"), 1.520, 114.1, "chi", 1, 0.0),
        ("SD", "CG", ("CA", "CB", "CG"), 1.803, 112.7, "chi", 2, 0.0),
        ("CE", "SD", ("CB", "CG", "SD"), 1.791, 100.9, "chi", 3, 0.0),
    ],
    "LYS": [
        ("CG", "CB", ("N", "CA", "CB"), 1.520, 114.1, "chi", 1, 0.0),
        ("CD", "CG", ("CA", "CB", "CG"), 1.520, 111.3, "chi", 2, 0.0),
        ("CE", "CD", ("CB", "CG", "CD"), 1.520, 111.3, "chi", 3, 0.0),
        ("NZ", "CE", ("CG", "CD", "CE"), 1.489, 111.9, "chi", 4, 0.0),
    ],
    "ARG": [
        ("CG", "CB", ("N", "CA", "CB"), 1.520, 114.1, "chi", 1, 0.0),
        ("CD", "CG", ("CA", "CB", "CG"), 1.520, 111.3, "chi", 2, 0.0),
        ("NE", "CD", ("CB", "CG", "CD"), 1.460, 112.0, "chi", 3, 0.0),
        ("CZ", "NE", ("CG", "CD", "NE"), 1.329, 124.2, "chi", 4, 0.0),
        ("NH1", "CZ", ("CD", "NE", "CZ"), 1.326, 120.0, "chi", 4, 180.0),
        ("NH2", "CZ", ("CD", "NE", "CZ"), 1.326, 120.0, "chi", 4, 0.0),
    ],
    "ASP": [
        ("CG", "CB", ("N", "CA", "CB"), 1.520, 114.1, "chi", 1, 0.0),
        ("OD1", "CG", ("CA", "CB", "CG"), 1.250, 118.4, "chi", 2, 0.0),
        ("OD2", "CG", ("CA", "CB", "CG"), 1.250, 118.4, "chi", 2, 180.0),
    ],
    "ASN": [
        ("CG", "CB", ("N", "CA", "CB"), 1.520, 114.1, "chi", 1, 0.0),
        ("OD1", "CG", ("CA", "CB", "CG"), 1.231, 120.8, "chi", 2, 0.0),
        ("ND2", "CG", ("CA", "CB", "CG"), 1.328, 116.4, "chi", 2, 180.0),
    ],
    "GLU": [
        ("CG", "CB", ("N", "CA", "CB"), 1.520, 114.1, "chi", 1, 0.0),
        ("CD", "CG", ("CA", "CB", "CG"), 1.516, 112.6, "chi", 2, 0.0),
        ("OE1", "CD", ("CB", "CG", "CD"), 1.250, 118.4, "chi", 3, 0.0),
        ("OE2", "CD", ("CB", "CG", "CD"), 1.250, 118.4, "chi", 3, 180.0),
    ],
    "GLN": [
        ("CG", "CB", ("N", "CA", "CB"), 1.520, 114.1, "chi", 1, 0.0),
        ("CD", "CG", ("CA", "CB", "CG"), 1.516, 112.6, "chi", 2, 0.0),
        ("OE1", "CD", ("CB", "CG", "CD"), 1.231, 120.8, "chi", 3, 0.0),
        ("NE2", "CD", ("CB", "CG", "CD"), 1.328, 116.4, "chi", 3, 180.0),
    ],
}

# 非标准氨基酸（三字母码）→ 标准氨基酸骨架（侧链按对应标准残基重建）
_NONSTANDARD_MAP = {
    "SEC": "CYS", "PYL": "LYS", "ASX": "ASP", "GLX": "GLU", "LEU/ILE": "LEU",
    "MHO": "MET", "SEP": "SER", "TPO": "THR", "PTR": "TYR", "MLY": "LYS",
    "ALY": "LYS", "HYP": "PRO", "SAC": "SER", "CSO": "CYS", "PDE": "MET",
    "MEQ": "GLU", "FME": "MET", "LLP": "LYS",
}
# 非标准残基中需要改名的侧链原子
_NONSTANDARD_RENAME = {"SEC": {"SG": "SE"}}

# 默认 χ 角（取常用 g- 旋扭子）
_DEFAULT_CHI = {
    "chi1": -60.0, "chi2": -60.0, "chi3": 180.0, "chi4": 180.0,
}

# 芳环二维模板（x 轴沿 CG→CB 方向，原点在 CG；取自 1MBO/1UBQ 实测几何）
_RING_TEMPLATE_HEX = {
    "CG": (0.000, 0.000),
    "CD1": (-0.695, 1.204),
    "CE1": (-2.085, 1.204),
    "CZ": (-2.780, 0.000),
    "CE2": (-2.085, -1.204),
    "CD2": (-0.695, -1.204),
}
_RING_TEMPLATE_IME = {
    "CG": (0.000, 0.000),
    "ND1": (-0.737, 1.145),
    "CE1": (-2.030, 0.839),
    "NE2": (-2.125, -0.488),
    "CD2": (-0.873, -1.027),
}
# 吲哚环（TRP）：正五元环（吡咯）与正六元环（苯）共边 CG–CD2。
# 旧模板的六元环未闭合（CD2–CZ2 达 2.47 Å、CE3–CG 达 2.60 Å），
# 现按理想键长 1.378 Å 重建，且保持 CD1 相对 CG 的方向不变以兼容 χ2 定义。
_RING_TEMPLATE_INDOLE = {
    "CG": (0.000, 0.000),
    "CD1": (-0.826, 1.103),
    "NE1": (-2.130, 0.658),
    "CE2": (-2.110, -0.720),
    "CD2": (-0.794, -1.126),
    "CZ2": (-0.215, -2.377),
    "CH2": (1.157, -2.501),
    "CZ3": (1.951, -1.375),
    "CE3": (1.372, -0.124),
}

# 芳环几何参数：(CB-CG 键长, CA-CB-CG 角, 模板, χ2 参考原子)
_RING_PARAMS = {
    "PHE": (1.502, 113.7, _RING_TEMPLATE_HEX, "CD1"),
    "TYR": (1.512, 113.8, _RING_TEMPLATE_HEX, "CD1"),
    "HIS": (1.497, 113.8, _RING_TEMPLATE_IME, "ND1"),
    "TRP": (1.498, 113.6, _RING_TEMPLATE_INDOLE, "CD1"),
}

# 可构建侧链的标准氨基酸三字母码
_BUILDABLE = set(_SIDECHAIN_SPECS) | set(_RING_PARAMS) | {"ALA", "GLY", "PRO"}


def _resolve_code(code: str) -> str:
    """把单字母/三字母码映射为标准氨基酸三字母码（用于选择侧链构建方式）。"""
    code = (code or "").strip().upper()
    if len(code) == 3:
        if code in _BUILDABLE:
            return code
        if code in _NONSTANDARD_MAP:
            return _NONSTANDARD_MAP[code]
        return ""
    entry = AA.AA_BY_CODE.get(code)
    if entry:
        three = getattr(entry, "three", "")
        if three in _BUILDABLE:
            return three
        if three in _NONSTANDARD_MAP:
            return _NONSTANDARD_MAP[three]
        if three == "UNK":
            return ""
    if code in ("B", "Z", "J"):
        return {"B": "ASP", "Z": "GLU", "J": "LEU"}[code]
    return ""


def _chi_value(chis: Dict[str, float], index: int, offset: float) -> float:
    """取第 index 个 χ 角并加上偏移量。"""
    key = f"chi{index}"
    val = chis.get(key)
    if val is None:
        val = _DEFAULT_CHI.get(key, 0.0)
    return float(val) + offset


def _place_ring(atoms: Dict[str, Sequence[float]], code: str,
                chis: Dict[str, float]) -> Dict[str, List[float]]:
    """按刚性芳环模板生成环原子（苯环/咪唑/吲哚）。"""
    cb_bond, cb_angle, template, chi2_ref = _RING_PARAMS[code]
    n, ca, cb = atoms["N"], atoms["CA"], atoms["CB"]
    cg = place_atom(n, ca, cb, cb_bond, cb_angle, _chi_value(chis, 1, 0.0))

    # 环平面包含 CB-CG 轴；χ2 为环绕该轴的旋转角
    u = _unit(_sub(cg, cb))
    v = _sub(ca, cb)
    v = _sub(v, _scale(u, _dot(v, u)))
    if _norm(v) < 1e-6:
        v = _sub(cg, cb)
        v = _sub(v, _scale(u, _dot(v, u)))
    v = _unit(v)
    w = _cross(u, v)
    chi2 = _chi_value(chis, 2, 0.0)
    y3 = _add(_scale(v, math.cos(math.radians(chi2))),
              _scale(w, math.sin(math.radians(chi2))))
    x3 = _scale(u, -1.0)                      # 模板 x 轴 = CG→CB 方向

    out: Dict[str, List[float]] = {"CG": list(cg)}
    for name, (px, py) in template.items():
        if name == "CG":
            continue
        out[name] = [cg[i] + px * x3[i] + py * y3[i] for i in range(3)]

    if code == "TYR":                          # 酚羟基沿 CZ 外法向
        cz = out["CZ"]
        center = [(cg[i] + out["CD1"][i]) / 2.0 for i in range(3)]
        direction = _unit(_sub(cz, center))
        out["OH"] = [cz[i] + 1.376 * direction[i] for i in range(3)]
    return out


def _place_proline(atoms: Dict[str, Sequence[float]],
                   chis: Dict[str, float]) -> Dict[str, List[float]]:
    """脯氨酸侧链（CB/CG/CD）并闭合到主链 N。"""
    n, ca, cb = atoms["N"], atoms["CA"], atoms["CB"]
    chi1 = _chi_value(chis, 1, 0.0)
    cg = place_atom(n, ca, cb, 1.530, 104.5, chi1)
    target = 1.473                             # CD-N 键长

    def cd_at(chi2: float) -> List[float]:
        return place_atom(ca, cb, cg, 1.520, 105.5, chi2)

    best = None
    step = 5.0
    prev = None
    x = -180.0
    while x <= 180.0:
        d = distance(cd_at(x), n)
        err = d - target
        if prev is not None and prev[1] * err < 0:
            lo, hi = prev[0], x
            flo = prev[1]
            for _ in range(40):
                mid = (lo + hi) / 2.0
                fm = distance(cd_at(mid), n) - target
                if flo * fm <= 0:
                    hi = mid
                else:
                    lo, flo = mid, fm
            best = (lo + hi) / 2.0
            break
        prev = (x, err)
        x += step
    if best is None:                           # 无解时取最小偏差
        best = min(range(-180, 181, 2),
                   key=lambda v: abs(distance(cd_at(v), n) - target))
    return {"CB": list(cb), "CG": list(cg), "CD": cd_at(best)}


def build_sidechain(atoms: Dict[str, Sequence[float]], code: str,
                    chis: Optional[Dict[str, float]] = None) -> Dict[str, List[float]]:
    """由主链原子生成侧链原子。

    参数
    ----
    atoms : 至少包含 ``N``、``CA``、``C``；若已含 ``CB`` 则以其为锚点（保持原位置）
    code  : 残基单字母或三字母码
    chis  : 指定的 χ 角，如 ``{"chi1": -60.0, "chi2": 180.0}``

    返回侧链原子字典（含 CB，Gly 返回空字典）。
    """
    chis = dict(chis or {})
    std = _resolve_code(code)
    if std == "" or std == "GLY":
        return {}
    work = dict(atoms)
    if "CB" not in work:
        # CB 接在 CA 上：|CA-CB|=1.530、∠N-CA-CB=110.5°、t(N,CA,C,CB)=-120°（L-型）
        work["CB"] = place_atom(atoms["C"], atoms["N"], atoms["CA"],
                                BOND_CA_CB, ANG_N_CA_CB, CB_NERF_TAU)

    if std == "ALA":
        return _rename_atoms({"CB": list(work["CB"])}, code)

    if std in _RING_PARAMS:
        out = _place_ring(work, std, chis)
        out.setdefault("CB", list(work["CB"]))
        return _rename_atoms(out, code)

    if std == "PRO":
        return _rename_atoms(_place_proline(work, chis), code)

    spec = _SIDECHAIN_SPECS.get(std)
    if not spec:
        return {}
    out: Dict[str, List[float]] = {"CB": list(work["CB"])}
    for name, parent, frame, bond, ang, kind, index, offset in spec:
        a, b, c = frame
        if kind == "chi":
            tor = _chi_value(chis, index, offset)
        else:
            tor = offset
        out[name] = place_atom(work[a], work[b], work[parent], bond, ang, tor)
        work[name] = out[name]
    return _rename_atoms(out, code)


def _original_three(code: str) -> str:
    """取残基的三字母码。"""
    code = (code or "").strip().upper()
    if len(code) == 3:
        return code
    entry = AA.AA_BY_CODE.get(code)
    return getattr(entry, "three", "") if entry else ""


def _rename_atoms(atoms: Dict[str, List[float]], code: str) -> Dict[str, List[float]]:
    """非标准残基的侧链原子改名（如 SEC 的 SG → SE）。"""
    rename = _NONSTANDARD_RENAME.get(_original_three(code))
    if not rename:
        return atoms
    return {rename.get(name, name): xyz for name, xyz in atoms.items()}


# ---------------------------------------------------------------------------
# 完整结构构建
# ---------------------------------------------------------------------------
def build_structure(seq: str, ss: Optional[str] = None) -> dict:
    """按理想几何生成结构对象。

    主链按 N-CA-C(=O)-N 逐残基延展（反式肽键，理想键长键角），
    侧链按 χ 角生长，芳环以刚性模板回贴。
    """
    raw = (seq or "").upper()
    seq = "".join(ch for ch in raw if ch in AA.AA_BY_CODE)
    n = len(seq)
    if n == 0:
        return {"sequence": "", "name": "model", "residues": [],
                "metadata": {"method": "local_geometric", "secondary_structure": "",
                             "note": "空序列"}}

    if ss is None:
        ss = secondary_structure_guess(seq)
    ss = (str(ss).upper() + "C" * n)[:n]
    phi_psi = [ideal_phi_psi(s) for s in ss]

    residues: List[dict] = []
    prev_n = prev_ca = prev_c = None

    for i in range(n):
        code = seq[i]
        phi, psi = phi_psi[i]
        if i == 0:
            n_pos = [0.0, 0.0, 0.0]
            ca_pos = [BOND_N_CA, 0.0, 0.0]
            # C1：与 N-CA 成 111.2° 键角，落在 XY 平面
            ang = math.radians(180.0 - ANG_N_CA_C)
            c_pos = [ca_pos[0] + BOND_CA_C * math.cos(ang),
                     BOND_CA_C * math.sin(ang), 0.0]
        else:
            # N_i 由 psi_{i-1} 决定（psi 定义为 N-CA-C-N_next）
            prev_psi = phi_psi[i - 1][1]
            n_pos = place_atom(prev_n, prev_ca, prev_c, BOND_C_N, ANG_CA_C_N, prev_psi)
            ca_pos = place_atom(prev_ca, prev_c, n_pos, BOND_N_CA, ANG_C_N_CA, OMEGA)
            c_pos = place_atom(prev_c, n_pos, ca_pos, BOND_CA_C, ANG_N_CA_C, phi)
        o_pos = place_atom(n_pos, ca_pos, c_pos, BOND_C_O, ANG_CA_C_O, psi + 180.0)

        backbone = {"N": n_pos, "CA": ca_pos, "C": c_pos, "O": o_pos}
        side = build_sidechain(backbone, code)
        atom_map = dict(backbone)
        atom_map.update(side)

        entry = AA.AA_BY_CODE.get(code)
        residues.append({
            "index": i + 1,
            "resname": getattr(entry, "three", code),
            "code": code,
            "atoms": atom_map,
            "plddt": None,
        })
        prev_n, prev_ca, prev_c = n_pos, ca_pos, c_pos

    return {
        "sequence": seq,
        "name": "model",
        "residues": residues,
        "metadata": {
            "method": "local_geometric",
            "secondary_structure": ss,
            "phi_psi": phi_psi,
            "note": "NeRF 理想几何近似模型，不具备真实三维结构精度",
        },
    }


def backbone_torsions(structure: dict) -> List[Dict[str, object]]:
    """提取每个残基的 φ/ψ/ω 二面角（缺失记为 None）。"""
    residues = structure.get("residues", []) if structure else []
    out: List[Dict[str, object]] = []
    for i, res in enumerate(residues):
        a = res.get("atoms", {})
        prev = residues[i - 1].get("atoms", {}) if i > 0 else {}
        nxt = residues[i + 1].get("atoms", {}) if i + 1 < len(residues) else {}
        phi = psi = omega = None
        if "C" in prev and all(k in a for k in ("N", "CA", "C")):
            phi = round(torsion_angle(prev["C"], a["N"], a["CA"], a["C"]), 2)
        if "N" in nxt and all(k in a for k in ("N", "CA", "C")):
            psi = round(torsion_angle(a["N"], a["CA"], a["C"], nxt["N"]), 2)
        if "CA" in prev and "C" in prev and all(k in a for k in ("N", "CA")):
            omega = round(torsion_angle(prev["CA"], prev["C"], a["N"], a["CA"]), 2)
        out.append({"index": res.get("index"), "code": res.get("code"),
                    "phi": phi, "psi": psi, "omega": omega})
    return out


def geometry_quality(structure: dict) -> Dict[str, object]:
    """几何自检：键长偏差、键角偏差、原子冲突数（用于验证与展示）。"""
    residues = structure.get("residues", []) if structure else []
    bond_err: List[float] = []
    angle_err: List[float] = []
    ideal_bonds = {
        ("N", "CA"): BOND_N_CA, ("CA", "C"): BOND_CA_C,
        ("C", "O"): BOND_C_O,
        ("CA", "CB"): BOND_CA_CB,
    }
    for i, res in enumerate(residues):
        a = res.get("atoms", {})
        nxt = residues[i + 1].get("atoms", {}) if i + 1 < len(residues) else {}
        for (x, y), ref in ideal_bonds.items():
            if x in a and y in a:
                bond_err.append(abs(distance(a[x], a[y]) - ref))
        if "C" in a and "N" in nxt:
            bond_err.append(abs(distance(a["C"], nxt["N"]) - BOND_C_N))
        # 主链键角：N-CA-C、CA-C-O、N-CA-CB 用本残基；CA-C-N、C-N-CA 需下一残基的 N
        if all(k in a for k in ("N", "CA", "C")):
            angle_err.append(abs(angle_between(a["N"], a["CA"], a["C"]) - ANG_N_CA_C))
        if all(k in a for k in ("CA", "C", "O")):
            angle_err.append(abs(angle_between(a["CA"], a["C"], a["O"]) - ANG_CA_C_O))
        if all(k in a for k in ("N", "CA", "CB")):
            angle_err.append(abs(angle_between(a["N"], a["CA"], a["CB"]) - ANG_N_CA_CB))
        if "CA" in a and "C" in a and "N" in nxt:
            angle_err.append(abs(angle_between(a["CA"], a["C"], nxt["N"]) - ANG_CA_C_N))
        if "C" in a and "N" in nxt and "CA" in nxt:
            angle_err.append(abs(angle_between(a["C"], nxt["N"], nxt["CA"]) - ANG_C_N_CA))
    # 原子冲突：非共价、非 1-3 的重原子对距离 < 1.6 Å
    coords: List[Tuple[int, str, List[float]]] = []
    resnames: List[str] = []
    for res in residues:
        resnames.append((res.get("resname") or "").upper())
        for name, xyz in res.get("atoms", {}).items():
            coords.append((res.get("index", 0), name, xyz))
    name_by_index: Dict[int, str] = {}
    for res, rn in zip(residues, resnames):
        name_by_index[res.get("index", 0)] = rn
    clashes = 0
    clash_pairs: List[str] = []
    for i in range(len(coords)):
        ri, ni, xi = coords[i]
        for j in range(i + 1, len(coords)):
            rj, nj, xj = coords[j]
            d2 = (xi[0] - xj[0]) ** 2 + (xi[1] - xj[1]) ** 2 + (xi[2] - xj[2]) ** 2
            if d2 >= 2.56:                       # 1.6 Å
                continue
            if ri == rj:
                if _is_covalent_or_13(ni, nj, name_by_index.get(ri, "")):
                    continue
            elif abs(ri - rj) == 1:
                # 跨残基仅排除肽键 C-N
                if {ni, nj} == {"C", "N"}:
                    continue
            clashes += 1
            if len(clash_pairs) < 20:
                clash_pairs.append(f"{ri}:{ni}-{rj}:{nj}={d2 ** 0.5:.2f}Å")
    return {
        "residues": len(residues),
        "mean_bond_error": round(sum(bond_err) / len(bond_err), 4) if bond_err else 0.0,
        "max_bond_error": round(max(bond_err), 4) if bond_err else 0.0,
        "mean_angle_error": round(sum(angle_err) / len(angle_err), 3) if angle_err else 0.0,
        "max_angle_error": round(max(angle_err), 3) if angle_err else 0.0,
        "clashes": clashes,
        "clash_pairs": clash_pairs,
    }


# 残基内共价连接图（原子名 → 相邻原子名集合）
_BACKBONE_BONDS = {
    "N": {"CA"},
    "CA": {"N", "C", "CB"},
    "C": {"CA", "O", "OXT"},
    "O": {"C"},
    "CB": {"CA"},
    # 末端氧 OXT（羧基末端残基才有），与羰基 C 成键；
    # 缺了这条键，1.2 Å 的 C=OXT 会被当成原子间接触，产生上万 kcal/mol 的假排斥。
    "OXT": {"C"},
}
# 芳环环内连接（按模板环序）
_RING_BONDS = {
    "PHE": [("CB", "CG"), ("CG", "CD1"), ("CD1", "CE1"), ("CE1", "CZ"),
            ("CZ", "CE2"), ("CE2", "CD2"), ("CD2", "CG")],
    "TYR": [("CB", "CG"), ("CG", "CD1"), ("CD1", "CE1"), ("CE1", "CZ"),
            ("CZ", "CE2"), ("CE2", "CD2"), ("CD2", "CG"), ("CZ", "OH")],
    "HIS": [("CB", "CG"), ("CG", "ND1"), ("ND1", "CE1"), ("CE1", "NE2"),
            ("NE2", "CD2"), ("CD2", "CG")],
    "TRP": [("CB", "CG"), ("CG", "CD1"), ("CD1", "NE1"), ("NE1", "CE2"),
            ("CE2", "CD2"), ("CD2", "CG"), ("CD2", "CZ2"), ("CZ2", "CH2"),
            ("CH2", "CZ3"), ("CZ3", "CE3"), ("CE3", "CD2")],
}


def _residue_bonds(resname: str) -> Dict[str, set]:
    """返回残基内「原子名 → 相邻原子名集合」。"""
    bonds: Dict[str, set] = {k: set(v) for k, v in _BACKBONE_BONDS.items()}
    three = (resname or "").upper()
    for name, parent, _f, _b, _a, _k, _i, _o in _SIDECHAIN_SPECS.get(three, []):
        bonds.setdefault(name, set()).add(parent)
        bonds.setdefault(parent, set()).add(name)
    for a, b in _RING_BONDS.get(three, []):
        bonds.setdefault(a, set()).add(b)
        bonds.setdefault(b, set()).add(a)
    if three == "PRO":
        for a, b in (("CB", "CG"), ("CG", "CD"), ("CD", "N")):
            bonds.setdefault(a, set()).add(b)
            bonds.setdefault(b, set()).add(a)
    return bonds


def _is_covalent_or_13(a: str, b: str, resname: str) -> bool:
    """判断同一残基内两原子是共价键（1-2）还是 1-3 关系（需排除）。"""
    bonds = _residue_bonds(resname)
    if b in bonds.get(a, set()):              # 1-2
        return True
    na = bonds.get(a, set())
    nb = bonds.get(b, set())
    if na & nb:                               # 1-3（共享一个邻居）
        return True
    return False


def covalent_bonds(resname: str) -> Dict[str, set]:
    """返回残基内共价连接图「原子名 → 相邻原子名集合」（能量模块做排除用）。"""
    return _residue_bonds((resname or "").upper())
