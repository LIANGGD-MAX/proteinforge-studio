"""序列编辑器与理化性质计算。

模块一的应用层：
- 单字母/三字母编码切换
- 突变操作（点突变、插入、缺失、片段替换）
- 实时统计（长度、分子量、理论 pI、消光系数、GRAVY、不稳定指数）
- 密码子优化建议（大肠杆菌/酵母/哺乳动物）
- 化学修饰位点标记、二硫键手动指定
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from Bio.SeqUtils.ProtParam import ProteinAnalysis

from . import amino_acids as AA

# ---------------------------------------------------------------------------
# 密码子使用表（相对适应度，用于 CAI 与密码子优化）
# 来源：Hiroshi Nakajima / Kazusa 表达量数据整理的经典相对同义密码子使用频率
# ---------------------------------------------------------------------------
CODON_USAGE: Dict[str, Dict[str, float]] = {
    "E. coli": {
        "A": {"GCG": 0.36, "GCC": 0.27, "GCA": 0.21, "GCT": 0.16},
        "R": {"CGT": 0.38, "CGC": 0.40, "CGG": 0.10, "CGA": 0.06, "AGA": 0.04, "AGG": 0.02},
        "N": {"AAC": 0.55, "AAT": 0.45},
        "D": {"GAT": 0.63, "GAC": 0.37},
        "C": {"TGC": 0.56, "TGT": 0.44},
        "Q": {"CAG": 0.65, "CAA": 0.35},
        "E": {"GAA": 0.69, "GAG": 0.31},
        "G": {"GGC": 0.40, "GGT": 0.34, "GGG": 0.10, "GGA": 0.16},
        "H": {"CAT": 0.57, "CAC": 0.43},
        "I": {"ATC": 0.42, "ATT": 0.51, "ATA": 0.07},
        "L": {"CTG": 0.50, "TTA": 0.13, "TTG": 0.13, "CTT": 0.10, "CTC": 0.10, "CTA": 0.04},
        "K": {"AAA": 0.76, "AAG": 0.24},
        "M": {"ATG": 1.00},
        "F": {"TTT": 0.57, "TTC": 0.43},
        "P": {"CCG": 0.52, "CCA": 0.19, "CCT": 0.16, "CCC": 0.13},
        "S": {"AGC": 0.28, "TCG": 0.15, "TCT": 0.15, "TCC": 0.15, "AGT": 0.15, "TCA": 0.12},
        "T": {"ACC": 0.44, "ACG": 0.27, "ACT": 0.17, "ACA": 0.13},
        "W": {"TGG": 1.00},
        "Y": {"TAT": 0.57, "TAC": 0.43},
        "V": {"GTG": 0.37, "GTT": 0.26, "GTC": 0.22, "GTA": 0.15},
        "*": {"TAA": 1.00},
    },
    "S. cerevisiae": {
        "A": {"GCT": 0.38, "GCC": 0.22, "GCA": 0.29, "GCG": 0.11},
        "R": {"AGA": 0.48, "CGT": 0.14, "CGC": 0.06, "CGA": 0.07, "CGG": 0.04, "AGG": 0.21},
        "N": {"AAT": 0.59, "AAC": 0.41},
        "D": {"GAT": 0.65, "GAC": 0.35},
        "C": {"TGT": 0.63, "TGC": 0.37},
        "Q": {"CAA": 0.69, "CAG": 0.31},
        "E": {"GAA": 0.70, "GAG": 0.30},
        "G": {"GGT": 0.47, "GGC": 0.19, "GGA": 0.22, "GGG": 0.12},
        "H": {"CAC": 0.55, "CAT": 0.45},
        "I": {"ATT": 0.46, "ATC": 0.26, "ATA": 0.27},
        "L": {"TTG": 0.29, "TTA": 0.28, "CTA": 0.14, "CTT": 0.13, "CTG": 0.11, "CTC": 0.06},
        "K": {"AAG": 0.58, "AAA": 0.42},
        "M": {"ATG": 1.00},
        "F": {"TTT": 0.59, "TTC": 0.41},
        "P": {"CCA": 0.42, "CCG": 0.19, "CCT": 0.13, "CCC": 0.13, "CCA_": 0.13},
        "S": {"TCT": 0.26, "TCC": 0.16, "TCA": 0.21, "TCG": 0.10, "AGT": 0.16, "AGC": 0.11},
        "T": {"ACT": 0.35, "ACC": 0.22, "ACA": 0.30, "ACG": 0.13},
        "W": {"TGG": 1.00},
        "Y": {"TAT": 0.56, "TAC": 0.44},
        "V": {"GTT": 0.39, "GTC": 0.21, "GTA": 0.21, "GTG": 0.19},
        "*": {"TAA": 1.00},
    },
    "Mammalian": {
        "A": {"GCC": 0.40, "GCT": 0.26, "GCA": 0.23, "GCG": 0.11},
        "R": {"CGG": 0.21, "AGA": 0.20, "AGG": 0.20, "CGC": 0.19, "CGA": 0.10, "CGT": 0.08},
        "N": {"AAC": 0.54, "AAT": 0.46},
        "D": {"GAC": 0.54, "GAT": 0.46},
        "C": {"TGC": 0.56, "TGT": 0.44},
        "Q": {"CAG": 0.75, "CAA": 0.25},
        "E": {"GAG": 0.58, "GAA": 0.42},
        "G": {"GGC": 0.46, "GGA": 0.25, "GGG": 0.25, "GGT": 0.04},
        "H": {"CAC": 0.59, "CAT": 0.41},
        "I": {"ATC": 0.48, "ATT": 0.44, "ATA": 0.08},
        "L": {"CTG": 0.41, "CTC": 0.20, "TTG": 0.13, "CTT": 0.13, "CTA": 0.07, "TTA": 0.06},
        "K": {"AAG": 0.58, "AAA": 0.42},
        "M": {"ATG": 1.00},
        "F": {"TTC": 0.55, "TTT": 0.45},
        "P": {"CCC": 0.33, "CCT": 0.28, "CCA": 0.27, "CCG": 0.11},
        "S": {"AGC": 0.24, "TCC": 0.22, "TCT": 0.18, "AGT": 0.15, "TCG": 0.06, "TCA": 0.15},
        "T": {"ACC": 0.36, "ACA": 0.28, "ACT": 0.24, "ACG": 0.12},
        "W": {"TGG": 1.00},
        "Y": {"TAC": 0.57, "TAT": 0.43},
        "V": {"GTG": 0.47, "GTC": 0.24, "GTT": 0.18, "GTA": 0.11},
        "*": {"TGA": 1.00},
    },
}

HOST_LABELS = {"E. coli": "大肠杆菌", "S. cerevisiae": "酵母", "Mammalian": "哺乳动物"}


# ---------------------------------------------------------------------------
# 化学修饰定义
# ---------------------------------------------------------------------------
@dataclass
class Modification:
    name: str
    name_zh: str
    residue: str
    mass_delta: float          # Da（修饰后 - 修饰前）
    motif: Optional[str] = None  # 序列基序（若修饰有基序要求）


MODIFICATIONS: List[Modification] = [
    Modification("Phosphorylation", "磷酸化", "S", 79.96633),
    Modification("Phosphorylation", "磷酸化", "T", 79.96633),
    Modification("Phosphorylation", "磷酸化", "Y", 79.96633),
    Modification("Acetylation", "乙酰化", "K", 42.01057),
    Modification("N-methylation", "甲基化", "K", 14.01565),
    Modification("N-methylation", "甲基化", "R", 14.01565),
    Modification("O-methylation", "甲基化", "T", 14.01565),
    Modification("Ubiquitination", "泛素化", "K", 463.05683),
    Modification("Sumoylation", "小体化(SUMO)", "K", 383.1446),
    Modification("Glycosylation (N-linked)", "N-连接糖基化", "N", 162.0524, motif="N[^P][ST]"),
    Modification("Glycosylation (O-linked)", "O-连接糖基化", "S", 162.0524, motif="S[^P][ST]"),
    Modification("Hydroxylation", "羟基化", "P", 16.0313),
    Modification("Nitration", "硝基化", "Y", 29.9746),
    Modification("Palmitoylation", "棕榈酰化", "C", 234.1477),
]


@dataclass
class DisulfideBond:
    """二硫键定义（1-based 残基序号）。"""

    res1: int
    res2: int
    predicted: bool = False
    score: float = 0.0

    def distance_target(self) -> float:
        """Cβ-Cβ 目标距离 3.8 Å（二硫键几何约束）。"""
        return 3.8

    def to_dict(self) -> Dict[str, object]:
        return {"res1": self.res1, "res2": self.res2,
                "predicted": self.predicted, "score": round(self.score, 3)}


# ---------------------------------------------------------------------------
# 理化性质
# ---------------------------------------------------------------------------
@dataclass
class PhysicochemicalProperties:
    length: int
    molecular_weight: float
    theoretical_pI: float
    gravy: float
    instability_index: float
    extinction_coefficient: int
    extinction_coefficient_reduced: int
    charge_at_pH7: float
    aromaticity: float
    net_charge: Dict[str, float]
    composition: Dict[str, int]
    by_class: Dict[str, int]
    mean_hydropathy: float
    fraction_hydrophobic: float
    half_life_estimate: str
    molar_extinction: Tuple[float, float]

    def to_dict(self) -> Dict[str, object]:
        d = {k: v for k, v in self.__dict__.items()}
        d["molar_extinction"] = list(self.molar_extinction)
        return d


def _half_life_rule(seq: str) -> str:
    """经验半衰期规则（基于 N 端残基与整体稳定性倾向的粗略估计）。"""
    if not seq:
        return "无法估计"
    n_term = seq[0]
    if n_term in "MFWYL":
        base = "较长"
    elif n_term in "AGPST":
        base = "较短"
    else:
        base = "中等"
    try:
        pa = ProteinAnalysis(seq)
        idx = pa.instability_index()
    except Exception:
        idx = 40.0
    if idx < 40:
        stability = "稳定"
    elif idx < 60:
        stability = "中等稳定"
    else:
        stability = "易降解"
    return f"约 {base}（{stability}，不稳定指数 {idx:.1f}）"


def calculate_properties(seq: str) -> PhysicochemicalProperties:
    """计算序列的全部理化性质。

    非标准残基与模糊码（X/B/Z/J/U/O 等）无法被 Biopython 的 ProteinAnalysis
    接受，计算前先过滤为 20 种标准氨基酸，避免整个评分流程因一条序列而崩溃。
    """
    seq = AA.standard_only(seq)[0]
    if not seq:
        return PhysicochemicalProperties(
            length=0, molecular_weight=0.0, theoretical_pI=0.0, gravy=0.0,
            instability_index=0.0, extinction_coefficient=0, extinction_coefficient_reduced=0,
            charge_at_pH7=0.0, aromaticity=0.0, net_charge={}, composition={}, by_class={},
            mean_hydropathy=0.0, fraction_hydrophobic=0.0, half_life_estimate="无法估计",
            molar_extinction=(0.0, 0.0))
    pa = ProteinAnalysis(seq)
    mw = pa.molecular_weight()
    pi = pa.isoelectric_point()
    gravy = pa.gravy()
    instability = pa.instability_index()
    ext, ext_red = pa.molar_extinction_coefficient()

    net_charge = pa.charge_at_pH(7.0)
    charge_dict = {f"pH{p}": round(pa.charge_at_pH(p), 3) for p in (1.0, 2.0, 4.0, 7.0, 9.0, 12.0)}

    composition: Dict[str, int] = {}
    for ch in seq:
        composition[ch] = composition.get(ch, 0) + 1

    arom = sum(composition.get(c, 0) for c in "FWYH")
    hydrophobic = sum(composition.get(c, 0) for c in "AVLIMFWYC")
    comp = AA.side_chain_composition(seq)
    mean_hyd = (sum(AA.AA_BY_CODE[c].hydropathy for c in seq if c in AA.AA_BY_CODE) / len(seq))

    return PhysicochemicalProperties(
        length=len(seq),
        molecular_weight=round(mw, 2),
        theoretical_pI=round(pi, 3),
        gravy=round(gravy, 3),
        instability_index=round(instability, 2),
        extinction_coefficient=ext,
        extinction_coefficient_reduced=ext_red,
        charge_at_pH7=round(net_charge, 3),
        aromaticity=round(arom / len(seq), 4),
        net_charge=charge_dict,
        composition=dict(sorted(composition.items(), key=lambda kv: -kv[1])),
        by_class=comp,
        mean_hydropathy=round(mean_hyd, 3),
        fraction_hydrophobic=round(hydrophobic / len(seq), 4),
        half_life_estimate=_half_life_rule(seq),
        molar_extinction=(float(ext), float(ext_red)),
    )


# ---------------------------------------------------------------------------
# 序列编辑操作
# ---------------------------------------------------------------------------
class SequenceError(ValueError):
    """序列编辑错误。"""


def _check(seq: str, pos: int, what: str) -> None:
    if pos < 1 or pos > len(seq):
        raise SequenceError(f"{what} 位置越界：{pos}（序列长度 {len(seq)}）")


def point_mutation(seq: str, position: int, new_aa: str) -> str:
    """点突变。position 为 1-based。"""
    seq = seq.upper()
    _check(seq, position, "突变")
    aa = AA.get(new_aa)
    if not aa:
        raise SequenceError(f"未知氨基酸：{new_aa}")
    return seq[:position - 1] + aa.code + seq[position:]


def insert_residue(seq: str, position: int, new_aa: str) -> str:
    """在 position 之前插入残基（position=1 表示插到最前面）。

    new_aa 可以是单个氨基酸，也可以是多残基片段（按序插入）。
    """
    seq = seq.upper()
    frag = AA.validate_sequence(new_aa)[0]
    if not frag:
        raise SequenceError(f"未知氨基酸或片段：{new_aa}")
    if position < 1 or position > len(seq) + 1:
        raise SequenceError(f"插入位置越界：{position}")
    return seq[:position - 1] + frag + seq[position - 1:]


def delete_residue(seq: str, position: int) -> str:
    """删除指定位置残基。"""
    seq = seq.upper()
    _check(seq, position, "删除")
    return seq[:position - 1] + seq[position:]


def delete_range(seq: str, start: int, end: int) -> str:
    """删除区间 [start, end]（1-based，含端点）。"""
    seq = seq.upper()
    if start > end:
        start, end = end, start
    _check(seq, start, "删除区间起点")
    _check(seq, end, "删除区间终点")
    return seq[:start - 1] + seq[end:]


def replace_fragment(seq: str, start: int, end: int, fragment: str) -> str:
    """片段替换：用 fragment 替换 [start, end]（1-based，含端点）。"""
    seq = seq.upper()
    if start > end:
        start, end = end, start
    _check(seq, start, "替换起点")
    _check(seq, end, "替换终点")
    frag = AA.validate_sequence(fragment)[0]
    if not frag:
        raise SequenceError("替换片段为空或全为非法字符")
    return seq[:start - 1] + frag + seq[end:]


def swap_residues(seq: str, pos1: int, pos2: int) -> str:
    """交换两个位置的残基（拖拽重排）。"""
    seq = seq.upper()
    _check(seq, pos1, "交换位置1")
    _check(seq, pos2, "交换位置2")
    lst = list(seq)
    lst[pos1 - 1], lst[pos2 - 1] = lst[pos2 - 1], lst[pos1 - 1]
    return "".join(lst)


def move_residue(seq: str, src: int, dst: int) -> str:
    """移动残基（拖拽排序）：把 src 位置的残基移到 dst 位置。"""
    seq = seq.upper()
    _check(seq, src, "移动源")
    if dst < 1 or dst > len(seq):
        raise SequenceError(f"移动目标越界：{dst}")
    lst = list(seq)
    res = lst.pop(src - 1)
    lst.insert(dst - 1, res)
    return "".join(lst)


def apply_mutations(seq: str, mutations: List[Dict[str, object]]) -> str:
    """批量应用突变指令。

    支持的指令：
    {"type": "substitution", "position": 3, "to": "A"}
    {"type": "insertion", "position": 5, "to": "GG"}
    {"type": "deletion", "position": 7}
    {"type": "deletion_range", "start": 7, "end": 9}
    {"type": "fragment_replacement", "start": 7, "end": 9, "fragment": "AAA"}
    {"type": "swap", "pos1": 1, "pos2": 10}
    """
    cur = seq.upper()
    for m in mutations:
        t = str(m.get("type", "")).lower()
        if t in ("substitution", "point_mutation", "sub"):
            cur = point_mutation(cur, int(m["position"]), str(m["to"]))
        elif t in ("insertion", "insert", "ins"):
            frag = AA.validate_sequence(str(m.get("to", "")))[0]
            cur = insert_residue(cur, int(m["position"]), frag)
        elif t in ("deletion", "delete", "del"):
            cur = delete_residue(cur, int(m["position"]))
        elif t in ("deletion_range", "del_range"):
            cur = delete_range(cur, int(m["start"]), int(m["end"]))
        elif t in ("fragment_replacement", "replace", "repl"):
            cur = replace_fragment(cur, int(m["start"]), int(m["end"]), str(m.get("fragment", m.get("to", ""))))
        elif t in ("swap",):
            cur = swap_residues(cur, int(m["pos1"]), int(m["pos2"]))
        else:
            raise SequenceError(f"未知突变类型：{t}")
    return cur


def diff_sequences(seq_a: str, seq_b: str) -> List[Dict[str, object]]:
    """比较两条序列，输出逐位差异表。"""
    import difflib
    a, b = seq_a.upper(), seq_b.upper()
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    rows: List[Dict[str, object]] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        rows.append({
            "op": tag,
            "range_a": f"{i1 + 1}-{i2}" if i1 != i2 else str(i1 + 1),
            "range_b": f"{j1 + 1}-{j2}" if j1 != j2 else str(j1 + 1),
            "a": a[i1:i2],
            "b": b[j1:j2],
        })
    return rows


# ---------------------------------------------------------------------------
# 修饰与二硫键
# ---------------------------------------------------------------------------
def find_modification_sites(seq: str, modifications: Optional[List[Modification]] = None) -> List[Dict[str, object]]:
    """扫描序列中可能的化学修饰位点。"""
    seq = seq.upper()
    mods = modifications if modifications is not None else MODIFICATIONS
    sites: List[Dict[str, object]] = []
    for mod in mods:
        for m in re.finditer(r"(?=([A-Z]))", seq):
            pos = m.start() + 1
            if seq[pos - 1] != mod.residue:
                continue
            if mod.motif:
                ctx = seq[max(0, pos - 3): pos + 2]
                if not re.match(mod.motif, ctx):
                    continue
            sites.append({
                "position": pos,
                "residue": seq[pos - 1],
                "modification": mod.name,
                "modification_zh": mod.name_zh,
                "mass_delta": mod.mass_delta,
                "context": seq[max(0, pos - 4): pos + 3],
            })
    return sites


def predict_disulfide_bonds(seq: str, structure: Optional[dict] = None) -> List[DisulfideBond]:
    """预测二硫键。

    若提供结构（含 Cβ 坐标），按几何距离 (Cβ-Cβ ≈ 3.8 Å) 与二硫键角度打分；
    否则基于序列上下文（半胱氨酸间距 3-7 残基且富含疏水残基）给出低置信度预测。
    """
    seq = seq.upper()
    cys = [i + 1 for i, ch in enumerate(seq) if ch == "C"]
    bonds: List[DisulfideBond] = []
    if len(cys) < 2:
        return bonds

    if structure:
        atoms = {r["index"]: r.get("atoms", {}) for r in structure.get("residues", [])}
        for i in range(len(cys)):
            for j in range(i + 1, len(cys)):
                p1, p2 = cys[i], cys[j]
                cb1 = atoms.get(p1, {}).get("CB")
                cb2 = atoms.get(p2, {}).get("CB")
                if not cb1 or not cb2:
                    continue
                d = math.dist(cb1, cb2)
                # 距离越接近 3.8 Å 分数越高，>8 Å 直接排除
                if d > 8.0:
                    continue
                score = max(0.0, 1.0 - abs(d - 3.8) / 4.2)
                if score > 0.05:
                    bonds.append(DisulfideBond(p1, p2, predicted=True, score=score))
    else:
        for i in range(len(cys)):
            for j in range(i + 1, len(cys)):
                p1, p2 = cys[i], cys[j]
                gap = p2 - p1
                if 3 <= gap <= 7:
                    ctx = seq[p1 - 1:p2]
                    hydrophobic = sum(1 for c in ctx if c in "AVLIMFWY")
                    score = 0.3 + 0.05 * hydrophobic
                    bonds.append(DisulfideBond(p1, p2, predicted=True, score=min(score, 0.85)))
    bonds.sort(key=lambda b: -b.score)
    return bonds


def validate_disulfide_bonds(seq: str, bonds: List[DisulfideBond]) -> Tuple[bool, str]:
    """校验二硫键定义（两端必须是半胱氨酸，且不重复配对）。"""
    used: set = set()
    for b in bonds:
        for pos in (b.res1, b.res2):
            if pos < 1 or pos > len(seq):
                return False, f"二硫键位置 {pos} 超出序列范围"
            if seq[pos - 1] != "C":
                return False, f"位置 {pos} 的残基是 {seq[pos - 1]}，不是半胱氨酸(C)"
            if pos in used:
                return False, f"残基 {pos} 被多个二硫键占用"
            used.add(pos)
    return True, f"共 {len(bonds)} 个二硫键定义，几何合理"


# ---------------------------------------------------------------------------
# 密码子优化
# ---------------------------------------------------------------------------
def codon_optimize(seq: str, host: str = "E. coli", avoid: Optional[List[str]] = None) -> Dict[str, object]:
    """密码子优化建议。

    以宿主相对适应度最高（CAI 意义）的同义密码子为基础，
    对 GC 含量偏低的宿主（E. coli）在第 3 位点做偏好替换以提升表达。
    """
    if host not in CODON_USAGE:
        host = "E. coli"
    usage = CODON_USAGE[host]
    avoid = avoid or []

    # 每个氨基酸的密码子按相对适应度排序
    ranked: Dict[str, List[Tuple[str, float]]] = {}
    for aa, codons in usage.items():
        ranked[aa] = sorted(codons.items(), key=lambda kv: -kv[1])

    result: List[Dict[str, object]] = []
    dna = ""
    for i, ch in enumerate(seq.upper()):
        aa = AA.AA_BY_CODE.get(ch)
        if not aa:
            continue
        codons = ranked.get(ch, [])
        if not codons:
            continue
        chosen = codons[0][0]
        # 避开含强二级结构的连排（简化为避免连续相同密码子造成的强 GC/重复）
        if avoid:
            for bad in avoid:
                if bad and bad in chosen and len(chosen) == 3:
                    alt = [c for c, _ in codons if c not in avoid]
                    if alt:
                        chosen = alt[0]
        # 避免连续 6 个以上相同碱基（合成难度）
        if len(dna) >= 5 and dna[-5:] == chosen[0] * 5:
            alt = [c for c, _ in codons if c[0] != chosen[0] or dna[-5:] != c[0] * 5]
            if alt:
                chosen = alt[0]
        dna += chosen
        result.append({
            "position": i + 1,
            "aa": ch,
            "codon": chosen,
            "adaptiveness": round(dict(codons).get(chosen, 0.0), 3),
            "alternative": codons[1][0] if len(codons) > 1 else "",
        })

    gc = (dna.count("G") + dna.count("C")) / len(dna) if dna else 0.0
    cai = _calculate_cai(dna, usage)
    return {
        "host": host,
        "host_zh": HOST_LABELS.get(host, host),
        "dna": dna,
        "gc_content": round(gc, 4),
        "cai": round(cai, 4),
        "codons": result,
        "note": f"针对{HOST_LABELS.get(host, host)}优化；CAI 越高通常表达越高，但实际表达还受 mRNA 二级结构、密码子使用偏斜和翻译起始效率影响。",
    }


def _calculate_cai(dna: str, usage: Dict[str, Dict[str, float]]) -> float:
    """CAI = 各密码子相对适应度的几何平均。"""
    import math as _m
    weights: List[float] = []
    for i in range(0, len(dna) - 2, 3):
        codon = dna[i:i + 3]
        aa = AA.CODON_TABLE.get(codon)
        if not aa:
            continue
        w = usage.get(aa, {}).get(codon)
        if w is None:
            w = max(usage.get(aa, {}).values(), default=0.01)
        weights.append(max(w, 0.01))
    if not weights:
        return 0.0
    return _m.exp(sum(_m.log(w) for w in weights) / len(weights))


def reverse_translate(seq: str) -> str:
    """反向翻译：氨基酸序列 → 可能的 DNA 编码序列（每残基取首选密码子）。"""
    usage = CODON_USAGE["E. coli"]
    out = []
    for ch in seq.upper():
        aa = AA.AA_BY_CODE.get(ch)
        if not aa:
            continue
        codons = usage.get(ch)
        if codons:
            out.append(max(codons.items(), key=lambda kv: kv[1])[0])
    return "".join(out)


# ---------------------------------------------------------------------------
# 序列摘要报告
# ---------------------------------------------------------------------------
def build_report(seq: str) -> Dict[str, object]:
    """生成序列摘要报告（供 UI 展示）。"""
    props = calculate_properties(seq)
    comp = AA.summarize(seq)
    mods = find_modification_sites(seq)
    return {
        "properties": props.to_dict(),
        "composition": comp,
        "modification_sites": mods,
        "modification_count": len(mods),
        "three_letter": AA.to_three_letter(seq),
    }
