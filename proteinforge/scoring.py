"""功能预测与可开发性评估（模块五）。

包含：
- 序列层可开发性预测：溶解度、聚集倾向、免疫原性、表达可行性、修饰与降解热点
- 结构层评分：设计质量分 / 功能潜力分 / 可开发性分（0-100）
- 综合雷达图数据与报告文本
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import amino_acids as AA
from . import sequence as SQ


# ---------------------------------------------------------------------------
# 溶解度（CamSol 思路的轻量实现）
# ---------------------------------------------------------------------------
# 残基溶解度倾向（CamSol 残基尺度的一部分，按序列位置有少量修正）
_CAMSOL_RESIDUE = {
    "A": 0.30, "C": -0.24, "D": -1.10, "E": -0.76, "F": -1.70, "G": 0.62,
    "H": -0.51, "I": -0.60, "K": 0.16, "L": -0.86, "M": -0.60, "N": -0.22,
    "P": 0.29, "Q": -0.14, "R": 0.18, "S": 0.52, "T": 0.26, "V": -0.62,
    "W": -1.44, "Y": -1.03,
}
# 位置修正（CamSol 中 N 端与 C 端的贡献不同）
_CAMSOL_POS = {"N": 0.8, "C": -0.6, "M": 0.0}

# 能量评分标定（每残基平均总能量，kcal/mol）：越负越有利
#
# 标定依据（真实实验结构实测，10 个 PDB 条目，AMBER ff14SB 逐残基电荷改造后）：
#   天然折叠构象每残基能量区间  ≈ -4.71 ~ -0.74 kcal/mol
#     1MBO -4.71 / 1A3N -4.53 / 1CRN -4.44 / 1HZ6 -4.21 / 1UBQ -4.07
#     1SHG -3.74 / 2LYZ -2.40 / 1E0L -0.94 / 1BTA -0.86 / 2PTL -0.74
#   侧链扰动诱饵每残基能量区间  ≈ -4.31 ~ +2.74 kcal/mol（系统性高于天然）
#
# 下限取 -5.0（低于天然构象实测下界 -4.71，留 0.3 余量），上限取 +4.0
# （碰撞结构为 0 分）。
#
# 为什么下限不能太靠近实测下界：区间若取得太窄，多数天然结构的
# 每残基能量会被截断到 100 分，天然结构之间的差异被抹平。
# 实测判别力（天然结构 vs 侧链扰动诱饵，10 条目 × 12 诱饵）：
#   下限 -4.0 → 4 个条目（1MBO/1A3N/1CRN/1HZ6）被截断，天然得分差异被抹平
#   下限 -5.0 → 无截断，天然得分均值 78.5、诱饵均值 69.4，判优率 120/120
#
# 历史标定（GROMOS 风格粗粒化电荷时期）：下限 -4.0 / 上限 +4.0，
# 当时天然每残基区间为 -4.10 ~ -0.00。电荷改造后静电项量级变化，
# 区间随之放宽到 -5.0。
ENERGY_PER_RESIDUE_MIN = -5.0    # 每残基 -5.0 kcal/mol 记满分
ENERGY_PER_RESIDUE_MAX = 4.0     # 每残基 +4 kcal/mol 记 0 分


def solubility_score(seq: str) -> Dict[str, object]:
    """CamSol 风格的溶解度预测（返回分数与最差片段）。"""
    seq = seq.upper()
    if not seq:
        return {"score": 0.0, "label": "无序列", "worst_window": "", "worst_value": 0.0}
    vals = []
    for i, ch in enumerate(seq):
        base = _CAMSOL_RESIDUE.get(ch, 0.0)
        pos_adj = 0.0
        if i < 5:
            pos_adj += _CAMSOL_POS["N"] * (5 - i) / 5.0
        if i >= len(seq) - 5:
            pos_adj += _CAMSOL_POS["C"] * (i - (len(seq) - 5) + 1) / 5.0
        vals.append(base + pos_adj)
    mean = sum(vals) / len(vals)
    window = 7
    worst_val = None
    worst_i = 0
    for i in range(max(0, len(vals) - window + 1)):
        w = sum(vals[i:i + window]) / window
        if worst_val is None or w < worst_val:
            worst_val = w
            worst_i = i
    # 映射到 0-100
    score = max(0.0, min(100.0, (mean + 1.5) / 2.5 * 100.0))
    if worst_val is not None:
        score = max(0.0, min(100.0, score - max(0.0, (-worst_val - 0.2)) * 25.0))
    label = "高" if score >= 60 else ("中" if score >= 35 else "低")
    return {
        "score": round(score, 1),
        "label": label,
        "mean_residue_score": round(mean, 3),
        "worst_window": seq[worst_i:worst_i + window],
        "worst_start": worst_i + 1,
        "worst_value": round(worst_val or 0.0, 3),
        "note": "CamSol 思路简化实现；实际溶解度还受 pH、离子强度、表达宿主与浓度影响。",
    }


# ---------------------------------------------------------------------------
# 聚集倾向
# ---------------------------------------------------------------------------
def aggregation_score(seq: str) -> Dict[str, object]:
    """TANGO/AGGRESCAN 思路的聚集倾向评估。

    核心指标：长疏水片段（连续疏水残基）、低电荷疏水组合、β  propensity。
    """
    seq = seq.upper()
    hydrophobic = set("AVLIMFWYC")
    windows = []
    L = 7
    for i in range(max(0, len(seq) - L + 1)):
        w = seq[i:i + L]
        frac = sum(1 for c in w if c in hydrophobic) / L
        if frac >= 0.57:
            windows.append((i + 1, w, frac))
    # 惩罚：长疏水片段数量与最长片段
    max_run = 0
    run = 0
    for c in seq:
        if c in hydrophobic:
            run += 1
            max_run = max(max_run, run)
        else:
            run = 0
    risk = 0.0
    risk += min(len(windows), 6) * 7.0
    risk += max(0, max_run - 6) * 6.0
    # 高芳香比例加成
    arom = sum(1 for c in seq if c in "FWY") / max(len(seq), 1)
    risk += arom * 25.0
    score = max(0.0, min(100.0, risk))
    if score < 15:
        level = "低"
    elif score < 35:
        level = "中"
    else:
        level = "高"
    return {
        "score": round(score, 1),
        "risk_level": level,
        "hydrophobic_windows": [{"start": s, "sequence": w, "hydrophobic_fraction": round(f, 2)}
                                for s, w, f in windows[:8]],
        "longest_hydrophobic_run": max_run,
        "aromatic_fraction": round(arom, 3),
        "note": "TANGO/AGGRESCAN 思路简化实现，仅提示潜在聚集热点，需实验验证。",
    }


# ---------------------------------------------------------------------------
# 免疫原性（ MHC-II 结合基序启发式）
# ---------------------------------------------------------------------------
# 人类 MHC-II 偏好：疏水锚定在 P1、N+1 附近，P4/P6/P9 有偏好
_MHCII_ANCHOR_FAVOR = set("AVLIMFWY")


def immunogenicity_score(seq: str) -> Dict[str, object]:
    """免疫原性风险评估（MHC-II 表位启发式打分）。"""
    seq = seq.upper()
    L = 13
    hits: List[Dict[str, object]] = []
    for i in range(max(0, len(seq) - L + 1)):
        pep = seq[i:i + L]
        p1 = pep[0]
        p4 = pep[3] if len(pep) > 3 else "X"
        p6 = pep[5] if len(pep) > 5 else "X"
        p9 = pep[8] if len(pep) > 8 else "X"
        s = 0.0
        if p1 in _MHCII_ANCHOR_FAVOR:
            s += 1.0
        if p4 in _MHCII_ANCHOR_FAVOR:
            s += 0.6
        if p6 in _MHCII_ANCHOR_FAVOR:
            s += 0.6
        if p9 in _MHCII_ANCHOR_FAVOR:
            s += 0.8
        # 负电荷有利于与 MHC-II 结合
        if p1 in "DE":
            s += 0.3
        if s >= 2.0:
            hits.append({"start": i + 1, "peptide": pep, "score": round(s, 2)})
    hits.sort(key=lambda h: -h["score"])
    risk = min(100.0, len(hits) * 4.0 + len([h for h in hits if h["score"] >= 3.0]) * 6.0)
    return {
        "score": round(risk, 1),
        "risk_level": "高" if risk >= 50 else ("中" if risk >= 20 else "低"),
        "predicted_epitopes": hits[:10],
        "epitope_count": len(hits),
        "note": "基于人类 MHC-II 偏好基序的启发式筛查（类似 NetMHCIIpan 的简化版），非精确预测。",
    }


# ---------------------------------------------------------------------------
# 表达可行性（CAI / 稀有密码子）
# ---------------------------------------------------------------------------
def expression_feasibility(seq: str, host: str = "E. coli") -> Dict[str, object]:
    """表达可行性评估。"""
    opt = SQ.codon_optimize(seq, host)
    usage = SQ.CODON_USAGE[host]
    # 稀有密码子比例（相对适应度 < 0.15 视为稀有）
    rare = 0
    total = 0
    for aa, codons in usage.items():
        for codon, w in codons.items():
            total += 1
            if w < 0.15 and codon != "*":
                rare += 1
    rare_ratio = rare / total if total else 0.0
    cai = opt["cai"]
    # 评分：CAI 越高越好，GC 含量偏离 50% 略降分
    score = min(100.0, cai * 110.0)
    gc_penalty = abs(opt["gc_content"] - 0.52) * 60.0
    score = max(0.0, min(100.0, score - gc_penalty))
    return {
        "score": round(score, 1),
        "label": "高" if score >= 60 else ("中" if score >= 35 else "低"),
        "cai": cai,
        "gc_content": opt["gc_content"],
        "rare_codon_ratio": round(rare_ratio, 3),
        "host": host,
        "host_zh": SQ.HOST_LABELS.get(host, host),
        "note": "CAI 与 GC 含量是经验代理指标，实际表达还受启动子、mRNA 二级结构与蛋白酶影响。",
    }


# ---------------------------------------------------------------------------
# 化学降解热点
# ---------------------------------------------------------------------------
def degradation_hotspots(seq: str) -> List[Dict[str, object]]:
    """化学降解热点：脱酰胺（NG/NS）、氧化（Met/Trp）、异构化（DG）、蛋白酶切点。"""
    seq = seq.upper()
    spots: List[Dict[str, object]] = []
    for i in range(len(seq) - 1):
        d = seq[i:i + 2]
        if d in ("NG", "NS"):
            spots.append({"position": i + 1, "type": "脱酰胺(deamidation)",
                          "motif": d, "risk": "中",
                          "note": "天冬酰胺脱酰胺导致异构体与稳定性下降"})
        if d == "DG":
            spots.append({"position": i + 1, "type": "异构化(isomerization)",
                          "motif": d, "risk": "中",
                          "note": "天冬氨酸-甘氨酸易异构化为天冬氨酸-β"})
    for i, ch in enumerate(seq):
        if ch == "M":
            spots.append({"position": i + 1, "type": "氧化(oxidation)", "motif": "M",
                          "risk": "中", "note": "甲硫氨酸氧化"})
        elif ch == "W":
            spots.append({"position": i + 1, "type": "氧化(oxidation)", "motif": "W",
                          "risk": "高", "note": "色氨酸氧化，光/金属催化的典型热点"})
    # 蛋白酶切点：赖氨酸、精氨酸之后（胰蛋白酶）
    for i, ch in enumerate(seq[:-1]):
        if ch in "KR" and seq[i + 1] not in "P":
            spots.append({"position": i + 1, "type": "胰蛋白酶切点", "motif": f"{ch}|",
                          "risk": "低", "note": "内源胰蛋白酶切点"})
    return spots


# ---------------------------------------------------------------------------
# 翻译后修饰位点
# ---------------------------------------------------------------------------
def ptm_sites(seq: str) -> List[Dict[str, object]]:
    """翻译后修饰位点预测（N-糖基化基序 N-X-S/T 等）。"""
    seq = seq.upper()
    sites: List[Dict[str, object]] = []
    for i in range(len(seq) - 2):
        if seq[i] == "N" and seq[i + 1] != "P" and seq[i + 2] in "ST":
            sites.append({"position": i + 1, "type": "N-连接糖基化", "motif": seq[i:i + 3],
                          "risk": "中"})
        if seq[i] == "N" and seq[i + 1] == "P":
            sites.append({"position": i + 1, "type": "N-连接糖基化位点(被Pro抑制)",
                          "motif": seq[i:i + 3], "risk": "低"})
    return sites


# ---------------------------------------------------------------------------
# 结构层评分
# ---------------------------------------------------------------------------
def structure_quality_score(structure: Optional[dict], energy: Optional[dict] = None) -> Dict[str, object]:
    """设计质量分（0-100）：结构合理性 + 能量 + 可折叠性。"""
    if not structure:
        return {"score": 0.0, "components": {}, "note": "无结构数据"}
    residues = structure.get("residues", [])
    n = len(residues)
    if n == 0:
        return {"score": 0.0, "components": {}, "note": "无残基"}

    # 1) 坐标完整性
    backbone_ok = sum(1 for r in residues if all(k in r.get("atoms", {}) for k in ("N", "CA", "C", "O")))
    completeness = backbone_ok / n * 100.0

    # 2) 键长合理性（理想值附近比例）
    from . import geometry
    good_bonds = 0
    total_bonds = 0
    ideal = {"N-CA": 1.458, "CA-C": 1.525, "C-N": 1.329, "C-O": 1.231}
    for i in range(n - 1):
        a = residues[i].get("atoms", {})
        b = residues[i + 1].get("atoms", {})
        for (p1, p2), ref in ((("C", "N"), ideal["C-N"]),):
            if p1 in a and p2 in b:
                d = math.dist(a[p1], b[p2])
                total_bonds += 1
                if abs(d - ref) < 0.15:
                    good_bonds += 1
    bond_quality = good_bonds / total_bonds * 100.0 if total_bonds else 50.0

    # 3) 能量（若提供）：能量越负越好，按「每残基平均能量」归一化到 0-100
    energy_score = 50.0
    if energy and "total" in energy:
        e = float(energy["total"])
        per_res = e / max(1, n)
        span = ENERGY_PER_RESIDUE_MAX - ENERGY_PER_RESIDUE_MIN
        energy_score = max(0.0, min(100.0, 100.0 * (
            ENERGY_PER_RESIDUE_MAX - per_res) / span))

    # 4) 紧凑度（回转半径相对长度）
    try:
        ca = np.array([r["atoms"]["CA"] for r in residues if "CA" in r.get("atoms", {})], dtype=float)
        if len(ca) > 2:
            rg = float(np.sqrt(((ca - ca.mean(axis=0)) ** 2).sum(axis=1).mean()))
            ideal_rg = 2.2 * (n ** 0.38)
            compact = max(0.0, min(100.0, 100.0 - abs(rg - ideal_rg) / ideal_rg * 120.0))
        else:
            compact = 50.0
    except Exception:
        compact = 50.0

    comp = {
        "坐标完整性": round(completeness, 1),
        "主链几何质量": round(bond_quality, 1),
        "能量合理性": round(energy_score, 1),
        "结构紧凑度": round(compact, 1),
    }
    score = sum(comp.values()) / len(comp)
    return {"score": round(score, 1), "components": comp,
            "note": "基于几何完整性与能量的启发式评分。"}


def functional_potential_score(hits: List[dict], annotations: Optional[dict] = None) -> Dict[str, object]:
    """功能潜力分（0-100）：活性位点完整性 + 口袋质量 + 同源证据强度。"""
    if not hits:
        return {"score": 0.0, "components": {}, "note": "无同源命中，功能潜力无法评估"}
    top = hits[0]
    identity = float(top.get("seq_identity", 0.0) or 0.0)
    coverage = float(top.get("coverage", 0.0) or 0.0)
    # 不同检索后端返回的一致性量纲可能不一致（0-1 或 0-100），
    # 统一截断到 0-1，避免分项出现几百上千的越界值
    if identity > 1.0:
        identity = identity / 100.0
    if coverage > 1.0:
        coverage = coverage / 100.0
    identity = max(0.0, min(1.0, identity))
    coverage = max(0.0, min(1.0, coverage))
    comp = {
        "同源序列一致性": round(identity * 100, 1),
        "同源覆盖度": round(coverage * 100, 1),
        "命中多样性": round(min(100.0, len(hits) * 12.0), 1),
    }
    if annotations:
        has_go = bool(annotations.get("go_terms"))
        comp["功能注释完备度"] = 70.0 if has_go else 40.0
    score = sum(comp.values()) / len(comp)
    return {"score": round(max(0.0, min(100.0, score)), 1), "components": comp,
            "note": "基于同源命中强度与功能注释完备度的启发式评分。"}


def developability_score(seq: str, host: str = "E. coli") -> Dict[str, object]:
    """可开发性分（0-100）：溶解度 + 稳定性 + 低免疫原性 + 表达 + 修饰热点。"""
    seq = AA.standard_only(seq)[0]
    if not seq:
        # 空序列或完全不含标准氨基酸：不给任何默认高分，直接判 0
        return {
            "score": 0.0,
            "components": {"溶解度": 0.0, "聚集倾向(反向)": 0.0,
                           "免疫原性风险(反向)": 0.0, "蛋白稳定性": 0.0,
                           "表达可行性": 0.0, "化学热点(反向)": 0.0,
                           "修饰位点(反向)": 0.0},
            "details": {},
            "note": "序列为空或不含标准氨基酸，无法评估可开发性",
        }
    props = SQ.calculate_properties(seq)
    sol = solubility_score(seq)
    agg = aggregation_score(seq)
    imm = immunogenicity_score(seq)
    exp = expression_feasibility(seq, host)
    hotspots = degradation_hotspots(seq)
    ptms = ptm_sites(seq)

    # 不稳定指数 Biopython 允许为负（此时蛋白质极稳定），
    # 需双向截断在 [0, 100]，否则分项会超过满分
    stability = min(100.0, max(0.0, 100.0 - props.instability_index))
    comp = {
        "溶解度": sol["score"],
        "聚集倾向(反向)": round(100.0 - agg["score"], 1),
        "免疫原性风险(反向)": round(100.0 - imm["score"], 1),
        "蛋白稳定性": round(stability, 1),
        "表达可行性": exp["score"],
        "化学热点(反向)": round(max(0.0, 100.0 - len(hotspots) * 3.0), 1),
        "修饰位点(反向)": round(max(0.0, 100.0 - len(ptms) * 5.0), 1),
    }
    score = sum(comp.values()) / len(comp)
    return {
        "score": round(score, 1),
        "components": comp,
        "details": {"solubility": sol, "aggregation": agg, "immunogenicity": imm,
                    "expression": exp, "degradation_hotspots": hotspots,
                    "ptm_sites": ptms},
    }


# ---------------------------------------------------------------------------
# 综合报告
# ---------------------------------------------------------------------------
def radar_data(components: Dict[str, float]) -> List[List[float]]:
    """生成雷达图数据（角度-数值对）。"""
    labels = list(components.keys())
    n = len(labels)
    if n == 0:
        return []
    data: List[List[float]] = []
    for i, name in enumerate(labels):
        angle = 2 * math.pi * i / n
        value = float(components[name])
        data.append([round(math.degrees(angle), 2), round(value, 2)])
    return data


def full_report(seq: str, structure: Optional[dict] = None,
                hits: Optional[List[dict]] = None,
                annotations: Optional[dict] = None,
                energy: Optional[dict] = None,
                host: str = "E. coli") -> Dict[str, object]:
    """生成综合评估报告。"""
    design = structure_quality_score(structure, energy)
    functional = functional_potential_score(hits or [], annotations)
    develop = developability_score(seq, host)
    overall = (design["score"] * 0.3 + functional["score"] * 0.25 + develop["score"] * 0.45)
    return {
        "sequence_length": len(seq),
        "design_quality": design,
        "functional_potential": functional,
        "developability": develop,
        "overall_score": round(overall, 1),
        "radar_design": radar_data(design.get("components", {})),
        "radar_develop": radar_data(develop.get("components", {})),
        "disclaimer": ("本预测仅供研究参考，不构成实验指导，"
                       "实际实验需遵循机构生物安全委员会(IBC)审批。"),
    }


def report_markdown(report: Dict[str, object]) -> str:
    """把综合报告渲染为 Markdown 文本。"""
    lines = ["# ProteinForge Studio 综合评估报告", ""]
    lines.append(f"- 序列长度：{report.get('sequence_length')}")
    lines.append(f"- 综合得分：**{report.get('overall_score')}** / 100")
    lines.append("")

    for title, key in (("设计质量分", "design_quality"),
                       ("功能潜力分", "functional_potential"),
                       ("可开发性分", "developability")):
        sec = report.get(key, {})
        lines.append(f"## {title}：{sec.get('score', 0)}")
        comps = sec.get("components", {})
        if comps:
            lines.append("")
            lines.append("| 维度 | 得分 |")
            lines.append("| --- | --- |")
            for k, v in comps.items():
                lines.append(f"| {k} | {v} |")
        if sec.get("note"):
            lines.append("")
            lines.append(f"> {sec['note']}")
        lines.append("")

    lines.append("---")
    lines.append("")
    lines.append(f"*{report.get('disclaimer', '')}*")
    return "\n".join(lines)
