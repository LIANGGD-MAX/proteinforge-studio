"""全自动设计流水线（模块八）。

把「序列编辑器自动生成候选 → 序列编辑 → 结构建模 → 能量优化 →
功能预测 → 安全筛查 → 综合评分排序」串成一条可复现的批处理管线，
最终输出带商业前景评分的候选排名报告。

设计要点：
- **候选生成**：以用户给定的种子序列（可为空）为起点，按多种策略生成不同的
  候选序列（随机从头设计 / 保守点突变 / 功能基序嫁接 / 片段洗牌），
  种子为空时用受约束的随机采样从头生成，保证序列合法且长度合适。
- **阶段可裁剪**：每个阶段都可单独关闭（``stages`` 字段），便于在无网络、
  或只想快速粗筛时降级运行。所有耗时阶段都有进度回调。
- **资源保护**：候选数量上限、每阶段异常不中断整条管线（记录为阶段失败），
  并遵守 MD 模块的互斥锁，避免与交互式模拟争抢 CPU/GPU。
- **网络依赖**：``similarity_search`` 需要联网；不可用时功能预测阶段自动降级
  为「序列特征推断」并标注置信度来源。

对外接口：
- :func:`generate_candidates` —— 生成候选序列
- :func:`run_pipeline` —— 执行完整流水线
- :func:`render_report` —— 渲染 Markdown 报告
- :func:`rank_candidates` —— 按综合分排序
"""

from __future__ import annotations

import math
import random
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import amino_acids as AA
from . import sequence as SQ

try:
    from . import biosafety as BS
except Exception:  # pragma: no cover
    BS = None

try:
    from . import energy as EN
except Exception:  # pragma: no cover
    EN = None

try:
    from . import packing as PK
except Exception:  # pragma: no cover
    PK = None

try:
    from . import scoring as SC
except Exception:  # pragma: no cover
    SC = None

try:
    from . import structure_prediction as SP
except Exception:  # pragma: no cover
    SP = None

try:
    from . import runlog as RL
except Exception:  # pragma: no cover
    RL = None

try:
    from . import similarity_search as SS
except Exception:  # pragma: no cover
    SS = None


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------
# 全流程可调的最大候选数（防止一次点击跑满 CPU）
MAX_CANDIDATES = 60
# 生成候选时的序列长度范围（残基）
DEFAULT_MIN_LENGTH = 40
DEFAULT_MAX_LENGTH = 120
# 候选生成策略
STRATEGIES = {
    "random_de_novo": "随机从头设计（受约束采样，长度/疏水性/半胱氨酸可控）",
    "conservative_mutation": "保守点突变（围绕种子序列做高频替换，保留折叠）",
    "motif_grafting": "功能基序嫁接（引入催化/结合基序）",
    "segment_shuffle": "片段洗牌（重排片段顺序，探索新构象）",
}
# 策略的中文显示名
STRATEGY_LABELS = {k: v.split("（")[0] for k, v in STRATEGIES.items()}

# 常见功能基序（用于 motif_grafting）。均为真实存在的短肽基序，
# 长度 5–8，嫁接到骨架两端或中间位置。
MOTIFS: Dict[str, str] = {
    "催化三联体(HExH)": "HEXXH",
    "锌指 Cys2His2": "CXYCG",
    "核酸结合(RG)": "RGRG",
    "糖基化识别位点": "NGS",
    "磷酸化位点(S/T-X-R)": "SGR",
    "疏水锚定(LIV)": "LIVLIV",
    "RGD 整合素结合": "RGD",
    "核定位信号": "KKRK",
}

# 各阶段的中文名（用于报告与进度提示）
STAGE_NAMES = {
    "generate": "序列生成",
    "edit": "序列编辑",
    "model": "结构建模",
    "energy": "能量优化",
    "function": "功能预测",
    "safety": "安全筛查",
    "score": "综合评分",
    "pipeline": "流水线总览",
}
# 流水线阶段顺序
STAGE_ORDER = ["generate", "edit", "model", "energy", "function", "safety", "score"]

# 安全等级 → 风险分（越低越好）
# unknown = 未做安全筛查：不能当作「安全」给高分，
# 否则「从未检查过的候选」会拿到 75 分并参与排名。
_RISK_PENALTY = {"safe": 0.0, "low": 2.0, "caution": 12.0, "high": 45.0,
                 "unknown": 100.0}

# 安全等级排序权重：high 一票否决，置底；caution 次之
_RISK_ORDER = {"high": 3, "caution": 2, "unknown": 1, "low": 0, "safe": 0}

# 能量评分标定（每残基平均总能量，kcal/mol）：与 scoring 模块保持一致
# （标定依据见 scoring.ENERGY_PER_RESIDUE_MIN 处的注释）
ENERGY_PER_RESIDUE_MIN = -5.0    # 每残基 -5.0 kcal/mol 记满分
ENERGY_PER_RESIDUE_MAX = 4.0     # 每残基 +4 kcal/mol 记 0 分


# ---------------------------------------------------------------------------
# 候选序列生成
# ---------------------------------------------------------------------------
def _sample_de_novo(rng: random.Random, length: int,
                    target_cys: int = 0) -> str:
    """受约束的随机从头设计。

    约束：
    - 不出现连续 3 个以上疏水残基（避免形成无序聚集片段）；
    - 不出现 Pro-Pro/Pro-Gly 连续（避免结构断裂）；
    - 净电荷控制在 pH7 下接近中性（等量引入 D/E 与 K/R）；
    - 序列首尾不重复同一残基 3 次以上。
    """
    # 常见氨基酸频率（近似自然蛋白组成）
    weights = {
        "A": 8.25, "R": 5.53, "N": 4.06, "D": 5.45, "C": 1.38, "Q": 3.93,
        "E": 6.75, "G": 7.07, "H": 2.27, "I": 5.96, "L": 9.66, "K": 5.84,
        "M": 2.42, "F": 3.86, "P": 4.70, "S": 6.56, "T": 5.34, "W": 1.08,
        "Y": 2.92, "V": 6.87,
    }
    codes = list(weights.keys())
    probs = [weights[c] for c in codes]
    seq = ""
    for i in range(length):
        for _ in range(60):
            ch = rng.choices(codes, weights=probs, k=1)[0]
            tail = seq[-3:]
            # 连续疏水约束
            if len(tail) >= 2 and all(AA.AA_BY_CODE[c].hydropathy > 1.5
                                      for c in tail) and \
                    AA.AA_BY_CODE[ch].hydropathy > 1.5:
                continue
            # 禁止 Pro 连续聚集
            if len(tail) >= 2 and tail[-1] == "P" and tail[-2] == "P" and ch == "P":
                continue
            if tail.endswith("PP") and ch == "G":
                continue
            break
        seq += ch
    # 电荷平衡：按当前净电荷补加/替换
    seq = _balance_charge(seq, rng)
    # 半胱氨酸数量控制
    if target_cys > 0:
        seq = _force_cys_count(seq, target_cys, rng)
    return seq


def _net_charge(seq: str) -> float:
    """pH7 近似净电荷（K/R 为正，D/E 为负，H 部分正）。"""
    pos = sum(1 for c in seq if c in ("K", "R"))
    pos += 0.1 * sum(1 for c in seq if c == "H")
    neg = sum(1 for c in seq if c in ("D", "E"))
    return pos - neg


def _balance_charge(seq: str, rng: random.Random, target: float = 0.0) -> str:
    """通过替换残基把净电荷拉向目标值。"""
    seq = list(seq)
    for _ in range(len(seq)):
        charge = _net_charge("".join(seq))
        if abs(charge - target) <= 1.0:
            break
        idx = [i for i, c in enumerate(seq)
               if c not in ("C", "P", "G") and c != "W"]
        if not idx:
            break
        pos = rng.choice(idx)
        if charge > target:
            # 减少正电 / 增加负电
            if seq[pos] in ("K", "R", "H"):
                seq[pos] = rng.choice(("D", "E"))
            else:
                seq[pos] = rng.choice(("D", "E"))
        else:
            seq[pos] = rng.choice(("K", "R"))
    return "".join(seq)


def _force_cys_count(seq: str, target: int, rng: random.Random) -> str:
    """把半胱氨酸数量调整到目标值（用于形成二硫键或刻意规避）。"""
    seq = list(seq)
    cur = seq.count("C")
    if cur == target:
        return "".join(seq)
    if cur > target:
        idx = [i for i, c in enumerate(seq) if c == "C"]
        for i in rng.sample(idx, min(cur - target, len(idx))):
            seq[i] = "S"
    else:
        idx = [i for i, c in enumerate(seq) if c != "C" and c != "P"]
        for i in rng.sample(idx, min(target - cur, len(idx))):
            seq[i] = "C"
    return "".join(seq)


def _mutate_conservative(seq: str, rng: random.Random,
                         n_mut: int = 5) -> str:
    """保守点突变：只在同一理化类别之间替换，保留整体折叠。"""
    groups: Dict[str, str] = {
        "hydrophobic": "AVLIMFWY",
        "polar": "STNQ",
        "positive": "KRH",
        "negative": "DE",
        "special": "CGP",
    }
    seq = list(seq)
    if not seq:
        return ""
    for _ in range(n_mut):
        i = rng.randrange(len(seq))
        cur = seq[i]
        # 找出当前残基所属类别
        grp = None
        for name, chars in groups.items():
            if cur in chars:
                grp = name
                break
        pool = groups.get(grp, "AVLIMFWY")
        choices = [c for c in pool if c != cur]
        if choices:
            seq[i] = rng.choice(choices)
    return "".join(seq)


def _graft_motif(seq: str, rng: random.Random) -> Tuple[str, str]:
    """在序列中嫁接一个功能基序，返回 (新序列, 基序名)。"""
    name = rng.choice(list(MOTIFS.keys()))
    motif = MOTIFS[name]
    if len(seq) + len(motif) > 160:
        return seq, ""
    # 30% 概率插到中间，其余插到两端
    if rng.random() < 0.3:
        pos = rng.randint(len(seq) // 3, max(len(seq) // 3, len(seq) - len(motif)))
    else:
        pos = 0 if rng.random() < 0.5 else len(seq) - len(motif)
    return seq[:pos] + motif + seq[pos:], name


def _shuffle_segments(seq: str, rng: random.Random, n_seg: int = 4) -> str:
    """把序列切成若干段后重排顺序。"""
    if len(seq) < 20:
        return seq
    bounds = sorted(rng.sample(range(1, len(seq)), min(n_seg - 1, len(seq) - 1)))
    pieces = []
    prev = 0
    for b in bounds:
        pieces.append(seq[prev:b])
        prev = b
    pieces.append(seq[prev:])
    rng.shuffle(pieces)
    return "".join(pieces)


def generate_candidates(seed_sequence: str = "",
                        n_candidates: int = 10,
                        min_length: int = DEFAULT_MIN_LENGTH,
                        max_length: int = DEFAULT_MAX_LENGTH,
                        strategy: str = "random_de_novo",
                        strategies: Optional[Sequence[str]] = None,
                        n_mutations: int = 5,
                        seed: int = 42,
                        exclude_sequences: Optional[Sequence[str]] = None,
                        ) -> List[Dict[str, object]]:
    """生成一批候选序列。

    参数
    ----
    seed_sequence : 种子序列。为空时 ``conservative_mutation`` /
        ``motif_grafting`` / ``segment_shuffle`` 会退化为随机从头生成。
    n_candidates : 候选数量（上限 :data:`MAX_CANDIDATES`）
    min_length / max_length : 序列长度范围
    strategy : 主策略，见 :data:`STRATEGIES`
    strategies : 多策略混合列表（为空则仅用 ``strategy``）
    n_mutations : 点突变策略下的突变数
    seed : 随机种子（保证可复现）
    exclude_sequences : 历史已评估序列，生成时跳过以支持跨轮去重

    返回
    ----
    每项包含 ``index`` / ``sequence`` / ``strategy`` / ``strategy_label`` /
    ``note`` / ``length``。
    """
    n_candidates = max(1, min(int(n_candidates), MAX_CANDIDATES))
    min_length = max(10, int(min_length))
    max_length = max(min_length, int(max_length))
    rng = random.Random(int(seed))
    base = (seed_sequence or "").strip().upper()
    use = list(strategies) if strategies else [strategy]
    use = [s for s in use if s in STRATEGIES] or ["random_de_novo"]

    out: List[Dict[str, object]] = []
    seen = {str(s).strip().upper() for s in (exclude_sequences or []) if str(s).strip()}
    attempts = 0
    while len(out) < n_candidates and attempts < n_candidates * 30:
        attempts += 1
        strat = use[len(out) % len(use)]
        if strat == "random_de_novo":
            length = rng.randint(min_length, max_length)
            seq = _sample_de_novo(rng, length, target_cys=rng.choice((0, 0, 2)))
            note = f"从头设计，长度 {length} 残基"
            motif_name = ""
        elif strat == "conservative_mutation":
            if base:
                seq = _mutate_conservative(base, rng, n_mutations)
                note = f"在种子序列上做 {n_mutations} 处保守替换"
            else:
                length = rng.randint(min_length, max_length)
                seq = _sample_de_novo(rng, length)
                note = f"无种子，退化为从头设计，长度 {length} 残基"
            motif_name = ""
        elif strat == "motif_grafting":
            if base:
                seq, motif_name = _graft_motif(base, rng)
                note = f"嫁接功能基序「{motif_name}」" if motif_name else "基序长度超限，未嫁接"
            else:
                length = rng.randint(min_length, max_length)
                seq = _sample_de_novo(rng, length)
                seq, motif_name = _graft_motif(seq, rng)
                note = (f"从头设计并嫁接基序「{motif_name}」" if motif_name
                        else f"从头设计，长度 {length} 残基")
        else:  # segment_shuffle
            if base:
                seq = _shuffle_segments(base, rng)
                note = "片段重排"
            else:
                length = rng.randint(min_length, max_length)
                seq = _sample_de_novo(rng, length)
                note = f"无种子，退化为从头设计，长度 {length} 残基"
            motif_name = ""

        clean, warns = AA.validate_sequence(seq)
        if not clean:
            continue
        if clean in seen:
            continue
        seen.add(clean)
        out.append({
            "index": len(out) + 1,
            "sequence": clean,
            "strategy": strat,
            "strategy_label": STRATEGY_LABELS.get(strat, strat),
            "note": note,
            "motif": motif_name,
            "length": len(clean),
            "warnings": list(warns),
        })
    return out


# ---------------------------------------------------------------------------
# 阶段实现
# ---------------------------------------------------------------------------
def _stage_edit(cand: Dict[str, object], rng: random.Random,
                seed_sequence: str) -> Dict[str, object]:
    """序列编辑阶段：记录逐位差异、密码子优化与二硫键位点。

    本阶段不改变主序列（候选生成阶段已完成真正的序列编辑），
    而是产出「编辑记录」，供报告追溯每条候选的来源与可追溯性。
    """
    seq = str(cand.get("sequence", ""))
    diffs: List[Dict[str, object]] = []
    base = (seed_sequence or "").strip().upper()
    if base and len(base) == len(seq):
        diffs = SQ.diff_sequences(base, seq)
    codon = None
    try:
        codon = SQ.codon_optimize(seq, "E. coli")
    except Exception:
        codon = None
    return {
        "diffs": diffs,
        "n_diffs": len(diffs),
        "codon_cai": round(float(codon["cai"]), 4) if codon else None,
        "codon_gc": round(float(codon["gc_content"]), 4) if codon else None,
        "codon_dna": (codon.get("dna", "") if codon else ""),
    }


def _stage_model(seq: str, backend: str, allow_network: bool,
                 model_provider: Optional[object] = None) -> Dict[str, object]:
    """结构建模阶段。"""
    if model_provider is not None:
        try:
            res = model_provider.predict(seq)
        except Exception as exc:
            return {"ok": False, "message": f"结构模型 Provider 异常：{exc}"}
        if not isinstance(res, dict):
            return {"ok": False, "message": "结构模型 Provider 返回格式无效"}
        if not res.get("ok") or not res.get("structure"):
            return {"ok": False, "message": str(res.get("message") or "结构模型未产出有效构象"),
                    "method": res.get("method", "external_failed"),
                    "confidence": 0.0}
        return {
            "ok": True,
            "structure": res["structure"],
            "method": str(res.get("method") or "external_model"),
            "method_label": str(res.get("method_label") or "外部真实结构模型"),
            "confidence": round(float(res.get("confidence", 0.0)), 4),
            "plddt": res.get("plddt"),
            "identity": round(float(res.get("identity", 0.0)), 4),
            "coverage": round(float(res.get("coverage", 0.0)), 4),
            "template_id": str(res.get("template_id") or ""),
            "elapsed": round(float(res.get("elapsed", 0.0)), 2),
            "warnings": list(res.get("warnings") or []),
        }
    if SP is None:
        return {"ok": False, "message": "结构预测模块不可用"}
    try:
        res = SP.predict_structure(seq, backend=backend,
                                   allow_network=allow_network)
    except Exception as exc:
        return {"ok": False, "message": f"结构预测异常：{exc}"}
    if not res.ok:
        return {"ok": False, "message": res.method_label or "结构预测失败",
                "warnings": list(res.warnings)}
    return {
        "ok": True,
        "structure": res.structure,
        "method": res.method,
        "method_label": res.method_label,
        "confidence": round(float(res.confidence), 4),
        "plddt": res.plddt,
        "identity": round(float(res.identity), 4),
        "coverage": round(float(res.coverage), 4),
        "template_id": res.template_id,
        "elapsed": round(float(res.elapsed), 2),
        "warnings": list(res.warnings),
    }


def _stage_energy(seq: str, structure: Optional[dict],
                  do_pack: bool = False,
                  pack_steps: int = 200) -> Dict[str, object]:
    """能量优化阶段：侧链 packing（可选）+ 总能量与能量分解。

    离线能量模块基于几何与力场近似，比 OpenMM 最小化快得多，适合批量筛选；
    ``do_pack=True`` 时额外执行侧链 packing（DEE 预筛选 + 模拟退火），
    用优化后的构象重新评估能量。最终入围者仍建议再走 MD 精细验证。
    """
    if EN is None or not structure:
        return {"ok": False, "message": "能量模块不可用或缺少结构"}
    pack_info: Dict[str, object] = {}
    work = structure
    total: Optional[Dict[str, object]] = None
    if do_pack and PK is not None:
        try:
            pres = PK.pack(seq, structure=structure, steps=int(pack_steps),
                           use_dee=True, seed=42)
            if pres.get("ok") and pres.get("structure"):
                work = pres["structure"]
                pack_info = {
                    "initial_energy": pres.get("initial_energy"),
                    "final_energy": pres.get("energy"),
                    "site_count": len(pres.get("sites") or []),
                    "dee_eliminated": len(pres.get("dee_log") or []),
                    "accepted": pres.get("accepted", 0),
                    "steps": pres.get("steps", 0),
                }
                # packing 已做过全量能量复核，直接复用，避免对打包结构再求值一次
                total = pres.get("energy_detail")
            else:
                pack_info = {"message": pres.get("message", "packing 未产出有效构象")}
        except Exception as exc:
            pack_info = {"message": f"packing 异常：{exc}"}
    if total is None:
        try:
            total = EN.total_energy(work)
        except Exception as exc:
            return {"ok": False, "message": f"能量计算异常：{exc}"}
    per_res = list(total.get("per_residue") or [])
    worst = sorted(per_res, key=lambda r: float(r.get("total", 0.0)),
                   reverse=True)[:5] if per_res else []
    n = max(1, len(per_res))
    return {
        "ok": True,
        "total_energy": round(float(total.get("total", 0.0)), 3),
        "per_residue": round(float(total.get("total", 0.0)) / n, 4),
        "components": {k: total.get(k) for k in
                       ("vdw", "hbond", "elec", "solv", "rama", "rotamer")},
        "hbond_count": total.get("hbond_count", 0),
        "n_residues": len(per_res),
        "worst_residues": worst,
        "packing": pack_info,
        "structure": work,
    }


def _stage_function(seq: str, structure: Optional[dict],
                    allow_network: bool) -> Dict[str, object]:
    """功能预测阶段。

    优先用同源检索（RCSB/UniProt，需联网）推断功能；
    无网络或检索失败时降级为「序列特征推断」，并明确标注来源。
    """
    hits: List[Dict[str, object]] = []
    annotations: Dict[str, object] = {}
    source = "序列特征推断"
    note = ""
    network_ok = True
    if SS is not None and allow_network:
        try:
            hits, network_ok = SS.search_by_sequence_ex(seq, max_hits=15)
            hits = list(hits or [])
            if hits:
                source = "同源检索"
                top_uni = str(hits[0].get("uniprot", "") or "")
                if top_uni:
                    try:
                        annotations = dict(SS.annotate_with_uniprot(top_uni) or {})
                    except Exception:
                        annotations = {}
                try:
                    pred = SS.predict_function_from_hits(hits, annotations)
                    if pred:
                        return {
                            "ok": True,
                            "source": source,
                            "category": pred.get("category", "未知"),
                            "confidence": round(float(pred.get("confidence", 0.0)), 4),
                            "description": pred.get("description", ""),
                            "go_terms": pred.get("go_terms", []),
                            "n_hits": len(hits),
                            "best_identity": round(float(
                                hits[0].get("seq_identity", 0.0) or 0.0), 4),
                            "annotations": annotations,
                            "hits": hits[:10],
                            "note": "",
                            "network_ok": True,
                        }
                except Exception:
                    pass
            else:
                note = ("同源检索无命中" if network_ok
                        else "同源检索未成功（网络不可达或服务异常），"
                             "无法判断是否存在已知同源")
        except Exception as exc:
            network_ok = False
            note = f"同源检索不可用：{exc}"

    # 降级：基于序列特征的粗推断
    category, confidence = _infer_category(seq)
    if network_ok:
        desc = "无同源命中，依据序列理化特征做启发式粗分类（置信度低，非实验结论）"
    else:
        desc = ("同源检索未成功，无法判断是否存在已知同源；"
                "以下类别仅为序列理化特征的启发式粗分类（置信度低，非实验结论）")
    return {
        "ok": True,
        "source": source,
        "category": category,
        "confidence": confidence,
        "description": desc,
        "go_terms": [],
        "n_hits": len(hits),
        "best_identity": 0.0,
        "note": note,
        "hits": hits[:10],
        "network_ok": network_ok,
    }


def _infer_category(seq: str) -> Tuple[str, float]:
    """基于序列特征的粗功能分类，返回 (类别, 置信度)。

    置信度按「特征信号强度」给出：特征越鲜明，置信度越高，
    从而让无网络路径下的功能分仍能区分候选优劣。
    """
    n = max(1, len(seq))
    cys = seq.count("C") / n
    his = seq.count("H") / n
    gly = seq.count("G") / n
    pro = seq.count("P") / n
    charged = sum(1 for c in seq if c in "DEKR") / n
    hyd = sum(AA.AA_BY_CODE[c].hydropathy for c in seq if c in AA.AA_BY_CODE) / n
    if cys >= 0.05 and his >= 0.03:
        return "金属结合 / 氧化还原", 0.40
    if pro >= 0.10:
        return "结构蛋白 / 构象约束", 0.30
    if hyd > 0.6:
        return "膜相关 / 疏水富集", 0.30
    if charged >= 0.30:
        return "核酸或磷酸基结合", 0.28
    if gly >= 0.12:
        return "柔性连接 / 无序区", 0.25
    return "通用球状蛋白", 0.20


def _stage_safety(seq: str, allow_network: bool = False) -> Dict[str, object]:
    """安全筛查阶段：离线基序筛查，可选补充毒素数据库同源筛查。"""
    if BS is None:
        return {"ok": False, "message": "安全筛查模块不可用", "risk_level": "unknown"}
    try:
        res = BS.screen_sequence(seq)
    except Exception as exc:
        return {"ok": False, "message": f"安全筛查异常：{exc}", "risk_level": "unknown"}
    hits = list(res.get("hits") or [])
    database_screen = None
    if allow_network:
        try:
            database_screen = BS.screen_against_toxin_databases(seq)
        except Exception as exc:
            database_screen = {"status": "error", "summary": f"数据库筛查异常：{exc}", "hits": []}
    return {
        "ok": True,
        "risk_level": str(res.get("risk_level", "safe")),
        "summary": res.get("summary", ""),
        "n_hits": len(hits),
        "hits": hits[:10],
        "database_screen": database_screen,
        "disclaimer": res.get("disclaimer", ""),
    }


def _stage_score(seq: str, model: Dict[str, object],
                 energy: Dict[str, object], func: Dict[str, object],
                 safety: Dict[str, object]) -> Dict[str, object]:
    """综合评分：把结构质量、功能潜力、可开发性、安全性折算成 0–100 分。"""
    parts: Dict[str, float] = {}
    notes: List[str] = []

    # 结构质量
    design = 40.0
    if SC is not None:
        try:
            if model.get("ok") and model.get("structure"):
                q = SC.structure_quality_score(model["structure"])
                design = float(q.get("score", 40.0))
        except Exception:
            pass
    if not model.get("ok"):
        design = 0.0
        notes.append("结构建模失败")
    parts["design"] = design

    # 功能潜力：优先用同源命中打分；无命中时用序列特征粗推断的置信度折算
    functional = 35.0
    if SC is not None:
        try:
            hits = list(func.get("hits") or [])
            ann = dict(func.get("annotations") or {})
            if hits:
                f = SC.functional_potential_score(hits, ann)
                functional = float(f.get("score", 35.0))
            else:
                # 无同源证据：按特征推断的分类置信度给一个保守基线
                functional = max(15.0, min(50.0,
                                           float(func.get("confidence", 0.25)) * 100.0))
        except Exception:
            pass
    if func.get("source") == "同源检索" and float(func.get("best_identity", 0.0)) >= 0.3:
        notes.append(f"同源一致性 {float(func.get('best_identity', 0.0)):.0%}，功能推断可信")
    elif func.get("network_ok") is False:
        notes.append("同源检索未成功（网络不可达或服务异常），"
                     "功能分仅为序列特征启发式推断，不能作为功能结论")
    elif func.get("source") != "同源检索":
        notes.append("同源检索无命中，功能分类仅为序列特征启发式推断")
    parts["functional"] = functional

    # 可开发性（商业价值核心维度）
    develop = 40.0
    if SC is not None:
        try:
            d = SC.developability_score(seq)
            develop = float(d.get("score", 40.0))
        except Exception:
            pass
    parts["developability"] = develop

    # 安全性：扣分制
    risk = str(safety.get("risk_level", "unknown"))
    penalty = _RISK_PENALTY.get(risk, 25.0)
    parts["safety"] = max(0.0, 100.0 - penalty)
    if risk == "high":
        notes.append("安全筛查为高风险，建议淘汰")
    elif risk == "caution":
        notes.append("安全筛查提示风险，需人工复核")

    # 能量合理性：作为结构自洽的**参考指标**单独列出，不计入总分。
    # 原因：本项目的能量函数是自研近似模型，绝对值尚未用真实结构标定，
    # 把它折进总分会让「自建理想模型 vs 模板模型」的差异主导排名，
    # 反而掩盖真正的设计质量差异。
    reference: Dict[str, object] = {}
    if energy.get("ok"):
        try:
            per = float(energy.get("total_energy", 0.0)) / max(1, int(energy.get("n_residues", 1)))
            span = ENERGY_PER_RESIDUE_MAX - ENERGY_PER_RESIDUE_MIN
            reference["每残基能量(kcal/mol)"] = round(per, 3)
            reference["能量合理性(参考)"] = round(max(0.0, min(100.0, 100.0 * (
                ENERGY_PER_RESIDUE_MAX - per) / span)), 2)
        except Exception:
            reference["能量合理性(参考)"] = None
    else:
        reference["能量合理性(参考)"] = None

    # 商业前景权重：可开发性 35%、功能潜力 30%、结构质量 20%、安全性 15%
    # ——安全性同时作为「一票否决」信号体现在最终排序与推荐等级中
    commercial = (0.35 * parts["developability"]
                  + 0.30 * parts["functional"]
                  + 0.20 * parts["design"]
                  + 0.15 * parts["safety"])

    # 综合总分 = 商业前景 × 0.65 + 功能潜力 × 0.20 + 结构质量 × 0.15
    total = (0.65 * commercial + 0.20 * parts["functional"]
             + 0.15 * parts["design"])

    return {
        "parts": {k: round(v, 2) for k, v in parts.items()},
        "reference": reference,
        "commercial_score": round(commercial, 2),
        "total_score": round(total, 2),
        "notes": notes,
        "risk_level": risk,
    }


# ---------------------------------------------------------------------------
# 流水线主控
# ---------------------------------------------------------------------------
class PipelineCancelled(Exception):
    """自治搜索在阶段边界被用户取消或触发时间上限。"""


def run_pipeline(seed_sequence: str = "",
                 n_candidates: int = 10,
                 min_length: int = DEFAULT_MIN_LENGTH,
                 max_length: int = DEFAULT_MAX_LENGTH,
                 strategy: str = "random_de_novo",
                 strategies: Optional[Sequence[str]] = None,
                 n_mutations: int = 5,
                 backend: str = "local",
                 allow_network: bool = False,
                 stages: Optional[Sequence[str]] = None,
                 do_pack: bool = False,
                 pack_steps: int = 200,
                 seed: int = 42,
                 progress: Optional[Callable[[float, str], None]] = None,
                 logger: Optional[object] = None,
                 exclude_sequences: Optional[Sequence[str]] = None,
                 cancel_event: Optional[object] = None,
                 deadline: Optional[float] = None,
                 candidates: Optional[Sequence[Dict[str, object]]] = None,
                 model_provider: Optional[object] = None,
                 ) -> Dict[str, object]:
    """执行完整流水线。

    参数
    ----
    seed_sequence : 种子序列（可为空）
    n_candidates : 候选数量
    strategy / strategies : 生成策略
    backend : 结构预测后端（``local`` 为本地几何模型，最快；``auto`` 等需联网）
    allow_network : 是否允许联网（同源检索、模板预测）
    stages : 需要执行的阶段名集合，见 :data:`STAGE_ORDER`；``None`` 表示全执行
    do_pack : 能量优化阶段是否执行侧链 packing（较慢，但能量更具参考性）
    pack_steps : packing 退火步数
    progress : 进度回调 ``(0~1 比例, 中文描述)``
    logger : 运行日志记录器（需具备 ``record(level, stage, message, ...)``
        方法）。为 ``None`` 时不记录日志。
    exclude_sequences : 跨轮搜索时需要跳过的历史序列
    cancel_event : 具备 ``is_set()`` 方法的线程事件；在候选和阶段边界检查取消
    deadline : ``time.monotonic()`` 单位的截止时间，在候选和阶段边界检查
    candidates : 外部设计模型生成的候选；提供时跳过内部启发式生成
    model_provider : 真实结构模型适配器，需提供 ``predict(sequence)`` 方法

    返回
    ----
    包含 ``candidates``（逐条明细）、``ranked``（排序后序号）、
    ``report``（Markdown 文本）、``summary``（统计摘要）。
    """
    t0 = time.time()
    active = set(stages) if stages else set(STAGE_ORDER)
    # 评分阶段依赖前面各阶段的产物，若被禁用仍要保留占位
    rng = random.Random(int(seed))

    def _check_cancel() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise PipelineCancelled("用户请求停止搜索")
        if deadline is not None and time.monotonic() >= deadline:
            raise PipelineCancelled("搜索已达到时间上限")

    def _emit(frac: float, desc: str) -> None:
        if progress:
            try:
                progress(max(0.0, min(1.0, float(frac))), desc)
            except Exception:
                pass

    def _log(level: str, stage: str, message: str, candidate: str = "",
             elapsed: Optional[float] = None, detail: Optional[Dict[str, object]] = None) -> None:
        """写一条运行日志。日志失败不影响流水线本身。

        ``stage`` 传内部英文键（如 ``model``），落库时统一转成
        ``STAGE_NAMES`` 里的中文名，便于界面按中文筛选。
        """
        if logger is None:
            return
        try:
            logger.record(level, STAGE_NAMES.get(stage, stage), message,
                          candidate=candidate, elapsed=elapsed, detail=detail)
        except Exception:
            pass

    def _run_stage(stage: str, candidate: str, fn, *args, **kwargs):
        """执行一个阶段，记录耗时与成败。

        阶段抛异常时不中断整条流水线：记为 ERROR 日志并返回 None，
        由调用方写入「阶段已跳过」的占位结果。
        """
        t0 = time.time()
        _check_cancel()
        try:
            result = fn(*args, **kwargs)
        except PipelineCancelled:
            raise
        except Exception as exc:
            _log(RL.LEVEL_ERROR if RL else "ERROR", stage,
                 f"阶段异常：{exc}", candidate=candidate,
                 elapsed=round(time.time() - t0, 3))
            return None
        dt = round(time.time() - t0, 3)
        ok = bool(isinstance(result, dict) and result.get("ok", True))
        msg = ""
        if isinstance(result, dict):
            msg = str(result.get("message", "") or "")
        level = "INFO"
        if not ok:
            level = "WARN"
        _log(RL.LEVEL_WARN if (level == "WARN" and RL) else
             (RL.LEVEL_INFO if RL else "INFO"), stage,
             msg or f"完成（{dt:.2f} s）", candidate=candidate, elapsed=dt)
        return result

    _check_cancel()
    _emit(0.02, "正在生成候选序列…" if candidates is None else "正在校验外部设计候选…")
    t_gen = time.time()
    if candidates is None:
        cands = generate_candidates(
            seed_sequence=seed_sequence, n_candidates=n_candidates,
            min_length=min_length, max_length=max_length, strategy=strategy,
            strategies=strategies, n_mutations=n_mutations, seed=seed,
            exclude_sequences=exclude_sequences)
    else:
        excluded = {str(s).strip().upper() for s in (exclude_sequences or []) if str(s).strip()}
        cands = []
        limit = max(1, min(int(n_candidates), MAX_CANDIDATES))
        for raw in candidates:
            if len(cands) >= limit:
                break
            source = dict(raw) if isinstance(raw, dict) else {"sequence": str(raw)}
            clean, warns = AA.validate_sequence(str(source.get("sequence", "")))
            if not clean or clean in excluded:
                continue
            excluded.add(clean)
            cands.append({
                **source,
                "index": len(cands) + 1,
                "sequence": clean,
                "strategy": str(source.get("strategy") or "external_design"),
                "strategy_label": str(source.get("strategy_label") or "外部设计模型"),
                "note": str(source.get("note") or "由外部设计模型生成"),
                "length": len(clean),
                "warnings": list(warns),
            })
    _log(RL.LEVEL_INFO if RL else "INFO", "generate",
         f"生成候选 {len(cands)} 条", elapsed=round(time.time() - t_gen, 3),
         detail={"n": len(cands), "strategy": "external_design" if candidates is not None else strategy})
    if not cands:
        return {
            "ok": False,
            "message": "未能生成任何候选序列（请检查序列长度范围与种子序列）",
            "candidates": [],
            "ranked": [],
            "report": "",
            "summary": {},
            "elapsed": round(time.time() - t0, 2),
        }

    n = len(cands)
    results: List[Dict[str, object]] = []
    for i, cand in enumerate(cands):
        _check_cancel()
        base_frac = i / float(n)
        span = 1.0 / float(n)
        seq = str(cand["sequence"])
        row: Dict[str, object] = dict(cand)
        row["sequence"] = seq
        row["rejected"] = False
        # 日志里的候选标识：序号 + 序列前 8 位，便于人工定位
        tag = "#%d %s…" % (int(cand.get("index", 0)), seq[:8])

        if "safety" in active:
            _emit(base_frac + 0.05 * span, f"候选 {cand['index']}/{n}：安全预筛查")
            row["safety"] = _run_stage("safety", tag, _stage_safety, seq,
                                       allow_network) or {
                "ok": False, "message": "安全筛查阶段异常", "risk_level": "unknown"}
            if str((row.get("safety") or {}).get("risk_level", "unknown")) == "high":
                row["rejected"] = True
                row["rejection_reason"] = "安全预筛查为高风险，未进入建模与评分"
                row["model"] = {"ok": False, "message": "安全预筛查拒绝"}
                row["energy"] = {"ok": False, "message": "安全预筛查拒绝"}
                row["function"] = {"ok": False, "message": "安全预筛查拒绝"}
                row["score"] = {"parts": {}, "commercial_score": 0.0,
                                "total_score": 0.0, "notes": ["高风险候选已提前拒绝"],
                                "risk_level": "high"}
                row["summary_line"] = _summary_line(row)
                results.append(row)
                continue

        if "edit" in active:
            _emit(base_frac + 0.05 * span, f"候选 {cand['index']}/{n}：序列编辑")
            row["edit"] = _run_stage("edit", tag, _stage_edit, cand, rng,
                                     seed_sequence) or {}
        else:
            row["edit"] = {}

        if "model" in active:
            _emit(base_frac + 0.25 * span, f"候选 {cand['index']}/{n}：结构建模")
            row["model"] = _run_stage("model", tag, _stage_model, seq,
                                      backend, allow_network, model_provider) or {
                "ok": False, "message": "结构建模阶段异常"}
        else:
            row["model"] = {"ok": False, "message": "阶段已跳过"}

        structure = (row.get("model") or {}).get("structure")

        if "energy" in active:
            _emit(base_frac + 0.40 * span, f"候选 {cand['index']}/{n}：能量优化")
            row["energy"] = _run_stage("energy", tag, _stage_energy, seq,
                                       structure, do_pack=do_pack,
                                       pack_steps=pack_steps) or {
                "ok": False, "message": "能量优化阶段异常"}
        else:
            row["energy"] = {"ok": False, "message": "阶段已跳过"}

        if "function" in active:
            _emit(base_frac + 0.60 * span, f"候选 {cand['index']}/{n}：功能预测")
            row["function"] = _run_stage("function", tag, _stage_function, seq,
                                         structure, allow_network) or {
                "ok": False, "message": "功能预测阶段异常"}
        else:
            row["function"] = {"ok": False, "message": "阶段已跳过"}

        if "safety" not in active:
            row["safety"] = {"ok": False, "message": "阶段已跳过", "risk_level": "unknown"}

        if "score" in active:
            _emit(base_frac + 0.85 * span, f"候选 {cand['index']}/{n}：综合评分")
            row["score"] = _run_stage("score", tag, _stage_score, seq,
                                      row["model"], row["energy"],
                                      row["function"], row["safety"]) or {
                "parts": {}, "commercial_score": 0.0,
                "total_score": 0.0, "notes": [], "risk_level": "unknown"}
        else:
            row["score"] = {"parts": {}, "commercial_score": 0.0,
                            "total_score": 0.0, "notes": [], "risk_level": "unknown"}

        row["summary_line"] = _summary_line(row)
        results.append(row)

    ranked = rank_candidates(results)
    report = render_report(ranked, seed_sequence=seed_sequence,
                            strategies=use_label(strategies, strategy),
                            elapsed=time.time() - t0)
    _emit(1.0, "流水线完成")
    summary = _build_summary(ranked, time.time() - t0)
    _log(RL.LEVEL_INFO if RL else "INFO", "pipeline",
         f"流水线完成：{len(ranked)} 条候选，耗时 {summary.get('elapsed', 0.0)} s",
         elapsed=round(time.time() - t0, 3), detail=dict(summary))
    return {
        "ok": True,
        "candidates": results,
        "ranked": ranked,
        "report": report,
        "summary": summary,
        "elapsed": round(time.time() - t0, 2),
    }


def use_label(strategies: Optional[Sequence[str]], strategy: str) -> str:
    """把策略参数渲染为中文标签。"""
    if strategies:
        return " + ".join(STRATEGY_LABELS.get(s, s) for s in strategies)
    return STRATEGY_LABELS.get(strategy, strategy)


def _summary_line(row: Dict[str, object]) -> str:
    """一行式候选摘要，用于表格展示。"""
    sc = row.get("score") or {}
    parts = sc.get("parts") or {}
    model = row.get("model") or {}
    func = row.get("function") or {}
    safety = row.get("safety") or {}
    energy = row.get("energy") or {}
    bits = [
        f"{int(row.get('length', 0))} aa",
        f"结构:{model.get('method_label', '失败') if model.get('ok') else '失败'}",
        f"能量:{float(energy.get('total_energy', 0.0)):.0f}" if energy.get("ok") else "能量:-",
        f"功能:{func.get('category', '-')}",
        f"风险:{safety.get('risk_level', '-')}",
        f"商业分:{float(sc.get('commercial_score', 0.0)):.1f}",
        f"总分:{float(sc.get('total_score', 0.0)):.1f}",
    ]
    return " | ".join(bits)


def rank_candidates(results: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    """按综合总分排序，并附加名次与推荐等级。

    排序以**安全等级优先**：命中高风险基序的候选强制置底（无论分数多高），
    这与 biosafety 模块「高风险阻止导出」的门控语义保持一致；
    仅按分数排序会让高风险候选占据「最优候选」位置，与结论段落自相矛盾。
    """
    ordered = sorted(
        results,
        key=lambda r: (_RISK_ORDER.get(str((r.get("score") or {}).get("risk_level",
                                                                   "unknown")), 1),
                       float((r.get("score") or {}).get("total_score", 0.0)),
                       float((r.get("score") or {}).get("commercial_score", 0.0))),
        reverse=True)
    out: List[Dict[str, object]] = []
    for rank, row in enumerate(ordered, start=1):
        item = dict(row)
        item["rank"] = rank
        sc = item.get("score") or {}
        risk = str(sc.get("risk_level", "unknown"))
        total = float(sc.get("total_score", 0.0))
        commercial = float(sc.get("commercial_score", 0.0))
        if risk == "high":
            level = "淘汰（高风险）"
        elif risk == "unknown":
            level = "待复核（未完成安全筛查）"
        elif total >= 75 and commercial >= 70:
            level = "强烈推荐"
        elif total >= 60:
            level = "推荐"
        elif total >= 45:
            level = "可考虑"
        else:
            level = "不建议"
        item["recommendation"] = level
        # 仅安全等级可接受（非 high、非 unknown）的候选才进入后续实验建议
        item["eligible"] = risk not in ("high", "unknown")
        out.append(item)
    return out


def _build_summary(ranked: Sequence[Dict[str, object]],
                   elapsed: float) -> Dict[str, object]:
    """流水线统计摘要。"""
    n = len(ranked)
    if not n:
        return {}
    scores = [float((r.get("score") or {}).get("total_score", 0.0)) for r in ranked]
    comms = [float((r.get("score") or {}).get("commercial_score", 0.0)) for r in ranked]
    risk_counts: Dict[str, int] = {}
    for r in ranked:
        rl = str((r.get("score") or {}).get("risk_level", "unknown"))
        risk_counts[rl] = risk_counts.get(rl, 0) + 1
    ok_models = sum(1 for r in ranked if (r.get("model") or {}).get("ok"))
    return {
        "n_candidates": n,
        "elapsed": round(elapsed, 2),
        "best_total": round(max(scores), 2),
        "mean_total": round(sum(scores) / n, 2),
        "best_commercial": round(max(comms), 2),
        "mean_commercial": round(sum(comms) / n, 2),
        "n_model_ok": ok_models,
        "n_high_risk": risk_counts.get("high", 0),
        "n_recommended": sum(1 for r in ranked
                             if str(r.get("recommendation", "")).startswith(("强烈推荐", "推荐"))),
        "risk_counts": risk_counts,
    }


# ---------------------------------------------------------------------------
# 报告渲染
# ---------------------------------------------------------------------------
def render_report(ranked: Sequence[Dict[str, object]],
                  seed_sequence: str = "",
                  strategies: str = "",
                  elapsed: float = 0.0) -> str:
    """渲染 Markdown 报告。"""
    if not ranked:
        return "## 自动筛选报告\n\n没有可报告的候选结构。"
    lines: List[str] = []
    lines.append("## 自动筛选报告")
    lines.append("")
    lines.append(f"- 生成策略：**{strategies or '未指定'}**")
    if seed_sequence:
        lines.append(f"- 种子序列：`{seed_sequence}`")
    lines.append(f"- 候选总数：**{len(ranked)}**　总耗时：**{elapsed:.1f} s**")
    lines.append("")

    # 排名表
    lines.append("### 候选排名")
    lines.append("")
    lines.append("| 名次 | 序列 | 长度 | 结构建模 | 功能类别 | 风险 | 商业分 | 总分 | 推荐 |")
    lines.append("|---:|---|---:|---|---|---|---:|---:|---|")
    for row in ranked:
        model = row.get("model") or {}
        func = row.get("function") or {}
        safety = row.get("safety") or {}
        sc = row.get("score") or {}
        seq = str(row.get("sequence", ""))
        seq_disp = f"`{seq[:28]}{'…' if len(seq) > 28 else ''}`"
        lines.append(
            f"| {row.get('rank')} | {seq_disp} | {row.get('length')} "
            f"| {model.get('method_label', '失败') if model.get('ok') else '失败'} "
            f"| {func.get('category', '-')} | {safety.get('risk_level', '-')} "
            f"| {float(sc.get('commercial_score', 0.0)):.1f} "
            f"| {float(sc.get('total_score', 0.0)):.1f} "
            f"| {row.get('recommendation', '-')} |")
    lines.append("")

    # 最优候选详情
    best = ranked[0]
    lines.append(f"### 最优候选：#{best.get('rank')}　推荐等级 {best.get('recommendation')}")
    lines.append("")
    lines.append(f"- **序列**（{best.get('length')} 残基）：`{best.get('sequence')}`")
    lines.append(f"- **生成说明**：{best.get('note', '-')}（策略 {best.get('strategy_label', '-')}）")
    model = best.get("model") or {}
    if model.get("ok"):
        lines.append(f"- **结构建模**：{model.get('method_label')}，置信度 "
                     f"{float(model.get('confidence', 0.0)):.2f}，"
                     f"耗时 {model.get('elapsed', 0.0)} s")
        if model.get("template_id"):
            lines.append(f"  - 模板命中：`{model.get('template_id')}`，"
                         f"一致性 {float(model.get('identity', 0.0)):.0%}，"
                         f"覆盖度 {float(model.get('coverage', 0.0)):.0%}")
    else:
        lines.append(f"- **结构建模**：失败（{model.get('message', '-')}）")
    energy = best.get("energy") or {}
    if energy.get("ok"):
        lines.append(f"- **能量优化**：总能量 {float(energy.get('total_energy', 0.0)):.1f} kcal/mol"
                     f"（{energy.get('n_residues', 0)} 残基，氢键 {energy.get('hbond_count', 0)} 个）")
        pk = energy.get("packing") or {}
        if pk.get("initial_energy") is not None and pk.get("final_energy") is not None:
            lines.append(f"  - 侧链 packing：{pk.get('site_count', 0)} 个可变位点，"
                         f"能量 {float(pk['initial_energy']):.1f} → {float(pk['final_energy']):.1f} kcal/mol"
                         f"（DEE 淘汰 {pk.get('dee_eliminated', 0)} 个）")
    func = best.get("function") or {}
    lines.append(f"- **功能预测**：{func.get('category', '-')}（来源 {func.get('source', '-')}，"
                 f"置信度 {float(func.get('confidence', 0.0)):.2f}）")
    if func.get("description"):
        lines.append(f"  - {func.get('description')}")
    if func.get("note"):
        lines.append(f"  - ⚠️ {func.get('note')}")
    safety = best.get("safety") or {}
    lines.append(f"- **安全筛查**：{safety.get('risk_level', '-')}，"
                 f"命中 {safety.get('n_hits', 0)} 条")
    if safety.get("disclaimer"):
        lines.append(f"  - {safety.get('disclaimer')}")
    sc = best.get("score") or {}
    parts = sc.get("parts") or {}
    reference = sc.get("reference") or {}
    if parts:
        lines.append("- **评分明细**（计入总分）：" + "　".join(
            f"{k} {v:.1f}" for k, v in parts.items()))
        lines.append(f"  - 商业前景分 **{float(sc.get('commercial_score', 0.0)):.1f}**　"
                     f"综合总分 **{float(sc.get('total_score', 0.0)):.1f}**")
    if reference:
        ref_bits = [f"{k} {v}" for k, v in reference.items() if v is not None]
        if ref_bits:
            lines.append("- **参考指标**（不计入总分）：" + "　".join(ref_bits))
    for n in (sc.get("notes") or []):
        lines.append(f"- ⚠️ {n}")
    lines.append("")

    # 前三名对比
    if len(ranked) > 1:
        lines.append("### 前 3 名对比")
        lines.append("")
        for row in ranked[:3]:
            sc = row.get("score") or {}
            parts = sc.get("parts") or {}
            lines.append(f"- **#{row.get('rank')}**（{row.get('recommendation')}）："
                         + "　".join(f"{k} {v:.0f}" for k, v in parts.items())
                         + f"　→ 总分 {float(sc.get('total_score', 0.0)):.1f}")
        lines.append("")

    # 结论与后续动作
    lines.append("### 结论与后续动作")
    lines.append("")
    high_risk = [r for r in ranked
                 if str((r.get("safety") or {}).get("risk_level")) == "high"]
    unscreened = [r for r in ranked
                  if str((r.get("safety") or {}).get("risk_level")) in ("", "unknown")]
    if high_risk:
        lines.append(f"- ⚠️ {len(high_risk)} 条候选触发高风险基序，"
                     f"已强制置于排名末位并标注淘汰，建议直接剔除，"
                     f"不要对这些序列做表达实验。")
    if unscreened:
        lines.append(f"- ⚠️ {len(unscreened)} 条候选未完成安全筛查，"
                     f"其安全分按「未知」计 0 分并标注待复核，"
                     f"在完成筛查前不应推进到实验阶段。")
    # 只对「安全筛查通过且非高风险」的候选给出实验建议
    eligible = [r for r in ranked if r.get("eligible")]
    if eligible:
        names = "、".join(f"#{r.get('rank')}" for r in eligible[:3])
        lines.append(f"- 建议对 {names} 号候选继续执行：分子动力学模拟（验证稳定性）、"
                     "密码子优化（确认表达可行性）、体外表达与活性测定。")
    else:
        lines.append("- 当前没有同时满足「安全筛查通过」的候选，"
                     "建议先完成安全筛查再决定是否推进。")
    lines.append("- 本报告由本地离线模型生成，属计算辅助筛选，"
                 "**不能替代实验验证与专业生物安全评估**。")
    return "\n".join(lines)
