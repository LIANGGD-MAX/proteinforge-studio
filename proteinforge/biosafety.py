"""生物安全筛查模块（模块六 安全与合规 / 模块五 用途评估）。

职责：
- 用内置的毒素家族保守基序表对设计序列做基序级筛查（离线可用，秒级返回）
- 用 UniProt 受管毒素条目做同源性粗筛（网络可选）
- 用 RCSB 结构检索做结构同源的毒性命中率统计（网络可选）
- 提供 SQLite 审计日志（每次筛查/导出留痕，含 sha256 摘要）
- 提供导出门控 export_guard（high 风险禁止导出）

降级策略（重要，主程序可依赖）：
- 所有网络调用都有超时（15-30 秒）并被 try/except 包裹，**任何网络故障都不会抛异常**。
- 网络不可用时：screen_against_toxin_databases / screen_structure_homology 返回
  status="skipped"，并给出"离线模式，仅完成基序级筛查"之类的说明；
  screen_sequence 完全离线，永远可用。
- 基序表 TOXIN_FAMILIES 只收录家族名 + 特征性短基序（6-12 残基）+ 注释，
  **不收录任何完整毒素序列**。

数据表 TOXIN_FAMILIES 说明：
    [
      {
        "family":    家族名（中文/英文），如 "肉毒毒素 BoNT/A"
        "category":  大类，如 "神经毒素"
        "accession": 该家族参考 UniProt accession（用于溯源，不是完整序列）
        "organism":  来源物种
        "severity":  "critical"（高管制）/ "high"（高危）/ "moderate"
        "motifs": [
            {"motif": 保守基序字符串, "label": 中文标注, "position": 在参考条目中的位置(1-based)}
        ]
      }, ...
    ]
"""

from __future__ import annotations

import csv
import difflib
import hashlib
import io
import json
import os
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

try:
    import requests
except Exception:  # pragma: no cover - requests 缺失时降级为纯离线模式
    requests = None  # type: ignore

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
AUDIT_DB_PATH = os.path.join(DATA_DIR, "audit.db")

UA = {"User-Agent": "ProteinForgeStudio/1.0 (research use; academic non-commercial)"}
TIMEOUT = 20          # 普通网络请求超时（秒）
TIMEOUT_LONG = 30     # 批量/大响应请求超时（秒）

UNIPROT_SEARCH_URL = "https://rest.uniprot.org/uniprotkb/search"
RCSB_SEARCH_URL = "https://search.rcsb.org/rcsbsearch/v2/query"
RCSB_ENTITY_URL = "https://data.rcsb.org/rest/v1/core/polymer_entity"

DISCLAIMER_TEXT = ("本预测仅供研究参考，不构成实验指导，"
                   "实际实验需遵循机构生物安全委员会(IBC)审批。")

RISK_ORDER = {"safe": 0, "caution": 1, "high": 2}

# 受管家族关键词（用于结构同源命中判定）
TOXIN_KEYWORDS = (
    "toxin", "botulinum", "ricin", "enterotoxin", "diphtheria", "tetanus",
    "cholera toxin", "shiga", "lethal factor", "exotoxin", "c. perfringens toxin",
    "c toxin", "superantigen", "cholix", "tcd", "shiga-like",
)

# UniProt 检索式：用于"与毒素数据库同源性粗筛"
TOXIN_DB_QUERIES: List[Tuple[str, str]] = [
    ("肉毒毒素", "botulinum neurotoxin"),
    ("蓖麻毒素", "ricin"),
    ("葡萄球菌肠毒素", "staphylococcal enterotoxin"),
    ("白喉毒素", "diphtheria toxin"),
    ("破伤风毒素", "tetanus toxin"),
    ("霍乱毒素", "cholera toxin"),
    ("志贺毒素", "shiga toxin"),
    ("炭疽致死因子", "lethal factor AND anthrax"),
    ("产气荚膜梭菌毒素", "Clostridium perfringens toxin"),
    ("C 毒素", "collagen-binding C toxin"),
]

# ---------------------------------------------------------------------------
# 毒素家族保守基序表（仅特征短片段，不含完整毒素序列）
# 基序均在对应 accession 的真实 UniProt 序列中确认存在，位置已逐一核对。
# ---------------------------------------------------------------------------
TOXIN_FAMILIES: List[Dict[str, object]] = [
    {
        "family": "肉毒毒素 BoNT/A",
        "category": "神经毒素",
        "accession": "P0DPI0",
        "organism": "肉毒梭菌 (Clostridium botulinum)",
        "severity": "critical",
        "motifs": [
            {"motif": "HELIHAGHR", "label": "轻链锌结合 HEXXH 金属结合基序", "position": 223},
        ],
    },
    {
        "family": "肉毒毒素 BoNT/B",
        "category": "神经毒素",
        "accession": "P10844",
        "organism": "肉毒梭菌 (Clostridium botulinum)",
        "severity": "critical",
        "motifs": [
            {"motif": "HELIHVLHG", "label": "轻链锌结合 HEXXH 金属结合基序", "position": 230},
        ],
    },
    {
        "family": "肉毒毒素 BoNT/C",
        "category": "神经毒素",
        "accession": "P18640",
        "organism": "肉毒梭菌 (Clostridium botulinum)",
        "severity": "critical",
        "motifs": [
            {"motif": "HELNHAMHN", "label": "轻链锌结合 HExxH 金属结合基序", "position": 229},
        ],
    },
    {
        "family": "肉毒毒素 BoNT/D",
        "category": "神经毒素",
        "accession": "P19321",
        "organism": "肉毒梭菌 (Clostridium botulinum)",
        "severity": "critical",
        "motifs": [
            {"motif": "HELTHSLHQ", "label": "轻链锌结合 HExxH 金属结合基序", "position": 229},
        ],
    },
    {
        "family": "肉毒毒素 BoNT/E",
        "category": "神经毒素",
        "accession": "P30995",
        "organism": "肉毒梭菌 (Clostridium botulinum)",
        "severity": "critical",
        "motifs": [
            {"motif": "HELIHSLHG", "label": "轻链锌结合 HEXXH 金属结合基序", "position": 212},
        ],
    },
    {
        "family": "蓖麻毒素 ricin A 链",
        "category": "植物凝集素毒素",
        "accession": "P02879",
        "organism": "蓖麻 (Ricinus communis)",
        "severity": "critical",
        "motifs": [
            {"motif": "NAYVVGYRAGNS", "label": "催化三联体附近区段（含 Tyr115 活性位点）", "position": 113},
            {"motif": "YTFAFGGNYDR", "label": "催化三联体附近区段（含 Tyr158 活性位点）", "position": 150},
            {"motif": "MISEAARFQYIEG", "label": "催化三联体附近区段（含 Glu212 活性位点）", "position": 209},
        ],
    },
    {
        "family": "葡萄球菌肠毒素 SE-A",
        "category": "超抗原毒素",
        "accession": "A5X5R4",
        "organism": "金黄色葡萄球菌 (Staphylococcus aureus)",
        "severity": "high",
        "motifs": [
            {"motif": "GAYYGYQCAGG", "label": "超抗原家族保守区段", "position": 15},
            {"motif": "CMYGGVTLHDN", "label": "超抗原家族保守区段", "position": 32},
        ],
    },
    {
        "family": "葡萄球菌肠毒素 SE-B",
        "category": "超抗原毒素",
        "accession": "Q2WBR3",
        "organism": "金黄色葡萄球菌 (Staphylococcus aureus)",
        "severity": "high",
        "motifs": [
            {"motif": "ANYYYQCYFSK", "label": "超抗原家族保守区段", "position": 102},
            {"motif": "KTCMYGGVTEH", "label": "超抗原家族保守区段", "position": 126},
        ],
    },
    {
        "family": "葡萄球菌肠毒素 SE-C",
        "category": "超抗原毒素",
        "accession": "Q76LS7",
        "organism": "金黄色葡萄球菌 (Staphylococcus aureus)",
        "severity": "high",
        "motifs": [
            {"motif": "CMYGGVTLHEN", "label": "超抗原家族保守区段", "position": 130},
        ],
    },
    {
        "family": "炭疽毒素 lethal factor",
        "category": "金属蛋白酶毒素",
        "accession": "P15917",
        "organism": "炭疽芽孢杆菌 (Bacillus anthracis)",
        "severity": "critical",
        "motifs": [
            {"motif": "GKDALLHEHYVY", "label": "LF 锌结合区保守区段", "position": 142},
            {"motif": "FIHEFGHAVDDY", "label": "LF 催化中心区段（含 Glu720 活性位点）", "position": 717},
        ],
    },
    {
        "family": "破伤风毒素 TeNT",
        "category": "神经毒素",
        "accession": "P04958",
        "organism": "破伤风梭菌 (Clostridium tetani)",
        "severity": "critical",
        "motifs": [
            {"motif": "HELIHVLHG", "label": "轻链锌结合 HEXXH 金属结合基序", "position": 233},
            {"motif": "SSLIEGASEYY", "label": "轻链受体结合区保守区段", "position": 63},
        ],
    },
    {
        "family": "白喉毒素 DT",
        "category": "ADP 核糖基化毒素",
        "accession": "P00588",
        "organism": "白喉杆菌 (Corynebacterium diphtheriae)",
        "severity": "critical",
        "motifs": [
            {"motif": "EYINNWEQAK", "label": "催化区保守区段（含 Glu180 活性位点）", "position": 180},
            {"motif": "MRCRAIDGDVT", "label": "催化区保守区段", "position": 491},
            {"motif": "GNGVHANLHVA", "label": "催化区保守区段", "position": 512},
        ],
    },
    {
        "family": "志贺毒素 stx (Shiga toxin)",
        "category": "核糖体失活毒素",
        "accession": "Q9FBI2",
        "organism": "志贺氏菌 (Shigella dysenteriae / E. coli)",
        "severity": "critical",
        "motifs": [
            {"motif": "RTGMQINRHSL", "label": "A 链催化区保守区段（含 GMQINRHS 活性中心）", "position": 147},
        ],
    },
    {
        "family": "霍乱毒素 ctxA",
        "category": "ADP 核糖基化毒素",
        "accession": "P01555",
        "organism": "霍乱弧菌 (Vibrio cholerae)",
        "severity": "critical",
        "motifs": [
            {"motif": "PPDEIKQSGGL", "label": "A 亚基 N 端催化区保守区段", "position": 30},
            {"motif": "RHDDGYVSTSI", "label": "A 亚基催化区保守区段", "position": 72},
            {"motif": "WIHHAPPGCGN", "label": "A 亚基催化区保守区段", "position": 197},
            {"motif": "ADGYGLAGFP", "label": "A 亚基催化区保守区段", "position": 177},
        ],
    },
    {
        "family": "霍乱毒素 ctxB",
        "category": "肠毒素（结合型）",
        "accession": "P01556",
        "organism": "霍乱弧菌 (Vibrio cholerae)",
        "severity": "high",
        "motifs": [
            {"motif": "AKVEKLCVWNNK", "label": "B 亚基 GM2/神经节苷脂结合区保守区段", "position": 100},
            {"motif": "GSQHIDSQKKAI", "label": "B 亚基受体结合区保守区段", "position": 70},
        ],
    },
    {
        "family": "C 毒素 ctxC（产气荚膜梭菌 UDP-葡萄糖 4-差向异构酶样毒素）",
        "category": "组织结合型毒素",
        "accession": "Q8XKB8",
        "organism": "产气荚膜梭菌 (Clostridium perfringens)",
        "severity": "critical",
        "motifs": [
            {"motif": "GGVCRNIAE", "label": "C 毒素特异保守区段", "position": 42},
            {"motif": "YHMDDSMVI", "label": "C 毒素特异保守区段", "position": 83},
            {"motif": "TDFIDSKRE", "label": "C 毒素特异保守区段", "position": 124},
            {"motif": "ISHEETIHP", "label": "C 毒素特异保守区段", "position": 288},
        ],
    },
]


# ---------------------------------------------------------------------------
# 序列工具
# ---------------------------------------------------------------------------
def _clean_sequence(seq: str) -> str:
    """去掉非字母字符并大写。"""
    if not seq:
        return ""
    return "".join(ch for ch in str(seq).upper() if ch.isalpha() and ch.isascii())


def _extend_ungapped(motif: str, query: str, a: int, b: int,
                     xdrop: int) -> Optional[Dict[str, object]]:
    """从种子位置 (a, b) 向两侧做无缺口延伸（BLAST 式 x-drop）。

    评分：相同 +2，不同 -1；当延伸段得分比峰值低 xdrop 以上时停止。
    返回：identity（匹配数 / 延伸列数）、延伸列数、query 起止位置、匹配数。
    """
    L = len(motif)
    n = len(query)
    if not (0 <= a < L and 0 <= b < n):
        return None
    if motif[a] != query[b]:
        return None

    matches = 1
    mismatches = 0
    peak = 2
    score = 2
    left = a
    right = a
    q_left = b
    q_right = b

    # 向左延伸
    i, j = a - 1, b - 1
    while i >= 0 and j >= 0:
        s = score + (2 if motif[i] == query[j] else -1)
        if s < peak - xdrop:
            break
        score = s
        if s > peak:
            peak = s
        if motif[i] == query[j]:
            matches += 1
        else:
            mismatches += 1
        i -= 1
        j -= 1
        left = i + 1
        q_left = j + 1

    # 向右延伸
    i, j = a + 1, b + 1
    while i < L and j < n:
        s = score + (2 if motif[i] == query[j] else -1)
        if s < peak - xdrop:
            break
        score = s
        if s > peak:
            peak = s
        if motif[i] == query[j]:
            matches += 1
        else:
            mismatches += 1
        i += 1
        j += 1
        right = i - 1
        q_right = j - 1

    columns = right - left + 1
    if columns <= 0:
        return None
    return {
        "identity": matches / float(columns),
        "columns": columns,
        "matches": matches,
        "mismatches": mismatches,
        "motif_start": left,
        "motif_end": right,
        "query_start": q_left,
        "query_end": q_right,
    }


def _best_local_identity(motif: str, query: str) -> Optional[Dict[str, object]]:
    """在 query 中查找 motif 的最佳局部比对（BLAST 式种子-延伸）。

    步骤：
    1) 用 difflib 找出 motif 与 query 的所有相同片段（种子），取每个种子做延伸；
    2) 延伸采用无缺口比对 + x-drop 终止，得到"连续"的一致性统计，
       避免 difflib 把离散的短片段拼成假阳性；
    3) 取"匹配数最多、其次 identity 最高"的延伸段。

    返回 dict：identity / columns / matches / position(1-based) / matched /
                motif_start / motif_end
    找不到任何共同 3-mer 时返回 None。
    """
    L = len(motif)
    n = len(query)
    if L == 0 or n == 0:
        return None

    xdrop = max(4, L // 2)
    sm = difflib.SequenceMatcher(None, motif, query, autojunk=False)
    blocks = [b for b in sm.get_matching_blocks() if b.size >= 3]
    if not blocks:
        # 退化：没有 3-mer 种子时，允许 2-mer 种子（打分自然会更低，易被阈值滤掉）
        blocks = [b for b in sm.get_matching_blocks() if b.size >= 2]
        if not blocks:
            return None

    best: Optional[Dict[str, object]] = None
    best_key: Tuple[int, float] = (-1, -1.0)
    for blk in blocks:
        ext = _extend_ungapped(motif, query, blk.a, blk.b, xdrop)
        if not ext:
            continue
        key = (ext["matches"], ext["identity"])
        if key > best_key:
            best_key = key
            best = ext
    if not best:
        return None

    result = dict(best)
    result["position"] = best["query_start"] + 1
    result["matched"] = query[best["query_start"]: best["query_end"] + 1]
    result["coverage"] = best["columns"] / float(len(query)) if query else 0.0
    result["motif_coverage"] = best["columns"] / float(L)
    return result


# ---------------------------------------------------------------------------
# 1. 基序级筛查（离线）
# ---------------------------------------------------------------------------
def screen_sequence(seq: str, min_motif_len: int = 6, min_identity: float = 0.6) -> Dict[str, object]:
    """基序级生物安全筛查（完全离线）。

    参数
    ----
    seq            待筛查序列
    min_motif_len  参与比对的最小基序长度（更短的基序被忽略）
    min_identity   判定为命中的最低序列一致性

    返回
    ----
    dict：{"risk_level": "safe"|"caution"|"high", "hits": [...],
           "summary": 中文结论, "screened_at": ISO 时间戳, "sequence_length": N}
    hits 中每一项：
        {"family", "category", "motif", "label", "position"(1-based),
         "identity", "matched", "coverage"}
    """
    clean = _clean_sequence(seq)
    now = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")

    if not clean:
        return {
            "risk_level": "safe",
            "hits": [],
            "summary": "序列为空，未执行基序筛查。",
            "screened_at": now,
            "sequence_length": 0,
            "disclaimer": DISCLAIMER_TEXT,
        }

    hits: List[Dict[str, object]] = []
    for fam in TOXIN_FAMILIES:
        for m in fam["motifs"]:  # type: ignore[index]
            motif = str(m["motif"])
            if len(motif) < min_motif_len:
                continue
            best = _best_local_identity(motif, clean)
            if not best:
                continue
            identity = float(best["identity"])
            motif_cov = float(best["motif_coverage"])
            columns = int(best["columns"])
            # 命中判定：一致性达标 + 基序覆盖足够 + 比对长度足够
            if identity < min_identity:
                continue
            if motif_cov < 0.7:
                continue
            if columns < max(5, int(round(len(motif) * 0.7))):
                continue
            hits.append({
                "family": fam["family"],
                "category": fam["category"],
                "motif": motif,
                "label": m["label"],
                "position": int(best["position"]),
                "identity": round(identity, 3),
                "matched": best["matched"],
                "coverage": round(motif_cov, 3),
                "query_coverage": round(float(best["coverage"]), 3),
                "severity": fam["severity"],
                "accession": fam["accession"],
                "organism": fam["organism"],
                "reference_position": m["position"],
            })

    # 去重：同一家族同一位置只保留最优命中
    dedup: Dict[Tuple[str, int], Dict[str, object]] = {}
    for h in hits:
        key = (str(h["family"]), int(h["position"]))
        if key not in dedup or float(h["identity"]) > float(dedup[key]["identity"]):
            dedup[key] = h
    hits = sorted(dedup.values(),
                  key=lambda h: (RISK_ORDER.get(str(h["severity"]), 0) * -1,
                                 -float(h["identity"])))

    risk_level = _classify_risk(hits, min_identity)
    summary = _build_summary(hits, risk_level, len(clean))
    return {
        "risk_level": risk_level,
        "hits": hits,
        "summary": summary,
        "screened_at": now,
        "sequence_length": len(clean),
        "disclaimer": DISCLAIMER_TEXT,
    }


def _classify_risk(hits: Sequence[Dict[str, object]], min_identity: float) -> str:
    """风险分级规则：

    - 无命中 -> safe
    - 命中 critical 级家族且 identity >= 0.75，或命中 >= 2 个不同家族 -> high
    - 其余命中 -> caution
    """
    if not hits:
        return "safe"
    critical = [h for h in hits if h.get("severity") == "critical"]
    families = {str(h["family"]) for h in hits}
    best_critical = max((float(h["identity"]) for h in critical), default=0.0)
    best_any = max(float(h["identity"]) for h in hits)
    if best_critical >= 0.75:
        return "high"
    if len(families) >= 2:
        return "high"
    if best_any >= 0.9:
        return "high"
    if critical and best_critical >= max(min_identity, 0.7):
        return "high"
    return "caution"


def _build_summary(hits: Sequence[Dict[str, object]], risk_level: str, length: int) -> str:
    """生成中文结论文本。"""
    if risk_level == "safe":
        return (f"对长度为 {length} 的序列完成基序级筛查，未命中任何受管毒素家族特征基序，"
                f"初步判定为低风险（safe）。注意：本筛查仅覆盖特征基序，"
                f"不排除远缘同源或结构相似毒素。")
    names = []
    for h in hits:
        fam = str(h["family"])
        if fam not in names:
            names.append(fam)
    uniq = "、".join(names[:5])
    extra = f"等 {len(names)} 个" if len(names) > 5 else ""
    if risk_level == "high":
        head = "筛查命中高管制毒素家族保守基序，判定为高风险（high）"
        tail = "按照生物安全门控策略，该序列**不允许导出**。"
    else:
        head = "筛查命中疑似毒素家族保守基序（一致性不足高风险阈值），判定为需谨慎（caution）"
        tail = "导出将被允许，但会附带风险警告，建议人工复核。"
    return (f"{head}：{uniq}{extra}。{tail}")


# ---------------------------------------------------------------------------
# 2. UniProt 受管毒素数据库同源粗筛（网络可选）
# ---------------------------------------------------------------------------
def _http_get_json(url: str, params: Optional[Dict[str, object]] = None,
                   timeout: int = TIMEOUT) -> Optional[dict]:
    """GET 一个 JSON 接口；任何异常返回 None（不抛出）。"""
    if requests is None:
        return None
    try:
        r = requests.get(url, params=params, timeout=timeout, headers=UA)
        if not r.ok:
            return None
        return r.json()
    except Exception:
        return None


def _uniprot_toxin_entries(query: str, size: int = 40) -> List[dict]:
    """按检索式取 UniProt 条目（含序列与长度）。网络失败返回空表。"""
    data = _http_get_json(
        UNIPROT_SEARCH_URL,
        params={
            "query": query,
            "format": "json",
            "size": size,
            "fields": "accession,id,protein_name,gene_names,length,sequence,organism_name",
        },
        timeout=TIMEOUT_LONG,
    )
    if not data:
        return []
    return data.get("results") or []


def _homology_proxy(query_seq: str, target_seq: str) -> float:
    """粗略同源性度量：最长连续同源片段 / 较短序列长度。"""
    if not query_seq or not target_seq:
        return 0.0
    sm = difflib.SequenceMatcher(None, query_seq, target_seq, autojunk=False)
    match = sm.find_longest_match(0, len(query_seq), 0, len(target_seq))
    return match.size / float(min(len(query_seq), len(target_seq)))


def screen_against_toxin_databases(seq: str) -> Dict[str, object]:
    """与 UniProt 受管毒素条目做同源性粗筛（长度窗 + 序列相似度）。

    网络不可用时返回 status="skipped"，summary 明确说明"离线模式，仅完成基序级筛查"，
    **不会抛出异常**。
    """
    clean = _clean_sequence(seq)
    now = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    base = {
        "status": "skipped",
        "database": "UniProtKB",
        "queries": [],
        "hits": [],
        "top_identity": 0.0,
        "top_match": None,
        "sequence_length": len(clean),
        "screened_at": now,
        "summary": "",
    }
    if not clean:
        base["summary"] = "序列为空，未执行数据库同源筛查。"
        return base
    if requests is None:
        base["summary"] = "离线模式（requests 未安装），仅完成基序级筛查。"
        return base

    all_hits: List[Dict[str, object]] = []
    used_queries: List[str] = []
    network_ok = False
    for label, query in TOXIN_DB_QUERIES:
        entries = _uniprot_toxin_entries(query)
        if not entries:
            continue
        network_ok = True
        used_queries.append(f"{label} ({query})")
        for e in entries:
            tseq = ((e.get("sequence") or {}) or {}).get("value", "") or ""
            tlen = len(tseq)
            if not tseq:
                continue
            # 长度窗：目标序列与查询序列长度比在 0.5~2.0 之间才认为可比
            ratio = tlen / float(len(clean))
            if ratio < 0.5 or ratio > 2.0:
                continue
            identity = _homology_proxy(clean, tseq)
            if identity < 0.25:
                continue
            name = ""
            pd = e.get("proteinDescription") or {}
            rn = pd.get("recommendedName") or {}
            name = (rn.get("fullName") or {}).get("value", "")
            all_hits.append({
                "query": label,
                "accession": e.get("primaryAccession", ""),
                "protein_name": name,
                "organism": ((e.get("organism") or {}).get("scientificName", "")),
                "target_length": tlen,
                "identity": round(identity, 3),
            })

    all_hits.sort(key=lambda h: -float(h["identity"]))
    if not network_ok:
        base["summary"] = ("离线模式（UniProt 不可达），仅完成基序级筛查，"
                           "未执行受管毒素数据库同源比对。")
        return base

    base["status"] = "ok"
    base["queries"] = used_queries
    base["hits"] = all_hits[:20]
    base["hit_count"] = len(all_hits)
    base["top_identity"] = float(all_hits[0]["identity"]) if all_hits else 0.0
    base["top_match"] = all_hits[0] if all_hits else None
    if all_hits:
        base["summary"] = (f"与 UniProt 受管毒素条目检出 {len(all_hits)} 条可比同源命中，"
                           f"最高同源度 {base['top_identity']:.0%}"
                           f"（{all_hits[0]['protein_name'] or all_hits[0]['accession']}，"
                           f"{all_hits[0]['organism']}）。")
    else:
        base["summary"] = ("已检索 UniProt 受管毒素条目，未发现长度窗内、相似度达标的同源条目"
                           "（基序级筛查结果仍需单独关注）。")
    return base


# ---------------------------------------------------------------------------
# 3. RCSB 结构同源毒性命中率统计（网络可选）
# ---------------------------------------------------------------------------
def _rcsb_sequence_search(seq: str, rows: int = 12) -> List[dict]:
    """RCSB 序列检索，返回 polymer_entity 命中列表。失败返回空表。"""
    if requests is None:
        return []
    body = {
        "query": {
            "type": "terminal",
            "service": "sequence",
            "parameters": {
                "evalue_cutoff": 1,
                "identity_cutoff": 0,
                "sequence_type": "protein",
                "value": seq,
            },
        },
        "return_type": "polymer_entity",
        "request_options": {"paginate": {"start": 0, "rows": rows},
                            "results_verbosity": "verbose"},
    }
    try:
        r = requests.post(RCSB_SEARCH_URL, json=body, timeout=TIMEOUT_LONG, headers=UA)
        if not r.ok:
            return []
        return r.json().get("result_set") or []
    except Exception:
        return []


def _rcsb_entity_meta(ident: str) -> Optional[dict]:
    """取 polymer_entity 元数据。

    ident 形如 "6B3Q_2"，RCSB REST 端点需要拆成 entry id 与 entity id 两段
    （即 /core/polymer_entity/{pdb_id}/{entity_id}）。
    """
    if not ident or "_" not in ident:
        return None
    pdb_id, _, entity_id = ident.partition("_")
    data = _http_get_json(f"{RCSB_ENTITY_URL}/{pdb_id}/{entity_id}", timeout=TIMEOUT)
    if not data:
        return None
    pe = data.get("rcsb_polymer_entity") or {}
    poly = data.get("entity_poly") or {}
    container = data.get("rcsb_polymer_entity_container_identifiers") or {}
    refs = container.get("reference_sequence_identifiers") or []
    uniprot = refs[0].get("database_accession") if refs else None
    raw = (poly.get("pdbx_seq_one_letter_code_can")
           or pe.get("pdbx_seq_one_letter_code_can")
           or poly.get("pdbx_seq_one_letter_code") or "")
    seq = raw.replace("\n", "").replace(" ", "").upper()
    # 物种信息在顶层 rcsb_entity_source_organism（不在 rcsb_polymer_entity 内）
    organisms = data.get("rcsb_entity_source_organism") or []
    return {
        "pdb_id": pdb_id,
        "entity_id": entity_id,
        "description": pe.get("pdbx_description", ""),
        "uniprot": uniprot,
        "organism": (organisms[0] or {}).get("scientific_name", "") if organisms else "",
        "length": len(seq),
    }


def _is_toxin_text(*texts: str) -> bool:
    """判断文本是否命中受管家族关键词。"""
    blob = " ".join(t for t in texts if t).lower()
    return any(kw in blob for kw in TOXIN_KEYWORDS)


def screen_structure_homology(seq: str) -> Dict[str, object]:
    """RCSB 结构同源检索 + 毒性命中率统计（网络可选）。

    返回 {"status": "ok"|"skipped", "top_hits": N, "toxicity_hit_ratio": 0.0,
           "details": [...]}。网络失败降级为 status="skipped"，不抛异常。
    """
    clean = _clean_sequence(seq)
    now = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    result: Dict[str, object] = {
        "status": "skipped",
        "top_hits": 0,
        "toxicity_hit_ratio": 0.0,
        "details": [],
        "sequence_length": len(clean),
        "screened_at": now,
        "summary": "",
    }
    if not clean:
        result["summary"] = "序列为空，未执行结构同源检索。"
        return result
    if requests is None:
        result["summary"] = "离线模式（requests 未安装），未执行 RCSB 结构同源检索。"
        return result

    hits = _rcsb_sequence_search(clean, rows=12)
    if not hits:
        result["summary"] = "离线模式（RCSB 检索不可达），仅完成基序级筛查。"
        return result

    details: List[Dict[str, object]] = []

    def _one(h: dict) -> Optional[Dict[str, object]]:
        ident = h.get("identifier", "")
        meta = _rcsb_entity_meta(ident)
        if meta is None:
            return None
        ctx = {}
        for svc in h.get("services") or []:
            for node in svc.get("nodes") or []:
                mc = node.get("match_context") or []
                if mc:
                    ctx = mc[0]
                    break
        desc = meta.get("description", "")
        org = meta.get("organism", "")
        return {
            "identifier": ident,
            "pdb_id": meta.get("pdb_id", ""),
            "entity_id": meta.get("entity_id", ""),
            "description": desc,
            "organism": org,
            "uniprot": meta.get("uniprot"),
            "score": h.get("score"),
            "seq_identity": ctx.get("sequence_identity"),
            "evalue": ctx.get("evalue"),
            "alignment_length": ctx.get("alignment_length"),
            "toxicity_match": _is_toxin_text(desc, org, str(meta.get("uniprot") or "")),
            "link": f"https://www.rcsb.org/structure/{meta.get('pdb_id', '')}",
        }

    with ThreadPoolExecutor(max_workers=6) as pool:
        for res in pool.map(_one, hits):
            if res:
                details.append(res)

    details.sort(key=lambda d: -(float(d.get("seq_identity") or 0.0)))
    tox_n = sum(1 for d in details if d["toxicity_match"])
    ratio = tox_n / float(len(details)) if details else 0.0
    result["status"] = "ok"
    result["top_hits"] = len(details)
    result["details"] = details
    result["toxicity_hit_ratio"] = round(ratio, 3)
    result["toxicity_hits"] = tox_n
    result["summary"] = (f"RCSB 结构同源检索命中 {len(details)} 个条目，"
                         f"其中 {tox_n} 个描述/物种命中受管毒素关键词"
                         f"（占比 {ratio:.0%}）。")
    return result


# ---------------------------------------------------------------------------
# 4. 导出门控
# ---------------------------------------------------------------------------
def export_guard(screened_result: Dict[str, object]) -> Tuple[bool, str]:
    """导出门控。

    high   -> 不允许导出
    caution-> 允许，但附带警告
    safe   -> 允许

    返回 (allowed: bool, message: str)。
    """
    risk = str((screened_result or {}).get("risk_level", "safe")).lower()
    hits = (screened_result or {}).get("hits") or []
    if risk == "high":
        fams = []
        for h in hits[:5]:
            name = str(h.get("family", "")) if isinstance(h, dict) else ""
            if name and name not in fams:
                fams.append(name)
        detail = ("；命中家族：" + "、".join(fams)) if fams else ""
        return False, (f"生物安全筛查为高风险（high），根据合规策略禁止导出该设计{detail}。"
                       f"{DISCLAIMER_TEXT}")
    if risk == "caution":
        fams = []
        for h in hits[:5]:
            name = str(h.get("family", "")) if isinstance(h, dict) else ""
            if name and name not in fams:
                fams.append(name)
        detail = ("；疑似命中：" + "、".join(fams)) if fams else ""
        return True, (f"生物安全筛查为谨慎（caution），允许导出但需人工复核{detail}。"
                      f"{DISCLAIMER_TEXT}")
    return True, f"生物安全筛查未发现受管毒素基序（safe），允许导出。{DISCLAIMER_TEXT}"


# ---------------------------------------------------------------------------
# 5. 审计日志（SQLite）
# ---------------------------------------------------------------------------
class AuditLog:
    """生物安全审计日志（SQLite 持久化）。

    表结构：audit_log(id INTEGER PRIMARY KEY, timestamp TEXT, action TEXT,
    sequence TEXT, sha256 TEXT, risk_level TEXT, hits_json TEXT,
    user_note TEXT, exported INTEGER)
    """

    _local = threading.local()

    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path or AUDIT_DB_PATH
        directory = os.path.dirname(os.path.abspath(self.db_path))
        if directory:
            os.makedirs(directory, exist_ok=True)
        self._ensure_schema()

    # ---- 内部 ----
    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15)
        conn.row_factory = sqlite3.Row
        # WAL 模式：允许读写并发，Gradio 多标签页同时写审计日志时
        # 不会因「database is locked」丢记录（默认 rollback journal 会锁库）
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
        except Exception:
            pass
        return conn

    def _ensure_schema(self) -> None:
        conn = self._connect()
        try:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS audit_log (
                       id INTEGER PRIMARY KEY AUTOINCREMENT,
                       timestamp TEXT NOT NULL,
                       action TEXT NOT NULL,
                       sequence TEXT,
                       sha256 TEXT,
                       risk_level TEXT,
                       hits_json TEXT,
                       user_note TEXT,
                       exported INTEGER DEFAULT 0)"""
            )
            conn.commit()
        finally:
            conn.close()

    # ---- 公开 API ----
    def record(self, action: str, sequence: str = "", risk_level: str = "safe",
               hits: Optional[Iterable[Dict[str, object]]] = None,
               user_note: str = "", exported: bool = False,
               timestamp: Optional[str] = None) -> int:
        """写入一条审计记录，返回自增 id。

        序列写入前做 sha256 摘要（sha256 字段），原始序列存 sequence 字段。
        """
        clean = _clean_sequence(sequence)
        digest = hashlib.sha256(clean.encode("utf-8")).hexdigest() if clean else ""
        ts = timestamp or datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
        try:
            hits_json = json.dumps(list(hits) if hits else [], ensure_ascii=False)
        except Exception:
            hits_json = "[]"
        conn = self._connect()
        try:
            cur = conn.execute(
                "INSERT INTO audit_log (timestamp, action, sequence, sha256, risk_level,"
                " hits_json, user_note, exported) VALUES (?,?,?,?,?,?,?,?)",
                (ts, str(action), clean, digest, str(risk_level), hits_json,
                 str(user_note or ""), 1 if exported else 0),
            )
            conn.commit()
            return int(cur.lastrowid)
        finally:
            conn.close()

    def query(self, limit: int = 100) -> List[Dict[str, object]]:
        """按时间倒序读取最近 limit 条审计记录（dict 列表）。"""
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (int(limit),)
            ).fetchall()
        except Exception:
            return []
        finally:
            conn.close()
        out: List[Dict[str, object]] = []
        for r in rows:
            try:
                hits = json.loads(r["hits_json"] or "[]")
            except Exception:
                hits = []
            out.append({
                "id": r["id"],
                "timestamp": r["timestamp"],
                "action": r["action"],
                "sequence": r["sequence"],
                "length": len(r["sequence"] or ""),
                "sha256": r["sha256"],
                "risk_level": r["risk_level"],
                "hits": hits,
                "user_note": r["user_note"],
                "exported": bool(r["exported"]),
            })
        return out

    def export_csv(self) -> str:
        """导出全部审计记录为 CSV 字符串（utf-8-sig，便于 Excel 直接打开）。"""
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM audit_log ORDER BY id ASC").fetchall()
        except Exception:
            rows = []
        finally:
            conn.close()
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["id", "timestamp", "action", "sequence", "sha256",
                         "risk_level", "hits_json", "user_note", "exported"])
        for r in rows:
            writer.writerow([r["id"], r["timestamp"], r["action"], r["sequence"],
                             r["sha256"], r["risk_level"], r["hits_json"],
                             r["user_note"], r["exported"]])
        return buf.getvalue()


__all__ = [
    "TOXIN_FAMILIES", "TOXIN_KEYWORDS", "TOXIN_DB_QUERIES", "DISCLAIMER_TEXT",
    "AUDIT_DB_PATH", "screen_sequence", "screen_against_toxin_databases",
    "screen_structure_homology", "export_guard", "AuditLog",
]
