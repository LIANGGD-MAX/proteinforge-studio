"""结构/功能相似性搜索（模块五 功能预测与用途评估）。

职责：
- search_by_sequence      用 RCSB 序列检索找同源结构条目（含 UniProt/物种/一致性）
- foldseek_available      检测本机是否装有 foldseek / MMseqs2
- search_with_foldseek    用本地 foldseek 库做结构/序列检索（可选后端）
- annotate_with_uniprot   用 UniProt 条目补充功能注释（GO / EC / 关键词）
- predict_function_from_hits  依据同源命中 + 注释推断功能类别
- structure_alignment_proxy   下载 PDB 模板并做序列-结构映射（Kabsch + RMSD）

降级策略（重要，主程序可依赖）：
- 所有网络调用都有超时（15-30 秒）并被 try/except 包裹，**任何网络故障都不会抛异常**。
- 网络不可用时：search_by_sequence 返回 []、annotate_with_uniprot 返回 {}，
  由上层（ui.py）提示"未检索到同源结构（可能是全新序列，或网络受限）"。
- 本机没有 foldseek 时 search_with_foldseek 返回空列表，调用方应回退到 search_by_sequence。
- structure_alignment_proxy 在 PDB 不可下载时返回 coverage=0 / rmsd=None，不抛异常。

内部结构约定（与 structure_prediction.py 一致）：
    structure = {"residues": [{"index": 1, "code": "A", "resname": "ALA",
                                "atoms": {"N": [x,y,z], "CA": [x,y,z], ...}}], ...}
"""

from __future__ import annotations

import csv
import io
import json
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import requests
except Exception:  # pragma: no cover - requests 缺失时降级为纯离线模式
    requests = None  # type: ignore

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
PDB_CACHE_DIR = os.path.join(DATA_DIR, "pdb_cache")
os.makedirs(PDB_CACHE_DIR, exist_ok=True)

UA = {"User-Agent": "ProteinForgeStudio/1.0 (research use; academic non-commercial)"}
TIMEOUT = 20          # 普通请求超时（秒）
TIMEOUT_LONG = 30     # 大响应 / 批量请求超时（秒）

RCSB_SEARCH_URL = "https://search.rcsb.org/rcsbsearch/v2/query"
RCSB_ENTITY_URL = "https://data.rcsb.org/rest/v1/core/polymer_entity"
RCSB_PDB_DOWNLOAD = "https://files.rcsb.org/download/{pdb_id}.pdb"
UNIPROT_ENTRY_URL = "https://rest.uniprot.org/uniprotkb/{accession}.json"

# 三字母 -> 单字母（PDB 残基名转换）
_THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V", "MSE": "M", "SEC": "U", "PYL": "O",
}


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------
def _clean_sequence(seq: str) -> str:
    """去掉非字母字符并大写。"""
    if not seq:
        return ""
    return "".join(ch for ch in str(seq).upper() if ch.isalpha() and ch.isascii())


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


# ---------------------------------------------------------------------------
# 1. RCSB 序列检索
# ---------------------------------------------------------------------------
def _rcsb_sequence_search(seq: str, rows: int = 20) -> Tuple[List[dict], bool]:
    """RCSB 序列相似性检索（verbose 模式，可拿到 identity/evalue）。

    返回 (命中列表, 网络是否可达)。「网络不可达」与「检索成功但无同源」
    是不同结论，必须区分。
    """
    if requests is None:
        return [], False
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
        "request_options": {"paginate": {"start": 0, "rows": int(rows)},
                            "results_verbosity": "verbose"},
    }
    try:
        r = requests.post(RCSB_SEARCH_URL, json=body, timeout=TIMEOUT_LONG, headers=UA)
        if not r.ok:
            return [], False
        return (r.json().get("result_set") or []), True
    except Exception:
        return [], False


def _rcsb_entity_meta(ident: str) -> Optional[dict]:
    """取 polymer_entity 元数据。

    ident 形如 "6B3Q_2"；RCSB REST 端点需拆成 entry id 与 entity id 两段，
    即 /core/polymer_entity/{pdb_id}/{entity_id}。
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
        "ident": ident,
        "pdb_id": pdb_id,
        "entity_id": entity_id,
        "description": pe.get("pdbx_description", ""),
        "sequence": seq,
        "length": len(seq),
        "uniprot": uniprot,
        "organism": (organisms[0] or {}).get("scientific_name", "") if organisms else "",
    }


def search_by_sequence(seq: str, max_hits: int = 20) -> List[Dict[str, object]]:
    """用 RCSB 做序列相似性检索，返回结构命中列表。

    返回的每个 dict：
        {"pdb_id","entity_id","score","description","seq_identity","evalue",
         "uniprot","organism","length","link","coverage","alignment_length"}

    网络不可用或检索失败时返回 []（不抛异常）。
    若需要区分「检索失败」与「确实无同源」，请用 ``search_by_sequence_ex``。
    """
    hits, _ = search_by_sequence_ex(seq, max_hits)
    return hits


def search_by_sequence_ex(seq: str, max_hits: int = 20
                          ) -> Tuple[List[Dict[str, object]], bool]:
    """带检索状态的同源检索，返回 (命中列表, 检索是否成功执行)。

    ``network_ok=False`` 表示检索未做成（断网 / 超时 / 服务异常），
    与「检索成功但确实没有同源」必须区分，否则会把网络故障误报为序列新颖。
    """
    clean = _clean_sequence(seq)
    if not clean:
        return [], False

    # 本地 foldseek 后端优先：检测到本机装有 foldseek 且配置了本地结构库
    # （环境变量 ``PF_FOLDSEEK_DB`` 指向库路径）时，先走本地检索，更快且不依赖网络。
    local_rows = _search_with_local_foldseek(clean, max_hits)
    if local_rows:
        return local_rows, True

    raw_hits, network_ok = _rcsb_sequence_search(clean, rows=max_hits)
    if not raw_hits:
        return [], network_ok

    def _one(h: dict) -> Optional[Dict[str, object]]:
        ident = h.get("identifier", "")
        meta = _rcsb_entity_meta(ident)
        if meta is None:
            return None
        ctx: Dict[str, object] = {}
        for svc in h.get("services") or []:
            for node in svc.get("nodes") or []:
                mc = node.get("match_context") or []
                if mc:
                    ctx = mc[0]
                    break
        align_len = int(ctx.get("alignment_length") or 0)
        identity = ctx.get("sequence_identity")
        return {
            "pdb_id": meta["pdb_id"],
            "entity_id": meta["entity_id"],
            "score": h.get("score"),
            "description": meta["description"],
            "seq_identity": float(identity) if identity is not None else None,
            "evalue": ctx.get("evalue"),
            "bitscore": ctx.get("bitscore"),
            "alignment_length": align_len,
            "coverage": round(align_len / float(len(clean)), 4) if align_len and clean else 0.0,
            "uniprot": meta["uniprot"],
            "organism": meta["organism"],
            "length": meta["length"],
            "link": f"https://www.rcsb.org/structure/{meta['pdb_id']}",
        }

    out: List[Dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for res in pool.map(_one, raw_hits):
            if res:
                out.append(res)

    out.sort(key=lambda d: (-(float(d.get("seq_identity") or 0.0)),
                             float(d.get("score") or 0.0)))
    return out[:max_hits], network_ok


# ---------------------------------------------------------------------------
# 2. 本地 foldseek 后端
# ---------------------------------------------------------------------------
# 本地结构库路径：可用环境变量 ``PF_FOLDSEEK_DB`` 指定（指向 foldseek 库或
# 含有 PDB 文件的目录）。未设置或路径不存在时，本地后端自动跳过。
FOLDSEEK_DB_ENV = "PF_FOLDSEEK_DB"


def _foldseek_db_path() -> str:
    """取本地 foldseek 库路径（环境变量 ``PF_FOLDSEEK_DB``）。"""
    return os.environ.get(FOLDSEEK_DB_ENV, "").strip()


def foldseek_available() -> bool:
    """检测 PATH 中是否存在 foldseek 或 MMseqs2 可执行文件。"""
    return bool(shutil.which("foldseek") or shutil.which("mmseqs") or
                shutil.which("mmseqs2") or shutil.which("MMseqs2"))


def _foldseek_binary() -> Optional[str]:
    for name in ("foldseek", "mmseqs", "mmseqs2", "MMseqs2"):
        path = shutil.which(name)
        if path:
            return path
    return None


def search_with_foldseek(seq: str, pdb_db_path: str) -> List[Dict[str, object]]:
    """用本地 foldseek 库做序列/结构检索。

    命令行：foldseek easy-search <query.fasta> <target_db> <out> <tmp> --format-output csv
    若本机无 foldseek 或检索失败，返回空列表（调用方回退到 search_by_sequence）。
    """
    clean = _clean_sequence(seq)
    if not clean:
        return []
    binary = _foldseek_binary()
    if not binary:
        return []
    if not pdb_db_path or not os.path.exists(pdb_db_path):
        return []

    tmpdir = tempfile.mkdtemp(prefix="pf_foldseek_")
    query_fa = os.path.join(tmpdir, "query.fasta")
    out_base = os.path.join(tmpdir, "out")
    try:
        with open(query_fa, "w", encoding="utf-8") as fh:
            fh.write(">query\n" + clean + "\n")
        cmd = [binary, "easy-search", query_fa, pdb_db_path, out_base,
               os.path.join(tmpdir, "tmp"), "--format-output", "csv"]
        try:
            subprocess.run(cmd, check=True, capture_output=True, timeout=600)
        except Exception:
            return []

        csv_path = out_base + ".csv"
        if not os.path.exists(csv_path):
            return []
        rows: List[Dict[str, object]] = []
        with open(csv_path, "r", encoding="utf-8", errors="ignore", newline="") as fh:
            reader = csv.reader(fh)
            header = next(reader, [])
            idx = {name: i for i, name in enumerate(header)}
            for r in reader:
                if not r:
                    continue
                def _get(*names: str) -> str:
                    for nm in names:
                        if nm in idx and idx[nm] < len(r):
                            return r[idx[nm]]
                    return ""
                target = _get("target", "Target")
                if not target:
                    continue
                pdb_id = target.split("_")[0] if "_" in target else target.split()[0]
                identity = _get("fident", "sequence_identity", "pident")
                try:
                    ident_val = float(identity)
                except (TypeError, ValueError):
                    ident_val = None
                # foldseek 的 fident 是百分数（0-100），RCSB 路径是 0-1 小数，
                # 统一归一为 0-1，避免下游把一致性算成几百倍
                if ident_val is not None and ident_val > 1.0:
                    ident_val = ident_val / 100.0
                try:
                    evalue = float(_get("evalue", "Evalue") or "nan")
                except (TypeError, ValueError):
                    evalue = None
                # 覆盖度：比对长度 / 查询序列长度（与 RCSB 路径口径一致）
                try:
                    aln_len = float(_get("alnlen", "alignment_length") or 0)
                except (TypeError, ValueError):
                    aln_len = 0.0
                coverage = round(aln_len / float(len(clean)), 4) if aln_len else None
                rows.append({
                    "pdb_id": pdb_id,
                    "entity_id": target,
                    "score": ident_val,
                    "description": _get("tdescription", "target_description"),
                    "seq_identity": ident_val,
                    "evalue": evalue,
                    "alignment_length": int(aln_len) if aln_len else 0,
                    "coverage": coverage,
                    "uniprot": _get("uniprot", "accession"),
                    "organism": _get("taxonomy", "organism"),
                    "length": None,
                    "link": f"https://www.rcsb.org/structure/{pdb_id}",
                    "source": "foldseek",
                })
        rows.sort(key=lambda d: -(float(d.get("seq_identity") or 0.0)))
        return rows
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _search_with_local_foldseek(seq: str,
                                max_hits: int = 20
                                ) -> List[Dict[str, object]]:
    """用本地 foldseek 库检索（可选后端），不可用时返回空列表。

    只有同时满足「本机装有 foldseek」与「配置了本地结构库
    （环境变量 ``PF_FOLDSEEK_DB``）」两个条件才会真正执行检索，
    否则直接返回空列表，由调用方回退到 RCSB 网络检索。
    """
    if not foldseek_available():
        return []
    db_path = _foldseek_db_path()
    if not db_path or not os.path.exists(db_path):
        return []
    try:
        rows = search_with_foldseek(seq, db_path)
    except Exception:
        return []
    if not rows:
        return []
    # 与 RCSB 路径保持一致的字段口径（缺失字段补空，避免下游 KeyError）
    for r in rows:
        r.setdefault("entity_id", r.get("pdb_id", ""))
        r.setdefault("description", "")
        r.setdefault("seq_identity", None)
        r.setdefault("coverage", None)
        r.setdefault("uniprot", "")
        r.setdefault("organism", "")
        r.setdefault("length", None)
        r.setdefault("link", f"https://www.rcsb.org/structure/{r.get('pdb_id', '')}")
    rows.sort(key=lambda d: -(float(d.get("seq_identity") or 0.0)))
    return rows[:max_hits]


# ---------------------------------------------------------------------------
# 3. UniProt 功能注释
# ---------------------------------------------------------------------------
def _uniprot_text(entry: dict, comment_type: str) -> str:
    """取 UniProt 条目中某个 comment 的文本。"""
    for c in entry.get("comments") or []:
        if c.get("commentType") == comment_type:
            texts = c.get("texts") or []
            if texts:
                return texts[0].get("value", "") or ""
    return ""


def _uniprot_protein_name(entry: dict) -> str:
    """protein name：优先 recommendedName，其次 submissionNames。"""
    pd = entry.get("proteinDescription") or {}
    rn = pd.get("recommendedName") or {}
    name = (rn.get("fullName") or {}).get("value", "")
    if name:
        return name
    for sub in pd.get("submissionNames") or []:
        name = (sub.get("fullName") or {}).get("value", "")
        if name:
            return name
    return ""


def _uniprot_ec(entry: dict) -> str:
    """EC 号：优先 recommendedName.ecNumbers，其次 CATALYTIC ACTIVITY comment。"""
    pd = entry.get("proteinDescription") or {}
    rn = pd.get("recommendedName") or {}
    for e in rn.get("ecNumbers") or []:
        if e.get("value"):
            return str(e["value"])
    for c in entry.get("comments") or []:
        if c.get("commentType") == "CATALYTIC ACTIVITY":
            for rxn in c.get("reaction") or []:
                for e in rxn.get("ecNumbers") or []:
                    if e.get("value"):
                        return str(e["value"])
    return ""


def annotate_with_uniprot(accession: str) -> Dict[str, object]:
    """拉取 UniProt 条目并抽取功能注释。

    返回：{"accession","protein_name","gene","organism","function","go_terms",
           "ec","keywords","length"}
    网络不可用或 accession 为空时返回 {}。
    """
    if not accession:
        return {}
    if requests is None:
        return {}
    data = _http_get_json(UNIPROT_ENTRY_URL.format(accession=str(accession).strip().upper()),
                          timeout=TIMEOUT)
    if not data:
        return {}

    genes = data.get("genes") or []
    gene = ""
    for g in genes:
        if g.get("geneName"):
            gene = g["geneName"].get("value", "")
            break
        if g.get("orfNames"):
            gene = g["orfNames"][0].get("value", "")
            break

    go_terms: List[str] = []
    for x in data.get("uniProtKBCrossReferences") or []:
        if x.get("database") == "GO":
            props = {p.get("key"): p.get("value") for p in (x.get("properties") or [])}
            term = props.get("GoTerm") or props.get("GoTermName") or ""
            if term:
                go_terms.append(str(term))
            else:
                go_terms.append(str(x.get("id", "")))

    keywords = [k.get("name", "") for k in (data.get("keywords") or []) if k.get("name")]

    function = _uniprot_text(data, "FUNCTION")
    if not function:
        function = _uniprot_text(data, "SIMILARITY")
    if len(function) > 300:
        function = function[:297] + "..."

    return {
        "accession": data.get("primaryAccession", accession),
        "protein_name": _uniprot_protein_name(data),
        "gene": gene,
        "organism": (data.get("organism") or {}).get("scientificName", ""),
        "function": function,
        "go_terms": go_terms,
        "ec": _uniprot_ec(data),
        "keywords": keywords,
        "length": (data.get("sequence") or {}).get("length", 0),
    }


# ---------------------------------------------------------------------------
# 4. 功能类别推断
# ---------------------------------------------------------------------------
# 关键词规则：命中越多、越具体，置信度越高
_ENZYME_KEYWORDS = ("enzyme", "kinase", "transferase", "hydrolase", "synthase",
                    "dehydrogenase", "reductase", "oxidase", "isomerase", "lyase",
                    "ligase", "protease", "peptidase", "polymerase", "nuclease")
_RECEPTOR_KEYWORDS = ("receptor", "channel", "transporter", "agonist",
                      "antagonist", "g-protein")
_ANTIBODY_KEYWORDS = ("immunoglobulin", "antibody", "antibodies", "fab",
                      "variable fragment", "scfv", "nanobody", "heavy chain",
                      "light chain")
_STRUCTURAL_KEYWORDS = ("structural protein", "capsid", "ribosomal protein",
                        "elongation factor", "histone", "cytoskeletal",
                        "collagen", "keratin", "vimentin", "actin", "tubulin")
# 自由文本功能摘要里判定"酶"的严格短语：泛用词（如 kinase）容易在
# "...a receptor tyrosine kinase" 这类描述里造成误判，故只认动词/活性短语
_ENZYME_FUNCTION_PHRASES = ("catalytic activity", "catalyzes", "catalyses",
                            "hydrolyzes", "hydrolyses", "acts as an enzyme",
                            "enzyme activity", "transferase activity",
                            "hydrolase activity", "nuclease activity",
                            "synthesizes", "phosphorylates")
_CATALYTIC_GO = ("catalytic activity", "transferase activity", "kinase activity",
                 "hydrolase activity", "lyase activity", "isomerase activity",
                 "ligase activity", "oxidoreductase activity", "nuclease activity",
                 "protease activity", "synthase activity", "dehydrogenase activity")
# 注意：GO:0001620「receptor binding」不属于受体类别，故不列入
_RECEPTOR_GO = ("receptor activity", "ion channel activity", "channel activity",
                "transporter activity", "signal transducer activity")


def _as_annotation_list(uniprot_annotations) -> List[dict]:
    """允许传入单个 dict 或 dict 列表。"""
    if not uniprot_annotations:
        return []
    if isinstance(uniprot_annotations, dict):
        return [uniprot_annotations] if uniprot_annotations else []
    if isinstance(uniprot_annotations, (list, tuple)):
        return [a for a in uniprot_annotations if isinstance(a, dict)]
    return []


def predict_function_from_hits(hits: Sequence[dict],
                               uniprot_annotations) -> Dict[str, object]:
    """依据同源命中与 UniProt 注释推断功能类别。

    判定逻辑（优先级从高到低）：
    1. 注释里有 EC 号 -> enzyme（酶学编号是最强证据）
    2. 名称类文本（蛋白名 / 基因名 / UniProt 关键词 / 命中描述）含抗体相关词 -> antibody
    3. 名称类文本含受体/通道/转运体词，或 GO 含受体活性类术语 -> receptor
    4. 名称类文本或功能摘要含酶学词，或 GO 含催化活性类术语 -> enzyme
    5. 名称类文本含结构蛋白类词 -> structural
    6. 其它 -> unknown

    说明：受体/抗体关键词只在"名称类文本"中匹配，不扫描 UniProt 的自由文本
    功能摘要，避免 "binds to the insulin receptor" 这类描述把配体误判为受体。

    置信度由三部分加权：最佳命中的一致性(50%)、比对覆盖度(20%)、
    注释证据强度(30%，含 EC/GO/关键词时加分)。

    返回 {"category","confidence","evidence","go_terms","ec","description"}
    """
    anns = _as_annotation_list(uniprot_annotations)
    hits = [h for h in (hits or []) if isinstance(h, dict)]

    evidence: List[str] = []
    go_terms: List[str] = []
    ec = ""
    name_blob = ""   # 名称类文本（蛋白名/基因名/关键词/命中描述）
    func_blob = ""   # UniProt 自由文本功能摘要

    for a in anns:
        for key in ("protein_name", "gene"):
            v = a.get(key)
            if v:
                name_blob += " " + str(v).lower()
        v = a.get("function")
        if v:
            func_blob += " " + str(v).lower()
        for kw in (a.get("keywords") or []):
            name_blob += " " + str(kw).lower()
        if a.get("ec"):
            ec = str(a["ec"])
        for t in (a.get("go_terms") or []):
            if t and t not in go_terms:
                go_terms.append(str(t))

    for h in hits[:10]:
        d = str(h.get("description", "") or "")
        o = str(h.get("organism", "") or "")
        if d:
            name_blob += " " + d.lower()
        if o:
            name_blob += " " + o.lower()

    top_identity = 0.0
    top_coverage = 0.0
    if hits:
        try:
            top_identity = float(hits[0].get("seq_identity") or 0.0)
        except (TypeError, ValueError):
            top_identity = 0.0
        try:
            top_coverage = float(hits[0].get("coverage") or 0.0)
        except (TypeError, ValueError):
            top_coverage = 0.0
    # 一致性与覆盖度统一归一到 0-1（不同检索后端的原始量纲不一致）
    top_identity = max(0.0, min(1.0, top_identity))
    top_coverage = max(0.0, min(1.0, top_coverage))

    # GO 术语只在分子功能（F:）命名空间内参与判定：
    # 例如 "P:positive regulation of nitric-oxide synthase activity" 是生物学过程，
    # 并不能说明该蛋白本身是合成酶。
    go_f_blob = " ".join(
        str(t).lower() for t in go_terms if str(t).startswith("F:")
    )

    # ---- 类别判定 ----
    category = "unknown"
    if ec:
        category = "enzyme"
        evidence.append(f"UniProt 注释含 EC 编号 {ec}，判定为酶")
    elif any(k in name_blob for k in _ANTIBODY_KEYWORDS):
        category = "antibody"
        evidence.append("同源条目名称/描述含免疫球蛋白或抗体相关关键词")
    elif (any(k in name_blob for k in _RECEPTOR_KEYWORDS)
          or any(g in go_f_blob for g in _RECEPTOR_GO)):
        category = "receptor"
        evidence.append("同源条目名称/描述或 GO 分子功能注释提示为受体/通道/转运体")
    elif (any(k in name_blob for k in _ENZYME_KEYWORDS)
          or any(p in func_blob for p in _ENZYME_FUNCTION_PHRASES)
          or any(g in go_f_blob for g in _CATALYTIC_GO)):
        category = "enzyme"
        evidence.append("同源条目名称/描述或 GO 分子功能注释提示具有催化活性")
    elif any(k in name_blob for k in _STRUCTURAL_KEYWORDS):
        category = "structural"
        evidence.append("同源条目名称/描述提示为结构蛋白类")
    else:
        evidence.append("同源命中与注释中未发现可判定的功能关键词")

    # ---- 置信度 ----
    score_identity = min(1.0, top_identity / 0.9) if top_identity else 0.0
    score_coverage = min(1.0, top_coverage / 0.8) if top_coverage else 0.0
    annotation_bonus = 0.0
    if ec:
        annotation_bonus += 0.7
    if go_terms:
        annotation_bonus += 0.2
    if anns and (anns[0].get("function") or anns[0].get("protein_name")):
        annotation_bonus += 0.1
    if len(hits) >= 3:
        annotation_bonus += 0.1
    score_annotation = min(1.0, annotation_bonus)
    confidence = 0.5 * score_identity + 0.2 * score_coverage + 0.3 * score_annotation
    if category == "unknown":
        confidence = min(confidence, 0.35)
    # 覆盖度不足的比对不足以支撑功能外推：即便序列一致性很高，
    # 若只有一小段序列被比对上，功能类别的置信度必须封顶。
    if top_coverage < 0.5:
        if hits:
            evidence.append(f"最佳同源比对仅覆盖 {top_coverage:.0%} 序列，"
                            f"证据覆盖不足，置信度已封顶 35%")
        confidence = min(confidence, 0.35)
    confidence = round(max(0.0, min(1.0, confidence)), 3)

    if hits:
        evidence.insert(0, (
            f"最佳同源命中 {hits[0].get('pdb_id', '')}"
            f"（{hits[0].get('organism', '') or '未知物种'}），"
            f"序列一致性 {top_identity:.0%}，比对覆盖 {top_coverage:.0%}"
        ))

    labels = {
        "enzyme": "酶",
        "receptor": "受体/通道类",
        "antibody": "抗体/免疫球蛋白类",
        "structural": "结构蛋白类",
        "unknown": "功能未知",
    }
    description = (
        f"基于 {len(hits)} 个同源结构命中与 UniProt 注释，推断该设计的功能类别为"
        f"「{labels.get(category, category)}」，置信度 {confidence:.0%}。"
    )
    if ec:
        description += f"参考催化活性编号 EC {ec}。"
    if top_identity:
        if top_coverage >= 0.5:
            description += (f"与最佳同源序列一致性 {top_identity:.0%}，"
                            f"比对覆盖 {top_coverage:.0%}，可作为功能推断的主要依据。")
        else:
            description += (f"与最佳同源序列一致性 {top_identity:.0%}，"
                            f"但比对仅覆盖 {top_coverage:.0%} 序列，"
                            f"证据不足，功能类别判定可靠性低。")
    description += "本推断为同源外推结果，需实验验证。"

    return {
        "category": category,
        "category_label": labels.get(category, category),
        "confidence": confidence,
        "evidence": evidence,
        "go_terms": go_terms[:20],
        "ec": ec,
        "description": description,
    }


# ---------------------------------------------------------------------------
# 5. 结构比对代理（模板下载 + 残基映射 + Kabsch RMSD）
# ---------------------------------------------------------------------------
def _fetch_pdb_text(pdb_id: str) -> Optional[str]:
    """下载 PDB 坐标文本（带本地缓存）。失败返回 None。"""
    if requests is None:
        return None
    pid = str(pdb_id).strip().upper()
    if not pid:
        return None
    path = os.path.join(PDB_CACHE_DIR, f"{pid}.pdb")
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as fh:
                return fh.read()
        except OSError:
            pass
    try:
        r = requests.get(RCSB_PDB_DOWNLOAD.format(pdb_id=pid), timeout=TIMEOUT_LONG, headers=UA)
        if not r.ok:
            return None
        text = r.text
        with open(path, "w", encoding="utf-8", errors="ignore") as fh:
            fh.write(text)
        return text
    except Exception:
        return None


def _parse_pdb_chains(pdb_text: str) -> Dict[str, List[Tuple[int, str, np.ndarray]]]:
    """解析 PDB 文本 -> {chain: [(resnum, oneletter, CA坐标), ...]}（按出现顺序）。"""
    chains: Dict[str, List[Tuple[int, str, np.ndarray]]] = {}
    if not pdb_text:
        return chains
    for line in pdb_text.splitlines():
        if not line.startswith("ATOM"):
            continue
        atom = line[12:16].strip()
        if atom != "CA":
            continue
        try:
            resnum = int(line[22:26])
            xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])],
                           dtype=float)
        except (ValueError, IndexError):
            continue
        resname = line[17:20].strip()
        chain = line[21] if len(line) > 21 else "A"
        code = _THREE_TO_ONE.get(resname, "X")
        chains.setdefault(chain, []).append((resnum, code, xyz))
    return chains


def _global_align_pairs(a: str, b: str) -> List[Tuple[int, int]]:
    """Needleman-Wunsch 全局比对，返回 (a_idx, b_idx) 配对列表（含错配，跳过 gap）。

    用于把查询序列位置映射到模板链的残基位置。
    """
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return []
    # 得分矩阵（行滚动，保留整条方向矩阵用于回溯）
    score = np.zeros((n + 1, m + 1), dtype=np.int32)
    ptr = np.zeros((n + 1, m + 1), dtype=np.int8)  # 1=diag 2=up 3=left
    for i in range(1, n + 1):
        score[i][0] = -1 * i
        ptr[i][0] = 2
    for j in range(1, m + 1):
        score[0][j] = -1 * j
        ptr[0][j] = 3
    for i in range(1, n + 1):
        ai = a[i - 1]
        row = score[i]
        prow = score[i - 1]
        for j in range(1, m + 1):
            diag = prow[j - 1] + (2 if ai == b[j - 1] else -1)
            up = prow[j] - 1
            left = row[j - 1] - 1
            best = diag
            p = 1
            if up > best:
                best, p = up, 2
            if left > best:
                best, p = left, 3
            row[j] = best
            ptr[i][j] = p
    pairs: List[Tuple[int, int]] = []
    i, j = n, m
    while i > 0 and j > 0:
        p = ptr[i][j]
        if p == 1:
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif p == 2:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs


def _kabsch_rmsd(mobile: np.ndarray, target: np.ndarray) -> Optional[float]:
    """手写 Kabsch 叠合 + RMSD（不依赖 biopython）。

    mobile / target 形状均为 (N, 3)，返回最小 RMSD（Å）；点数不足返回 None。
    """
    if mobile is None or target is None:
        return None
    P = np.asarray(mobile, dtype=float)
    Q = np.asarray(target, dtype=float)
    if P.shape != Q.shape or P.ndim != 2 or P.shape[1] != 3 or P.shape[0] < 3:
        return None
    p_center = P.mean(axis=0)
    q_center = Q.mean(axis=0)
    P0 = P - p_center
    Q0 = Q - q_center
    H = P0.T @ Q0
    try:
        U, S, Vt = np.linalg.svd(H)
    except np.linalg.LinAlgError:
        return None
    # H = U·S·Vᵀ 时最优旋转为 R = U·D·Vᵀ（Vᵀ 即 Vt），D 纠正行列式符号。
    d = float(np.sign(np.linalg.det(U @ Vt.T)))
    D = np.diag([1.0, 1.0, d])
    R = U @ D @ Vt
    P_rot = P0 @ R
    diff = P_rot - Q0
    rmsd = float(np.sqrt((diff ** 2).sum() / P.shape[0]))
    return round(rmsd, 3)


def _structure_ca_coords(structure) -> Dict[int, np.ndarray]:
    """从项目内部结构 dict 提取 {residue_index: CA坐标}。"""
    out: Dict[int, np.ndarray] = {}
    if not structure:
        return out
    residues = structure.get("residues") if isinstance(structure, dict) else None
    if not residues:
        return out
    for r in residues:
        atoms = r.get("atoms") or {}
        ca = atoms.get("CA")
        if ca is None:
            continue
        try:
            out[int(r.get("index"))] = np.asarray(ca, dtype=float)
        except (TypeError, ValueError):
            continue
    return out


def structure_alignment_proxy(seq: str, pdb_id: str,
                              query_structure: Optional[dict] = None) -> Dict[str, object]:
    """序列-结构对应代理分析。

    1) 下载模板 PDB（缓存到 data/pdb_cache/）
    2) 对查询序列与模板各链做全局比对，得到查询残基 -> 模板残基 的映射
    3) 汇总 aligned_ranges（查询序列上的 1-based 区间列表）
    4) coverage = 被覆盖的查询残基数 / 查询序列长度
    5) rmsd_to_template：若同时提供 query_structure（项目内部结构 dict），
       则取对应残基的 Cα 做 Kabsch 叠合并计算 RMSD；否则为 None

    网络不可用或 PDB 解析失败时返回 coverage=0 / rmsd=None / aligned_ranges=[]，不抛异常。
    """
    clean = _clean_sequence(seq)
    result: Dict[str, object] = {
        "pdb_id": str(pdb_id or "").upper(),
        "aligned_ranges": [],
        "coverage": 0.0,
        "rmsd_to_template": None,
        "chains": [],
        "aligned_residues": 0,
        "identity": 0.0,
        "notes": "",
    }
    if not clean:
        result["notes"] = "查询序列为空。"
        return result

    text = _fetch_pdb_text(pdb_id)
    if not text:
        result["notes"] = "模板 PDB 不可用（网络失败或条目不存在），无法计算结构对应。"
        return result

    chains = _parse_pdb_chains(text)
    if not chains:
        result["notes"] = "模板 PDB 中未解析到 Cα 原子。"
        return result

    best: Optional[Dict[str, object]] = None
    for chain, residues in chains.items():
        template_seq = "".join(code for _, code, _ in residues)
        if not template_seq:
            continue
        pairs = _global_align_pairs(clean, template_seq)
        if not pairs:
            continue
        same = sum(1 for qi, ti in pairs if clean[qi] == template_seq[ti])
        identity = same / float(len(pairs))
        cand = {
            "chain": chain,
            "residues": residues,
            "template_seq": template_seq,
            "pairs": pairs,
            "identity": identity,
        }
        if best is None or cand["identity"] > best["identity"]:
            best = cand
    if best is None:
        result["notes"] = "模板与查询序列无可用比对。"
        return result

    pairs: List[Tuple[int, int]] = best["pairs"]  # type: ignore[assignment]
    residues = best["residues"]  # type: ignore[assignment]
    template_seq = best["template_seq"]  # type: ignore[assignment]

    # ---- 对齐区间（查询序列上的连续区间，1-based） ----
    ranges: List[List[int]] = []
    for qi, _ti in pairs:
        if ranges and qi == ranges[-1][1]:
            ranges[-1][1] = qi + 1
        else:
            ranges.append([qi + 1, qi + 1])

    same = sum(1 for qi, ti in pairs if clean[qi] == template_seq[ti])
    identity = same / float(len(pairs))
    coverage = len(pairs) / float(len(clean))

    result["aligned_ranges"] = ranges
    result["coverage"] = round(coverage, 4)
    result["identity"] = round(identity, 4)
    result["aligned_residues"] = len(pairs)
    result["chains"] = [best["chain"]]  # type: ignore[list-item]
    result["template_length"] = len(template_seq)

    # ---- Cα RMSD（需要查询结构） ----
    qca = _structure_ca_coords(query_structure)
    if qca:
        mob: List[np.ndarray] = []
        tgt: List[np.ndarray] = []
        for qi, ti in pairs:
            qkey = qi + 1
            if qkey in qca and 0 <= ti < len(residues):
                mob.append(qca[qkey])
                tgt.append(residues[ti][2])
        if len(mob) >= 3:
            rmsd = _kabsch_rmsd(np.array(mob, dtype=float), np.array(tgt, dtype=float))
            result["rmsd_to_template"] = rmsd
            result["rmsd_residues"] = len(mob)
            result["notes"] = (f"基于 {len(mob)} 对 Cα 的 Kabsch 叠合计算 RMSD"
                               f"（链 {best['chain']}）。")
        else:
            result["notes"] = "可对应的 Cα 原子不足 3 对，无法计算 RMSD。"
    else:
        result["notes"] = ("未提供查询结构（query_structure），仅给出序列层对应关系与覆盖度；"
                           "传入结构后可得到基于 Cα 的 Kabsch RMSD。")

    return result


__all__ = [
    "search_by_sequence", "search_by_sequence_ex",
    "foldseek_available", "search_with_foldseek",
    "annotate_with_uniprot", "predict_function_from_hits", "structure_alignment_proxy",
    "PDB_CACHE_DIR", "FOLDSEEK_DB_ENV",
]
