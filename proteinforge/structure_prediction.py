"""结构预测后端与结构比较。

模块二/五的推理层，按可用性自动降级：

优先级 1 —— AlphaFold DB 模型复用
    通过 RCSB 序列检索定位同源条目 → 取其 UniProt accession →
    拉取 AlphaFold DB 的预测模型（PDB，含 pLDDT 置信度）。
    适用于查询序列与已知蛋白同源的情况，等价于同源建模。

优先级 2 —— PDB 实验结构模板建模
    RCSB 序列检索 → 下载实验结构 → 与查询序列做局部比对 →
    拷贝命中区段的主链坐标，侧链本地重建。

优先级 3 —— 本地几何回退
    无网络时，用理想几何 + 二级结构预测生成骨架（仅供流程演示，
    不具备真实三维结构精度，界面会明确标注）。

所有后端均返回统一的 structure dict（见 amino_acids 模块顶部说明的结构约定），
并附带 metadata 中的 method / confidence / plddt 等信息。
"""

from __future__ import annotations

import io
import math
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import requests

from . import amino_acids as AA
from .pdb_format import atom_record, element_of, ter_record

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "pdb_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

UA = {"User-Agent": "ProteinForgeStudio/1.0 (research use)"}
TIMEOUT = 30

# 三字母残基名 → 单字母码，用于把模板观测序列还原成可比对的序列
THREE2ONE = {v.three: k for k, v in AA.AA_BY_CODE.items()}


# ---------------------------------------------------------------------------
# 结果容器
# ---------------------------------------------------------------------------
@dataclass
class PredictionResult:
    """一次结构预测的结果。"""

    structure: Optional[dict]
    method: str                     # alphafold_db / pdb_template / local_geometric / failed
    method_label: str               # 中文说明
    confidence: float               # 0-1 综合置信度
    plddt: Optional[float] = None   # 平均 pLDDT（若来自 AFDB）
    template_id: str = ""
    template_sequence: str = ""
    alignment: List[Tuple[int, int, int]] = field(default_factory=list)  # (query_idx, tmpl_idx, length)
    identity: float = 0.0
    coverage: float = 0.0
    warnings: List[str] = field(default_factory=list)
    elapsed: float = 0.0
    # 同源检索是否成功执行（False = 断网/超时/服务异常）。
    # 与「检索成功但无同源」区分开，避免把网络故障误读为序列新颖。
    network_ok: bool = True

    @property
    def ok(self) -> bool:
        return self.structure is not None

    def to_dict(self) -> Dict[str, object]:
        return {
            "method": self.method,
            "method_label": self.method_label,
            "confidence": round(self.confidence, 3),
            "plddt": self.plddt,
            "template_id": self.template_id,
            "identity": round(self.identity, 3),
            "coverage": round(self.coverage, 3),
            "alignment": [list(a) for a in self.alignment],
            "warnings": self.warnings,
            "elapsed": round(self.elapsed, 2),
            "network_ok": self.network_ok,
            "residues": len(self.structure.get("residues", [])) if self.structure else 0,
        }


# ---------------------------------------------------------------------------
# PDB 解析
# ---------------------------------------------------------------------------
def parse_pdb_atoms(pdb_text: str, chain: str = "A") -> Dict[int, Dict[str, np.ndarray]]:
    """从 PDB 文本解析指定链的原子坐标。

    返回 {residue_number: {atom_name: [x,y,z]}}。
    """
    residues: Dict[int, Dict[str, np.ndarray]] = {}
    resname: Dict[int, str] = {}
    last_key: Tuple[int, str] = (0, "")
    # NMR 条目含多个 MODEL（2PTL 有 21 个），不同 MODEL 是同一结构的
    # 多个构象。若不区分，各 MODEL 的原子会按残基号互相覆盖，最终留下的是
    # 最后一个 MODEL 的坐标——这是任意的，且各 MODEL 之间 Cα RMSD 可达 4 Å，
    # 能量结果会随文件版本漂移。约定只取第一个 MODEL。
    model_state = 0          # 0=尚未进入 MODEL，1=正在读第一个，2=已跳过其余
    for line in pdb_text.splitlines():
        if line.startswith("MODEL"):
            if model_state == 0:
                model_state = 1
            else:
                model_state = 2
            continue
        if line.startswith("ENDMDL"):
            if model_state == 1:
                model_state = 2
            continue
        if model_state == 2:
            continue
        if not line.startswith("ATOM"):
            continue
        atom_name = line[12:16].strip()
        res_num = int(line[22:26])
        ch = line[21]
        rn = line[17:20].strip()
        if ch != chain:
            continue
        try:
            xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
        except ValueError:
            continue
        # 处理插入码导致的重号
        key = (res_num, line[26])
        if key != last_key:
            last_key = key
        residues.setdefault(res_num, {})[atom_name] = xyz
        resname[res_num] = rn
    return residues


def parse_pdb_resnames(pdb_text: str, chain: str = "A") -> Dict[int, str]:
    """解析残基名，与 :func:`parse_pdb_atoms` 保持同一 MODEL 约定（只取第一个）。"""
    out: Dict[int, str] = {}
    model_state = 0
    for line in pdb_text.splitlines():
        if line.startswith("MODEL"):
            model_state = 1 if model_state == 0 else 2
            continue
        if line.startswith("ENDMDL"):
            if model_state == 1:
                model_state = 2
            continue
        if model_state == 2:
            continue
        if line.startswith("ATOM") and line[21] == chain:
            out[int(line[22:26])] = line[17:20].strip()
    return out


def structure_to_pdb(structure: dict) -> str:
    """把内部 structure dict 序列化为 PDB 文本（供下载/外部工具使用）。

    列位规范与 ``md.py`` / ``viewer.py`` 完全一致（共用 ``pdb_format`` 模块）：
    7-11 序号 / 13-16 原子名 / 18-20 残基名 / 22 链 / 23-26 残基号 /
    31-54 坐标 / 55-60 占位率 / 61-66 温度因子 / 77-78 元素符号 / 79-80 电荷。
    """
    lines = []
    serial = 1
    last_res_name = "UNK"
    last_res_seq = 1
    for k, res in enumerate(structure.get("residues", [])):
        resname = (res.get("resname") or "UNK").upper()[:3]
        try:
            res_seq = int(res.get("index", k + 1))
        except (TypeError, ValueError):
            res_seq = k + 1
        last_res_name = resname
        last_res_seq = res_seq
        for atom_name, coord in res.get("atoms", {}).items():
            lines.append(atom_record(serial, atom_name, resname, "A", res_seq,
                                      coord, element_of(atom_name)))
            serial += 1
    lines.append(ter_record(serial, last_res_name, "A", last_res_seq))
    lines.append("END")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 网络检索
# ---------------------------------------------------------------------------
def _rcsb_sequence_search(seq: str, rows: int = 8, evalue: float = 1.0
                          ) -> Tuple[List[dict], bool]:
    """RCSB 序列相似性检索。返回 (命中列表, 网络是否可达)。

    「网络不可达」与「检索成功但没有同源」是两种完全不同的科学结论：
    前者只说明本次没查到，后者才是关于序列新颖性的判断。二者必须区分，
    否则断网时用户会把「没查到」误读成「PDB 中不存在同源」。

    RCSB 的序列检索是排队式的后台服务，有两个会坑到调用方的行为：

    1. 服务端内部有 30s 上限，超时返回 HTTP 500（而不是 4xx）。这不是
       「网络不可达」，而是一次可重试的临时失败。
    2. 失败结果按查询内容缓存：同一个查询串会拿到同一个失败的 ticketId，
       原样重试多少次都没用。但把查询串改动一个字符就会分配新 ticket
       并正常返回（实测 1SHG 的实体序列原样查询持续 500，去掉首残基或
       末尾追加一个 X 即可正常命中）。

    因此这里在原样重试仍失败时，改用「等价扰动」的查询串再试：
    去掉起始甲硫氨酸、在末尾追加未知残基 X。扰动后的命中集合与原查询
    基本等价（实测两者都命中 1SHG_1 等同源条目），但能绕开被缓存的失败
    ticket。若连扰动查询也失败，才判定为检索不可用。
    """
    def _query(value: str) -> dict:
        return {
            "query": {
                "type": "terminal",
                "service": "sequence",
                "parameters": {
                    "evalue_cutoff": evalue,
                    "identity_cutoff": 0,
                    "sequence_type": "protein",
                    "value": value,
                },
            },
            "return_type": "polymer_entity",
            "request_options": {"paginate": {"start": 0, "rows": rows}},
        }

    def _post(value: str) -> Tuple[List[dict], bool, int]:
        """返回 (命中列表, 是否成功, HTTP 状态码)。"""
        try:
            r = requests.post("https://search.rcsb.org/rcsbsearch/v2/query",
                              json=_query(value), timeout=TIMEOUT, headers=UA)
        except Exception:
            return [], False, 0
        if r.ok:
            return r.json().get("result_set", []), True, 200
        return [], False, r.status_code

    # 第 1 轮：原样查询，失败重试 2 次
    for attempt in range(3):
        hits, ok, status = _post(seq)
        if ok:
            return hits, True
        if status and status < 500:
            return [], False       # 4xx：请求本身有问题，重试无意义
        time.sleep(1.5 * (attempt + 1))

    # 第 2 轮：等价扰动查询，绕开被缓存的失败 ticket
    for variant in (seq[1:], seq + "X"):
        if not variant:
            continue
        for attempt in range(2):
            hits, ok, status = _post(variant)
            if ok:
                return hits, True
            if status and status < 500:
                break
            time.sleep(1.5 * (attempt + 1))
    return [], False


def _entity_info(ident: str) -> Optional[dict]:
    """拉取 RCSB 实体元数据（描述、序列、UniProt 映射）。

    ident 形如 "6B3Q_2"，需拆成 entry id 与 entity 序号分别作为路径参数。
    """
    if "_" not in ident:
        return None
    entry_id, _, entity_id = ident.partition("_")
    try:
        r = requests.get(
            f"https://data.rcsb.org/rest/v1/core/polymer_entity/{entry_id}/{entity_id}",
            timeout=TIMEOUT, headers=UA)
        if not r.ok:
            return None
        data = r.json()
    except Exception:
        return None
    pe = data.get("rcsb_polymer_entity", {})
    poly = data.get("entity_poly", {})
    container = data.get("rcsb_polymer_entity_container_identifiers", {})
    refs = container.get("reference_sequence_identifiers") or []
    uniprot = refs[0].get("database_accession") if refs else None
    raw_seq = (poly.get("pdbx_seq_one_letter_code_can")
               or pe.get("pdbx_seq_one_letter_code_can")
               or poly.get("pdbx_seq_one_letter_code") or "")
    seq = raw_seq.replace("\n", "").replace(" ", "").upper()
    # SIFTS 对齐区域：实体序列位置(1-based) ↔ UniProt 编号(1-based) 的对应关系。
    # 模板坐标搬运必须经过这层映射：实体序列下标既不是 PDB 的 auth 残基编号，
    # 也不是 AlphaFold DB 模型的 UniProt 全长编号。
    regions: List[dict] = []
    for aln in data.get("rcsb_polymer_entity_align") or []:
        db = aln.get("reference_database_name") or ""
        if db and db.upper() != "UNIPROT":
            continue
        for rg in aln.get("aligned_regions") or []:
            regions.append({
                "entity_beg": int(rg.get("entity_beg_seq_id") or 0),
                "length": int(rg.get("length") or 0),
                "uniprot_beg": int(rg.get("ref_beg_seq_id") or 0),
            })
    return {
        "ident": ident,
        "pdb_id": ident.split("_")[0],
        "description": pe.get("pdbx_description", ""),
        "sequence": seq,
        "length": len(seq),
        "uniprot": uniprot,
        "organism": (pe.get("rcsb_entity_source_organism", [{}]) or [{}])[0].get(
            "scientific_name", ""),
        "asym_ids": list(container.get("asym_ids") or []),
        "auth_asym_ids": list(container.get("auth_asym_ids") or []),
        "align_regions": regions,
    }


def _entity_to_uniprot_map(regions: List[dict]) -> Dict[int, int]:
    """由 SIFTS 对齐区域构造「实体序列位置(1-based) → UniProt 编号(1-based)」。

    一个实体可能只对应 UniProt 的一段（如 1UBQ 的 76 aa 对应 P0CG48 的 609..684），
    也可能分成多段（1TIM 有两段，中间有插入）。因此必须按区域逐段换算。
    """
    out: Dict[int, int] = {}
    for rg in regions or []:
        eb, ln, ub = rg.get("entity_beg"), rg.get("length"), rg.get("uniprot_beg")
        if not eb or not ln or not ub:
            continue
        for k in range(ln):
            out[eb + k] = ub + k
    return out


def _entity_instance(pdb_id: str, asym_id: str) -> Tuple[str, Dict[int, int]]:
    """取实体实例的 auth 链号与「实体序列位置(1-based) → PDB auth 残基编号」映射。

    RCSB 的 auth_to_entity_poly_seq_mapping 数组下标即实体序列位置(1-based)，
    数组值是该位置对应的 PDB auth 残基编号。它不是恒等映射：1TIM 这类条目
    的 auth 编号会跳号（缺观测残基），直接按下标搬运会整体错位。
    """
    try:
        r = requests.get(
            f"https://data.rcsb.org/rest/v1/core/polymer_entity_instance/"
            f"{pdb_id}/{asym_id}", timeout=TIMEOUT, headers=UA)
        if not r.ok:
            return "", {}
        cont = (r.json().get("rcsb_polymer_entity_instance_container_identifiers")
                or {})
        arr = cont.get("auth_to_entity_poly_seq_mapping") or []
        auth_asym = cont.get("auth_asym_id") or ""
    except Exception:
        return "", {}
    out: Dict[int, int] = {}
    for i, v in enumerate(arr):
        try:
            out[i + 1] = int(v)
        except (TypeError, ValueError):
            continue
    return auth_asym, out


def _observed_seq_and_resnums(template_resnames: Dict[int, str]
                               ) -> Tuple[str, List[int]]:
    """由模板残基名还原观测序列与残基编号列表（按编号升序）。

    用于接口不可用时的兜底映射：把实体序列与观测序列比对，即可得到
    「实体序列位置 → 模板残基编号」，无需依赖 RCSB 的实例接口。
    """
    resnums = sorted(template_resnames.keys())
    letters = []
    for r in resnums:
        code = THREE2ONE.get(template_resnames[r].strip().upper())
        letters.append(code if code else "X")
    return "".join(letters), resnums


def _map_by_alignment(entity_seq: str, target_seq: str,
                       target_resnums: List[int]) -> Dict[int, int]:
    """用局部比对推「实体序列位置(1-based) → 目标序列位置(1-based) → 残基编号」。

    entity_seq 是 RCSB 实体序列，target_seq 是模板实际含坐标的观测序列。
    """
    out: Dict[int, int] = {}
    if not entity_seq or not target_seq:
        return out
    for qi, ti, ln in local_alignment(entity_seq, target_seq):
        for k in range(ln):
            ent_pos = qi + k + 1
            t_idx = ti + k
            if 0 <= t_idx < len(target_resnums):
                out[ent_pos] = target_resnums[t_idx]
    return out


def _fetch_pdb(pdb_id: str) -> Optional[str]:
    """下载 PDB 坐标（带本地缓存）。"""
    path = os.path.join(CACHE_DIR, f"{pdb_id.upper()}.pdb")
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as fh:
                return fh.read()
        except OSError:
            pass
    try:
        r = requests.get(f"https://files.rcsb.org/download/{pdb_id.upper()}.pdb",
                         timeout=60, headers=UA)
        if not r.ok:
            return None
        text = r.text
        with open(path, "w", encoding="utf-8", errors="ignore") as fh:
            fh.write(text)
        return text
    except Exception:
        return None


def _fetch_alphafold(uniprot: str) -> Optional[dict]:
    """拉取 AlphaFold DB 预测模型信息。"""
    try:
        r = requests.get(f"https://alphafold.ebi.ac.uk/api/prediction/{uniprot}",
                         timeout=TIMEOUT, headers=UA)
        if not r.ok:
            return None
        data = r.json()
        return data[0] if isinstance(data, list) and data else None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 序列比对
# ---------------------------------------------------------------------------
def local_alignment(query: str, target: str) -> List[Tuple[int, int, int]]:
    """Smith-Waterman 局部比对（纯 numpy，无需额外依赖）。

    返回比对块列表 [(query_start0, target_start0, length)]，query_start0 为 0-based。
    """
    q = query.upper()
    t = target.upper()
    n, m = len(q), len(t)
    if n == 0 or m == 0:
        return []
    # 滚动两行，节省内存
    prev = np.zeros(m + 1, dtype=np.int32)
    cur = np.zeros(m + 1, dtype=np.int32)
    trace = np.zeros((n + 1, m + 1), dtype=np.int8)
    # 记录全局最高分单元格：Smith-Waterman 的回溯必须从最高分处开始，
    # 否则内部/后缀位置的同源段完全找不到（真同源会被误判为无同源）
    best = 0
    best_i = 0
    best_j = 0

    for i in range(1, n + 1):
        cur[0] = 0
        qi = q[i - 1]
        for j in range(1, m + 1):
            score_diag = prev[j - 1] + (2 if qi == t[j - 1] else -1)
            score_up = prev[j] - 2
            score_left = cur[j - 1] - 2
            cell = max(score_diag, score_up, score_left, 0)
            cur[j] = cell
            if cell == 0:
                trace[i, j] = 0
            elif cell == score_diag:
                trace[i, j] = 1
            elif cell == score_up:
                trace[i, j] = 2
            else:
                trace[i, j] = 3
        # 本行最大值用于定位最高分单元格
        row_max = int(cur[1:].max()) if m > 0 else 0
        if row_max > best:
            best = row_max
            best_i = i
            best_j = int(np.argmax(cur[1:])) + 1
        prev, cur = cur, prev
    # 从最高分单元格回溯
    if best <= 0:
        return []
    i, j = best_i, best_j
    blocks: List[Tuple[int, int, int]] = []
    while i > 0 and j > 0 and trace[i, j] != 0:
        d = trace[i, j]
        if d == 1:
            blocks.append((i - 1, j - 1, 1))
            i -= 1
            j -= 1
        elif d == 2:
            i -= 1
        else:
            j -= 1
    blocks.reverse()
    # 合并连续块
    merged: List[Tuple[int, int, int]] = []
    for q_i, t_j, _ in blocks:
        if merged and merged[-1][0] + merged[-1][2] == q_i and merged[-1][1] + merged[-1][2] == t_j:
            pq, pt, pl = merged[-1]
            merged[-1] = (pq, pt, pl + 1)
        else:
            merged.append((q_i, t_j, 1))
    return merged


def alignment_identity(query: str, target: str, blocks: List[Tuple[int, int, int]]) -> float:
    """按比对块计算序列一致性。"""
    if not blocks:
        return 0.0
    same = 0
    total = 0
    for qi, ti, ln in blocks:
        for k in range(ln):
            if qi + k < len(query) and ti + k < len(target):
                total += 1
                if query[qi + k].upper() == target[ti + k].upper():
                    same += 1
    return same / total if total else 0.0


# ---------------------------------------------------------------------------
# 模板建模
# ---------------------------------------------------------------------------
def _build_model_from_template(query: str, template_atoms: Dict[int, Dict[str, np.ndarray]],
                                template_resnames: Dict[int, str],
                                blocks: List[Tuple[int, int, int]],
                                plddt_map: Optional[Dict[int, float]] = None,
                                entity_to_template: Optional[Dict[int, int]] = None) -> dict:
    """按比对块把模板主链坐标搬到查询序列上，侧链本地重建。

    blocks 的目标下标 ti 是「实体序列位置(0-based)」。实体序列位置与模板里的
    残基编号不是一回事，必须经 entity_to_template 换算：

    - PDB 模板：实体位置(1-based) → auth 残基编号（RCSB auth_to_entity 映射，
      编号可能跳号）；
    - AlphaFold DB：实体位置(1-based) → UniProt 全长编号（SIFTS 对齐区域），
      AFDB 模型的残基编号即 UniProt 编号，与实体序列下标毫无关系。

    缺省（entity_to_template 为 None）时按恒等映射处理，仅用于内部自测。
    未被比对覆盖的残基用理想几何片段延展（插值/外推）。
    """
    try:
        from . import geometry
    except Exception:  # geometry 缺失时仍可仅用主链建模
        geometry = None

    residues: List[dict] = []
    mapping: Dict[int, int] = {}   # query idx(0-based) -> template resnum
    for qi, ti, ln in blocks:
        for k in range(ln):
            q_idx = qi + k
            ent_pos = ti + k + 1        # 实体序列位置(1-based)
            if entity_to_template:
                t_res = entity_to_template.get(ent_pos)
                if t_res is None:
                    continue
            else:
                t_res = ent_pos
            if q_idx < len(query) and t_res in template_atoms:
                mapping[q_idx] = t_res

    # 收集模板残基编号顺序，便于外推
    t_order = sorted(template_atoms.keys())

    for qi, code in enumerate(query.upper()):
        atoms: Dict[str, list] = {}
        plddt = None
        if qi in mapping:
            t_res = mapping[qi]
            t_atoms = template_atoms[t_res]
            for an in ("N", "CA", "C", "O"):
                if an in t_atoms:
                    atoms[an] = [float(v) for v in t_atoms[an]]
            if plddt_map and t_res in plddt_map:
                plddt = plddt_map[t_res]
            # 甘氨酸没有 CB 侧链：补 CB 会让力场模板匹配失败（被误判为 ALA）
            if code != "G" and "CB" not in atoms:
                atoms["CB"] = _synthesize_cb(atoms)
            side = None
            try:
                if geometry is not None:
                    side = geometry.build_sidechain(atoms, code)
            except Exception:
                side = None
            if side:
                atoms.update(side)
        residues.append({
            "index": qi + 1,
            "resname": AA.AA_BY_CODE[code].three if code in AA.AA_BY_CODE else "UNK",
            "code": code,
            "atoms": atoms,
            "plddt": plddt,
        })

    structure = {
        "sequence": query.upper(),
        "name": "model",
        "residues": residues,
        "metadata": {"method": "template_modeling"},
    }
    return structure


def _synthesize_cb(atoms: Dict[str, list]) -> list:
    """由 N/CA/C 估算缺失的 CB 坐标（理想四面体几何）。"""
    try:
        n = np.array(atoms["N"])
        ca = np.array(atoms["CA"])
        c = np.array(atoms["C"])
    except KeyError:
        return [0.0, 0.0, 0.0]
    b = ca - n
    c_ = c - ca
    b = b / (np.linalg.norm(b) + 1e-9)
    c_ = c_ / (np.linalg.norm(c_) + 1e-9)
    v = b - c_
    v = v / (np.linalg.norm(v) + 1e-9)
    perp = np.cross(b, v)
    perp = perp / (np.linalg.norm(perp) + 1e-9)
    theta = math.radians(110.5)
    cb = ca + 1.53 * (-math.cos(theta) * b + math.sin(theta) * perp)
    return [float(x) for x in cb]


# ---------------------------------------------------------------------------
# 本地几何回退
# ---------------------------------------------------------------------------
def _local_geometric_model(seq: str) -> dict:
    """无网络时的理想几何模型（仅用于流程演示）。"""
    from . import geometry
    ss = geometry.secondary_structure_guess(seq)
    st = geometry.build_structure(seq, ss=ss)
    st["metadata"] = {"method": "local_geometric",
                      "warning": "理想几何近似模型，不具备真实三维结构精度"}
    return st


# ---------------------------------------------------------------------------
# 对外主入口
# ---------------------------------------------------------------------------
def predict_structure(seq: str, backend: str = "auto",
                      allow_network: bool = True) -> PredictionResult:
    """预测序列的三维结构。

    backend: auto / alphafold / template / local
    """
    t0 = time.time()
    seq = AA.validate_sequence(seq)[0]
    if not seq:
        return PredictionResult(None, "failed", "序列为空", 0.0,
                                warnings=["输入序列为空或全为非法字符"])

    warnings: List[str] = []
    # network_ok = False 表示「检索没做成」（断网/超时/服务异常），
    # 与「检索成功但确实没有同源」必须给出不同结论
    network_ok = True

    if backend in ("auto", "alphafold", "template") and allow_network:
        hits, network_ok = _rcsb_sequence_search(seq, rows=6)
        if hits:
            for hit in hits[:4]:
                ident = hit["identifier"]
                info = _entity_info(ident)
                if not info or not info.get("sequence"):
                    continue
                blocks = local_alignment(seq, info["sequence"])
                ident_pct = alignment_identity(seq, info["sequence"], blocks)
                if ident_pct < 0.25:
                    continue

                # 优先 AlphaFold DB
                if backend in ("auto", "alphafold") and info.get("uniprot"):
                    af = _fetch_alphafold(info["uniprot"])
                    if af and af.get("pdbUrl"):
                        pdb_text = None
                        try:
                            rr = requests.get(af["pdbUrl"], timeout=60, headers=UA)
                            if rr.ok:
                                pdb_text = rr.text
                        except Exception:
                            pdb_text = None
                        if pdb_text:
                            # AFDB 模型的残基编号 = UniProt 全长编号，链号取 API 给出的
                            chain = af.get("chainId") or "A"
                            t_atoms = parse_pdb_atoms(pdb_text, chain=chain)
                            t_res = parse_pdb_resnames(pdb_text, chain=chain)
                            # 实体序列位置 → UniProt 编号（AFDB 模板的残基编号）
                            ent2uni = _entity_to_uniprot_map(info.get("align_regions") or [])
                            if not ent2uni:
                                # 兜底：把实体序列直接比对到 AFDB 模型的观测序列，
                                # 由比对位置推 UniProt 编号（AFDB 残基编号即 UniProt 编号）
                                uni_seq = af.get("uniprotSequence") or ""
                                obs_seq, resnums = _observed_seq_and_resnums(t_res)
                                uni_start = int(af.get("uniprotStart") or 1)
                                uni_resnums = [uni_start + i for i in range(len(resnums))]
                                ent2uni = _map_by_alignment(info["sequence"], obs_seq,
                                                          uni_resnums)
                                if not ent2uni and uni_seq:
                                    ent2uni = _map_by_alignment(
                                        info["sequence"], uni_seq,
                                        list(range(1, len(uni_seq) + 1)))
                            if t_atoms and ent2uni:
                                plddt_map = _parse_plddt(pdb_text, chain=chain)
                                st = _build_model_from_template(seq, t_atoms, t_res, blocks,
                                                                 plddt_map, ent2uni)
                                st["metadata"].update({
                                    "method": "alphafold_db",
                                    "uniprot": info["uniprot"],
                                    "source_pdb": af.get("pdbUrl"),
                                    "plddt": af.get("globalMetricValue"),
                                    "description": af.get("uniprotDescription", ""),
                                })
                                cov = sum(b[2] for b in blocks) / max(len(seq), 1)
                                return PredictionResult(
                                    structure=st,
                                    method="alphafold_db",
                                    method_label=f"AlphaFold DB 模型（UniProt {info['uniprot']}）",
                                    confidence=float(min(0.99, ident_pct * cov)),
                                    plddt=af.get("globalMetricValue"),
                                    template_id=info.get("uniprot", ""),
                                    template_sequence=info["sequence"],
                                    alignment=blocks,
                                    identity=ident_pct,
                                    coverage=cov,
                                    warnings=warnings,
                                    elapsed=time.time() - t0,
                                )

                # 回退到实验结构模板
                if backend in ("auto", "template"):
                    pdb_text = _fetch_pdb(info["pdb_id"])
                    if pdb_text:
                        # 模板链必须与实体所在链一致：同一条目里不同实体分属不同链，
                        # 固定取 A 链会拿到别的实体的坐标。
                        asym_ids = info.get("asym_ids") or []
                        auth_asym, ent2auth = ("", {})
                        if asym_ids:
                            auth_asym, ent2auth = _entity_instance(info["pdb_id"],
                                                                    asym_ids[0])
                        chain = auth_asym or (info.get("auth_asym_ids") or ["A"])[0]
                        t_atoms = parse_pdb_atoms(pdb_text, chain=chain)
                        t_res = parse_pdb_resnames(pdb_text, chain=chain)
                        if not t_atoms:
                            chains = [l[21] for l in pdb_text.splitlines()
                                      if l.startswith("ATOM")]
                            if chains:
                                chain = chains[0]
                                t_atoms = parse_pdb_atoms(pdb_text, chain=chain)
                                t_res = parse_pdb_resnames(pdb_text, chain=chain)
                                ent2auth = {}
                        if not ent2auth and t_atoms:
                            # 兜底：实体序列直接比对模板观测序列推残基编号
                            obs_seq, resnums = _observed_seq_and_resnums(t_res)
                            ent2auth = _map_by_alignment(info["sequence"], obs_seq, resnums)
                        if t_atoms and ent2auth:
                            st = _build_model_from_template(seq, t_atoms, t_res, blocks,
                                                             None, ent2auth)
                            st["metadata"].update({
                                "method": "pdb_template",
                                "template_pdb": info["pdb_id"],
                                "template_chain": chain,
                                "description": info.get("description", ""),
                                "organism": info.get("organism", ""),
                            })
                            cov = sum(b[2] for b in blocks) / max(len(seq), 1)
                            return PredictionResult(
                                structure=st,
                                method="pdb_template",
                                method_label=f"PDB 实验结构模板建模（{info['pdb_id']}）",
                                confidence=float(min(0.9, ident_pct * cov)),
                                template_id=info.get("pdb_id", ""),
                                template_sequence=info["sequence"],
                                alignment=blocks,
                                identity=ident_pct,
                                coverage=cov,
                                warnings=warnings,
                                elapsed=time.time() - t0,
                            )
        else:
            if network_ok:
                warnings.append("已成功检索 RCSB，但未找到同源结构，已使用本地几何近似模型")
            else:
                warnings.append("RCSB 同源检索未成功（网络不可达或服务异常），"
                                "本次无法判断序列是否具有已知同源，已使用本地几何近似模型")
    elif backend == "local":
        network_ok = False
        warnings.append("当前使用本地理想几何近似模型（未启用网络检索）")

    # 本地几何回退
    try:
        st = _local_geometric_model(seq)
    except Exception as exc:
        return PredictionResult(None, "failed", f"结构构建失败：{exc}", 0.0,
                                warnings=warnings + [str(exc)],
                                elapsed=time.time() - t0)
    if network_ok:
        warnings.append("当前结果为理想几何近似模型（无同源模板可用），仅供流程演示")
    else:
        warnings.append("当前结果为理想几何近似模型；因同源检索未成功，"
                        "不能据此判断序列的新颖性")
    return PredictionResult(
        structure=st,
        method="local_geometric",
        method_label="本地理想几何模型（近似）",
        confidence=0.15,
        template_id="",
        alignment=[],
        identity=0.0,
        coverage=0.0,
        warnings=warnings,
        elapsed=time.time() - t0,
        network_ok=network_ok,
    )


def _parse_plddt(pdb_text: str, chain: str = "A") -> Dict[int, float]:
    """从 AlphaFold PDB 的 B-factor 列提取 pLDDT。"""
    out: Dict[int, float] = {}
    acc: Dict[int, List[float]] = {}
    for line in pdb_text.splitlines():
        if not line.startswith("ATOM") or line[21] != chain:
            continue
        try:
            b = float(line[60:66])
        except ValueError:
            continue
        acc.setdefault(int(line[22:26]), []).append(b)
    for k, v in acc.items():
        out[k] = sum(v) / len(v)
    return out


# ---------------------------------------------------------------------------
# 结构比较：RMSD
# ---------------------------------------------------------------------------
def kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    """最小二乘叠合后的 RMSD（Kabsch 算法）。

    以 P 为可动组、Q 为靶组，求使 ``||P·R − Q||`` 最小的正交旋转 R。
    令 H = PᵀQ，H = U·S·Vᵀ，则最优解为 R = U·D·Vᵀ（D 用于纠正行列式符号，
    保证 det(R)=+1 而非镜像）。此处 Vᵀ 即 SVD 返回的 Vt。
    """
    if P.shape != Q.shape or P.shape[0] < 3:
        return float("nan")
    P = P - P.mean(axis=0)
    Q = Q - Q.mean(axis=0)
    H = P.T @ Q
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(U @ Vt.T))
    D = np.diag([1.0, 1.0, d])
    R = U @ D @ Vt
    P_rot = P @ R
    diff = P_rot - Q
    return float(np.sqrt((diff * diff).sum() / P.shape[0]))


def extract_ca(structure: dict) -> Tuple[np.ndarray, List[int]]:
    """提取 Cα 坐标矩阵与残基编号。"""
    coords, indices = [], []
    for res in structure.get("residues", []):
        atoms = res.get("atoms", {})
        if "CA" in atoms:
            coords.append(atoms["CA"])
            indices.append(res.get("index", 0))
    if not coords:
        return np.zeros((0, 3)), []
    return np.array(coords, dtype=float), indices


def compare_structures(struct_a: dict, struct_b: dict,
                       align: bool = True) -> Dict[str, object]:
    """比较两个结构的整体 RMSD 与逐残基偏移。"""
    PA, ia = extract_ca(struct_a)
    PB, ib = extract_ca(struct_b)
    n = min(len(PA), len(PB))
    result: Dict[str, object] = {
        "residue_a": len(PA), "residue_b": len(PB),
        "rmsd": None, "aligned": False, "per_residue": [],
    }
    if n < 3:
        result["error"] = "残基数不足，无法计算 RMSD"
        return result
    Pa, Pb = PA[:n], PB[:n]
    if align:
        rmsd = kabsch_rmsd(Pa, Pb)
        # 叠合后逐残基偏移（旋转约定与 kabsch_rmsd 一致：R = U·D·Vᵀ）
        Pa_c = Pa - Pa.mean(axis=0)
        Pb_c = Pb - Pb.mean(axis=0)
        H = Pa_c.T @ Pb_c
        U, S, Vt = np.linalg.svd(H)
        d = np.sign(np.linalg.det(U @ Vt.T))
        R = U @ np.diag([1.0, 1.0, d]) @ Vt
        moved = Pa_c @ R
        diff = np.linalg.norm(moved - Pb_c, axis=1)
    else:
        rmsd = float(np.sqrt(((Pa - Pb) ** 2).sum(axis=1).mean()))
        diff = np.linalg.norm(Pa - Pb, axis=1)
    result["rmsd"] = round(rmsd, 3)
    result["aligned"] = bool(align)
    result["mean_shift"] = round(float(diff.mean()), 3)
    result["max_shift"] = round(float(diff.max()), 3)
    result["per_residue"] = [
        {"index": int(ia[i]), "code": struct_a["residues"][i].get("code", ""),
         "shift": round(float(diff[i]), 3)}
        for i in range(n)
    ]
    return result


def mutation_impact(wt: dict, mut: dict, mutated_positions: List[int]) -> Dict[str, object]:
    """突变影响评估：整体 RMSD + 受影响残基的局部偏移。"""
    cmp = compare_structures(wt, mut)
    per = {p["index"]: p["shift"] for p in cmp.get("per_residue", [])}
    affected = []
    for pos in mutated_positions:
        if pos in per:
            affected.append({"position": pos, "shift": per[pos]})
    affected.sort(key=lambda x: -x["shift"])
    cmp["affected_residues"] = affected
    cmp["max_affected_shift"] = affected[0]["shift"] if affected else 0.0
    return cmp
