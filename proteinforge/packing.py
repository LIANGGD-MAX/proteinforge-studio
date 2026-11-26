"""侧链 packing 模块：Dead-End Elimination + 模拟退火（模块二）。

按 ``API设计.md`` §4.3 / §4.4 实现：

- **DEE（Dead-End Elimination）**：Goldstein 三元判据的旋扭子级形式。
  对位点 i 与两个相邻位点 j、k，若同一位点的另一个旋扭子 r' 在**所有**三元组
  （j,k）上都比旋扭子 r 更优，则 r 不可能出现在最优解中，可安全淘汰。
  迭代至不动点后转入模拟退火。
- **模拟退火**：Metropolis 准则 ``P_accept = exp(−ΔE/T)``，温度按几何级数
  ``T ← T·cool`` 降温；ΔE 用受影响旋扭子的成对能量增量计算（O(位点度数)）。

实现要点
--------
搜索使用**旋扭子能量矩阵**（每个位点的每个候选自能 + 位点间成对能量），
因此每次试探的能量增量是 O(位点度数) 而不是 O(全原子对)，
可满足「packing ≤ 3 s / 50 残基」的性能要求。
最终把最优分配写回结构，再用 ``energy.total_energy`` 做全量复核；
若全量能量反而变差，则回退到输入构象，保证「结果不劣于输入」。

对外接口：
- ``pack(seq, structure=None, ...)``          → 主入口，返回打包结果字典
- ``build_rotamer_candidates(seq)``            → 位点/旋扭子候选表
- ``dee_eliminate(...)`` / ``anneal(...)``     → 两个阶段可单独调用
- ``packing_report(result)`` / ``packing_markdown(result)``
"""

from __future__ import annotations

import copy
import math
import random
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import amino_acids as AA
from . import energy as EN

try:
    from . import geometry as GEO
except Exception:                        # pragma: no cover
    GEO = None


# ---------------------------------------------------------------------------
# 参数
# ---------------------------------------------------------------------------
# 可变位点：侧链含 χ 角的残基类型（Gly/Ala 无 χ 角，不参与 packing）
VARIABLE_RESIDUES = {
    "SER", "CYS", "THR", "VAL", "LEU", "ILE", "MET", "LYS", "ARG",
    "ASP", "ASN", "GLU", "GLN", "PHE", "TYR", "TRP", "HIS", "PRO",
}

# 温度与降温
T_START = 2.0                   # 起始温度（kcal/mol）
T_END = 0.02                    # 结束温度
COOL_RATE = 0.97                # 几何级数降温系数
MAX_STEPS = 2000                # 最大退火步数
DEE_MAX_ROUNDS = 6              # DEE 最大迭代轮数

# 位点邻接判据：两个可变位点的 CA 距离小于该值才计入成对能量（Å）
NEIGHBOR_CUTOFF = 12.0

# 原子对作用
VDW_CUTOFF = 8.0
COULOMB_CUTOFF = 20.0
DIELECTRIC = 80.0
SCREENING_MOLARITY = 0.15
KAPPA = 0.329 * math.sqrt(SCREENING_MOLARITY)
ELEC_332 = 332.0
LJ_PAIR_MAX = EN.LJ_PAIR_MAX if EN is not None else 8.0

# 芳环 χ2 的标准定义参考原子（与 geometry 内部约定一致，已由实测标定）
RING_CHI2_REF = {
    "PHE": ("CA", "CB", "CG", "CD1"),
    "TYR": ("CA", "CB", "CG", "CD1"),
    "TRP": ("CA", "CB", "CG", "CD1"),
    "HIS": ("CA", "CB", "CG", "ND1"),
}


# ---------------------------------------------------------------------------
# 原子辅助结构
# ---------------------------------------------------------------------------
class _PAtom:
    """packing 内部使用的原子记录。"""

    __slots__ = ("name", "xyz", "res_idx", "resname", "sigma", "epsilon",
                 "charge", "element")

    def __init__(self, name: str, xyz: Sequence[float], res_idx: int,
                 resname: str):
        self.name = name
        self.xyz = np.asarray(xyz, dtype=float)
        self.res_idx = res_idx
        self.resname = resname
        self.element = EN._element_of(name)
        sigma, eps, _, _polar = EN._ELEMENT_PARAMS[self.element]
        self.sigma = sigma
        self.epsilon = eps
        self.charge = EN._charge_of(resname, name)


class _Rotamer:
    """一个候选旋扭子：χ 角组合 + 生成出的侧链原子（不含 CB）。"""

    __slots__ = ("name", "chis", "atoms")

    def __init__(self, name: str, chis: Dict[str, float],
                 atoms: List[_PAtom]):
        self.name = name
        self.chis = chis
        self.atoms = atoms


class _Site:
    """一个可打包位点（残基 + 其候选旋扭子）。"""

    __slots__ = ("res_index", "res_name", "code", "res_idx",
                 "rotamers", "excl", "orig_chis")

    def __init__(self, res_index: int, res_name: str, code: str,
                 res_idx: int, rotamers: List[_Rotamer], excl: Dict[str, set],
                 orig_chis: Dict[str, float]):
        self.res_index = res_index
        self.res_name = res_name
        self.code = code
        self.res_idx = res_idx
        self.rotamers = rotamers
        self.excl = excl
        self.orig_chis = orig_chis


# ---------------------------------------------------------------------------
# 排除关系
# ---------------------------------------------------------------------------
def _exclusion_map(resname: str) -> Dict[str, set]:
    """残基内「原子名 → 应排除（1-2、1-3）的原子名集合」。"""
    bonds = GEO.covalent_bonds(resname) if GEO is not None else {}
    out: Dict[str, set] = {}
    for a, nbs in bonds.items():
        excl = set(nbs)
        for b in nbs:
            excl |= bonds.get(b, set())
        excl.discard(a)
        out[a] = excl
    return out


# ---------------------------------------------------------------------------
# χ 角反算与候选旋扭子生成
# ---------------------------------------------------------------------------
def _residue_chi_angles(atoms: Dict[str, Sequence[float]],
                         resname: str) -> Dict[str, float]:
    """从已有坐标反算残基的 χ 角（与 geometry 内部约定完全一致）。

    - 芳香环：χ1 = t(N,CA,CB,CG)，χ2 = t(CA,CB,CG,CD1)（HIS 用 ND1）；
    - 脯氨酸：χ1 = t(N,CA,CB,CG)，χ2 = t(CA,CB,CG,CD)；
    - 其余：按 ``geometry._SIDECHAIN_SPECS`` 的框架逐级反算，
      并扣除该原子的扭转偏移量（分支原子如 Val CG2 带 −120° 偏移）。
      同一 χ 序号只取规格表中**首次出现**的原子（其偏移量为 0），
      避免分支原子污染 χ 值。
    """
    if GEO is None:
        return {}
    three = (resname or "").upper()
    chis: Dict[str, float] = {}
    try:
        if three in RING_CHI2_REF:
            if all(k in atoms for k in ("N", "CA", "CB", "CG")):
                chis["chi1"] = round(GEO.torsion_angle(
                    atoms["N"], atoms["CA"], atoms["CB"], atoms["CG"]), 2)
            ref = RING_CHI2_REF[three]
            if all(k in atoms for k in ref):
                chis["chi2"] = round(GEO.torsion_angle(
                    atoms[ref[0]], atoms[ref[1]], atoms[ref[2]], atoms[ref[3]]), 2)
            return chis
        if three == "PRO":
            if all(k in atoms for k in ("N", "CA", "CB", "CG", "CD")):
                chis["chi1"] = round(GEO.torsion_angle(
                    atoms["N"], atoms["CA"], atoms["CB"], atoms["CG"]), 2)
                chis["chi2"] = round(GEO.torsion_angle(
                    atoms["CA"], atoms["CB"], atoms["CG"], atoms["CD"]), 2)
            return chis
        spec = GEO._SIDECHAIN_SPECS.get(three, [])
        seen: set = set()
        for name, parent, frame, _bond, _ang, kind, index, offset in spec:
            if kind != "chi" or index in seen:
                continue
            a, b = frame[0], frame[1]
            if a in atoms and b in atoms and parent in atoms and name in atoms:
                t = GEO.torsion_angle(atoms[a], atoms[b], atoms[parent],
                                      atoms[name])
                chis[f"chi{index}"] = round(t - offset, 2)
                seen.add(index)
    except Exception:
        return chis
    return chis


def _chi_candidates(code: str) -> List[Dict[str, object]]:
    """取某残基的候选 χ 角组合（来自旋扭子库）。"""
    entry = AA.AA_BY_CODE.get(code)
    if entry is None:
        return []
    out: List[Dict[str, object]] = []
    seen = set()
    for rot in entry.rotamers:
        chi = {k: float(v) for k, v in (rot.get("chi") or {}).items()}
        key = tuple(sorted((k, round(v, 1)) for k, v in chi.items()))
        if key in seen:
            continue
        seen.add(key)
        out.append({"name": str(rot.get("name", "")), "chi": chi})
    if not out:
        out.append({"name": "orig", "chi": {}})
    return out


def _build_rotamers(code: str, resname: str,
                    backbone: Dict[str, Sequence[float]],
                    orig_chis: Dict[str, float]) -> List[_Rotamer]:
    """生成某位点的全部候选旋扭子（含「原始构象」候选）。

    「原始构象」始终作为第一个候选，保证 packing 结果不劣于输入结构。
    """
    out: List[_Rotamer] = []
    seen: set = set()

    def _add(name: str, chis: Dict[str, float]) -> None:
        key = tuple(sorted((k, round(float(v), 1)) for k, v in chis.items()))
        if key in seen:
            return
        seen.add(key)
        merged = dict(orig_chis)
        merged.update({k: float(v) for k, v in chis.items()})
        try:
            side = GEO.build_sidechain({k: list(v) for k, v in backbone.items()},
                                       resname, merged) if GEO else {}
        except Exception:
            side = {}
        atoms = [_PAtom(name=n, xyz=v, res_idx=0, resname=resname)
                 for n, v in (side or {}).items() if n != "CB"]
        out.append(_Rotamer(name=name, chis={k: float(v) for k, v in chis.items()},
                            atoms=atoms))

    _add("orig", dict(orig_chis))
    for cand in _chi_candidates(code):
        _add(str(cand["name"]), dict(cand["chi"]))
    return out


def build_rotamer_candidates(seq: str) -> List[Dict[str, object]]:
    """列出每个可变残基的旋扭子候选（用于界面展示）。"""
    out: List[Dict[str, object]] = []
    raw = (seq or "").upper()
    for i, code in enumerate(raw):
        entry = AA.AA_BY_CODE.get(code)
        if entry is None:
            continue
        three = getattr(entry, "three", "")
        if three not in VARIABLE_RESIDUES:
            continue
        cands = _chi_candidates(code)
        out.append({
            "index": i + 1,
            "code": code,
            "resname": three,
            "candidate_count": len(cands),
            "candidates": [{"name": c["name"],
                            "chi": {k: round(float(v), 1)
                                    for k, v in c["chi"].items()}}
                           for c in cands],
        })
    return out


# ---------------------------------------------------------------------------
# 位点准备
# ---------------------------------------------------------------------------
def _prepare_sites(structure: dict) -> Tuple[List[_Site], List[_PAtom]]:
    """从结构中提取可变位点与「固定原子」集合。

    固定原子 = 所有残基的主链原子（N/CA/C/O）+ CB + 不可变残基的整条侧链。
    可变残基的侧链（CB 之外）由旋扭子候选提供。
    """
    residues = structure.get("residues", []) or []
    fixed: List[_PAtom] = []
    sites: List[_Site] = []
    for res in residues:
        idx = int(res.get("index", 0))
        code = (res.get("code") or "").upper()
        entry = AA.AA_BY_CODE.get(code)
        three = getattr(entry, "three", "") if entry else \
            (res.get("resname") or "").upper()
        atoms = res.get("atoms") or {}
        variable = three in VARIABLE_RESIDUES
        for name, xyz in atoms.items():
            if name in ("N", "CA", "C", "O", "CB") or not variable:
                fixed.append(_PAtom(name, xyz, idx, three))
        if not variable:
            continue
        if "CB" not in atoms:
            continue
        backbone = {k: list(v) for k, v in atoms.items()
                    if k in ("N", "CA", "C", "O", "CB")}
        orig_chis = _residue_chi_angles(atoms, three)
        rotamers = _build_rotamers(code, three, backbone, orig_chis)
        sites.append(_Site(idx, three, code, idx, rotamers,
                           _exclusion_map(three), orig_chis))
    return sites, fixed


# ---------------------------------------------------------------------------
# 能量矩阵
# ---------------------------------------------------------------------------
def _pair_energy_matrix(rot_i: Sequence[_Rotamer], rot_j: Sequence[_Rotamer]
                        ) -> np.ndarray:
    """两个位点之间的成对能量矩阵 ``M[r_i][r_j]``（kcal/mol）。

    采用与 ``energy`` 模块一致的 Lorentz-Berthelot 混合规则：
    ``σ_ij = (σ_i+σ_j)/2``、``ε_ij = √(ε_i ε_j)``；LJ 12-6 在 8 Å 截断，
    单对软排斥上限 ``LJ_PAIR_MAX``；静电用 Debye-Hückel 屏蔽的 Coulomb。
    """
    ni = len(rot_i)
    nj = len(rot_j)
    if ni == 0 or nj == 0:
        return np.zeros((ni, nj), dtype=float)

    def _flat(rots: Sequence[_Rotamer]):
        coords, sig, eps, q, ridx = [], [], [], [], []
        for r, rot in enumerate(rots):
            for a in rot.atoms:
                coords.append(a.xyz)
                sig.append(a.sigma)
                eps.append(a.epsilon)
                q.append(a.charge)
                ridx.append(r)
        if not coords:
            return (np.zeros((0, 3)), np.zeros(0), np.zeros(0), np.zeros(0),
                    np.zeros(0, dtype=int))
        return (np.array(coords), np.array(sig), np.array(eps), np.array(q),
                np.array(ridx, dtype=int))

    ci, si, ei, qi, ri = _flat(rot_i)
    cj, sj, ej, qj, rj = _flat(rot_j)
    if ci.shape[0] == 0 or cj.shape[0] == 0:
        return np.zeros((ni, nj), dtype=float)

    diff = ci[:, None, :] - cj[None, :, :]
    d = np.sqrt((diff ** 2).sum(axis=2))
    d = np.maximum(d, 1e-6)
    sig = 0.5 * (si[:, None] + sj[None, :])
    ep = np.sqrt(ei[:, None] * ej[None, :])

    # LJ 12-6（8 Å 截断 + shift 平滑，单对上限 LJ_PAIR_MAX）
    ratio = sig / d
    sr6 = ratio ** 6
    src6 = (sig / VDW_CUTOFF) ** 6
    lj = 4.0 * ep * (sr6 * sr6 - sr6) - 4.0 * ep * (src6 * src6 - src6)
    lj = np.where(d < VDW_CUTOFF, lj, 0.0)
    np.clip(lj, None, LJ_PAIR_MAX, out=lj)
    # Coulomb + Debye-Hückel 屏蔽
    elec = (ELEC_332 * qi[:, None] * qj[None, :] / (DIELECTRIC * d) *
            np.exp(-KAPPA * d))
    e = lj + np.where(d < COULOMB_CUTOFF, elec, 0.0)

    out = np.zeros((ni, nj), dtype=float)
    np.add.at(out, (ri[:, None], rj[None, :]), e)
    return out


def _env_energy_matrix(site: _Site, fixed: Sequence[_PAtom]) -> np.ndarray:
    """位点自身候选与「固定原子环境」的作用能矩阵 ``E[r]``（kcal/mol）。

    同残基内 1-2 / 1-3 原子对被排除（避免共价键产生虚假排斥）。
    """
    n = len(site.rotamers)
    out = np.zeros(n, dtype=float)
    if n == 0 or not fixed:
        return out
    fx = np.array([a.xyz for a in fixed])
    fsig = np.array([a.sigma for a in fixed])
    feps = np.array([a.epsilon for a in fixed])
    fq = np.array([a.charge for a in fixed])
    fres = np.array([a.res_idx for a in fixed])
    fnames = np.array([a.name for a in fixed])
    same_res = fres == site.res_idx

    for r, rot in enumerate(site.rotamers):
        if not rot.atoms:
            continue
        cx = np.array([a.xyz for a in rot.atoms])
        csig = np.array([a.sigma for a in rot.atoms])
        ceps = np.array([a.epsilon for a in rot.atoms])
        cq = np.array([a.charge for a in rot.atoms])

        diff = cx[:, None, :] - fx[None, :, :]
        d = np.sqrt((diff ** 2).sum(axis=2))
        d = np.maximum(d, 1e-6)
        sig = 0.5 * (csig[:, None] + fsig[None, :])
        ep = np.sqrt(ceps[:, None] * feps[None, :])

        ratio = sig / d
        sr6 = ratio ** 6
        src6 = (sig / VDW_CUTOFF) ** 6
        lj = 4.0 * ep * (sr6 * sr6 - sr6) - 4.0 * ep * (src6 * src6 - src6)
        lj = np.where(d < VDW_CUTOFF, lj, 0.0)
        np.clip(lj, None, LJ_PAIR_MAX, out=lj)
        elec = (ELEC_332 * cq[:, None] * fq[None, :] / (DIELECTRIC * d) *
                np.exp(-KAPPA * d))
        e = lj + np.where(d < COULOMB_CUTOFF, elec, 0.0)

        # 同残基 1-2 / 1-3 原子对排除（避免共价键产生虚假排斥）
        for i, atom in enumerate(rot.atoms):
            banned = site.excl.get(atom.name)
            if not banned:
                continue
            hit = same_res & np.isin(fnames, list(banned))
            if hit.any():
                e[i, hit] = 0.0
        out[r] = float(e.sum())
    return out


def _compute_matrices(sites: Sequence[_Site], fixed: Sequence[_PAtom],
                      ca_xyz: Dict[int, np.ndarray]
                      ) -> Tuple[List[np.ndarray], Dict[Tuple[int, int], np.ndarray],
                                 List[List[int]]]:
    """计算位点自能矩阵、位点间成对能量矩阵与邻接表。

    返回 ``(self_energy, pair, neighbors)``：

    - ``self_energy[i]``：长度等于第 i 个位点候选数的一维数组（各位点候选数不同，
      故用列表按位点存储，不能用二维矩形阵）；
    - ``pair[(i, j)]``：形状 ``(n_i, n_j)`` 的成对能量矩阵；
    - ``neighbors[i]``：第 i 个位点的邻接位点列表。
    """
    n = len(sites)
    self_energy: List[np.ndarray] = []
    for site in sites:
        self_energy.append(_env_energy_matrix(site, fixed))

    neighbors: List[List[int]] = [[] for _ in range(n)]
    pair: Dict[Tuple[int, int], np.ndarray] = {}
    for i in range(n):
        ci = ca_xyz.get(sites[i].res_idx)
        for j in range(i + 1, n):
            cj = ca_xyz.get(sites[j].res_idx)
            if ci is not None and cj is not None:
                if float(np.linalg.norm(ci - cj)) > NEIGHBOR_CUTOFF:
                    continue
            mat = _pair_energy_matrix(sites[i].rotamers, sites[j].rotamers)
            pair[(i, j)] = mat
            neighbors[i].append(j)
            neighbors[j].append(i)
    return self_energy, pair, neighbors


def _site_pair(pair: Dict[Tuple[int, int], np.ndarray],
               i: int, j: int, r: int, s: int) -> float:
    """取位点 i（旋扭子 r）与位点 j（旋扭子 s）的成对能量。"""
    if i == j:
        return 0.0
    key = (i, j) if i < j else (j, i)
    mat = pair.get(key)
    if mat is None:
        return 0.0
    return float(mat[r, s] if i < j else mat[s, r])


# ---------------------------------------------------------------------------
# DEE（Goldstein 三元判据，旋扭子级）
# ---------------------------------------------------------------------------
def dee_eliminate(sites: Sequence[_Site],
                  self_energy: Sequence[np.ndarray],
                  pair: Dict[Tuple[int, int], np.ndarray],
                  neighbors: Sequence[Sequence[int]]
                  ) -> Tuple[List[List[int]], List[Dict[str, object]]]:
    """Dead-End Elimination：Goldstein 三元判据（旋扭子级）。

    对位点 i 的旋扭子 r，若存在同位点旋扭子 r'，使得对**所有**由 i 的邻居
    构成的三元组（j,k）以及**所有** r_j、r_k 组合，都有

    ``E(i,r; j,k) < E(i,r'; j,k)``

    则 r 不可能出现在最优解中，可安全淘汰。其中三元组能量

    ``E(i,r; j,k) = env(i,r) + P_ij(r,r_j) + P_ik(r,r_k) + P_jk(r_j,r_k)``

    中与 r 无关的 ``P_jk(r_j,r_k)`` 在比较时抵消；对 r_j、r_k 分别取最小值后
    判据等价于

    ``min_{r_j}[P_ij(r,r_j) − P_ij(r',r_j)] + min_{r_k}[P_ik(r,r_k) − P_ik(r',r_k)]
    + env(i,r) − env(i,r') > 0``

    该式对 r_j、r_k 相互独立，可用矩阵列间最小值一次性判定。

    返回 ``(存活候选列表, 淘汰日志)``。
    """
    n = len(sites)
    alive = [list(range(len(s.rotamers))) for s in sites]
    log: List[Dict[str, object]] = []
    if n < 2:
        return alive, log

    for _round in range(DEE_MAX_ROUNDS):
        removed = 0
        for i in range(n):
            nb = list(neighbors[i])
            if not nb or len(alive[i]) <= 1:
                continue
            # 每个邻居的有向矩阵（行 = 位点 i 的旋扭子，列 = 邻居的旋扭子）
            mats: Dict[int, np.ndarray] = {}
            for j in nb:
                key = (i, j) if i < j else (j, i)
                m = pair.get(key)
                if m is None:
                    continue
                mats[j] = m if i < j else m.T
            jlist = list(mats.keys())
            if not jlist:
                continue

            for r in list(alive[i]):
                if len(alive[i]) <= 1:
                    break
                if r == 0:
                    # 始终保留「原始构象」候选，作为退火起点与保底方案
                    continue
                dominated = False
                reason = ""
                for r2 in alive[i]:
                    if r2 == r:
                        continue
                    # 每个邻居上「r 相对 r2 的最小能量差」（负值代表 r2 更差）
                    dmin: Dict[int, float] = {}
                    for j in jlist:
                        cols = alive[j]
                        if not cols:
                            dmin[j] = 0.0
                            continue
                        m = mats[j]
                        dmin[j] = float(np.min(m[r, cols] - m[r2, cols]))
                    env_diff = float(self_energy[i][r] - self_energy[i][r2])

                    # (1) Goldstein 三元判据：对**所有**成三元组的邻居对 (j,k)，
                    #     r2 都必须严格更优（其余项抵消后的判据，见文档字符串）
                    triples_ok = True
                    triple_txt = ""
                    has_triple = False
                    for a in range(len(jlist)):
                        for b in range(a + 1, len(jlist)):
                            j, k = jlist[a], jlist[b]
                            tkey = (j, k) if j < k else (k, j)
                            if tkey not in pair:
                                continue      # j-k 不成三元组
                            has_triple = True
                            if env_diff + dmin[j] + dmin[k] <= 1e-9:
                                triples_ok = False
                                break
                            triple_txt = (f"{sites[j].res_name}{sites[j].res_index}"
                                          f"/{sites[k].res_name}{sites[k].res_index}")
                        if not triples_ok:
                            break
                    if has_triple and triples_ok:
                        dominated = True
                        reason = (f"Goldstein 三元判据：在所有三元组"
                                  f"（如 {triple_txt}）上严格更优")

                    # (2) 总能量判据：所有邻居上 r2 的能量差之和为正，
                    #     则无论邻居如何取旋扭子，r2 都比 r 更优
                    if (not dominated and
                            env_diff + sum(dmin[j] for j in jlist) > 1e-9):
                        dominated = True
                        reason = "总能量判据：所有邻居上另一旋扭子均更优"

                if dominated:
                    log.append({
                        "round": _round,
                        "site": sites[i].res_index,
                        "resname": sites[i].res_name,
                        "removed": r,
                        "reason": reason,
                    })
                    alive[i].remove(r)
                    removed += 1
        if removed == 0:
            break
    return alive, log


# ---------------------------------------------------------------------------
# 模拟退火
# ---------------------------------------------------------------------------
def anneal(sites: Sequence[_Site],
           self_energy: Sequence[np.ndarray],
           pair: Dict[Tuple[int, int], np.ndarray],
           neighbors: Sequence[Sequence[int]],
           alive: Optional[List[List[int]]] = None,
           steps: int = MAX_STEPS,
           t_start: float = T_START,
           t_end: float = T_END,
           cool: float = COOL_RATE,
           seed: Optional[int] = 42) -> Dict[str, object]:
    """模拟退火搜索旋扭子组合（使用能量矩阵做增量评估）。

    初始解取每个位点的「原始构象」候选（候选 0），因此退火不会比输入更差。
    """
    rng = random.Random(seed)
    n = len(sites)
    if n == 0:
        return {"assignment": [], "energy": 0.0, "steps": 0,
                "trajectory": [], "accepted": 0}
    if alive is None:
        alive = [list(range(len(s.rotamers))) for s in sites]

    assign: List[int] = []
    for i in range(n):
        cand = alive[i] or [0]
        assign.append(0 if 0 in cand else cand[0])

    def _total(a: Sequence[int]) -> float:
        e = float(sum(self_energy[i][a[i]] for i in range(n)))
        for i in range(n):
            for j in neighbors[i]:
                if j > i:
                    e += _site_pair(pair, i, j, a[i], a[j])
        return e

    cur_e = _total(assign)
    best_assign = list(assign)
    best_e = cur_e

    traj: List[Tuple[float, float]] = []
    accepted = 0
    temp = float(t_start)
    decay = (float(t_end) / float(t_start)) ** (1.0 / max(1, steps))
    for _step in range(steps):
        temp = max(float(t_end), temp * decay)
        i = rng.randrange(n)
        choices = [c for c in alive[i] if c != assign[i]]
        if not choices:
            continue
        new_pick = rng.choice(choices)
        old_pick = assign[i]
        delta = float(self_energy[i][new_pick] - self_energy[i][old_pick])
        for j in neighbors[i]:
            delta += (_site_pair(pair, i, j, new_pick, assign[j]) -
                      _site_pair(pair, i, j, old_pick, assign[j]))
        if delta <= 0 or rng.random() < math.exp(-delta / max(temp, 1e-9)):
            assign[i] = new_pick
            cur_e += delta
            accepted += 1
            if cur_e < best_e - 1e-9:
                best_e = cur_e
                best_assign = list(assign)
        traj.append((temp, cur_e))
    return {"assignment": best_assign, "energy": best_e, "steps": steps,
            "trajectory": traj, "accepted": accepted, "final_energy": cur_e}


# ---------------------------------------------------------------------------
# 结果写回结构
# ---------------------------------------------------------------------------
def _apply_assignment(structure: dict, sites: Sequence[_Site],
                       assignment: Sequence[int]) -> dict:
    """按分配把旋扭子原子写回结构（深拷贝，主链不动）。"""
    out = copy.deepcopy(structure)
    residues = out.get("residues", [])
    by_index = {int(r.get("index", 0)): r for r in residues}
    for site, pick in zip(sites, assignment):
        res = by_index.get(site.res_index)
        if res is None:
            continue
        if not (0 <= pick < len(site.rotamers)):
            continue
        atoms = res.get("atoms") or {}
        for name in list(atoms.keys()):
            if name not in ("N", "CA", "C", "O", "CB"):
                atoms.pop(name, None)
        for a in site.rotamers[pick].atoms:
            atoms[a.name] = list(a.xyz)
        res["atoms"] = atoms
    return out


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------
def pack(seq: str, structure: Optional[dict] = None,
         steps: int = MAX_STEPS,
         t_start: float = T_START,
         t_end: float = T_END,
         cool: float = COOL_RATE,
         use_dee: bool = True,
         seed: Optional[int] = 42) -> Dict[str, object]:
    """侧链 packing 主入口。

    参数
    ----
    seq : 目标序列
    structure : 待打包结构；为 None 时用 ``geometry.build_structure`` 现场建模
    steps : 模拟退火步数
    use_dee : 是否执行 DEE 预筛选

    返回字典含 ``structure``（打包后结构）、``energy``（全量复核能量）、
    ``initial_energy``、``assignment``、``sites``、``dee_log``、``trajectory``。
    """
    raw = (seq or "").upper()
    empty = {"ok": False, "message": "", "structure": None, "energy": None,
             "initial_energy": None, "assignment": [], "chosen": [], "sites": [],
             "dee_log": [], "trajectory": [], "steps": 0, "accepted": 0}
    if not raw:
        empty["message"] = "序列为空"
        return empty
    if structure is None:
        if GEO is None:
            empty["message"] = "几何模块不可用"
            return empty
        structure = GEO.build_structure(raw)

    sites, fixed = _prepare_sites(structure)
    if not sites:
        empty["message"] = "该序列没有可变侧链位点"
        empty["structure"] = structure
        try:
            empty["energy"] = EN.total_energy(structure).get("total")
        except Exception:
            empty["energy"] = None
        return empty

    ca_xyz = {}
    for res in structure.get("residues", []) or []:
        atoms = res.get("atoms") or {}
        if "CA" in atoms:
            ca_xyz[int(res.get("index", 0))] = np.asarray(atoms["CA"], float)

    self_energy, pair, neighbors = _compute_matrices(sites, fixed, ca_xyz)
    alive: List[List[int]] = [list(range(len(s.rotamers))) for s in sites]
    dee_log: List[Dict[str, object]] = []
    if use_dee:
        alive, dee_log = dee_eliminate(sites, self_energy, pair, neighbors)

    result = anneal(sites, self_energy, pair, neighbors, alive, steps=steps,
                    t_start=t_start, t_end=t_end, cool=cool, seed=seed)
    packed = _apply_assignment(structure, sites, result["assignment"])

    # 全量复核：打包后的构象与输入构象各求值一次（两者是不同结构，必须各算一次），
    # 求值结果随结果一起返回，调用方（UI / 流水线）直接复用，不要再算第三遍
    packed_energy: Optional[Dict[str, object]] = None
    struct_energy: Optional[Dict[str, object]] = None
    try:
        packed_energy = EN.total_energy(packed)
        struct_energy = EN.total_energy(structure)
        final_energy = float(packed_energy.get("total", 0.0))
        initial_energy = float(struct_energy.get("total", 0.0))
    except Exception:
        final_energy = float(result.get("energy", 0.0))
        initial_energy = None

    # 全量复核：若打包后能量反而变差，回退到输入构象
    reverted = False
    if initial_energy is not None and final_energy > initial_energy + 1e-6:
        packed = copy.deepcopy(structure)
        final_energy = initial_energy
        packed_energy = struct_energy      # 回退后返回的就是输入构象
        reverted = True

    chosen: List[Dict[str, object]] = []
    for site, pick in zip(sites, result["assignment"]):
        rot = site.rotamers[pick] if 0 <= pick < len(site.rotamers) else None
        chosen.append({
            "index": site.res_index,
            "code": site.code,
            "resname": site.res_name,
            "rotamer": rot.name if rot else "",
            "chi": {k: round(float(v), 1)
                    for k, v in (rot.chis.items() if rot else {})},
        })

    return {
        "ok": True,
        "message": (f"完成 {len(sites)} 个位点的侧链 packing"
                    + ("（能量未改善，已回退到输入构象）" if reverted else "")),
        "structure": packed,
        "energy": final_energy,
        "initial_energy": initial_energy,
        # 完整能量分解（调用方复用，避免对同一结构再求值一次）
        "energy_detail": packed_energy,
        "initial_energy_detail": struct_energy,
        "matrix_energy": result.get("energy"),
        "assignment": list(result["assignment"]),
        "chosen": chosen,
        "sites": [{"index": s.res_index, "code": s.code, "resname": s.res_name,
                   "candidates": len(s.rotamers)} for s in sites],
        "dee_log": dee_log,
        "trajectory": result.get("trajectory", []),
        "steps": result.get("steps", 0),
        "accepted": result.get("accepted", 0),
        "reverted": reverted,
    }


def packing_report(result: Dict[str, object]) -> Dict[str, object]:
    """返回界面展示用的 packing 摘要。"""
    if not result:
        return {"ok": False}
    e0 = result.get("initial_energy")
    e1 = result.get("energy")
    return {
        "ok": bool(result.get("ok")),
        "message": result.get("message", ""),
        "site_count": len(result.get("sites", [])),
        "initial_energy": e0,
        "final_energy": e1,
        "delta": (round(float(e1) - float(e0), 4)
                  if isinstance(e0, (int, float)) and isinstance(e1, (int, float))
                  else None),
        "dee_eliminated": len(result.get("dee_log", [])),
        "accepted": result.get("accepted", 0),
        "steps": result.get("steps", 0),
        "reverted": bool(result.get("reverted", False)),
    }


def packing_markdown(result: Dict[str, object]) -> str:
    """packing 结果的 Markdown 片段。"""
    rep = packing_report(result)
    lines = ["| 指标 | 数值 |", "| --- | --- |"]
    lines.append(f"| 可变位点 | {rep.get('site_count', 0)} |")
    if rep.get("initial_energy") is not None:
        lines.append(f"| 打包前能量 | {float(rep['initial_energy']):.3f} kcal/mol |")
    if rep.get("final_energy") is not None:
        lines.append(f"| 打包后能量 | {float(rep['final_energy']):.3f} kcal/mol |")
    if rep.get("delta") is not None:
        lines.append(f"| 能量变化 | {float(rep['delta']):+.3f} kcal/mol |")
    lines.append(f"| DEE 淘汰数 | {rep.get('dee_eliminated', 0)} |")
    lines.append(f"| 退火步数 | {rep.get('steps', 0)} |")
    lines.append(f"| 接受步数 | {rep.get('accepted', 0)} |")
    lines.append("")
    lines.append(str(result.get("message", "")))
    return "\n".join(lines)
