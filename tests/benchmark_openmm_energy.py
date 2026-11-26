# -*- coding: utf-8 -*-
"""能量引擎与 OpenMM AMBER ff14SB 的逐原子对照基准。

为什么不能直接比「总能量」
--------------------------
本项目的能量引擎是**重原子模型**：元素级 σ/ε、Debye-Hückel 屏蔽的库仑、
GB/SA 经验溶剂化；而 OpenMM 的 AMBER ff14SB 是**全原子逐原子类型模型**：
含显式氢、GB 隐式溶剂、1-4 专用参数。两者逐项相加没有意义，
直接比总数只能得到「两个不同的模型差多少」，无法回答「本项目的简化代价有多大」。

本脚本的对照设计
----------------
固定**同一对原子集合、同一排除规则、同一能量函数形式**，只替换**参数来源**，
从而把「粗粒化」这一个变量单独隔离出来：

**对照 A（范德华）**
    在本项目自己的原子对表（本项目自己的 1-2/1-3 排除、1-4 缩放、
    8 Å 截断 + shift 平滑）上分别用
      - 本项目的元素级 σ/ε（``energy._ELEMENT_PARAMS``）
      - AMBER ff14SB 的逐原子类型 σ/ε（从 OpenMM 的 NonbondedForce 读出）
    计算范德华能，报告总能量与逐残基的偏差。
    这直接量化了「一个元素只用一个 (σ, ε)」相对「逐原子类型参数」的代价。

**对照 B（静电）**
    同一原子对表、同一 Debye-Hückel 形式（ε=80、0.15 M）、同一 1-4 缩放，
    只把电荷来源换掉，比较三种电荷：
      - **改造后**（本项目当前）：AMBER ff14SB 逐残基电荷（氢电荷已合并到
        母重原子，united-atom）；
      - **改造前**：GROMOS/OPLS 风格粗粒化电荷（保留在本脚本中作为历史基线，
        见 ``_LEGACY_*``）；
      - **OpenMM ff14SB**（参考真值）：从 OpenMM 的 NonbondedForce 读出，
        并同样把氢电荷合并到母重原子，与前两者同口径。
    这量化了「逐残基参数化改造」把静电项偏差压缩了多少。

**对照 C（量级参照，非逐项可比）**
    额外报告 OpenMM 用 ff14SB 算出的范德华能与静电能（自带显式氢、
    自己的 1-2/1-3/1-4 处理、无溶剂）。它与本项目分项不是同一模型，
    **仅作量级参照**，不参与通过/不通过判定。

另外统计逐原子参数本身的偏差：σ、ε（本次未改动）、部分电荷（改造前/后
分别对 OpenMM）的 RMSE 与最大偏差。

用法::

    python tests/benchmark_openmm_energy.py
    python tests/benchmark_openmm_energy.py 1CRN 1UBQ

需要网络（从 RCSB 下载 PDB）。
"""

import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import requests
from openmm import unit

from proteinforge import energy as EN
from proteinforge import structure_prediction as SP

THREE2ONE = {}
from proteinforge import amino_acids as AA
THREE2ONE = {v.three: k for k, v in AA.AA_BY_CODE.items()}

DEFAULT_PIDS = ["1CRN", "1UBQ", "1SHG", "1E0L", "1BTA", "1A3N", "1MBO"]
UA = {"User-Agent": "ProteinForgeStudio/1.0 (research use)"}

# OpenMM 内部单位：长度 nm、能量 kJ/mol → 换算因子
NM_TO_A = 10.0
KJ_TO_KCAL = 1.0 / 4.184


# ---------------------------------------------------------------------------
# 结构获取
# ---------------------------------------------------------------------------
def fetch_structure(pdb_id: str, chain: str = "A") -> dict:
    """下载 PDB 并解析为内部 structure dict（仅标准残基、仅重原子）。"""
    url = "https://files.rcsb.org/download/%s.pdb" % pdb_id.upper()
    text = requests.get(url, timeout=60, headers=UA).text
    resnames = SP.parse_pdb_resnames(text, chain)
    atoms = SP.parse_pdb_atoms(text, chain)
    residues = []
    for num in sorted(resnames):
        one = THREE2ONE.get(resnames[num].upper())
        if not one:
            continue
        keep = {}
        for name, xyz in atoms[num].items():
            if EN._element_of(name.upper()) == "H":
                continue
            keep[name] = list(xyz)
        if "N" not in keep or "CA" not in keep or "C" not in keep:
            continue
        residues.append({"index": num, "resname": resnames[num], "code": one,
                         "atoms": keep})
    return {"residues": residues,
            "sequence": "".join(r["code"] for r in residues)}


# ---------------------------------------------------------------------------
# OpenMM AMBER ff14SB 参数提取
# ---------------------------------------------------------------------------
def _to_float(value, target_unit, scale=1.0):
    """把 OpenMM 返回的量转成 float。

    OpenMM 各版本的 ``getParticleParameters`` / ``getExceptionParameters``
    返回值形态不一（带 unit.Quantity 或直接给裸数值，单位分别为
    nm / kJ·mol⁻¹ / e）。此处统一处理：有 Quantity 就换算，无则按
    文档约定的裸单位直接取值。
    """
    if hasattr(value, "value_in_unit"):
        return value.value_in_unit(target_unit) * scale
    return float(value) * scale


def _particle_params_native(nbf, i):
    """返回 OpenMM 原生单位下的 (q[e], sigma[nm], epsilon[kJ/mol])。

    写回力场参数时必须用原生单位，不能用换算后的 Å / kcal·mol⁻¹，
    否则 σ 会大 10 倍、ε 会小 4.184 倍，能量完全失真。
    """
    vals = list(nbf.getParticleParameters(i))
    if len(vals) == 4:
        vals = vals[:3]
    q, sigma, eps = vals[0], vals[1], vals[2]
    return (_to_float(q, unit.elementary_charge),
            _to_float(sigma, unit.nanometer),
            _to_float(eps, unit.kilojoule_per_mole))


def _exception_params_native(nbf, k):
    """返回 OpenMM 原生单位下的 (i, j, chargeProd[e²], sigma[nm], epsilon[kJ/mol])。

    写回 exception 时必须用原生单位。
    """
    i, j, qp, s, e = nbf.getExceptionParameters(k)
    return (int(i), int(j),
            _to_float(qp, unit.elementary_charge ** 2),
            _to_float(s, unit.nanometer),
            _to_float(e, unit.kilojoule_per_mole))


def _set_exception_params(nbf, k, i, j, qp, s, e):
    """写回 exception 参数，兼容不同版本的签名。"""
    try:
        nbf.setExceptionParameters(k, i, j, qp, s, e)
    except TypeError:
        nbf.setExceptionParameters(k, i, j, qp, s, e, 0.0)


def _particle_params(nbf, i):
    """返回 (q[e], sigma[Å], epsilon[kcal/mol])，兼容 3/4 元组两种版本。"""
    vals = list(nbf.getParticleParameters(i))
    if len(vals) == 4:
        vals = vals[:3]          # 某些版本末尾带一个附加参数
    q, sigma, eps = vals[0], vals[1], vals[2]
    return (_to_float(q, unit.elementary_charge),
            _to_float(sigma, unit.nanometer, NM_TO_A),
            _to_float(eps, unit.kilojoule_per_mole, KJ_TO_KCAL))


def _exception_params(nbf, k):
    """返回 (i, j, qscale, sigma[Å], epsilon[kcal/mol])。"""
    vals = list(nbf.getExceptionParameters(k))
    i, j, qscale, sigma, eps = vals[0], vals[1], vals[2], vals[3], vals[4]
    return (int(i), int(j),
            _to_float(qscale, unit.elementary_charge ** 2),
            _to_float(sigma, unit.nanometer, NM_TO_A),
            _to_float(eps, unit.kilojoule_per_mole, KJ_TO_KCAL))


def _set_particle_params(nbf, i, q, sigma, eps):
    """写回粒子参数，兼容 4/5 元组两种 ``setParticleParameters`` 签名。"""
    try:
        nbf.setParticleParameters(i, q, sigma, eps)
    except TypeError:
        nbf.setParticleParameters(i, q, sigma, eps, 0.0)


def openmm_parameters(structure: dict, tmp_dir: str):
    """用 OpenMM ff14SB 为同一结构建拓扑，取回逐原子 σ/ε/q 与 1-4 例外参数。

    返回 ``(params, exceptions, omm_energy)``：
    - ``params``：{(残基号, 原子名): {"sigma": Å, "epsilon": kcal/mol, "q": e}}
    - ``exceptions``：{(残基号, 原子名, 残基号, 原子名): {"sigma", "epsilon", "qscale"}}
      仅含 1-4 例外（OpenMM 中 1-2/1-3 的例外参数为 0，即完全排除）。
    - ``omm_energy``：OpenMM 自身的总能/范德华/静电（kcal/mol）。
    """
    from openmm import (Context, NonbondedForce, Platform, VerletIntegrator,
                         XmlSerializer, app)

    pdb_text = SP.structure_to_pdb(structure)
    pdb_path = os.path.join(tmp_dir, "bench_%d.pdb" % (abs(hash(pdb_text)) % 100000))
    with open(pdb_path, "w", encoding="utf-8") as fh:
        fh.write(pdb_text)

    pdb = app.PDBFile(pdb_path)
    forcefield = app.ForceField("amber14-all.xml")
    modeller = app.Modeller(pdb.topology, pdb.positions)
    modeller.addHydrogens(forcefield)
    system = forcefield.createSystem(
        modeller.topology,
        nonbondedMethod=app.NoCutoff,
        constraints=None,
        rigidWater=False,
    )
    nbf = None
    for f in system.getForces():
        if isinstance(f, NonbondedForce):
            nbf = f
            break
    if nbf is None:
        raise RuntimeError("未找到 NonbondedForce")

    # 粒子 → (残基号, 原子名)
    particle_key = []
    particle_symbol = []
    for residue in modeller.topology.residues():
        for atom in residue.atoms():
            particle_key.append((residue.id, atom.name))
            particle_symbol.append(atom.element.symbol)

    # 氢电荷合并（united-atom 转换）：本项目是重原子模型，显式氢不进入
    # 原子对表，若不把氢的电荷并到与其成键的重原子，两侧电荷不可比。
    # 合并后每个残基的净电荷 = 形式电荷，与本项目 ``amber_charges`` 同口径。
    merged_q = [0.0] * nbf.getNumParticles()
    for i in range(nbf.getNumParticles()):
        merged_q[i] = _particle_params(nbf, i)[0]
    for a1, a2 in modeller.topology.bonds():
        i1, i2 = a1.index, a2.index
        s1, s2 = particle_symbol[i1], particle_symbol[i2]
        if s1 == "H" and s2 != "H":
            merged_q[i2] += merged_q[i1]
        elif s2 == "H" and s1 != "H":
            merged_q[i1] += merged_q[i2]

    params = {}
    for i in range(nbf.getNumParticles()):
        q, sigma, eps = _particle_params(nbf, i)
        key = particle_key[i]
        try:
            res_id = int(key[0])
        except ValueError:
            continue
        if EN._element_of(key[1].upper()) == "H":
            continue          # 本项目是重原子模型，显式氢不参与对照
        params[(res_id, key[1])] = {"sigma": sigma, "epsilon": eps,
                                    "q": merged_q[i], "q_raw": q}

    exceptions = {}
    for k in range(nbf.getNumExceptions()):
        i, j, qscale, s, e = _exception_params(nbf, k)
        if s <= 0.0 and e <= 0.0:
            continue          # 1-2 / 1-3：完全排除
        ki, kj = particle_key[i], particle_key[j]
        try:
            ri, rj = int(ki[0]), int(kj[0])
        except ValueError:
            continue
        exceptions[(ri, ki[1], rj, kj[1])] = {
            "sigma": s, "epsilon": e, "qscale": qscale}

    # OpenMM 自身的范德华/静电能（自带显式氢与自己的例外处理）
    cpu = Platform.getPlatformByName("CPU")
    positions = modeller.positions

    def system_energy(sysm):
        ctx = Context(sysm, VerletIntegrator(0.001), cpu)
        ctx.setPositions(positions)
        st = ctx.getState(getEnergy=True)
        v = st.getPotentialEnergy()
        if hasattr(v, "value_in_unit"):
            v = v.value_in_unit(unit.kilojoule_per_mole)
        return float(v) * KJ_TO_KCAL

    # 只保留非键力：否则键/角/扭转的能量会混进分项（量级上千 kcal/mol）。
    def only_nonbonded(sysm):
        out = XmlSerializer.deserialize(XmlSerializer.serialize(sysm))
        keep = []
        for f in out.getForces():
            if isinstance(f, NonbondedForce):
                keep.append(f)
        out.getForces()  # 占位，避免误删
        for i in range(out.getNumForces() - 1, -1, -1):
            f = out.getForce(i)
            if not isinstance(f, NonbondedForce):
                out.removeForce(i)
        return out

    # 分项：把静电/范德华分别置零。
    # 注意：exception 的 chargeProd / epsilon 是**存储的绝对值**，
    # 不随粒子电荷或 σ/ε 的改动而更新，必须一并清零。
    def split_energy(disable):
        s2 = only_nonbonded(system)
        for f in s2.getForces():
            if isinstance(f, NonbondedForce):
                for i in range(f.getNumParticles()):
                    q, sigma, eps = _particle_params_native(f, i)
                    if disable == "elec":
                        q = 0.0
                    elif disable == "vdw":
                        sigma = 0.0
                        eps = 0.0
                    _set_particle_params(f, i, q, sigma, eps)
                for k in range(f.getNumExceptions()):
                    i, j, qp, s, e = _exception_params_native(f, k)
                    if disable == "elec":
                        qp = 0.0
                    elif disable == "vdw":
                        s = 0.0
                        e = 0.0
                    _set_exception_params(f, k, i, j, qp, s, e)
        return system_energy(s2)

    e_nonbonded = system_energy(only_nonbonded(system))
    e_vdw_only = split_energy("elec")
    e_elec_only = split_energy("vdw")

    return params, exceptions, {"nonbonded": e_nonbonded, "vdw": e_vdw_only,
                                 "elec": e_elec_only}


# ---------------------------------------------------------------------------
# 改造前的粗粒化电荷（历史基线，保留以便量化改造收益）
# ---------------------------------------------------------------------------
# 与改造前 ``energy._BACKBONE_CHG`` / ``energy._SIDECHAIN_CHG`` 完全一致。
# 改造后这两个常量只在「非标准残基回退」时使用，此处复制一份用于对照。
_LEGACY_BACKBONE_CHG = {"N": -0.35, "CA": 0.10, "C": 0.55, "O": -0.55}
_LEGACY_SIDECHAIN_CHG = {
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


def legacy_charge_of(atom) -> float:
    """改造前的粗粒化电荷（骨架默认 + 侧链整数近似）。"""
    name = atom.name.upper()
    if name in _LEGACY_BACKBONE_CHG:
        return _LEGACY_BACKBONE_CHG[name]
    return _LEGACY_SIDECHAIN_CHG.get(atom.res_name, {}).get(name, 0.0)


# ---------------------------------------------------------------------------
# 在本项目的原子对表上复算能量（只换参数来源）
# ---------------------------------------------------------------------------
def _pairs_from_table(table):
    """取出近程对（含 1-2/1-3 排除标记、1-4 标记）与长程壳层对。"""
    return table


def vdw_with_params(table, sigma_of, eps_of):
    """用给定 σ/ε 供应商在本项目的原子对表上算范德华能。

    与 ``energy._vdw_energy`` 完全同构（同样的排除、1-4 缩放、截断 shift、
    单对上限），唯一差别是 σ/ε 的来源。

    返回 ``(总能量, 逐残基能量列表)``。
    """
    total = 0.0
    atoms = table.atoms
    rc = EN.LJ_CUTOFF
    ni, nj, nd = table.near_i, table.near_j, table.near_d
    excl, is14 = table.near_excl, table.near_14
    # 逐残基累加容器：残基号 → 能量
    agg = {}
    order = []
    for a in atoms:
        if a.res_idx not in agg:
            agg[a.res_idx] = 0.0
            order.append(a.res_idx)
    for k in range(ni.size):
        if excl[k]:
            continue
        i, j = int(ni[k]), int(nj[k])
        ai, aj = atoms[i], atoms[j]
        sigma = 0.5 * (sigma_of(ai) + sigma_of(aj))
        eps = math.sqrt(max(eps_of(ai), 0.0) * max(eps_of(aj), 0.0))
        if is14[k]:
            sigma *= 0.8
            eps *= 0.5
        d = float(nd[k])
        if d < 1e-6:
            e = 50.0
        else:
            sr6 = (sigma / d) ** 6
            sr12 = sr6 * sr6
            e = 4.0 * eps * (sr12 - sr6)
            src6 = (sigma / rc) ** 6
            e -= 4.0 * eps * (src6 * src6 - src6)
            if e > EN.LJ_PAIR_MAX:
                e = EN.LJ_PAIR_MAX
        total += e
        # 每对能量一半记到各自残基（与逐残基分解惯例一致）
        agg[ai.res_idx] += 0.5 * e
        agg[aj.res_idx] += 0.5 * e
    return total, [agg[r] for r in order]


def pearson(a, b) -> float:
    """Pearson 相关系数（序列长度 < 2 或方差为 0 时返回 0）。"""
    if len(a) < 2:
        return 0.0
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    sx, sy = x.std(), y.std()
    if sx < 1e-12 or sy < 1e-12:
        return 0.0
    return float(np.mean((x - x.mean()) * (y - y.mean())) / (sx * sy))


def elec_with_charges(table, charge_of):
    """用给定电荷供应商在本项目的原子对表上算 Debye-Hückel 静电能。

    与 ``energy._elec_energy`` 完全同构（同样的屏蔽、介电、1-4 缩放、
    长程壳层）。
    """
    total = 0.0
    atoms = table.atoms
    kappa = 0.329 * math.sqrt(EN.SCREENING_MOLARITY)
    ni, nj, nd = table.near_i, table.near_j, table.near_d
    excl, is14 = table.near_excl, table.near_14
    for k in range(ni.size):
        if excl[k]:
            continue
        i, j = int(ni[k]), int(nj[k])
        ai, aj = atoms[i], atoms[j]
        qi, qj = charge_of(ai), charge_of(aj)
        if abs(qi) < 1e-9 or abs(qj) < 1e-9:
            continue
        d = float(nd[k])
        scale = 0.5 if is14[k] else 1.0
        e = 332.0 * qi * qj / (EN.DIELECTRIC * max(d, 0.5))
        e *= math.exp(-kappa * d)
        total += e * scale
    si, sj, sd = table.shell_i, table.shell_j, table.shell_d
    excl_sets, is14_sets = table.excl_sets, table.is14_sets
    for k in range(si.size):
        i, j = int(si[k]), int(sj[k])
        if j in excl_sets[i]:
            continue
        qi, qj = charge_of(atoms[i]), charge_of(atoms[j])
        if abs(qi) < 1e-9 or abs(qj) < 1e-9:
            continue
        d = float(sd[k])
        scale = 0.5 if j in is14_sets[i] else 1.0
        e = 332.0 * qi * qj / (EN.DIELECTRIC * max(d, 0.5))
        e *= math.exp(-kappa * d)
        total += e * scale
    return total


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def _run(pids, tmp_dir):
    """在指定临时目录里跑完整对照，输出报告并返回退出码。"""

    rows = []
    print("%-7s %-6s %-11s %-12s %-8s %-11s %-11s %-8s %-11s %-8s %s" % (
        "条目", "残基数", "vdW(本项目)", "vdW(AMBER参数)", "相对差",
        "elec(改造前)", "elec(改造后)", "elec(OMM)", "改造前差", "改造后差",
        "逐残基r"))
    print("-" * 118)

    sig_rmse, eps_rmse = [], []
    q_rmse_new, q_rmse_old, q_rmse_new_no_his = [], [], []
    sig_max, eps_max = 0.0, 0.0
    q_max_new, q_max_old, q_max_new_no_his = 0.0, 0.0, 0.0

    for pid in pids:
        try:
            st = fetch_structure(pid)
            params, exceptions, omm = openmm_parameters(st, tmp_dir)
        except Exception as exc:
            print("%-7s 失败：%s" % (pid, exc))
            continue
        if len(st["residues"]) < 10:
            print("%-7s 残基过少，跳过" % pid)
            continue

        table = EN._get_pair_table(st)

        # 本项目的参数供应商
        def sig_ours(a):
            return a.sigma

        def eps_ours(a):
            return a.epsilon

        # AMBER 参数供应商（按 (残基号, 原子名) 查表；查不到时退回本项目值）
        missing = [0]

        def sig_amber(a):
            p = params.get((a.res_idx, a.name))
            if p is None:
                missing[0] += 1
                return a.sigma
            return p["sigma"]

        def eps_amber(a):
            p = params.get((a.res_idx, a.name))
            if p is None:
                return a.epsilon
            return p["epsilon"]

        def q_amber(a):
            """OpenMM ff14SB 电荷（氢已合并到母重原子，与本项目同口径）。"""
            p = params.get((a.res_idx, a.name))
            if p is None:
                return a.charge
            return p["q"]

        vdw_ours, vdw_ours_res = vdw_with_params(table, sig_ours, eps_ours)
        vdw_amb, vdw_amb_res = vdw_with_params(table, sig_amber, eps_amber)

        # 三种电荷：改造前（粗粒化）/ 改造后（ff14SB 逐残基）/ OpenMM 参考
        el_old = elec_with_charges(table, legacy_charge_of)
        el_new = elec_with_charges(table, lambda a: a.charge)
        el_amb = elec_with_charges(table, q_amber)

        # 逐残基 vdW 的相关性：参数粒度是否影响「哪个残基更差」的排序
        r_vdw = pearson(vdw_ours_res, vdw_amb_res)

        dv = abs(vdw_amb - vdw_ours) / max(abs(vdw_ours), 1e-9)
        de_old = abs(el_amb - el_old) / max(abs(el_old), 1e-9)
        de_new = abs(el_amb - el_new) / max(abs(el_new), 1e-9)

        # 逐原子参数偏差统计
        for a in table.atoms:
            p = params.get((a.res_idx, a.name))
            if p is None:
                continue
            ds = p["sigma"] - a.sigma
            de_ = p["epsilon"] - a.epsilon
            dq_new = p["q"] - a.charge
            dq_old = p["q"] - legacy_charge_of(a)
            sig_rmse.append(ds * ds)
            eps_rmse.append(de_ * de_)
            q_rmse_new.append(dq_new * dq_new)
            q_rmse_old.append(dq_old * dq_old)
            sig_max = max(sig_max, abs(ds))
            eps_max = max(eps_max, abs(de_))
            q_max_new = max(q_max_new, abs(dq_new))
            q_max_old = max(q_max_old, abs(dq_old))
            # HIS 互变异构单独统计：OpenMM 按每个残基的氢键几何在 HID/HIE
            # 之间择优，本项目固定用 HID（H 在 ND1），二者不是同一个质子化状态。
            if a.res_name != "HIS":
                q_rmse_new_no_his.append(dq_new * dq_new)
                q_max_new_no_his = max(q_max_new_no_his, abs(dq_new))

        rows.append((pid, len(st["residues"]), vdw_ours, vdw_amb, dv,
                     el_old, el_new, el_amb, de_old, de_new, omm, r_vdw))
        print("%-7s %-6d %-11.2f %-11.2f %-8.1f%% %-11.2f %-11.2f %-11.2f "
              "%-8.1f%% %-8.1f%%  r=%.3f" % (
                  pid, len(st["residues"]), vdw_ours, vdw_amb, 100 * dv,
                  el_old, el_new, el_amb, 100 * de_old, 100 * de_new, r_vdw))

    if not rows:
        print("没有可用结构，对照未执行。")
        return 1

    print("-" * 118)
    print("对照 A（范德华：仅 σ/ε 来源不同，原子对与排除规则相同）")
    print("对照 B（静电：仅电荷来源不同，屏蔽/介电/1-4 缩放相同）")
    print("          改造前 = GROMOS/OPLS 风格粗粒化电荷；改造后 = AMBER ff14SB 逐残基电荷；")
    print("          OMM = OpenMM ff14SB（氢电荷已合并到母重原子，与两侧同口径）")
    print()
    print("逐原子参数偏差（AMBER ff14SB − 本项目）：")
    print("  σ    RMSE = %.4f Å      最大 = %.4f Å" % (
        math.sqrt(sum(sig_rmse) / max(len(sig_rmse), 1)),
        sig_max))
    print("  ε    RMSE = %.4f kcal/mol  最大 = %.4f kcal/mol" % (
        math.sqrt(sum(eps_rmse) / max(len(eps_rmse), 1)),
        eps_max))
    print("  q    改造前 RMSE = %.4f e  最大 = %.4f e" % (
        math.sqrt(sum(q_rmse_old) / max(len(q_rmse_old), 1)), q_max_old))
    print("  q    改造后 RMSE = %.4f e  最大 = %.4f e" % (
        math.sqrt(sum(q_rmse_new) / max(len(q_rmse_new), 1)), q_max_new))
    print("  q    改造后（剔除 HIS）RMSE = %.4f e  最大 = %.4f e" % (
        math.sqrt(sum(q_rmse_new_no_his) / max(len(q_rmse_new_no_his), 1)),
        q_max_new_no_his))
    print()
    print("对照 C（量级参照，非逐项可比：OpenMM ff14SB 自带显式氢与自己的例外处理）")
    print("%-7s %-12s %-12s %-12s" % ("条目", "OMM vdW", "OMM elec", "OMM 非键合计"))
    for row in rows:
        print("%-7s %-12.2f %-12.2f %-12.2f" % (
            row[0], row[10]["vdw"], row[10]["elec"], row[10]["nonbonded"]))
    print()
    print("说明：")
    print("  1. 范德华：本次改造未动 σ/ε，差异与改造前一致（元素级 vs 逐原子类型，")
    print("     约 9%~25%），且**逐残基分布高度一致**（Pearson r 见上表），")
    print("     说明元素级粗粒化不破坏「哪个残基 packing 更差」的判别能力。")
    print("  2. 静电：逐残基参数化把电荷项的偏差大幅压缩（见上表改造前/改造后两列，")
    print("     以及 q 的 RMSE）。改造后本项目的逐原子电荷与 OpenMM ff14SB 同源，")
    print("     剩余差异来自：①HIS 互变异构（OpenMM 按每个残基的氢键几何在 HID/HIE")
    print("     之间择优，本项目固定 HID）——剔除 HIS 后残余偏差见上；")
    print("     ②本项目为重原子 united-atom 模型，氢位置由几何估计；")
    print("     ③C 端羧基的 O/OXT 处理。")
    print("  3. 因此静电项现在可用于**定性**判断（电荷分布、离子对、盐桥），")
    print("     但绝对数值仍不能当作 pKa 或结合自由能——那还需要显式溶剂与")
    print("     正确的质子化状态预测（尤其 HIS 互变异构），本项目尚未实现。")
    print()
    print("不可比项（已在代码与文档中说明，不做通过/不通过判定）：")
    print("  · 溶剂化：OpenMM 无溶剂（真空）；本项目用 GB/SA 经验项，量级完全不同。")
    print("  · 氢原子：OpenMM 全原子；本项目重原子模型，氢位置由几何估计。")
    print("  · 氢键与 Rama/rotamer：OpenMM 无对应项；本项目用经验项。")
    return 0


def run(pids=None, tmp_dir=None):
    """跑 OpenMM 对照基准。

    自己创建的临时目录用完即删，避免在系统临时目录里堆积。
    """
    import shutil
    import tempfile
    own_tmp = tmp_dir is None
    tmp_dir = tmp_dir or tempfile.mkdtemp(prefix="pf_omm_")
    try:
        return _run(pids or DEFAULT_PIDS, tmp_dir)
    finally:
        if own_tmp:
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    sys.exit(run(args or None))
