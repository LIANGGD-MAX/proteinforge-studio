"""分子动力学模拟引擎（模块三，基于 OpenMM）。

设计要点：
- 输入为统一结构字典（与 energy / packing 模块一致），先转换为标准 PDB 文本，
  再交由 OpenMM 的 ``PDBFile`` 解析并做模板匹配（力场模板要求残基/原子命名标准）。
- C 端补 ``OXT`` 帽基：缺失端帽时 OpenMM 会因「外部成键原子不匹配」而匹配不到模板。
- 氢原子由 ``Modeller.addHydrogens`` 按 pH 分配质子化状态（等价于 PROPKA 的常规用途）。
- 溶剂支持：隐式（GBn2 / OBC）与显式（TIP3P 盒子 + PME）。NPT 系综需要周期性盒子，
  因此仅在显式溶剂下开放。
- 能量最小化按需求文档实现两级：先自研最速下降法（steepest descent），
  再交给 OpenMM 的 L-BFGS（局部能量最小化器）收尾。
- 分析输出：RMSD 曲线（CA 对齐）、RMSF（逐残基）、回转半径 Rg、氢键数量统计、
  势能与瞬时温度。

降级策略：OpenMM 未安装时本模块置 ``MD_AVAILABLE = False``，
所有对外函数抛出带中文说明的 ``RuntimeError``，界面层按既有的 try/except 模式降级。
"""

from __future__ import annotations

import math
import os
import shutil
import tempfile
import threading
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:  # pragma: no cover - 依赖缺失时降级
    import openmm
    from openmm import app, unit

    MD_AVAILABLE = True
    OPENMM_VERSION = getattr(openmm, "version", None)
    OPENMM_VERSION = OPENMM_VERSION.version if OPENMM_VERSION else "未知"
except Exception:  # pragma: no cover
    openmm = None
    app = None
    unit = None
    MD_AVAILABLE = False
    OPENMM_VERSION = "未安装"

try:  # pragma: no cover
    from . import geometry as GEO
except Exception:  # pragma: no cover
    GEO = None

from .pdb_format import (
    atom_record as _atom_record,
    element_of as _element_of,
    ter_record as _ter_record,
)


# ---------------------------------------------------------------------------
# 力场与溶剂选项
# ---------------------------------------------------------------------------
# protein : 蛋白/配体力场文件
# implicit: 隐式溶剂文件
# water   : 显式水模型文件（None 表示该力场不支持显式溶剂）
FORCE_FIELDS: Dict[str, Dict[str, object]] = {
    "AMBER ff14SB": {
        "protein": "amber14-all.xml",
        "implicit": "implicit/gbn2.xml",
        "water": "amber14/tip3pfb.xml",
        "supports_explicit": True,
        "note": "AMBER ff14SB + GBn2 隐式溶剂 / TIP3P 显式溶剂（AMBER 官方力场，默认推荐）",
    },
    "AMBER ff19SB": {
        "protein": "amber19-all.xml",
        "implicit": "implicit/gbn2.xml",
        "water": "amber14/tip3pfb.xml",
        "supports_explicit": True,
        "note": "AMBER ff19SB（更新的侧链参数），溶剂模型沿用 TIP3P",
    },
    "AMBER ff99SB": {
        "protein": "amber99sb.xml",
        "implicit": "amber99_obc.xml",
        "water": "amber14/tip3pfb.xml",
        "supports_explicit": True,
        "note": "经典 AMBER ff99SB + OBC 隐式溶剂",
    },
    "CHARMM36m": {
        "protein": "charmm36.xml",
        "implicit": "implicit/gbn2.xml",
        "water": None,
        "supports_explicit": False,
        "note": "CHARMM36m 蛋白力场；OpenMM 未内置 CHARMM 水模型，仅支持隐式溶剂",
    },
    "OPLS-AA/M": {
        "protein": None,
        "implicit": None,
        "water": None,
        "supports_explicit": False,
        "available": False,
        "note": "OpenMM 未内置 OPLS-AA/M 力场，需由用户导入参数文件后使用",
    },
}

SOLVENTS = {
    "隐式溶剂 (GBn2)": "implicit",
    "显式溶剂 (TIP3P)": "explicit",
}

# 溶剂内部标识 → 中文显示名
_SOLVENT_LABELS = {
    "implicit": "隐式溶剂 (GBn2)",
    "explicit": "显式溶剂 (TIP3P)",
}

# 体系参数默认值
DEFAULT_TEMPERATURE = 300.0          # K
MIN_TEMPERATURE = 200.0
MAX_TEMPERATURE = 500.0
DEFAULT_TIMESTEP_FS = 2.0             # fs
MIN_TIMESTEP_FS = 1.0
MAX_TIMESTEP_FS = 2.0
DEFAULT_DURATION_PS = 30.0            # ps
MAX_DURATION_PS = 1000.0
DEFAULT_EQUIL_PS = 5.0                # ps（平衡阶段初始请求值，实际可能自动延长）
MAX_EQUIL_PS = 100.0                  # ps（平衡阶段时长上限，防止无限续延）
MAX_STEPS = 2_000_000                 # 步数硬上限，防止误操作跑满 CPU
MAX_EXPLICIT_ATOMS = 60_000           # 显式溶剂体系原子数上限（保护内存资源）
# 隐式溶剂体系原子数上限。GB 系列没有空间截断，静电/去溶剂化按 O(N²) 计算，
# 原子数一多就线性拖慢每一步，叠加步数上限会让任务跑上数小时。
MAX_IMPLICIT_ATOMS = 20_000
# 残基数上限：MD 是 CPU 平台串行执行，残基越多每步越慢，先挡住明显跑不动的规模
MAX_MD_RESIDUES = 800

# 平衡阶段的温度收敛判据：块平均温度与目标温度的相对偏差不得超过该比例
EQUIL_TOL_RATIO = 0.15
# 平衡阶段温度监控的分块长度（ps）：块内多点采样求平均，抵消瞬时涨落噪声
EQUIL_BLOCK_PS = 0.5
# 判定收敛所需的连续分块数（用于计算滑动窗口平均）
EQUIL_WINDOW_BLOCKS = 4

# 非标准残基 → 标准残基（OpenMM 力场模板不含非标准残基）
_NONSTANDARD_TO_STD = {
    "SEC": "CYS", "PYL": "LYS", "ASX": "ASP", "GLX": "GLU", "MHO": "MET",
    "SEP": "SER", "TPO": "THR", "PTR": "TYR", "MLY": "LYS", "ALY": "LYS",
    "HYP": "PRO", "SAC": "SER", "CSO": "CYS", "PDE": "MET", "MEQ": "GLU",
    "FME": "MET", "LLP": "LYS", "DLE": "ASP", "DAL": "ALA",
}
# 非标准残基的原子改名（与 geometry 模块保持一致）
_NONSTANDARD_RENAME = {"SEC": {"SE": "SG"}}

# 蛋白重原子（用于 Rg / RMSF / 轨迹导出）
_PROTEIN_ELEMENTS = ("C", "N", "O", "S")

# 原子对最小接触距离（Å）。隐式溶剂（GB 系列）没有空间截断，
# 异号电荷靠近时库仑项按 −1/r 发散，坐标略微重叠就会得到虚假的大负能量。
# 最小化时必须限制原子接触距离，否则最速下降会把原子推入该奇点。
MIN_CONTACT_A = 0.90
# 相对初始构型的最大收缩比例（同一原子对不得缩短超过该比例）
MAX_SHRINK_RATIO = 0.85
# 接触对的初始搜索半径（Å）
CONTACT_CUTOFF_A = 3.2

# 模拟任务互斥锁：OpenMM 的 GPU/CPU 计算会占满硬件资源，
# 多个模拟并发执行会导致系统卡死，因此同一时刻只允许一个 MD 任务运行。
_SIM_LOCK = threading.Lock()


def _require_openmm() -> None:
    if not MD_AVAILABLE:
        raise RuntimeError("未检测到 OpenMM，无法进行分子动力学模拟；"
                           "请先执行 pip install openmm")


# ---------------------------------------------------------------------------
# 结构字典 → 标准 PDB 文本
# ---------------------------------------------------------------------------
def _c_terminal_oxt(atoms: Dict[str, Sequence[float]]) -> List[float]:
    """生成 C 端羧基第二个氧（OXT）的坐标。

    羧基碳为 sp2 杂化，理想键角约 120°，因此 OXT 不能简单放在 C—O 的反方向
    （那会形成 180° 的错误键角，产生每纳米数百万 kJ/mol 的巨大初始力）。
    这里绕 C—CA 轴把 C→O 方向旋转约 123° 得到 OXT 位置。
    """
    c = np.asarray(atoms["C"], dtype=float)
    o = np.asarray(atoms["O"], dtype=float)
    ca = np.asarray(atoms["CA"], dtype=float)
    axis = c - ca
    n = float(np.linalg.norm(axis))
    if n < 1e-6:
        return list(c)
    axis = axis / n
    v = o - c
    # Rodrigues 旋转：绕 axis 轴旋转 theta
    theta = math.radians(123.0)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    v_rot = (v * cos_t + np.cross(axis, v) * sin_t
             + axis * float(np.dot(axis, v)) * (1.0 - cos_t))
    return list(c + v_rot / max(float(np.linalg.norm(v_rot)), 1e-9) * 1.25)


def structure_to_pdb(structure: dict, disulfides: Optional[Sequence[Sequence[int]]] = None) -> str:
    """把统一结构字典转为可被 OpenMM 模板匹配的标准 PDB 文本。

    处理要点：
    - 非标准残基替换为对应标准残基（力场模板不含非标准残基）；
    - C 端补 ``OXT``（按 120° 正确键角构造），否则末端残基无法匹配模板；
    - 二硫键以 CONECT 记录写出。
    """
    residues = (structure or {}).get("residues") or []
    if not residues:
        raise RuntimeError("结构为空，无法转换为 PDB")

    lines: List[str] = []
    serial = 1
    serial_by_atom: Dict[Tuple[int, str], int] = {}
    n = len(residues)
    last_res_name = "UNK"
    last_res_seq = 1
    for k, res in enumerate(residues):
        raw = (res.get("resname") or "UNK").upper()
        std = _NONSTANDARD_TO_STD.get(raw, raw)
        rename = _NONSTANDARD_RENAME.get(raw, {})
        atoms = dict(res.get("atoms") or {})
        if std != raw:
            atoms = {rename.get(name, name): coord for name, coord in atoms.items()}
        # 甘氨酸无 CB 侧链：若上游误加了 CB，AMBER 模板匹配会把它当成 ALA 而失败
        if std == "GLY":
            atoms.pop("CB", None)
        if k == n - 1 and "OXT" not in atoms and "C" in atoms and "O" in atoms \
                and "CA" in atoms:
            atoms["OXT"] = _c_terminal_oxt(atoms)
        try:
            res_seq = int(res.get("index", k + 1))
        except (TypeError, ValueError):
            res_seq = k + 1
        last_res_name = std[:3]
        last_res_seq = res_seq
        for name, coord in atoms.items():
            lines.append(_atom_record(serial, name, std[:3], "A", res_seq,
                                      coord, _element_of(name)))
            serial_by_atom[(res_seq, name)] = serial
            serial += 1

    for pair in (disulfides or []):
        try:
            a, b = int(pair[0]), int(pair[1])
        except (TypeError, ValueError, IndexError):
            continue
        sa = serial_by_atom.get((a, "SG"))
        sb = serial_by_atom.get((b, "SG"))
        if sa and sb:
            lines.append("CONECT%5d%5d" % (sa, sb))
            lines.append("CONECT%5d%5d" % (sb, sa))

    lines.append(_ter_record(serial, last_res_name, "A", last_res_seq))
    lines.append("END")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 体系构建
# ---------------------------------------------------------------------------
class _SystemBundle:
    """一次体系构建的产物（上下文 + 坐标映射）。"""

    def __init__(self) -> None:
        self.context = None
        self.system = None
        self.topology = None
        self.positions = None
        self.atom_map: List[Tuple[int, str, int]] = []   # (残基序号, 原子名, OpenMM 索引)
        self.protein_indices: List[int] = []             # 蛋白重原子索引
        self.protein_all_indices: List[int] = []         # 蛋白全部原子索引（含 H）
        self.ca_indices: List[int] = []                  # CA 索引
        # (残基序号, 该残基的重原子索引)
        self.residue_groups: List[Tuple[int, List[int]]] = []
        # 残基序号 -> (PDB 残基号, PDB 残基名)
        # 残基号取自 OpenMM 拓扑的 ``Residue.id``，即输入 PDB 23-26 列的原始残基号
        # （可能不是 1 起，例如从 PDB 模板载入时）；
        # 残基名取自 ``structure_to_pdb`` 实际写出的三字母名（非标准残基已被替换），
        # 轨迹 PDB 沿用同一套编号与命名，才能与输入 PDB 逐原子对齐。
        self.residue_pdb_info: List[Tuple[int, str]] = []
        self.donors: List[Tuple[int, int]] = []          # (供体重原子, 氢原子)
        self.acceptors: List[int] = []                   # 受体重原子索引
        self.warnings: List[str] = []


def _build_system(structure: dict, forcefield: str, solvent: str,
                  ph: float = 7.0, padding_nm: float = 1.1,
                  ionic_molar: float = 0.15,
                  constraints: bool = True,
                  temperature: float = DEFAULT_TEMPERATURE,
                  disulfides: Optional[Sequence[Sequence[int]]] = None) -> _SystemBundle:
    """构建 OpenMM 体系（隐式或显式溶剂）。"""
    _require_openmm()
    spec = FORCE_FIELDS.get(forcefield)
    if not spec:
        raise RuntimeError(f"未知力场：{forcefield}")
    if not spec.get("protein"):
        raise RuntimeError(f"力场「{forcefield}」在当前环境不可用：{spec.get('note', '')}")
    if solvent == "explicit" and not spec.get("supports_explicit"):
        raise RuntimeError(f"力场「{forcefield}」不支持显式溶剂：{spec.get('note', '')}")

    # 规模提前检查：在建体系之前就挡住明显跑不动的规模，
    # 避免先加完水/力场再失败，白白消耗时间与内存
    n_res = len(structure.get("residues") or [])
    if n_res > MAX_MD_RESIDUES:
        raise RuntimeError(
            f"结构残基数 {n_res} 超过 MD 上限 {MAX_MD_RESIDUES}："
            f"MD 在 CPU 平台串行执行，请缩短序列后重试")

    files = [str(spec["protein"])]
    if solvent == "explicit":
        files.append(str(spec["water"]))
    else:
        files.append(str(spec["implicit"]))
    try:
        ff = app.ForceField(*files)
    except Exception as exc:
        raise RuntimeError(f"力场加载失败（{' + '.join(files)}）：{exc}") from exc

    bundle = _SystemBundle()
    pdb_text = structure_to_pdb(structure, disulfides)
    tmp_dir = tempfile.mkdtemp(prefix="pf_md_")
    pdb_path = os.path.join(tmp_dir, "input.pdb")
    with open(pdb_path, "w", encoding="utf-8") as fh:
        fh.write(pdb_text)
    try:
        pdb = app.PDBFile(pdb_path)
    except Exception as exc:
        raise RuntimeError(f"PDB 解析失败：{exc}") from exc
    finally:
        # PDBFile 已在构造时读入拓扑与坐标，临时文件立即清理
        shutil.rmtree(tmp_dir, ignore_errors=True)

    modeller = app.Modeller(pdb.topology, pdb.positions)
    try:
        modeller.addHydrogens(ff, pH=float(ph))
    except Exception as exc:
        raise RuntimeError(f"加氢/质子化状态分配失败：{exc}") from exc

    # 蛋白原子索引映射（加氢后原原子顺序不变）
    # 键使用「残基序号（0 基，与结构字典 residues 列表顺序一致）」而非 OpenMM 的
    # Residue.index（后者为链内 0 基索引，与结构字典的 1 基 index 不可直接对应）。
    residues = list(modeller.topology.residues())
    protein_res_count = len(residues)
    atom_map: List[Tuple[int, str, int]] = []
    for ordinal, res in enumerate(residues):
        for atom in res.atoms():
            atom_map.append((ordinal, atom.name, atom.index))
    bundle.atom_map = atom_map

    protein_atom_idx = {idx for _r, _n, idx in atom_map}
    # PDB 残基号与残基名：OpenMM 解析输入 PDB 时把 23-26 列的原始残基号存进
    # ``Residue.id``（见 openmm/app/pdbfile.py），因此这里直接取拓扑值，
    # 轨迹 PDB 才能与输入 PDB 使用同一套编号，残基号非 1 起时也不会错位。
    residue_pdb_info: List[Tuple[int, str]] = []
    for ordinal, res in enumerate(residues):
        try:
            res_num = int(str(res.id).strip())
        except (TypeError, ValueError):
            res_num = ordinal + 1
        residue_pdb_info.append((res_num, res.name))
    bundle.residue_pdb_info = residue_pdb_info

    # 供体/受体（用于氢键统计）
    atom_by_index: Dict[int, object] = {a.index: a for a in modeller.topology.atoms()}
    bond_partners: Dict[int, List[int]] = {}
    for bond in modeller.topology.bonds():
        bond_partners.setdefault(bond[0].index, []).append(bond[1].index)
        bond_partners.setdefault(bond[1].index, []).append(bond[0].index)
    donors: List[Tuple[int, int]] = []
    acceptors: List[int] = []
    for res in residues:
        for atom in res.atoms():
            if atom.element is None:
                continue
            el = atom.element.symbol.upper()
            if el not in _PROTEIN_ELEMENTS:
                continue
            if el in ("N", "O", "S"):
                acceptors.append(atom.index)
                for nb in bond_partners.get(atom.index, []):
                    nbatom = atom_by_index.get(nb)
                    if nbatom is not None and nbatom.element is not None \
                            and nbatom.element.symbol.upper() == "H":
                        donors.append((atom.index, nb))
    bundle.donors = donors
    bundle.acceptors = acceptors

    if solvent == "explicit":
        try:
            modeller.addSolvent(ff, padding=float(padding_nm) * unit.nanometer,
                                ionicStrength=float(ionic_molar) * unit.molar)
        except Exception as exc:
            raise RuntimeError(f"显式溶剂加盒失败：{exc}") from exc
        # 体系规模保护：显式溶剂下原子数过多会耗尽内存/GPU 资源导致系统卡死
        n_total = modeller.topology.getNumAtoms()
        if n_total > MAX_EXPLICIT_ATOMS:
            raise RuntimeError(
                f"显式溶剂体系过大（{n_total} 原子，上限 {MAX_EXPLICIT_ATOMS}）："
                f"请缩短序列、减小水盒边距（当前 {padding_nm} nm）"
                f"或改用隐式溶剂")
    else:
        # 隐式体系规模保护：GB 没有空间截断，每步能量按 O(N²) 计算，
        # 原子数一多每步耗时成平方增长，同样会让任务跑不完
        n_total = modeller.topology.getNumAtoms()
        if n_total > MAX_IMPLICIT_ATOMS:
            raise RuntimeError(
                f"隐式溶剂体系过大（{n_total} 原子，上限 {MAX_IMPLICIT_ATOMS}）："
                f"GB 无空间截断，每步耗时随原子数平方增长，"
                f"请缩短序列或改用更短的模拟时长")

    # 只有蛋白部分参与分析
    protein_indices: List[int] = []
    ca_indices: List[int] = []
    # (残基序号, 该残基的重原子索引)：残基序号用于取回 PDB 残基号与残基名，
    # 不能用列表下标代替——缺少重原子的残基不会进入列表，下标会随之错位。
    residue_groups: List[Tuple[int, List[int]]] = []
    for ordinal, res in enumerate(residues[:protein_res_count]):
        group: List[int] = []
        for atom in res.atoms():
            if atom.index not in protein_atom_idx:
                continue
            if atom.element is None or atom.element.symbol.upper() not in _PROTEIN_ELEMENTS:
                continue
            group.append(atom.index)
            if atom.name == "CA":
                ca_indices.append(atom.index)
        if group:
            protein_indices.extend(group)
            residue_groups.append((ordinal, group))
    bundle.protein_indices = protein_indices
    bundle.ca_indices = ca_indices
    bundle.residue_groups = residue_groups
    bundle.protein_all_indices = sorted(protein_atom_idx)

    nonbonded = app.PME if solvent == "explicit" else app.NoCutoff
    kwargs: Dict[str, object] = {"nonbondedMethod": nonbonded}
    if solvent == "explicit":
        kwargs["nonbondedCutoff"] = 0.9 * unit.nanometer
        kwargs["ewaldErrorTolerance"] = 0.005
    if constraints:
        kwargs["constraints"] = app.HBonds
    try:
        system = ff.createSystem(modeller.topology, **kwargs)
    except Exception as exc:
        raise RuntimeError(f"力场参数化失败：{exc}") from exc

    if solvent == "explicit":
        try:
            system.addForce(app.MonteCarloBarostat(
                1.0 * unit.bar, float(temperature) * unit.kelvin, 100))
        except Exception:
            pass

    bundle.system = system
    bundle.topology = modeller.topology
    bundle.positions = modeller.positions
    bundle.context = None
    return bundle


def _pick_platform() -> str:
    """选择可用的计算平台。

    默认使用 **CPU** 平台：OpenCL/CUDA 平台在 PME 与大体系下
    可能触发显卡驱动挂死，导致整机无响应，只能强制断电，因此 GPU 平台
    需通过环境变量 ``PF_MD_PLATFORM=OpenCL`` 显式开启。
    """
    if not MD_AVAILABLE:
        return "None"
    names = [openmm.Platform.getPlatform(i).getName()
             for i in range(openmm.Platform.getNumPlatforms())]
    forced = (os.environ.get("PF_MD_PLATFORM") or "").strip()
    if forced:
        for want in (forced,):
            for name in names:
                if name.lower() == want.lower():
                    return name
    for want in ("CPU", "Reference"):
        if want in names:
            return want
    return names[0] if names else "Reference"


def _make_context(bundle: _SystemBundle, platform_name: str):
    """创建 OpenMM 上下文。

    CPU 平台限制线程数为 1，避免多任务并行时占满全部核心导致系统卡死。
    """
    try:
        platform = openmm.Platform.getPlatformByName(platform_name)
    except Exception:
        platform = None
    props = {}
    if platform is not None:
        props = _platform_props(platform.getName())
        context = openmm.Context(bundle.system, _make_integrator(bundle),
                                  platform, props)
    else:
        context = openmm.Context(bundle.system, _make_integrator(bundle))
    context.setPositions(bundle.positions)
    bundle.context = context
    return context


def _platform_props(platform_name: str) -> Dict[str, str]:
    """平台属性。

    CPU 平台限制线程数（默认 4，可用环境变量 ``PF_MD_THREADS`` 调整），
    避免占满全部核心导致系统响应迟缓。
    """
    if platform_name == "CPU":
        try:
            threads = int(os.environ.get("PF_MD_THREADS") or "4")
        except ValueError:
            threads = 4
        return {"Threads": str(max(1, min(threads, 16)))}
    return {}


def platform_info() -> str:
    """当前计算平台的说明（供界面提示用）。"""
    if not MD_AVAILABLE:
        return "未安装 OpenMM，分子动力学功能不可用"
    name = _pick_platform()
    props = _platform_props(name)
    detail = ""
    if "Threads" in props:
        detail = f"，线程数 {props['Threads']}"
    gpu_hint = ""
    if name == "CPU":
        gpu_hint = "；如需使用显卡加速可设置环境变量 `PF_MD_PLATFORM=OpenCL`" \
                   "（集成显卡执行 PME 存在驱动挂死风险）"
    return (f"计算平台：**{name}**{detail}；OpenMM {OPENMM_VERSION}{gpu_hint}")


def _make_integrator(bundle: _SystemBundle):
    """Langevin Middle 恒温器积分器（温度与时间步长在模拟阶段设置）。"""
    return openmm.LangevinMiddleIntegrator(
        DEFAULT_TEMPERATURE * unit.kelvin,
        1.0 / unit.picosecond,
        DEFAULT_TIMESTEP_FS * unit.femtosecond,
    )


# ---------------------------------------------------------------------------
# 能量最小化
# ---------------------------------------------------------------------------
def _contact_pairs(coords_ang: np.ndarray, cutoff: float = CONTACT_CUTOFF_A):
    """找出坐标中距离小于 ``cutoff`` 的原子对，返回 (i, j, d0)。

    只用于建立「接触距离下限」的参照集合：这些原子对在最小化过程中
    不允许收缩到破坏化学接触的程度。采用分块计算，避免大体系下
    N×N 距离矩阵占用过多内存。
    """
    n = coords_ang.shape[0]
    if n < 2:
        return (np.zeros(0, dtype=int), np.zeros(0, dtype=int), np.zeros(0))
    ii_all, jj_all, d_all = [], [], []
    chunk = max(1, min(n, int(4_000_000 // max(n, 1)) + 1))
    cut2 = cutoff * cutoff
    for start in range(0, n, chunk):
        stop = min(n, start + chunk)
        d2 = np.sum((coords_ang[start:stop, None, :]
                     - coords_ang[None, :, :]) ** 2, axis=-1)
        rows = np.arange(start, stop)
        d2[np.arange(stop - start), rows] = np.inf
        ri, cj = np.where(d2 < cut2)
        if ri.size:
            ii_all.append(ri + start)
            jj_all.append(cj)
            d_all.append(np.sqrt(d2[ri, cj]))
    if not ii_all:
        return (np.zeros(0, dtype=int), np.zeros(0, dtype=int), np.zeros(0))
    ii = np.concatenate(ii_all)
    jj = np.concatenate(jj_all)
    d0 = np.concatenate(d_all)
    sel = ii < jj
    return ii[sel], jj[sel], d0[sel]


def _respects_contacts(cand_ang: np.ndarray, pairs) -> bool:
    """检查候选构型是否仍满足接触距离下限（防止坐标重叠）。"""
    ii, jj, d0 = pairs
    if ii.size == 0:
        return True
    limits = np.maximum(MIN_CONTACT_A, MAX_SHRINK_RATIO * d0)
    d_new = np.linalg.norm(cand_ang[ii] - cand_ang[jj], axis=1)
    return bool(np.all(d_new >= limits))


def _build_contact_pairs(bundle: _SystemBundle, positions) -> Optional[tuple]:
    """按初始构型建立蛋白部分的接触原子对参照集合（用于最小化时的重叠保护）。

    显式溶剂下只取蛋白原子：水分子的接触由 OpenMM 自身的刚性水模型保证，
    全体系统计会把配对数放大到不可接受。
    """
    idx = np.asarray(bundle.protein_all_indices, dtype=int)
    if idx.size < 2:
        return None
    xyz = np.asarray(positions.value_in_unit(unit.angstrom), dtype=float)[idx]
    ii, jj, d0 = _contact_pairs(xyz)
    if ii.size == 0:
        return None
    return idx[ii], idx[jj], d0


def _steepest_descent(context, positions, max_iter: int = 500,
                       tol: float = 10.0, max_shift: float = 0.002,
                       contact_pairs=None):
    """最速下降法最小化（带回溯线搜索的自适应步长）。

    下降方向为**力方向**（F = −∇E，即沿梯度下降），并按原子限幅：
    每个原子单步位移不超过 ``max_shift`` nm。这样受力最大的原子不会把
    位移放大到不可控的量级，而受力小的原子仍能按比例跟随，
    避免"全局归一化"在大应变初始结构上使能量反升。

    线搜索除 Armijo 下降条件外，还要求候选构型满足接触距离下限
    （``contact_pairs``），防止原子进入隐式溶剂库仑奇点而得到虚假能量。

    返回 (最小化后坐标, 能量序列, 迭代次数, 是否收敛)。
    """
    x = np.array(positions.value_in_unit(unit.nanometer), dtype=float)
    state = context.getState(getEnergy=True, getForces=True)
    energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    history = [energy]
    converged = False
    it = 0
    for it in range(1, int(max_iter) + 1):
        state = context.getState(getEnergy=True, getForces=True)
        energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        forces = np.asarray(
            state.getForces(asNumpy=True).value_in_unit(
                unit.kilojoule_per_mole / unit.nanometer), dtype=float)
        fmax = float(np.max(np.linalg.norm(forces, axis=1))) if forces.size else 0.0
        if fmax < tol:
            converged = True
            break
        # 下降方向 = 力方向，按原子限幅
        fmag = np.linalg.norm(forces, axis=1)
        scale = np.ones_like(fmag)
        big = fmag > max_shift
        scale[big] = max_shift / fmag[big]
        direction = forces * scale[:, None]

        moved = False
        new_energy = energy
        alpha = 1.0
        # 相对阈值：OpenCL 平台为单精度，能量量级 1e4 kJ/mol 时
        # 绝对阈值 1e-6 已低于数值噪声，会导致线搜索永远失败。
        threshold = 1e-4 * max(1.0, abs(energy))
        for _ in range(30):
            cand = x + alpha * direction
            if contact_pairs is not None and not _respects_contacts(cand * 10.0,
                                                                    contact_pairs):
                alpha *= 0.5
                if alpha < 1e-10:
                    break
                continue
            try:
                context.setPositions(cand * unit.nanometer)
                cand_e = context.getState(getEnergy=True).getPotentialEnergy() \
                    .value_in_unit(unit.kilojoule_per_mole)
            except Exception:
                cand_e = float("inf")
            # Armijo 条件：能量必须下降
            if np.isfinite(cand_e) and cand_e < energy - threshold:
                x = cand
                new_energy = cand_e
                moved = True
                break
            alpha *= 0.5
            if alpha < 1e-10:
                break
        if not moved:
            converged = fmax < tol
            break
        history.append(new_energy)
    try:
        context.setPositions(x * unit.nanometer)
    except Exception:
        pass
    return x, history, it, converged


def minimize(structure: dict, forcefield: str = "AMBER ff14SB",
             solvent: str = "implicit", ph: float = 7.0,
             padding_nm: float = 1.1, ionic_molar: float = 0.15,
             max_iter: int = 500, tolerance: float = 10.0,
             disulfides: Optional[Sequence[Sequence[int]]] = None) -> Dict[str, object]:
    """能量最小化（最速下降 + L-BFGS 收尾）。

    返回字典：包含初始/最终能量、耗时、收敛状态与最小化后结构。
    """
    _require_openmm()
    if not structure or not structure.get("residues"):
        return {"ok": False, "message": "⚠️ 请先预测结构"}
    if not _SIM_LOCK.acquire(blocking=False):
        return {"ok": False,
                "message": "⚠️ 已有分子动力学任务在运行，请等待其完成后再试"}
    t0 = time.time()
    try:
        bundle = _build_system(structure, forcefield, solvent, ph=ph,
                               padding_nm=padding_nm, ionic_molar=ionic_molar,
                               disulfides=disulfides)
        platform_name = _pick_platform()
        context = _make_context(bundle, platform_name)
        try:
            e_initial = context.getState(getEnergy=True).getPotentialEnergy() \
                .value_in_unit(unit.kilojoule_per_mole)
            contact_pairs = _build_contact_pairs(bundle, bundle.positions)
            _, sd_history, sd_iters, sd_ok = _steepest_descent(
                context, bundle.positions, max_iter=max_iter, tol=tolerance,
                contact_pairs=contact_pairs)
            e_sd = context.getState(getEnergy=True).getPotentialEnergy() \
                .value_in_unit(unit.kilojoule_per_mole)
            # L-BFGS 收尾
            openmm.LocalEnergyMinimizer.minimize(
                context,
                tolerance=tolerance * unit.kilojoule_per_mole / unit.nanometer,
                maxIterations=2000)
            e_final = context.getState(getEnergy=True).getPotentialEnergy() \
                .value_in_unit(unit.kilojoule_per_mole)
            new_positions = context.getState(getPositions=True).getPositions()
            refined = _write_back_positions(structure, bundle, new_positions)
        finally:
            try:
                del bundle.context
            except Exception:
                pass
    except Exception as exc:
        return {"ok": False, "message": f"❌ 能量最小化失败：{exc}"}
    finally:
        _SIM_LOCK.release()

    return {
        "ok": True,
        "mode": "minimize",
        "message": (f"✅ 能量最小化完成：{e_initial:.1f} → {e_final:.1f} kJ/mol"
                    f"（最速下降 {sd_iters} 步后接 L-BFGS）"),
        "energy_initial": round(float(e_initial), 3),
        "energy_final": round(float(e_final), 3),
        "energy_sd": round(float(e_sd), 3),
        "sd_iterations": sd_iters,
        "converged": bool(sd_ok),
        "elapsed": round(time.time() - t0, 2),
        "platform": platform_name,
        "forcefield": forcefield,
        "solvent": solvent,
        "n_atoms": int(bundle.system.getNumParticles()),
        "structure": refined,
        "warnings": bundle.warnings,
    }


# ---------------------------------------------------------------------------
# 坐标回写
# ---------------------------------------------------------------------------
def _write_back_positions(structure: dict, bundle: _SystemBundle, positions) -> dict:
    """把 OpenMM 的蛋白坐标写回结构字典（按残基序号 + 原子名匹配）。"""
    xyz = np.array(positions.value_in_unit(unit.angstrom), dtype=float)
    out = dict(structure or {})
    residues = []
    lookup: Dict[Tuple[int, str], int] = {}
    for ordinal, name, idx in bundle.atom_map:
        lookup[(ordinal, name)] = idx
    for ordinal, res in enumerate((structure or {}).get("residues", [])):
        new_res = dict(res)
        atoms = dict(res.get("atoms") or {})
        for name in list(atoms.keys()):
            idx = lookup.get((ordinal, name))
            if idx is not None and idx < xyz.shape[0]:
                atoms[name] = [float(v) for v in xyz[idx]]
        new_res["atoms"] = atoms
        residues.append(new_res)
    out["residues"] = residues
    return out


# ---------------------------------------------------------------------------
# 几何分析工具
# ---------------------------------------------------------------------------
def _kabsch_rotation(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """求把 P 叠合到 Q 的旋转矩阵（Kabsch 算法）。

    约定：返回的 R 满足 ``(P - mean(P)) @ R + mean(Q) ≈ Q``。

    推导：H = Pᵀ·Q = U·S·Vᵀ，最小化 ‖P·R − Q‖ 等价于最大化 tr(Rᵀ·H)，
    其最优解为 **R = U·D·Vᵀ**（D = diag(1, 1, sign(det(U·Vᵀ)))，
    用于纠正行列式符号、避免出现镜像）。
    注意 ``R = Vᵀ·D·Uᵀ`` 求的是逆旋转，会把刚体变换误判为形变。
    """
    pc = P.mean(axis=0)
    qc = Q.mean(axis=0)
    H = (P - pc).T @ (Q - qc)
    U, _S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(U @ Vt.T))
    D = np.diag([1.0, 1.0, d])
    return U @ D @ Vt


def _align_to(ref: np.ndarray, mob: np.ndarray) -> np.ndarray:
    """把 mob 刚性叠合到 ref（返回旋转+平移后的坐标）。"""
    R = _kabsch_rotation(mob, ref)
    return (mob - mob.mean(axis=0)) @ R + ref.mean(axis=0)


def _apply_ca_transform(frame: np.ndarray, ref_ca: np.ndarray,
                        mob_ca: np.ndarray) -> np.ndarray:
    """用 CA 子集求得的刚体变换作用于整帧坐标（蛋白原子）。"""
    R = _kabsch_rotation(mob_ca, ref_ca)
    return (frame - mob_ca.mean(axis=0)) @ R + ref_ca.mean(axis=0)


def _radius_of_gyration(coords: np.ndarray) -> float:
    if coords.size == 0:
        return 0.0
    com = coords.mean(axis=0)
    d = coords - com
    return float(np.sqrt(np.mean(np.sum(d * d, axis=1))))


def _count_hbonds(coords: np.ndarray, donors: Sequence[Tuple[int, int]],
                   acceptors: Sequence[int]) -> int:
    """基于几何判据统计氢键数：d(D,A) < 3.5 Å 且 ∠D-H···A > 90°。"""
    if not donors or not acceptors:
        return 0
    acc = np.asarray(acceptors, dtype=int)
    acc_xyz = coords[acc]
    count = 0
    for d_idx, h_idx in donors:
        d_pos = coords[d_idx]
        h_pos = coords[h_idx]
        vec = acc_xyz - d_pos
        dist = np.linalg.norm(vec, axis=1)
        cand = np.where((dist < 3.5) & (dist > 1.0))[0]
        for ci in cand:
            a_pos = acc_xyz[ci]
            v1 = d_pos - h_pos
            v2 = a_pos - h_pos
            n1 = np.linalg.norm(v1)
            n2 = np.linalg.norm(v2)
            if n1 < 1e-6 or n2 < 1e-6:
                continue
            cosang = float(np.dot(v1, v2) / (n1 * n2))
            if cosang < 0.0:      # ∠D-H···A > 90°
                count += 1
    return count


# ---------------------------------------------------------------------------
# MD 模拟
# ---------------------------------------------------------------------------
def simulate(structure: dict, forcefield: str = "AMBER ff14SB",
             solvent: str = "implicit", ensemble: str = "NVT",
             temperature: float = DEFAULT_TEMPERATURE,
             timestep_fs: float = DEFAULT_TIMESTEP_FS,
             duration_ps: float = DEFAULT_DURATION_PS,
             ph: float = 7.0, padding_nm: float = 1.1,
             ionic_molar: float = 0.15, seed: int = 42,
             equil_ps: float = DEFAULT_EQUIL_PS,
             min_steps: int = 200, max_steps: int = MAX_STEPS,
             report_frames: int = 200,
             disulfides: Optional[Sequence[Sequence[int]]] = None) -> Dict[str, object]:
    """执行分子动力学模拟并完成轨迹分析（对外入口，串行化以避免资源争抢）。

    参数
    ----
    ensemble : ``"NVT"`` 或 ``"NPT"``（NPT 仅显式溶剂可用）
    temperature : 温度（K），有效范围 200–500
    timestep_fs : 时间步长（fs），有效范围 1–2
    duration_ps : 模拟时长（ps），为平衡阶段之后的正式采样时长
    equil_ps : 平衡阶段最小时长（ps），用于消除初始结构残余应变，不计入分析；
        实际平衡时长可被引擎自动延长（上限 :data:`MAX_EQUIL_PS`），
        直到温度收敛到目标值附近
    """
    _require_openmm()
    if not _SIM_LOCK.acquire(blocking=False):
        return {"ok": False,
                "message": "⚠️ 已有分子动力学任务在运行，请等待其完成后再试"}
    try:
        return _simulate_core(
            structure, forcefield=forcefield, solvent=solvent, ensemble=ensemble,
            temperature=temperature, timestep_fs=timestep_fs,
            duration_ps=duration_ps, ph=ph, padding_nm=padding_nm,
            ionic_molar=ionic_molar, seed=seed, equil_ps=equil_ps,
            min_steps=min_steps, max_steps=max_steps,
            report_frames=report_frames, disulfides=disulfides)
    except Exception as exc:
        return {"ok": False, "message": f"❌ 分子动力学模拟失败：{exc}"}
    finally:
        _SIM_LOCK.release()


def _simulate_core(structure: dict, forcefield: str = "AMBER ff14SB",
                   solvent: str = "implicit", ensemble: str = "NVT",
                   temperature: float = DEFAULT_TEMPERATURE,
                   timestep_fs: float = DEFAULT_TIMESTEP_FS,
                   duration_ps: float = DEFAULT_DURATION_PS,
                   ph: float = 7.0, padding_nm: float = 1.1,
                   ionic_molar: float = 0.15, seed: int = 42,
                   equil_ps: float = DEFAULT_EQUIL_PS,
                   min_steps: int = 200, max_steps: int = MAX_STEPS,
                   report_frames: int = 200,
                   disulfides: Optional[Sequence[Sequence[int]]] = None) -> Dict[str, object]:
    """分子动力学模拟主流程（由 :func:`simulate` 串行化调用）。"""
    _require_openmm()
    if not structure or not structure.get("residues"):
        return {"ok": False, "message": "⚠️ 请先预测结构"}
    temperature = float(min(MAX_TEMPERATURE, max(MIN_TEMPERATURE, float(temperature))))
    timestep_fs = float(min(MAX_TIMESTEP_FS, max(MIN_TIMESTEP_FS, float(timestep_fs))))
    duration_ps = float(min(MAX_DURATION_PS, max(0.1, float(duration_ps))))
    if ensemble.upper() == "NPT" and solvent != "explicit":
        return {"ok": False,
                "message": "⚠️ NPT 系综需要周期性水盒，请选择「显式溶剂 (TIP3P)」"}

    steps = int(round(duration_ps * 1000.0 / timestep_fs))
    steps = max(int(min_steps), min(int(max_steps), steps))
    duration_ps = steps * timestep_fs / 1000.0

    t0 = time.time()
    bundle = _build_system(structure, forcefield, solvent, ph=ph,
                           padding_nm=padding_nm, ionic_molar=ionic_molar,
                           temperature=temperature,
                           disulfides=disulfides)
    platform_name = _pick_platform()
    integrator = openmm.LangevinMiddleIntegrator(
        temperature * unit.kelvin, 1.0 / unit.picosecond,
        timestep_fs * unit.femtosecond)
    try:
        platform = openmm.Platform.getPlatformByName(platform_name)
        context = openmm.Context(bundle.system, integrator, platform,
                                 _platform_props(platform.getName()))
    except Exception:
        context = openmm.Context(bundle.system, integrator)
        platform_name = "默认平台"
    bundle.context = context
    context.setPositions(bundle.positions)

    # 能量最小化作为起点：先用自研最速下降逐步释放初始应变，
    # 再交给 OpenMM 的 L-BFGS 收尾（直接用 L-BFGS 处理高应变结构易产生 NaN）。
    t_min = time.time()
    contact_pairs = _build_contact_pairs(bundle, bundle.positions)
    _, _hist, _iters, _ok = _steepest_descent(
        context, bundle.positions, max_iter=200, tol=10.0,
        contact_pairs=contact_pairs)
    try:
        openmm.LocalEnergyMinimizer.minimize(
            context, tolerance=5 * unit.kilojoule_per_mole / unit.nanometer,
            maxIterations=2000)
    except Exception as exc:
        raise RuntimeError(f"能量最小化失败（坐标出现数值异常）：{exc}") from exc
    _chk = context.getState(getPositions=True).getPositions()
    if not np.all(np.isfinite(np.asarray(
            _chk.value_in_unit(unit.nanometer), dtype=float))):
        raise RuntimeError("能量最小化后坐标出现 NaN/Inf，"
                           "请检查结构是否存在严重原子重叠或改用隐式溶剂")
    minimize_time = time.time() - t_min
    e_min = context.getState(getEnergy=True).getPotentialEnergy() \
        .value_in_unit(unit.kilojoule_per_mole)
    context.setVelocitiesToTemperature(temperature * unit.kelvin, int(seed))

    # 采样间隔
    stride = max(1, steps // max(2, int(report_frames)))
    frames: List[np.ndarray] = []
    energies: List[float] = []
    temps: List[float] = []
    times: List[float] = []
    hbonds: List[int] = []
    prot_idx = np.asarray(bundle.protein_indices, dtype=int)
    ca_idx = np.asarray(bundle.ca_indices, dtype=int)

    def snapshot(t_ps: float) -> None:
        st = context.getState(getPositions=True, getEnergy=True, getVelocities=True)
        pos = np.array(st.getPositions().value_in_unit(unit.angstrom), dtype=float)
        frames.append(pos[prot_idx].copy())
        energies.append(st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
        # 温度 = 2KE / (N_dof · k_B)，N_dof = 3N − 约束数
        n_atoms = bundle.system.getNumParticles()
        ke = st.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole)
        dof = max(1, 3 * n_atoms - bundle.system.getNumConstraints())
        temps.append(2.0 * ke / (dof * 0.008314462618))
        times.append(float(t_ps))
        hbonds.append(_count_hbonds(pos, bundle.donors, bundle.acceptors))

    # 平衡阶段：消除初始结构的残余应变与能量漂移，不计入正式分析。
    #
    # 背景：能量最小化会把结构压入较深的能量阱（GB 隐式溶剂下尤为明显），
    # 动力学初期势能快速回升，这部分能量来自动能，导致瞬时温度先明显低于
    # 目标值（实测约 240 K），需要数 ps 才能被 Langevin 恒温器拉回目标温度。
    # 因此这里采用「自适应平衡」：以 0.5 ps 为块统计块平均温度，
    # 先跑满用户请求的平衡时长；若滑动窗口平均温度仍偏离目标超过容差，
    # 则自动续延平衡，直到温度收敛或达到续延上限。
    t_md = time.time()
    equil_target_ps = float(equil_ps)
    equil_steps = max(0, int(round(equil_target_ps * 1000.0 / timestep_fs)))
    # 自动续延上限：至少给 20 ps 预算，但不超过全局硬上限
    auto_equil_cap_ps = min(MAX_EQUIL_PS, max(equil_target_ps * 4.0, 20.0))
    max_equil_steps = min(int(round(auto_equil_cap_ps * 1000.0 / timestep_fs)),
                          int(max_steps))
    block_steps = max(1, int(round(EQUIL_BLOCK_PS * 1000.0 / timestep_fs)))
    dof_total = max(1, 3 * bundle.system.getNumParticles()
                    - bundle.system.getNumConstraints())

    def _instant_temp() -> float:
        """当前瞬时温度（K）。"""
        ke = context.getState(getEnergy=True, getVelocities=True) \
            .getKineticEnergy().value_in_unit(unit.kilojoule_per_mole)
        return 2.0 * ke / (dof_total * 0.008314462618)

    block_means: List[float] = []
    equil_temp_series: List[Tuple[float, float]] = []
    equil_converged = False
    done_eq = 0
    while done_eq < max_equil_steps:
        chunk = min(block_steps, max_equil_steps - done_eq)
        # 块内多点采样求平均：单点瞬时温度涨落大，块平均才稳定
        sub = max(1, chunk // 8)
        acc: List[float] = []
        for _ in range(chunk // sub):
            integrator.step(sub)
            done_eq += sub
            acc.append(_instant_temp())
        if chunk % sub:
            integrator.step(chunk % sub)
            done_eq += chunk % sub
            acc.append(_instant_temp())
        block_mean = float(np.mean(acc)) if acc else _instant_temp()
        block_means.append(block_mean)
        equil_temp_series.append((done_eq * timestep_fs / 1000.0, block_mean))
        # 收敛判据（需同时满足）：
        #   ① 已跑满用户请求的平衡时长；
        #   ② 最近两个滑动窗口的平均温度都在目标容差内（说明已稳定而非仍在爬升）；
        #   ③ 末块温度也在容差内。
        if (done_eq >= equil_steps
                and len(block_means) >= 2 * EQUIL_WINDOW_BLOCKS):
            win_now = float(np.mean(block_means[-EQUIL_WINDOW_BLOCKS:]))
            win_prev = float(np.mean(block_means[-2 * EQUIL_WINDOW_BLOCKS:
                                                -EQUIL_WINDOW_BLOCKS]))
            t_last = block_means[-1]
            if (abs(win_now - temperature) <= EQUIL_TOL_RATIO * temperature
                    and abs(win_prev - temperature) <= EQUIL_TOL_RATIO * temperature
                    and abs(t_last - temperature) <= EQUIL_TOL_RATIO * temperature):
                equil_converged = True
                break
    equil_time = time.time() - t_md

    # 平衡末温度：取滑动窗口平均（代表稳定水平），而非单点瞬时值
    window = block_means[-EQUIL_WINDOW_BLOCKS:]
    equil_temperature = float(np.mean(window)) if window else _instant_temp()
    warnings: List[str] = list(bundle.warnings)
    actual_equil_ps = done_eq * timestep_fs / 1000.0
    if equil_converged:
        if actual_equil_ps > equil_target_ps + 1e-6:
            warnings.append(
                f"平衡期已自动延长至 {actual_equil_ps:.1f} ps"
                f"（原设定 {equil_target_ps:.1f} ps），"
                f"温度收敛于 {equil_temperature:.0f} K（目标 {temperature:.0f} K）")
    else:
        warnings.append(
            f"平衡期已达上限 {actual_equil_ps:.1f} ps，"
            f"温度仍未收敛（平衡末 {equil_temperature:.0f} K，目标 {temperature:.0f} K）；"
            f"建议延长平衡时长或降低采样阶段的统计波动")

    # 正式采样阶段
    t_sample = time.time()
    snapshot(0.0)
    done = 0
    while done < steps:
        chunk = min(stride, steps - done)
        integrator.step(chunk)
        done += chunk
        snapshot(done * timestep_fs / 1000.0)
    md_time = time.time() - t_md
    sample_time = time.time() - t_sample

    final_state = context.getState(getPositions=True)
    refined = _write_back_positions(structure, bundle,
                                     final_state.getPositions())
    trajectory = _build_trajectory_pdb(bundle, frames)
    try:
        del context
        bundle.context = None
    except Exception:
        pass

    # ---- 分析 ----
    frames_arr = np.asarray(frames, dtype=float)      # (n_frames, n_protein, 3)
    n_frames = frames_arr.shape[0]
    ca_local = []
    if ca_idx.size:
        pos2prot = {int(g): i for i, g in enumerate(prot_idx)}
        for g in ca_idx:
            gi = int(g)
            if gi in pos2prot:
                ca_local.append(pos2prot[gi])
    ca_local_arr = np.asarray(ca_local, dtype=int)

    rmsd_series: List[Tuple[float, float]] = []
    if ca_local_arr.size >= 3:
        ref = frames_arr[0][ca_local_arr]
        for i in range(n_frames):
            cur = frames_arr[i][ca_local_arr]
            aligned = _align_to(ref, cur)
            rmsd_series.append((times[i], float(np.sqrt(np.mean(np.sum(
                (aligned - ref) ** 2, axis=1))))))
    else:
        for i in range(n_frames):
            rmsd_series.append((times[i], 0.0))

    # RMSF：用 CA 求得的刚体变换作用于全部蛋白原子，再算逐原子涨落
    rmsf: List[Tuple[int, str, float]] = []
    if n_frames >= 2 and ca_local_arr.size >= 3:
        ref_ca = frames_arr[0][ca_local_arr]
        aligned = np.stack([_align_to(ref_ca, f[ca_local_arr]) for f in frames_arr])
        # 由 CA 对齐结果反推作用于全蛋白的旋转/平移
        full_aligned = np.stack([_apply_ca_transform(f, ref_ca, f[ca_local_arr])
                                 for f in frames_arr])
        mean_xyz = full_aligned.mean(axis=0)
        fluct = np.sqrt(np.mean(np.sum((full_aligned - mean_xyz) ** 2, axis=2), axis=0))
        pos_map = {int(g): i for i, g in enumerate(prot_idx)}
        for ordinal, grp in bundle.residue_groups:
            vals = [float(fluct[pos_map[int(g)]]) for g in grp
                    if int(g) in pos_map]
            if not vals:
                continue
            # 残基号与残基名沿用 PDB 编号口径，与轨迹 PDB、输入 PDB 保持一致
            res_num, res_name = bundle.residue_pdb_info[ordinal]
            rmsf.append((int(res_num), str(res_name), float(np.mean(vals))))
    else:
        rmsf = []

    rg_series = [(times[i], _radius_of_gyration(frames_arr[i]))
                 for i in range(n_frames)]

    e_arr = np.asarray(energies, dtype=float)
    t_arr = np.asarray(temps, dtype=float)

    result: Dict[str, object] = {
        "ok": True,
        "mode": "simulate",
        "message": (f"✅ MD 模拟完成：{duration_ps:.1f} ps / {steps} 步"
                    f"（{ensemble.upper()}，{temperature:.0f} K，{timestep_fs:.1f} fs）"),
        "forcefield": forcefield,
        "solvent": solvent,
        "ensemble": ensemble.upper(),
        "temperature": temperature,
        "timestep_fs": timestep_fs,
        "duration_ps": duration_ps,
        "steps": steps,
        "equil_ps": round(actual_equil_ps, 3),
        "equil_ps_requested": round(equil_target_ps, 3),
        "equil_converged": bool(equil_converged),
        "equil_temperature": round(float(equil_temperature), 2),
        "equil_temp_series": [[round(float(t), 4), round(float(v), 2)]
                               for t, v in equil_temp_series],
        "seed": int(seed),
        "platform": platform_name,
        "n_atoms": int(bundle.system.getNumParticles()),
        "n_residues": len(bundle.residue_groups),
        "elapsed": round(time.time() - t0, 2),
        "minimize_time": round(minimize_time, 2),
        "equil_time": round(equil_time, 2),
        "sample_time": round(sample_time, 2),
        "md_time": round(md_time, 2),
        "energy_minimized": round(float(e_min), 3),
        "energy_initial": round(float(e_arr[0]), 3),
        "energy_final": round(float(e_arr[-1]), 3),
        "energy_mean": round(float(e_arr.mean()), 3),
        "temperature_mean": round(float(t_arr.mean()), 2),
        "temperature_std": round(float(t_arr.std()), 2),
        "temperature_series": [[round(float(times[i]), 4), round(float(t_arr[i]), 2)]
                               for i in range(len(times))],
        "rmsd_series": [[round(float(t), 4), round(float(v), 4)]
                         for t, v in rmsd_series],
        "rmsd_final": round(rmsd_series[-1][1], 4) if rmsd_series else 0.0,
        "rmsf": [[int(i), str(n), round(float(v), 4)] for i, n, v in rmsf],
        "rg_series": [[round(float(t), 4), round(float(v), 4)]
                      for t, v in rg_series],
        "rg_mean": round(float(np.mean([v for _t, v in rg_series])), 4)
        if rg_series else 0.0,
        "hbond_series": [[round(float(t), 4), int(c)] for t, c in zip(times, hbonds)],
        "hbond_mean": round(float(np.mean(hbonds)), 2) if hbonds else 0.0,
        "hbond_final": int(hbonds[-1]) if hbonds else 0,
        "structure": refined,
        "trajectory_pdb": trajectory,
        "warnings": warnings,
    }
    return result


def _build_trajectory_pdb(bundle: _SystemBundle,
                          frames: Sequence[np.ndarray]) -> str:
    """把蛋白重原子轨迹写成多模型 PDB 文本。

    列位严格遵循 PDB v3 规范（与 ``structure_to_pdb`` 完全一致）：
    7-11 序号 / 13-16 原子名 / 18-20 残基名 / 22 链 / 23-26 残基号 /
    31-54 坐标 / 55-66 占位率与温度因子 / 77-78 元素符号 / 79-80 电荷，
    每行恰好 80 列。

    另外：
    - 残基号与残基名取自 ``bundle.residue_pdb_info``（即输入 PDB 的编号体系），
      轨迹才能与输入 PDB 逐原子对齐；
    - 每个 MODEL 内序号从 1 重新计数（与 OpenMM 写出的多模型 PDB 一致）；
    - MODEL 内以 TER 记录收尾，链信息才完整。
    """
    if not frames:
        return ""
    # 蛋白原子索引 -> (PDB 残基号, 残基名, 原子名)
    info: Dict[int, Tuple[int, str, str]] = {}
    for ordinal, atom_name, idx in bundle.atom_map:
        res_num, res_name = bundle.residue_pdb_info[ordinal]
        info[idx] = (int(res_num), str(res_name), atom_name)
    lines: List[str] = []
    for model, frame in enumerate(frames):
        lines.append("MODEL     %4d" % (model + 1))
        serial = 1
        last: Tuple[int, str] = (1, "UNK")
        for i, idx in enumerate(bundle.protein_indices):
            res_num, res_name, atom_name = info.get(idx, (1, "UNK", "C"))
            x, y, z = frame[i]
            lines.append(_atom_record(serial, atom_name, res_name, "A",
                                      res_num, (x, y, z),
                                      _element_of(atom_name)))
            last = (res_num, res_name)
            serial += 1
        lines.append(_ter_record(serial, last[1], "A", last[0]))
        lines.append("ENDMDL")
    lines.append("END")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 结果格式化
# ---------------------------------------------------------------------------
def md_report(result: Dict[str, object]) -> Dict[str, object]:
    """把模拟结果整理为可序列化的报告字典。"""
    if not result or not result.get("ok"):
        return {"ok": False, "message": (result or {}).get("message", "无结果")}
    out = {k: v for k, v in result.items() if k != "structure"}
    out["ok"] = True
    return out


def md_markdown(result: Dict[str, object]) -> str:
    """生成中文 Markdown 形式的模拟结果说明。"""
    if not result or not result.get("ok"):
        return str((result or {}).get("message", "⚠️ 无可用结果"))
    mode = result.get("mode", "simulate")
    lines: List[str] = []
    if mode == "minimize":
        lines.append("### 能量最小化结果")
        lines.append("")
        lines.append(f"- 力场：{result.get('forcefield')}　"
                     f"溶剂：{_SOLVENT_LABELS.get(result.get('solvent'), result.get('solvent'))}")
        lines.append(f"- 初始能量：**{result.get('energy_initial')} kJ/mol**")
        lines.append(f"- 最小化后能量：**{result.get('energy_final')} kJ/mol**")
        lines.append(f"- 最速下降迭代：{result.get('sd_iterations')} 步　"
                     f"收敛：{'是' if result.get('converged') else '否'}")
        lines.append(f"- 耗时：{result.get('elapsed')} s　平台：{result.get('platform')}")
        return "\n".join(lines)

    lines.append("### 分子动力学模拟结果")
    lines.append("")
    lines.append(f"- 力场：{result.get('forcefield')}　"
                 f"溶剂：{_SOLVENT_LABELS.get(result.get('solvent'), result.get('solvent'))}")
    lines.append(f"- 系综：{result.get('ensemble')}　温度：{result.get('temperature')} K"
                 f"（实测 {result.get('temperature_mean')} ± {result.get('temperature_std')} K）")
    lines.append(f"- 时间步长：{result.get('timestep_fs')} fs　"
                 f"时长：{result.get('duration_ps')} ps（{result.get('steps')} 步）")
    lines.append(f"- 平衡阶段：{result.get('equil_ps')} ps（用于消除初始应变，不计入分析）"
                 f"　温度收敛：{'是' if result.get('equil_converged') else '否'}"
                 f"（平衡末 {result.get('equil_temperature')} K）")
    lines.append(f"- 体系规模：{result.get('n_atoms')} 原子 / {result.get('n_residues')} 残基")
    lines.append(f"- 平台：{result.get('platform')}　最小化 {result.get('minimize_time')} s"
                 f"　平衡 {result.get('equil_time')} s　采样 {result.get('sample_time')} s")
    lines.append("")
    lines.append("**能量与结构指标**")
    lines.append("")
    lines.append(f"- 势能：{result.get('energy_initial')} → {result.get('energy_final')} kJ/mol"
                 f"（均值 {result.get('energy_mean')}）")
    lines.append(f"- CA-RMSD：终值 {result.get('rmsd_final')} Å")
    lines.append(f"- 回转半径 Rg：均值 {result.get('rg_mean')} Å")
    lines.append(f"- 氢键数：均值 {result.get('hbond_mean')}，终值 {result.get('hbond_final')}")
    warns = result.get("warnings") or []
    if warns:
        lines.append("")
        lines.append("**注意事项**")
        lines.append("")
        for w in warns:
            lines.append(f"- ⚠️ {w}")
    return "\n".join(lines)
