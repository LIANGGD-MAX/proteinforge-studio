# -*- coding: utf-8 -*-
"""二级结构预测精度基准测试（Chou-Fasman vs 结构参考标注）。

原理
----
用 ``geometry.secondary_structure_guess``（纯序列的 Chou-Fasman 预测）去比对
「真实」二级结构，统计一致率。本脚本使用两套互相独立的参考标注：

**参考 A —— PDB 作者标注**
    直接读 PDB 文件的 ``HELIX`` / ``SHEET`` 记录，即解结构作者给出的
    二级结构注释。口径：
    - ``SHEET`` 记录的**所有** strand 都记作 E（同一条折叠的各条链都是 β 链）；
    - ``HELIX`` 记录按 helix class 区分：class 1（右旋 α）记作 H，
      class 2/3/5（3₁₀、π 螺旋）以及无法判定的旧格式记录记作 C；
    - 其余残基记作 C。
    局限：作者标注的粒度与 DSSP 不完全一致（尤其是旧格式条目）。

**参考 B —— 坐标 φ/ψ 二态判定**
    由实验坐标直接计算主链 φ/ψ 角，按 Ramachandran 区域判 H/E/C：
    - H：φ∈[-160,-20] 且 ψ∈[-120,50]
    - E：φ∈[-180,-40] 且 ψ∈[90,180]
    - 其余：C
    这一参考完全独立于序列预测，且不依赖任何外部注释文件，
    因此作为主要指标；参考 A 作为交叉校验一并给出。

统计指标
--------
- **Q3**：三态一致率（H/E/C 三类均需算对）
- **Q2**：二态一致率（螺旋 vs 非螺旋）
- 各类的精确率 / 召回率

用法::

    python tests/benchmark_secondary_structure.py            # 默认一组结构
    python tests/benchmark_secondary_structure.py 1CRN 1UBQ

需要网络（从 RCSB 下载 PDB）。
"""

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import requests

from proteinforge import amino_acids as AA
from proteinforge import geometry as GEO
from proteinforge import structure_prediction as SP

# 覆盖不同折叠类型：α（1UBQ）、β（1SHG）、αβ（1CRN、1E0L）、
# 丝氨酸蛋白酶（1BTA）、大结构（1A3N、1MBO）
DEFAULT_PIDS = ["1CRN", "1UBQ", "1SHG", "1E0L", "1BTA", "1A3N", "1MBO"]
UA = {"User-Agent": "ProteinForgeStudio/1.0 (research use)"}
THREE2ONE = {v.three: k for k, v in AA.AA_BY_CODE.items()}


# ---------------------------------------------------------------------------
# PDB 下载与基础解析
# ---------------------------------------------------------------------------
def fetch_pdb_text(pdb_id: str) -> str:
    url = "https://files.rcsb.org/download/%s.pdb" % pdb_id.upper()
    r = requests.get(url, timeout=60, headers=UA)
    r.raise_for_status()
    return r.text


def chain_residues(pdb_text: str, chain: str = "A"):
    """返回 [(残基号, 单字母码, 原子字典)]，按残基号升序。

    复用 ``structure_prediction`` 的解析（已处理 MODEL 约定与插入码）。
    """
    resnames = SP.parse_pdb_resnames(pdb_text, chain)
    atoms = SP.parse_pdb_atoms(pdb_text, chain)
    out = []
    for num in sorted(resnames):
        one = THREE2ONE.get(resnames[num].upper())
        if not one:
            continue
        out.append((num, one, atoms[num]))
    return out


# ---------------------------------------------------------------------------
# 参考 A：PDB 作者标注（HELIX / SHEET）
# ---------------------------------------------------------------------------
def _helix_class(line: str):
    """读取 HELIX 记录的 helix class（第 39-40 列，即 0-based 38:40）。

    早期（1994 年前）提交的条目里注释会挤占 class 字段，此时该字段读出的
    数字不可信。此类条目的螺旋类型写在紧随其后的注释文本里（``13/10`` 表示
    3₁₀ 螺旋），据此回退判断。
    """
    tail = line[37:52].upper()
    if "3/10" in tail or "3-10" in tail:
        return 5
    raw = line[38:40].strip()
    try:
        cls = int(raw)
    except ValueError:
        return None
    return cls if 1 <= cls <= 10 else None


def parse_pdb_annotations(pdb_text: str, chain: str = "A") -> dict:
    """解析 HELIX / SHEET 记录，返回 {残基号: "H"/"E"/"C"}。

    列位（PDB v3.3 规范，0-based 下标）：
      HELIX：起始残基名 15-17 / 起始链 19 / 起始残基号 21-24 /
              结束残基名 27-29 / 结束链 31 / 结束残基号 33-36 / class 38-39
      SHEET：起始残基名 17-19 / 起始链 21 / 起始残基号 22-25 /
              结束残基名 28-30 / 结束链 32 / 结束残基号 33-36
    """
    ann = {}

    for line in pdb_text.splitlines():
        if not line.startswith("HELIX"):
            continue
        try:
            init_chain = line[19]
            end_chain = line[31]
            init_num = int(line[21:25])
            end_num = int(line[33:37])
        except (ValueError, IndexError):
            continue
        if init_chain != chain or end_chain != chain:
            continue
        cls = _helix_class(line)
        # class 1 = 右旋 α 螺旋 → H；class 2/3/5 = 3₁₀ / π 螺旋 → 归入 C
        state = "H" if cls == 1 else "C"
        for num in range(init_num, end_num + 1):
            ann[num] = state

    for line in pdb_text.splitlines():
        if not line.startswith("SHEET"):
            continue
        try:
            init_chain = line[21]
            end_chain = line[32]
            init_num = int(line[22:26])
            end_num = int(line[33:37])
        except (ValueError, IndexError):
            continue
        if init_chain != chain or end_chain != chain:
            continue
        # 同一折叠的每一条 strand 都是 β 链，全部记作 E
        for num in range(init_num, end_num + 1):
            if ann.get(num) == "H":
                continue
            ann[num] = "E"

    return ann


# ---------------------------------------------------------------------------
# 参考 B：坐标 φ/ψ 判定
# ---------------------------------------------------------------------------
def _phi_psi(residues):
    """逐残基计算 φ/ψ（度）。φ_i = t(C_{i-1}, N_i, CA_i, C_i)，ψ_i = t(N_i, CA_i, C_i, N_{i+1})。"""
    res = []
    for i, (num, _one, atoms) in enumerate(residues):
        phi = psi = None
        if i >= 1:
            p = residues[i - 1][2]
            if "C" in p and all(k in atoms for k in ("N", "CA", "C")):
                phi = GEO.torsion_angle(p["C"], atoms["N"], atoms["CA"], atoms["C"])
        if i + 1 < len(residues):
            nxt = residues[i + 1][2]
            if all(k in atoms for k in ("N", "CA", "C")) and "N" in nxt:
                psi = GEO.torsion_angle(atoms["N"], atoms["CA"], atoms["C"], nxt["N"])
        res.append((num, phi, psi))
    return res


def ramachandran_state(phi, psi):
    """按 Ramachandran 区域给出 H / E / C。"""
    if phi is None or psi is None:
        return "C"
    if -160.0 <= phi <= -20.0 and -120.0 <= psi <= 50.0:
        return "H"
    if -180.0 <= phi <= -40.0 and 90.0 <= psi <= 180.0:
        return "E"
    return "C"


def reference_from_coords(residues):
    """参考 B：{残基号: "H"/"E"/"C"}。"""
    ann = {}
    for num, phi, psi in _phi_psi(residues):
        ann[num] = ramachandran_state(phi, psi)
    return ann


# ---------------------------------------------------------------------------
# 统计
# ---------------------------------------------------------------------------
def score(pairs):
    """pairs: [(参考, 预测)] → 统计量字典。"""
    total = len(pairs)
    q3 = sum(1 for r, p in pairs if r == p) / total if total else 0.0
    q2 = sum(1 for r, p in pairs if (r == "H") == (p == "H")) / total if total else 0.0
    per = {}
    for cls in ("H", "E", "C"):
        tp = sum(1 for r, p in pairs if r == cls and p == cls)
        fp = sum(1 for r, p in pairs if r != cls and p == cls)
        fn = sum(1 for r, p in pairs if r == cls and p != cls)
        per[cls] = {
            "tp": tp, "fp": fp, "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else float("nan"),
            "recall": tp / (tp + fn) if tp + fn else float("nan"),
            "n_ref": tp + fn,
        }
    return {"n": total, "q3": q3, "q2": q2, "per": per}


def fmt_per(per: dict) -> str:
    parts = []
    for cls in ("H", "E", "C"):
        d = per[cls]
        parts.append("%s P=%.2f R=%.2f" % (cls, d["precision"], d["recall"]))
    return "  ".join(parts)


def fmt_per_with_n(per: dict) -> str:
    parts = []
    for cls in ("H", "E", "C"):
        d = per[cls]
        parts.append("%s(n=%d) P=%.2f R=%.2f" % (cls, d["n_ref"], d["precision"], d["recall"]))
    return "  ".join(parts)


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def run(pids=None):
    pids = pids or DEFAULT_PIDS
    pairs_a, pairs_b = [], []
    print("条目     残基数   参考A(作者标注)              参考B(坐标φ/ψ)")
    print("%-8s %-7s %-8s %-8s %-8s %-8s %s" % (
        "", "", "Q3", "Q2", "Q3", "Q2", "参考B 各类 P/R"))
    print("-" * 88)
    for pid in pids:
        try:
            text = fetch_pdb_text(pid)
        except Exception as exc:
            print("%-8s 下载失败：%s" % (pid, exc))
            continue
        residues = chain_residues(text)
        if not residues:
            print("%-8s 未解析到残基，跳过" % pid)
            continue
        seq = "".join(one for _, one, _ in residues)
        pred = GEO.secondary_structure_guess(seq)
        if len(pred) != len(residues):
            print("%-8s 预测长度不一致，跳过" % pid)
            continue
        ann_a = parse_pdb_annotations(text)
        ann_b = reference_from_coords(residues)
        pa, pb = [], []
        for (num, _one, _atoms), p in zip(residues, pred):
            pa.append((ann_a.get(num, "C"), p))
            pb.append((ann_b.get(num, "C"), p))
        sa, sb = score(pa), score(pb)
        pairs_a.extend(pa)
        pairs_b.extend(pb)
        print("%-8s %-7d %-8.3f %-8.3f %-8.3f %-8.3f %s" % (
            pid, sa["n"], sa["q3"], sa["q2"], sb["q3"], sb["q2"], fmt_per(sb["per"])))

    if not pairs_a:
        print("没有可用结构，测试未执行。")
        return 1

    ta, tb = score(pairs_a), score(pairs_b)
    print("-" * 88)
    print("合计残基数 = %d" % ta["n"])
    print("参考A（PDB 作者标注）：Q3 = %.4f   Q2 = %.4f" % (ta["q3"], ta["q2"]))
    print("        各类：%s" % fmt_per_with_n(ta["per"]))
    print("参考B（坐标 φ/ψ 判定）：Q3 = %.4f   Q2 = %.4f" % (tb["q3"], tb["q2"]))
    print("        各类：%s" % fmt_per_with_n(tb["per"]))
    print()
    print("参照：单序列二级结构预测方法的三态一致率（Q3）通常在 0.50~0.65；")
    print("      Chou-Fasman 属早期方法，通常处于该区间下沿。")
    print("结论：本项目二级结构预测为「粗略参考级」，")
    print("      其结果仅用于生成骨架的理想几何，不作为结构真实性依据。")
    return 0


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    sys.exit(run(args or None))
