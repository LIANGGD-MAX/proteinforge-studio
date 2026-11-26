# -*- coding: utf-8 -*-
"""能量函数判别力基准测试（Rosetta 式诱饵判别）。

原理
----
保持主链不动、随机旋转侧链生成同序列诱饵。真实天然构象是进化优化的结果，
其能量应系统性低于同序列的随机侧链构象。用「原生判优率」与 AUC 量化
能量函数的判别能力——这是 Rosetta 等成熟力场的标准验证手段。

用法::

    python tests/benchmark_decoy.py            # 默认 8 个结构
    python tests/benchmark_decoy.py 1CRN 1UBQ

需要网络（从 RCSB 下载 PDB）。默认每残基能量标定下，原生判优率应 ≥ 90%；
随机猜测为 50%。若判优率掉到 50% 附近，说明能量项或标定出了问题。
"""

import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from proteinforge import amino_acids as AA
from proteinforge import energy as EN
from proteinforge import structure_prediction as SP

THREE2ONE = {v.three: k for k, v in AA.AA_BY_CODE.items()}

# 覆盖不同折叠类型：α螺旋(1CRN 混合/1UBQ αβ)、β折叠(1SHG)、NMR(2PTL)、
# 锌结合(1E0L)、丝氨酸蛋白酶(1BTA)、大结构(1A3N/1MBO)
DEFAULT_PIDS = ["1CRN", "1UBQ", "1SHG", "2PTL", "1E0L", "1BTA", "1A3N", "1MBO"]
N_DECOYS = 12
MAX_ANGLE = 0.35          # 侧链绕 CA–CB 轴的随机旋转幅度（弧度）
MIN_RES, MAX_RES = 20, 200


def fetch_structure(pdb_id: str, chain: str = "A") -> dict:
    """下载并解析 PDB 条目为内部 structure dict。"""
    import requests
    url = "https://files.rcsb.org/download/%s.pdb" % pdb_id
    text = requests.get(url, timeout=60).text
    resnames = SP.parse_pdb_resnames(text, chain)
    atoms = SP.parse_pdb_atoms(text, chain)
    residues = []
    for num in sorted(resnames):
        one = THREE2ONE.get(resnames[num].upper(), "X")
        if one == "X":
            continue
        residues.append({"index": num, "resname": resnames[num], "code": one,
                         "atoms": {k: list(v) for k, v in atoms[num].items()}})
    return {"residues": residues,
            "sequence": "".join(r["code"] for r in residues)}


def _rotate(v, axis, angle):
    v = np.asarray(v, float)
    k = np.asarray(axis, float)
    k = k / (np.linalg.norm(k) + 1e-12)
    c, s = math.cos(angle), math.sin(angle)
    return v * c + np.cross(k, v) * s + k * np.dot(k, v) * (1 - c)


def perturb_sidechains(structure: dict, rng: random.Random,
                       max_angle: float = MAX_ANGLE) -> dict:
    """保持主链不动，随机旋转各残基侧链，生成同序列诱饵。"""
    out = json.loads(json.dumps(structure))
    backbone = {"N", "CA", "C", "O"}
    for res in out["residues"]:
        at = res["atoms"]
        if "CB" not in at or "CA" not in at:
            continue
        ca = np.asarray(at["CA"], float)
        cb = np.asarray(at["CB"], float)
        angle = rng.uniform(-max_angle, max_angle)
        for name in list(at):
            if name in backbone:
                continue
            at[name] = list(_rotate(np.asarray(at[name], float) - ca,
                                     cb - ca, angle) + ca)
    return out


def auc_lower_is_better(pos, neg) -> float:
    """AUC：正类（天然，能量应更低）排在负类（诱饵）之前的概率。

    1.0 = 完全正确排序；0.5 = 随机。
    """
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg],
                  key=lambda x: x[0])
    ranks = [0.0] * len(allv)
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1][0] == allv[i][0]:
            j += 1
        avg = (i + j) / 2.0 + 1
        for k in range(i, j + 1):
            ranks[k] = avg
        i = j + 1
    n_pos, n_neg = len(pos), len(neg)
    r_pos = sum(ranks[k] for k in range(len(allv)) if allv[k][1] == 1)
    u = r_pos - n_pos * (n_pos + 1) / 2.0
    # U 统计量给出的是「正类大于负类」的概率；此处正类应更小，故取反
    return 1.0 - u / (n_pos * n_neg)


def run(pids=None, n_decoys: int = N_DECOYS, seed: int = 2024):
    pids = pids or DEFAULT_PIDS
    rows = []
    print("%-7s %-7s %-11s %-11s %-12s %-8s %s" % (
        "条目", "残基数", "天然总能量", "诱饵均值", "原生更优", "AUC", "间隔(REU)"))
    print("-" * 84)
    for pid in pids:
        try:
            st = fetch_structure(pid)
        except Exception as exc:
            print("%-7s 下载失败：%s" % (pid, exc))
            continue
        n_res = len(st["residues"])
        if n_res < MIN_RES or n_res > MAX_RES:
            print("%-7s 残基数 %d 超出范围，跳过" % (pid, n_res))
            continue
        native = float(EN.total_energy(st)["total"])
        rng = random.Random(seed)
        decoys = [float(EN.total_energy(perturb_sidechains(st, rng))["total"])
                  for _ in range(n_decoys)]
        wins = sum(1 for v in decoys if native < v)
        auc = auc_lower_is_better([native] * len(decoys), decoys)
        gap = (sum(decoys) / len(decoys)) - native
        rows.append((pid, wins, n_decoys, auc))
        print("%-7s %-7d %-11.2f %-11.2f %-12s %-8.3f %+.2f" % (
            pid, n_res, native, sum(decoys) / len(decoys),
            "%d/%d" % (wins, len(decoys)), auc, gap))

    if not rows:
        print("没有可用的结构，测试未执行。")
        return 1
    total_win = sum(r[1] for r in rows)
    total_n = sum(r[2] for r in rows)
    mean_auc = sum(r[3] for r in rows) / len(rows)
    print("-" * 84)
    print("平均 AUC = %.3f    天然构象判优率 = %d/%d = %.1f%%" % (
        mean_auc, total_win, total_n, 100.0 * total_win / total_n))
    print("参考：随机猜测 = 50%；Rosetta 等成熟力场在同类侧链诱饵集上通常 > 90%")
    ok = total_win / total_n >= 0.90
    print("结论：%s" % ("通过（判优率 ≥ 90%）" if ok else "不通过（判优率低于 90%）"))
    return 0 if ok else 1


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    sys.exit(run(args or None))
