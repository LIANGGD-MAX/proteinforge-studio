# -*- coding: utf-8 -*-
"""结构获取精度基准：三级降级链各级的实际收益。

要回答的问题
------------
README「后续路线」写的是：*对比 AlphaFold/ESMFold 的 pLDDT/RMSD，衡量
「三级降级链」各级的实际收益*。具体拆成三问：

1. **pLDDT 是否真的预测了精度？** 把 AlphaFold DB 模型的 pLDDT 按置信度
   分档（very high / confident / low / very low），统计每一档的实际 Cα
   偏差。若 pLDDT 与实际偏差无单调关系，说明它不能作为本项目的置信度代理。
2. **降级链每一级到底差多少？** 对同一条蛋白，分别走
   - 第 1 级：AlphaFold DB 模型复用（同源建模）
   - 第 2 级：PDB 实验结构模板建模（同源实验结构搬运）
   - 第 3 级：本地理想几何近似
   三条路径各自产出的结构，与实验结构的真实 Cα 坐标比 RMSD。
   这直接量化了「从一级降到二级、再降到三级」的精度代价。
3. **搬运本身是否无损？** 模板坐标搬到查询序列上的偏差应接近 0；
   这项是降级链的精度前提，出错则上面所有数字都无意义。

ESMFold 说明
------------
本机无法运行 ESMFold：``esm`` 包未安装、HuggingFace 的
``Efacebook/esmfold_v1`` 权重返回 403、torch 为 CPU-only 版本。
因此本基准只覆盖 AlphaFold DB 一侧，**不包含 ESMFold 对照**，
输出中会显式标注该项缺失，不做任何推测性填数。

用法::

    python tests/benchmark_structure_accuracy.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from proteinforge import structure_prediction as SP

# 基准集：覆盖小/中型、含二硫键、含血红素、含柔性环区的蛋白。
# 每个条目都用 PDB 实验结构作为真值。
CASES = [
    ("1CRN", "Crambin", "46 残基三硫键小蛋白"),
    ("1UBQ", "泛素", "76 残基经典折叠"),
    ("1E0L", "PDZ 结构域", "柔性环区"),
    ("1SHG", "SH3 结构域", "含多段 SIFTS 对齐"),
    ("1TIM", " TIM 桶", "auth 编号跳号"),
    ("1AKI", "溶菌酶", "含二硫键"),
    ("2TRX", "硫氧还蛋白", "含 CXXC 活性位"),
    ("1A3N", "血红蛋白 α 链", "含血红素"),
]

# pLDDT 分档边界（AlphaFold 官方定义）
PLDDT_BINS = [
    ("very high", 90.0, 100.0),
    ("confident", 70.0, 90.0),
    ("low", 50.0, 70.0),
    ("very low", 0.0, 50.0),
]


def bin_of(plddt: float) -> str:
    for name, lo, hi in PLDDT_BINS:
        if lo <= plddt < hi:
            return name
    return "very low"


def _load_case(pdb_id):
    """取回条目的实验结构真值与实体元数据。"""
    info = SP._entity_info(f"{pdb_id}_1")
    if not info:
        return None
    pdb_text = SP._fetch_pdb(pdb_id)
    if not pdb_text:
        return None
    asym_ids = info.get("asym_ids") or []
    auth_asym, ent2auth = ("", {})
    if asym_ids:
        auth_asym, ent2auth = SP._entity_instance(pdb_id, asym_ids[0])
    chain = auth_asym or (info.get("auth_asym_ids") or ["A"])[0]
    atoms = SP.parse_pdb_atoms(pdb_text, chain=chain)
    resnames = SP.parse_pdb_resnames(pdb_text, chain=chain)
    if not atoms:
        return None
    if not ent2auth:
        obs_seq, resnums = SP._observed_seq_and_resnums(resnames)
        ent2auth = SP._map_by_alignment(info["sequence"], obs_seq, resnums)
    return {
        "info": info,
        "atoms": atoms,
        "resnames": resnames,
        "ent2auth": ent2auth,
        "chain": chain,
    }


def truth_ca(case):
    """真值 Cα 坐标与对应的实体序列位置(1-based)。"""
    info = case["info"]
    atoms = case["atoms"]
    ent2auth = case["ent2auth"]
    inv = {auth: ent for ent, auth in ent2auth.items()}
    pts, pos = [], []
    for auth in sorted(atoms):
        if "CA" not in atoms[auth]:
            continue
        ent = inv.get(auth)
        if ent is None:
            continue
        pts.append(atoms[auth]["CA"])
        pos.append(ent)
    return np.array(pts) if pts else None, pos


def ca_of_model(model, n_ref):
    """从产出的 structure 里取前 n_ref 个有 CA 的残基坐标。"""
    pts = []
    for res in model.get("residues", [])[:n_ref]:
        atoms = res.get("atoms", {})
        if "CA" in atoms:
            pts.append(atoms["CA"])
    return np.array(pts) if pts else None


def main():
    print("=" * 78)
    print("结构获取精度基准 —— 三级降级链各级的实际收益")
    print("=" *78)
    print("ESMFold 对照：本机不可用（esm 包缺失 / HuggingFace 权重 403 / "
          "torch CPU-only），本基准仅覆盖 AlphaFold DB 一侧。")
    print()

    # ---- 第 1 部分：pLDDT 与实际 Cα 偏差的关系 ----
    print("-" * 78)
    print("[1] AlphaFold DB 模型：pLDDT 分档 vs 实际 Cα 偏差")
    print("-" * 78)
    print(f"{'条目':<8}{'配对残基':>8}{'整体RMSD':>10}{'分档':>14}"
          f"{'平均偏差':>10}{'最大偏差':>10}")

    plddt_rows = []
    bin_acc = {name: {"n": 0, "sum": 0.0, "max": 0.0} for name, _, _ in PLDDT_BINS}
    all_dev = []

    for pdb_id, name_cn, note in CASES:
        try:
            case = _load_case(pdb_id)
            if not case:
                print(f"{pdb_id:<8} 跳过（结构或元数据获取失败）")
                continue
            info = case["info"]
            uniprot = info.get("uniprot")
            if not uniprot:
                print(f"{pdb_id:<8} 跳过（无 UniProt 映射，无法取 AFDB 模型）")
                continue
            af = SP._fetch_alphafold(uniprot)
            if not af or not af.get("pdbUrl"):
                print(f"{pdb_id:<8} 跳过（AFDB 无模型）")
                continue

            import requests
            txt = requests.get(af["pdbUrl"], timeout=60, headers=SP.UA).text
            chain = af.get("chainId") or "A"
            af_atoms = SP.parse_pdb_atoms(txt, chain=chain)
            af_plddt = SP._parse_plddt(txt, chain=chain)

            # 实验结构真值
            tpts, tpos = truth_ca(case)
            # AFDB 坐标按 UniProt 编号取；实体位置 → UniProt 编号
            ent2uni = SP._entity_to_uniprot_map(info.get("align_regions") or [])
            uni2ent = {u: e for e, u in ent2uni.items()}

            af_pts, af_pos, af_pl = [], [], []
            for ent in tpos:
                uni = ent2uni.get(ent)
                if uni is None or uni not in af_atoms or "CA" not in af_atoms[uni]:
                    continue
                p = af_plddt.get(uni)
                if p is None:
                    continue
                af_pts.append(af_atoms[uni]["CA"])
                af_pos.append(ent)
                af_pl.append(p)
            if len(af_pts) < 3:
                print(f"{pdb_id:<8} 跳过（AFDB 与实验结构配对残基不足）")
                continue

            # 实验结构按同一批实体位置取点，保证一一对应
            order = {p: i for i, p in enumerate(tpos)}
            exp_pts = np.array([tpts[order[p]] for p in af_pos])

            rmsd = SP.kabsch_rmsd(np.array(af_pts), exp_pts)
            # 叠合后逐残基偏差
            P = np.array(af_pts) - np.array(af_pts).mean(0)
            Q = exp_pts - exp_pts.mean(0)
            U, S, Vt = np.linalg.svd(P.T @ Q)
            d = np.sign(np.linalg.det(U @ Vt.T))
            Rot = U @ np.diag([1.0, 1.0, d]) @ Vt
            dev = np.linalg.norm(P @ Rot - Q, axis=1)

            for p, dv in zip(af_pl, dev):
                b = bin_of(p)
                bin_acc[b]["n"] += 1
                bin_acc[b]["sum"] += float(dv)
                bin_acc[b]["max"] = max(bin_acc[b]["max"], float(dv))
            all_dev.extend(dev.tolist())
            plddt_rows.append((pdb_id, len(af_pts), rmsd))

            print(f"{pdb_id:<8}{len(af_pts):>8}{rmsd:>10.3f}"
                  f"{'（全体）':>14}{dev.mean():>10.3f}{dev.max():>10.3f}")
        except Exception as exc:
            print(f"{pdb_id:<8} 失败：{type(exc).__name__} {exc}")

    print()
    print("pLDDT 分档汇总（全部条目合并）：")
    print(f"{'分档':<14}{'残基数':>8}{'平均Cα偏差(Å)':>16}{'最大(Å)':>10}")
    for name, _, _ in PLDDT_BINS:
        acc = bin_acc[name]
        if acc["n"]:
            print(f"{name:<14}{acc['n']:>8}{acc['sum'] / acc['n']:>16.3f}"
                  f"{acc['max']:>10.3f}")
        else:
            print(f"{name:<14}{0:>8}{'—':>16}{'—':>10}")
    if all_dev:
        arr = np.array(all_dev)
        print(f"\n全部配对残基：n={len(arr)}  平均偏差={arr.mean():.3f} Å  "
              f"中位数={np.median(arr):.3f} Å  P90={np.percentile(arr, 90):.3f} Å  "
              f"最大={arr.max():.3f} Å")
        frac_1a = float((arr < 1.0).mean())
        frac_2a = float((arr < 2.0).mean())
        print(f"偏差 < 1.0 Å 的残基占比 {frac_1a * 100:.1f}%；"
              f"< 2.0 Å 占比 {frac_2a * 100:.1f}%")

    # ---- 第 2 部分：三级降级链各级 vs 实验结构 ----
    print()
    print("-" * 78)
    print("[2] 三级降级链：各级产出结构 vs 实验结构真值（Cα RMSD，Å）")
    print("-" * 78)
    print("第1级=AlphaFold DB 模型复用  第2级=PDB 实验结构模板  "
          "第3级=本地理想几何近似")
    print("比较按「实体序列位置」对齐，只取各级与真值都有坐标的公共位置。")

    chain_rows = []
    for pdb_id, name_cn, note in CASES:
        try:
            case = _load_case(pdb_id)
            if not case:
                continue
            info = case["info"]
            seq = info["sequence"]
            atoms = case["atoms"]
            resnames = case["resnames"]
            ent2auth = case["ent2auth"]

            # 真值：实体位置 → Cα 坐标
            truth = {}
            for auth in sorted(atoms):
                if "CA" not in atoms[auth]:
                    continue
                for ent, a in ent2auth.items():
                    if a == auth:
                        truth[ent] = atoms[auth]["CA"]
                        break
            if len(truth) < 3:
                continue

            def compare(model):
                """按实体位置取公共坐标并算 RMSD。"""
                got = {}
                for ent, res in enumerate(model.get("residues", []), start=1):
                    ca = res.get("atoms", {}).get("CA")
                    if ca is not None:
                        got[ent] = ca
                common = sorted(set(got) & set(truth))
                if len(common) < 3:
                    return float("nan"), 0
                P = np.array([got[e] for e in common])
                Q = np.array([truth[e] for e in common])
                return SP.kabsch_rmsd(P, Q), len(common)

            blocks = SP.local_alignment(seq, seq)

            # 第 2 级：同一条目的实验结构作模板搬运
            m2 = SP._build_model_from_template(seq, atoms, resnames, blocks,
                                               None, ent2auth)
            r2, n2 = compare(m2)

            # 第 1 级：AFDB 模型作模板搬运
            r1, n1 = float("nan"), 0
            uniprot = info.get("uniprot")
            af = SP._fetch_alphafold(uniprot) if uniprot else None
            if af and af.get("pdbUrl"):
                import requests
                txt = requests.get(af["pdbUrl"], timeout=60, headers=SP.UA).text
                chain = af.get("chainId") or "A"
                af_atoms = SP.parse_pdb_atoms(txt, chain=chain)
                af_res = SP.parse_pdb_resnames(txt, chain=chain)
                ent2uni = SP._entity_to_uniprot_map(info.get("align_regions") or [])
                if af_atoms and ent2uni:
                    m1 = SP._build_model_from_template(seq, af_atoms, af_res, blocks,
                                                       None, ent2uni)
                    r1, n1 = compare(m1)

            # 第 3 级：本地理想几何近似
            m3 = SP._local_geometric_model(seq)
            r3, n3 = compare(m3)

            chain_rows.append((pdb_id, name_cn, r1, n1, r2, n2, r3, n3))
            def f(x):
                return f"{x:.3f}" if x == x else "n/a"
            print(f"{pdb_id:<8}{name_cn:<14}"
                  f"{f(r1):>9}{f(r2):>9}{f(r3):>9}   (公共位置 {n1}/{n2}/{n3})")
        except Exception as exc:
            print(f"{pdb_id:<8} 失败：{type(exc).__name__} {exc}")

    if chain_rows:
        print()
        print(f"{'条目':<8}{'蛋白':<14}{'L1 AFDB':>10}{'L2 PDB模板':>12}{'L3 本地几何':>14}")
        for pdb_id, name_cn, r1, n1, r2, n2, r3, n3 in chain_rows:
            def f(x):
                return f"{x:.3f}" if x == x else "n/a"
            print(f"{pdb_id:<8}{name_cn:<14}{f(r1):>10}{f(r2):>12}{f(r3):>14}")
        arr1 = np.array([r1 for _, _, r1, _, _, _, _, _ in chain_rows if r1 == r1])
        arr2 = np.array([r2 for _, _, _, _, r2, _, _, _ in chain_rows if r2 == r2])
        arr3 = np.array([r3 for _, _, _, _, _, _, r3, _ in chain_rows if r3 == r3])
        print()
        if len(arr1):
            print(f"第1级 AlphaFold DB      平均 RMSD = {arr1.mean():.3f} Å")
        if len(arr2):
            print(f"第2级 PDB 实验结构模板 平均 RMSD = {arr2.mean():.3f} Å")
        if len(arr3):
            print(f"第3级 本地理想几何      平均 RMSD = {arr3.mean():.3f} Å")

    print()
    print("-" * 78)
    print("[3] 搬运保真度自检（第 2 级的 RMSD 应接近 0）")
    print("-" * 78)
    if chain_rows:
        arr2 = np.array([r2 for _, _, _, _, r2, _, _, _ in chain_rows if r2 == r2])
        if len(arr2):
            print(f"第 2 级平均 RMSD = {arr2.mean():.4f} Å，"
                  f"最大 = {arr2.max():.4f} Å")
            ok = arr2.max() < 0.05
            print("结论：" + ("搬运无损，映射正确。" if ok else
                              "搬运存在系统性偏差，映射仍有问题。"))
    print()
    print("（第 2 级用的是条目自身的实验结构，所以它衡量的是「搬运是否无损」，"
          "不是预测精度；预测精度看第 1 级与 AFDB 的对比。）")


if __name__ == "__main__":
    main()
