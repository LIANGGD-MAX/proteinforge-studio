# -*- coding: utf-8 -*-
"""模板坐标搬运映射的单元测试（离线，不依赖网络）。

背景
----
结构获取的三级降级链都要把「模板坐标」搬到「查询序列」上。搬运的定位依据是
局部比对块，比对目标是 RCSB 的**实体序列**（entity sequence）。而模板里的残基
编号却有两套完全不同的口径：

- PDB 实验结构：auth 残基编号（可能跳号、可能不从 1 开始）；
- AlphaFold DB 模型：UniProt 全长编号（与实体序列下标毫无关系）。

若把实体序列下标直接当残基编号用，坐标会整体错位一个残基（表现为恒定
约 3.8 Å 的 Cα 偏差，即 CA–CA 距离）。这些测试把三处映射逻辑固定下来。
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from proteinforge import structure_prediction as SP


def test_entity_to_uniprot_map_single_region():
    """单段 SIFTS 区域：实体位置 → UniProt 编号应逐段平移。"""
    regions = [{"entity_beg": 1, "length": 76, "uniprot_beg": 609}]
    m = SP._entity_to_uniprot_map(regions)
    assert len(m) == 76
    assert m[1] == 609 and m[76] == 684
    assert m[40] == 648


def test_entity_to_uniprot_map_multi_region():
    """多段区域（如 1TIM 的两段，中间有插入）应分别换算，互不串号。"""
    regions = [
        {"entity_beg": 1, "length": 200, "uniprot_beg": 2},
        {"entity_beg": 202, "length": 46, "uniprot_beg": 203},
    ]
    m = SP._entity_to_uniprot_map(regions)
    assert m[1] == 2 and m[200] == 201
    assert m[202] == 203 and m[247] == 248
    # 中间的实体位置 201 不在任何区域内，不应有映射
    assert 201 not in m


def test_entity_to_uniprot_map_empty():
    """无 SIFTS 对齐时返回空映射，调用方据此走比对兜底。"""
    assert SP._entity_to_uniprot_map([]) == {}
    assert SP._entity_to_uniprot_map([{"entity_beg": 0, "length": 0,
                                      "uniprot_beg": 0}]) == {}


def test_map_by_alignment_handles_offset_numbering():
    """兜底映射：模板编号不从 1 开始时，比对仍应正确定位。

    构造一个编号为 10..15 的模板，实体序列与之同源，
    期望实体位置 1..6 映射到残基编号 10..15。
    """
    entity_seq = "ACDEFG"
    obs_seq = "ACDEFG"
    m = SP._map_by_alignment(entity_seq, obs_seq, [10, 11, 12, 13, 14, 15])
    assert m == {1: 10, 2: 11, 3: 12, 4: 13, 5: 14, 6: 15}


def test_observed_seq_and_resnums():
    """残基名 → 单字母码，残基编号按升序输出。"""
    resnames = {12: "ALA", 10: "GLY", 11: "SER"}
    seq, resnums = SP._observed_seq_and_resnums(resnames)
    assert resnums == [10, 11, 12]
    assert seq == "GSA"


def test_build_model_uses_entity_to_template_mapping():
    """搬运必须经 entity_to_template 换算，而不是把实体下标当残基编号。

    模板残基编号从 100 起，若沿用「实体下标 = 残基编号」的旧写法，
    所有残基都取不到坐标；若正确换算，坐标应与模板逐一对应。
    """
    # 三残基模板，编号 100/101/102，坐标沿 x 轴依次排开
    template_atoms = {
        100: {"N": [0.0, 0.0, 0.0], "CA": [1.0, 0.0, 0.0], "C": [2.0, 0.0, 0.0]},
        101: {"N": [0.0, 1.0, 0.0], "CA": [1.0, 1.0, 0.0], "C": [2.0, 1.0, 0.0]},
        102: {"N": [0.0, 2.0, 0.0], "CA": [1.0, 2.0, 0.0], "C": [2.0, 2.0, 0.0]},
    }
    template_resnames = {100: "ALA", 101: "GLY", 102: "SER"}
    blocks = [(0, 0, 3)]
    mapping = {1: 100, 2: 101, 3: 102}

    st = SP._build_model_from_template("AGS", template_atoms, template_resnames,
                                       blocks, None, mapping)
    coords = [np.array(r["atoms"]["CA"]) for r in st["residues"]]
    assert np.allclose(coords[0], [1.0, 0.0, 0.0])
    assert np.allclose(coords[1], [1.0, 1.0, 0.0])
    assert np.allclose(coords[2], [1.0, 2.0, 0.0])


def test_build_model_skips_unmapped_positions():
    """映射缺失的位置不应搬运到别的残基坐标上（否则会张冠李戴）。"""
    template_atoms = {
        100: {"N": [0.0, 0.0, 0.0], "CA": [1.0, 0.0, 0.0], "C": [2.0, 0.0, 0.0]},
        101: {"N": [0.0, 1.0, 0.0], "CA": [1.0, 1.0, 0.0], "C": [2.0, 1.0, 0.0]},
    }
    template_resnames = {100: "ALA", 101: "GLY"}
    blocks = [(0, 0, 2)]
    # 只有实体位置 1 有映射；位置 2 无映射
    st = SP._build_model_from_template("AG", template_atoms, template_resnames,
                                       blocks, None, {1: 100})
    assert "CA" in st["residues"][0]["atoms"]
    assert "CA" not in st["residues"][1]["atoms"]


def test_kabsch_rmsd_identity():
    """Kabsch 叠合：自身对自身的 RMSD 应为 0。"""
    P = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    assert abs(SP.kabsch_rmsd(P, P)) < 1e-9


def test_kabsch_rmsd_recovers_rigid_motion():
    """刚体变换（旋转+平移）不应改变 RMSD。"""
    P = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
                  [0.0, 1.0, 0.0], [1.0, 1.0, 1.0]])
    theta = np.pi / 3
    R = np.array([[np.cos(theta), -np.sin(theta), 0.0],
                  [np.sin(theta), np.cos(theta), 0.0],
                  [0.0, 0.0, 1.0]])
    Q = (R @ P.T).T + np.array([5.0, -3.0, 2.0])
    assert abs(SP.kabsch_rmsd(P, Q)) < 1e-8


def _rigid_pair():
    """构造一对仅相差刚体变换的坐标点集。"""
    P = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
                  [1.0, 1.0, 1.0], [2.0, -1.0, 0.5]])
    theta = np.pi / 3
    R = np.array([[np.cos(theta), -np.sin(theta), 0.0],
                  [np.sin(theta), np.cos(theta), 0.0],
                  [0.0, 0.0, 1.0]])
    Q = (R @ P.T).T + np.array([5.0, -3.0, 2.0])
    return P, Q


def test_md_kabsch_rotation_aligns_rigid_motion():
    """md.py 的 Kabsch 旋转方向：叠合刚体变换后 RMSD 必须为 0。

    这里曾用 ``R = Vᵀ·D·Uᵀ``（逆旋转），会把刚体变换误判成形变。
    """
    from proteinforge import md as MD
    P, Q = _rigid_pair()
    R = MD._kabsch_rotation(P, Q)
    aligned = (P - P.mean(axis=0)) @ R + Q.mean(axis=0)
    assert float(np.sqrt(((aligned - Q) ** 2).sum(1).mean())) < 1e-8


def test_compare_structures_per_residue_shift():
    """compare_structures 的逐残基偏移也必须用同一套旋转约定。

    整体 RMSD 与逐残基偏移必须来自同一个叠合，否则两者会自相矛盾
    （整体 RMSD = 0 而逐残基偏移有数 Å）。
    """
    P, Q = _rigid_pair()

    def _mk(coords):
        return {"residues": [{"index": i + 1, "code": "A", "resname": "ALA",
                              "atoms": {"CA": list(c)}}
                             for i, c in enumerate(coords)]}

    res = SP.compare_structures(_mk(P), _mk(Q), align=True)
    assert abs(res["rmsd"]) < 1e-6
    assert abs(res["mean_shift"]) < 1e-6
    assert abs(res["max_shift"]) < 1e-6


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in fns:
        try:
            fn()
            print("OK   %s" % fn.__name__)
        except Exception as exc:
            failed += 1
            print("FAIL %s: %s" % (fn.__name__, exc))
    print("\n%d/%d 通过" % (len(fns) - failed, len(fns)))
    sys.exit(1 if failed else 0)
