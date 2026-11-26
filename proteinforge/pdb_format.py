"""PDB 记录列位写出规范（全项目共用）。

统一所有 PDB 文本写出路径（MD 输入/轨迹、3D 可视化、结构导出），
使同一套结构在任何模块中产出的 PDB 列位完全一致，并且与 OpenMM
``writeFile`` 的输出逐字节相同。

列位（PDB v3，1 基）：
1-6 记录名 / 7-11 序号 / 12 空格 / 13-16 原子名 / 17 交替位置 /
18-20 残基名 / 21 空格 / 22 链 ID / 23-26 残基号 / 27 插入码 /
28-30 空格 / 31-38 X / 39-46 Y / 47-54 Z / 55-60 占位率 /
61-66 温度因子 / 67-72 空格 / 73-76 片段 ID / 77-78 元素符号 / 79-80 电荷

原子名按元素符号对齐：单字母元素占 14 列（``" CA "``），
双字母元素占 13-14 列（``"SE  "``），与 OpenMM 的写法一致；
元素符号另写入 77-78 列，避免解析器从原子名反推元素时取错。
"""

from __future__ import annotations

from typing import Sequence

__all__ = [
    "element_of",
    "format_coord",
    "format_res_seq",
    "pdb_atom_name",
    "atom_record",
    "ter_record",
]


def element_of(atom_name: str) -> str:
    """由原子名推断元素符号（用于 PDB 第 77-78 列）。

    蛋白重原子的首字母即元素符号，仅两种例外：端基氧 ``OXT``
    与以数字开头的氢（如 ``1HG``）。
    """
    name = (atom_name or "").strip()
    if not name:
        return "C"
    if name.startswith("OXT"):
        return "O"
    if name[0].isdigit():
        return name[1].upper() if len(name) > 1 else "C"
    return name[0].upper()


def format_coord(value: float) -> str:
    """按宽度 8 输出坐标。

    坐标一旦超出 8 字符就会挤占后续列位，整行解析随之错位；
    因此超限时按 OpenMM 的做法逐步截断精度，保证列宽恒定。
    """
    f = float(value)
    if -999.999 < f < 9999.999:
        return "%8.3f" % f
    if -9999999 < f < 99999999:
        return ("%8.3f" % f)[:8]
    raise ValueError(f"坐标 {f} 无法用宽度 8 的字段表示")


def format_res_seq(value: int) -> str:
    """把残基号格式化为 4 字符（PDB 23-26 列）。

    超出 4 位十进制范围时无法用十进制表达，且 PDB 规范没有 5 位残基号，
    因此直接报错，避免写出错位的行。
    """
    v = int(value)
    if not (0 <= v <= 9999):
        raise ValueError(f"残基号 {v} 超出 PDB 23-26 列可表示范围（0-9999）")
    return "%4d" % v


def pdb_atom_name(atom_name: str, element: str) -> str:
    """按 PDB v3 规范排列原子名（13-16 列）。

    单字母元素的原子名需把元素符号放在第 14 列（如 ``" CA "``、``" SG "``），
    与 OpenMM 写出的规则一致；否则按元素推断列的解析器会取到错误元素。
    """
    name = (atom_name or "").strip()
    if not name:
        return "    "
    if len(name) > 4:
        name = name[:4]
    if len(name) < 4 and name[:1].isalpha() and len(element) < 2:
        name = " " + name
    return "%-4s" % name


def atom_record(serial: int, atom_name: str, res_name: str, chain_id: str,
                res_seq: int, coord: Sequence[float], element: str,
                occupancy: float = 1.00, b_factor: float = 0.00) -> str:
    """生成一行标准 80 列的 ATOM 记录。

    列位：7-11 序号 / 13-16 原子名 / 18-20 残基名 / 22 链 / 23-26 残基号 /
    31-54 坐标 / 55-60 占位率 / 61-66 温度因子 / 77-78 元素符号 / 79-80 电荷。

    ``b_factor`` 用于把 pLDDT 写进温度因子列（可视化按置信度着色时用）。
    """
    x, y, z = coord
    line = ("ATOM  %5d %-4s %3s %1s%s    %s%s%s%6.2f%6.2f          %2s  "
            % (int(serial), pdb_atom_name(atom_name, element),
               ("%3s" % res_name[:3]), (chain_id or "A")[:1],
               format_res_seq(res_seq),
               format_coord(x), format_coord(y), format_coord(z),
               float(occupancy), float(b_factor),
               ("%2s" % element.upper()[:2])))
    if len(line) != 80:
        raise ValueError(f"ATOM 行宽度异常（{len(line)} != 80）：{line!r}")
    return line


def ter_record(serial: int, res_name: str, chain_id: str, res_seq: int) -> str:
    """生成 TER 记录（7-11 序号 / 18-20 残基名 / 22 链 / 23-26 残基号）。"""
    return "TER   %5d      %3s %1s%s" % (
        int(serial), ("%3s" % res_name[:3]), (chain_id or "A")[:1],
        format_res_seq(res_seq))
