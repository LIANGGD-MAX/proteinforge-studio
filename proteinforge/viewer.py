"""实时 3D 可视化层（模块四）。

设计要点（基于 3Dmol.js 2.5.5 实测 API）：
- 3Dmol.js 不存在 ``addHydrogenBonds`` / ``addClipPlane``，因此氢键由 Python 端
  计算 N/O 供受体对后用 ``addCylinder(dashed=True)`` 绘制；截面切割由 Python 端
  裁剪坐标后重新生成 PDB。
- 合法 colorscheme 仅 ``Jmol`` / ``ssJmol`` / ``chain`` / ``rasmol``；pLDDT、
  疏水性、按侧链类别着色一律在 Python 端算色，再按残基分组调用
  ``addStyle({"model":0,"resi":[...]}, {"cartoon":{"color":"#RRGGBB"}})``。
- Gradio 6 的 ``gr.HTML`` 通过 ``innerHTML`` 渲染，内联 ``<script>`` 不会执行，
  因此可视化改为「html_template 承载容器 + head 引入 3Dmol + js_on_load 构建场景」，
  并通过 ``watch('value', ...)`` 在后端更新时重建场景。

对外接口：
- ``RENDER_MODES``：渲染模式定义
- ``build_payload(...)``：生成场景载荷（dict，可 JSON 序列化）
- ``VIEWER_JS``：前端场景构建脚本
- ``build_viewer_html(...)``：生成可独立打开的 HTML 文件（用于导出）
- ``residue_details`` / ``measure_distance`` / ``measure_angle`` / ``contact_map`` /
  ``topology_diagram`` / ``ramachandran_plot_data`` / ``energy_funnel_data``
"""

from __future__ import annotations

import base64
import json
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import amino_acids as AA
from .pdb_format import atom_record, element_of, ter_record

# ---------------------------------------------------------------------------
# 渲染模式
# ---------------------------------------------------------------------------
# (中文名, 基础 style, 备注)
RENDER_MODES: Dict[str, Tuple[Dict, str]] = {
    "cartoon": ({"cartoon": {"colorscheme": "ssJmol"}},
                "卡通/丝带（二级结构着色）"),
    "ball_and_stick": ({"stick": {"colorscheme": "Jmol", "radius": 0.15},
                        "sphere": {"scale": 0.18, "colorscheme": "Jmol"}},
                       "球棍模型（原子级细节）"),
    "spacefill": ({"sphere": {"scale": 1.0, "colorscheme": "Jmol"}},
                  "空间填充/VDW"),
    "surface": ({"cartoon": {"colorscheme": "ssJmol"}},
                "分子表面（SAS）+ 卡通"),
    "secondary": ({"cartoon": {"colorscheme": "ssJmol"}},
                  "二级结构着色"),
    "plddt": ({"cartoon": {"colorscheme": "Jmol"}},
              "pLDDT 置信度热图"),
    "hydrophobic": ({"cartoon": {"colorscheme": "Jmol"}},
                    "疏水性着色（Kyte-Doolittle）"),
    "by_class": ({"cartoon": {"colorscheme": "Jmol"}},
                 "按侧链性质着色"),
}

# 侧链类别配色（与文档配色规范一致）
CLASS_COLOR_JS: Dict[str, str] = {
    "ALA": "#E8E8E8", "GLY": "#E8E8E8", "VAL": "#E8E8E8", "LEU": "#E8E8E8",
    "ILE": "#E8E8E8", "MET": "#E8E8E8", "PRO": "#E8E8E8",
    "PHE": "#8E24AA", "TYR": "#8E24AA", "TRP": "#8E24AA", "HIS": "#8E24AA",
    "SER": "#4CAF50", "THR": "#4CAF50", "ASN": "#4CAF50", "GLN": "#4CAF50",
    "ASP": "#E53935", "GLU": "#E53935",
    "LYS": "#1E88E5", "ARG": "#1E88E5",
    "CYS": "#F9A825", "SEC": "#F9A825",
}

BACKGROUND = "#11141c"
ACCENT = "#4FC3F7"
HIGHLIGHT = "#FFEB3B"


# ---------------------------------------------------------------------------
# 颜色计算
# ---------------------------------------------------------------------------
def _plddt_color(value: float) -> str:
    """AlphaFold 风格 pLDDT 配色。"""
    if value is None:
        value = 0.0
    v = float(value)
    if v >= 90:
        return "#0053D6"
    if v >= 70:
        return "#65CBF3"
    if v >= 50:
        return "#FFDB13"
    return "#FF7D45"


def _hydrophobic_color(hydropathy: float) -> str:
    """疏水性着色：疏水（高 Kyte-Doolittle）→ 橙红，亲水 → 蓝。"""
    h = max(-4.5, min(4.5, float(hydropathy)))
    t = (h + 4.5) / 9.0  # 0 = 最亲水，1 = 最疏水
    r = int(round(60 + t * 195))
    g = int(round(140 - t * 100))
    b = int(round(220 - t * 165))
    return "#%02X%02X%02X" % (r, g, b)


def _residue_color_map(structure: dict, mode: str) -> Dict[int, str]:
    """按渲染模式计算「残基编号 → 颜色」映射。"""
    out: Dict[int, str] = {}
    if mode not in ("plddt", "hydrophobic", "by_class"):
        return out
    for res in structure.get("residues", []):
        idx = int(res.get("index", 0))
        code = (res.get("code") or "").upper()
        if mode == "plddt":
            out[idx] = _plddt_color(res.get("plddt", 0.0))
        elif mode == "hydrophobic":
            aa = AA.AA_BY_CODE.get(code)
            out[idx] = _hydrophobic_color(aa.hydropathy if aa else 0.0)
        else:
            out[idx] = CLASS_COLOR_JS.get(res.get("resname", "UNK"), "#CCCCCC")
    return out


# ---------------------------------------------------------------------------
# 二级结构记录（写入 PDB 的 HELIX/SHEET，使 3Dmol 的 ssJmol 生效）
# ---------------------------------------------------------------------------
def _secondary_structure(structure: dict) -> str:
    """返回长度与残基数一致的二级结构字符串（H/E/C）。

    优先使用 geometry 模块的预测；不可用时退化为基于 φ/ψ 的几何判定。
    """
    seq = structure.get("sequence") or ""
    n = len(structure.get("residues", []))
    if not n:
        return ""
    try:
        from . import geometry
        guess = geometry.secondary_structure_guess(seq)
        if guess and len(guess) >= n:
            return guess[:n]
    except Exception:
        pass
    # 几何回退：连续 α 螺旋（φ≈-60, ψ≈-45）或 β 折叠（φ≈-120, ψ≈+120）
    residues = structure.get("residues", [])
    ss = ["C"] * n
    try:
        from . import geometry
        for i in range(1, n - 1):
            prev, cur, nxt = residues[i - 1], residues[i], residues[i + 1]
            try:
                phi = geometry.torsion_angle(prev["atoms"]["C"], cur["atoms"]["N"],
                                             cur["atoms"]["CA"], cur["atoms"]["C"])
                psi = geometry.torsion_angle(cur["atoms"]["N"], cur["atoms"]["CA"],
                                             cur["atoms"]["C"], nxt["atoms"]["N"])
            except Exception:
                continue
            if abs(phi + 60) < 40 and abs(psi + 45) < 50:
                ss[i] = "H"
            elif abs(phi + 120) < 50 and abs(psi - 120) < 60:
                ss[i] = "E"
    except Exception:
        pass
    return "".join(ss)


def _ss_records(structure: dict) -> List[str]:
    """生成 HELIX / SHEET 记录行。

    列位严格按 PDB 现行规范（RCSB 实际输出格式）排列，因为 3Dmol.js 解析
    HELIX 时取的是「链 ID = 第 20 列、起始残基号 = 第 22-25 列、
    终止残基号 = 第 34-37 列」——与官方规范一致但与旧版文档不同。
    """
    ss = _secondary_structure(structure)
    if not ss:
        return []
    residues = structure.get("residues", [])
    lines: List[str] = []
    start = 0
    serial = 0
    for i in range(1, len(ss) + 1):
        if i == len(ss) or ss[i] != ss[start]:
            if ss[start] in ("H", "E") and i - start >= 3:
                res_a = residues[start] if start < len(residues) else {}
                res_b = residues[i - 1] if i - 1 < len(residues) else {}
                a = int(res_a.get("index", start + 1))
                b = int(res_b.get("index", i))
                rna = (res_a.get("resname") or "UNK")[:3]
                rnb = (res_b.get("resname") or "UNK")[:3]
                length = i - start
                serial += 1
                if ss[start] == "H":
                    # HELIX：链 20 列、起始号 22-25 列、终止号 34-37 列
                    lines.append(
                        "HELIX " + " " + f"{serial:>3}" + "  " + "H1" + " "
                        + f"{rna:>3}" + " " + "A" + f"{a:>5}" + "  "
                        + f"{rnb:>3}" + " " + "A" + f"{b:>5}" + "  "
                        + "1 " + " " * 29 + f"{length:>5}"
                    )
                else:
                    lines.append(
                        "SHEET " + " " + f"{serial:>3}" + "  " + "S1" + " "
                        + f"{rna:>3}" + " " + "A" + f"{a:>5}" + "  "
                        + f"{rnb:>3}" + " " + "A" + f"{b:>5}" + "  "
                        + "0 " + " " * 29 + f"{length:>5}"
                    )
            start = i
    return lines


# ---------------------------------------------------------------------------
# 结构导出
# ---------------------------------------------------------------------------
def _structure_to_pdb(structure: dict, with_ss: bool = True) -> str:
    """将统一结构字典转为 PDB 文本（B-factor 列写入 pLDDT）。

    列位规范与 ``md.py`` 完全一致（共用 ``pdb_format`` 模块）：
    7-11 序号 / 13-16 原子名 / 18-20 残基名 / 22 链 / 23-26 残基号 /
    31-54 坐标 / 55-60 占位率 / 61-66 温度因子 / 77-78 元素符号 / 79-80 电荷。
    残基号取结构字典的 ``index``，缺失时退化为按顺序从 1 递增。
    """
    lines: List[str] = []
    for rec in _ss_records(structure) if with_ss else []:
        lines.append(rec)
    serial = 1
    last_res_name = "UNK"
    last_res_seq = 1
    for k, res in enumerate(structure.get("residues", [])):
        b = float(res.get("plddt", 0.0) or 0.0)
        resname = (res.get("resname") or "UNK").upper()[:3]
        try:
            res_seq = int(res.get("index", k + 1))
        except (TypeError, ValueError):
            res_seq = k + 1
        last_res_name = resname
        last_res_seq = res_seq
        for atom_name, coord in (res.get("atoms") or {}).items():
            lines.append(atom_record(serial, atom_name, resname, "A", res_seq,
                                      coord, element_of(atom_name),
                                      occupancy=1.00, b_factor=b))
            serial += 1
    lines.append(ter_record(serial, last_res_name, "A", last_res_seq))
    lines.append("END")
    return "\n".join(lines)


def _structure_to_pdb_with_bfactor(structure: dict) -> str:
    """兼容旧接口的 PDB 导出。"""
    return _structure_to_pdb(structure, with_ss=True)


# ---------------------------------------------------------------------------
# 截面切割（Python 端裁剪）
# ---------------------------------------------------------------------------
def clip_structure(structure: dict, normal: Sequence[float],
                   offset: float = 0.0, keep: str = "negative") -> dict:
    """按平面裁剪结构，保留平面某一侧的原子。

    平面方程： n·x + d = 0；keep="negative" 保留 n·x + d < 0 的一侧。
    """
    n = np.asarray(normal, dtype=float)
    if n.size != 3 or float(np.linalg.norm(n)) < 1e-9:
        return structure
    n = n / np.linalg.norm(n)
    new_res = []
    for res in structure.get("residues", []):
        atoms = {}
        for name, coord in (res.get("atoms") or {}).items():
            v = float(np.dot(n, np.asarray(coord, dtype=float)) + offset)
            inside = v < 0 if keep == "negative" else v > 0
            if inside:
                atoms[name] = coord
        if atoms:
            new_res.append({**res, "atoms": atoms})
    out = dict(structure)
    out["residues"] = new_res
    return out


# ---------------------------------------------------------------------------
# 氢键计算（Python 端）
# ---------------------------------------------------------------------------
def compute_hbonds(structure: dict, cutoff: float = 3.5,
                   min_separation: int = 2) -> List[Dict[str, object]]:
    """计算结构中的氢键（供 3D 视图绘制虚线）。

    判据与 ``energy`` 模块完全一致：按化学几何估计供体 H 方向、排除 1-2/1-3
    共价对（含肽键共轭）、并施加 D–H···A 与 ∠X–A–H 双角度项。这样 3D 视图里
    画出的氢键与能量表中的氢键一一对应，不会出现「视图里有、能量里没有」
    或「方向画反（把受体当供体）」的情况。

    ``cutoff`` 与 ``min_separation`` 为兼容旧调用签名保留，实际距离上限由
    ``energy.HBOND_R_MAX`` 决定。
    """
    try:
        from . import energy as EN
        raw = EN.hbond_list(structure)
    except Exception:
        raw = []

    pairs: List[Dict[str, object]] = []
    for p in raw:
        try:
            dx = p.get("donor_xyz") or []
            ax = p.get("acceptor_xyz") or []
            hx = p.get("h_xyz") or []
            if len(dx) != 3 or len(ax) != 3:
                continue
            # 虚线画在「估计的 H」与「受体」之间（H···A），这才是氢键的真实走向；
            # 若画 D···A 则方向会因 D–H 键长而偏离，看起来像斜线。
            start = hx if len(hx) == 3 else dx
            pairs.append({
                "a": {"x": float(start[0]), "y": float(start[1]), "z": float(start[2])},
                "b": {"x": float(ax[0]), "y": float(ax[1]), "z": float(ax[2])},
                "distance": p.get("distance", 0.0),
                "donor": p.get("donor", ""),
                "acceptor": p.get("acceptor", ""),
                "energy": p.get("energy", 0.0),
            })
        except (TypeError, ValueError, KeyError):
            continue
    pairs.sort(key=lambda p: p.get("distance", 0.0))
    return pairs


# ---------------------------------------------------------------------------
# 场景载荷
# ---------------------------------------------------------------------------
def build_payload(structure: Optional[dict],
                  render_mode: str = "cartoon",
                  show_hbonds: bool = False,
                  show_surface: bool = False,
                  highlight_residues: Optional[List[int]] = None,
                  overlay_structure: Optional[dict] = None,
                  overlay_color: str = "#FF6B6B",
                  clip_planes: Optional[List[Dict[str, float]]] = None,
                  measure_pairs: Optional[List[List[int]]] = None) -> Dict[str, object]:
    """生成 3Dmol 场景载荷。"""
    payload: Dict[str, object] = {
        "pdb": "",
        "overlay_pdb": "",
        "style": {},
        "colors": [],
        "surface": bool(show_surface),
        "hbonds": [],
        "highlight": list(highlight_residues or []),
        "measures": [],
        "background": BACKGROUND,
        "projection": "orthographic",
        "message": "",
    }
    if not structure or not structure.get("residues"):
        payload["message"] = "暂无结构数据"
        return payload

    if clip_planes:
        cp = clip_planes[0]
        structure = clip_structure(structure,
                                   [cp.get("x", 0.0), cp.get("y", 0.0), cp.get("z", 1.0)],
                                   float(cp.get("d", 0.0)),
                                   cp.get("keep", "negative"))
        if not structure.get("residues"):
            payload["message"] = "截面裁剪后无剩余原子"
            return payload

    payload["pdb"] = _structure_to_pdb(structure)

    style, _ = RENDER_MODES.get(render_mode, RENDER_MODES["cartoon"])
    payload["style"] = style

    # 需要按残基着色的模式：Python 端算色 → 按颜色分组
    color_map = _residue_color_map(structure, render_mode)
    if color_map:
        groups: Dict[str, List[int]] = {}
        for idx, color in color_map.items():
            groups.setdefault(color, []).append(idx)
        payload["colors"] = [{"color": c, "resi": sorted(v)} for c, v in groups.items()]

    if overlay_structure and overlay_structure.get("residues"):
        payload["overlay_pdb"] = _structure_to_pdb(overlay_structure)
        payload["overlay_color"] = overlay_color

    if show_hbonds:
        payload["hbonds"] = compute_hbonds(structure)

    for pair in (measure_pairs or []):
        try:
            i1, i2 = int(pair[0]), int(pair[1])
        except (TypeError, ValueError, IndexError):
            continue
        c1 = _atom_coord(structure, i1, "CA")
        c2 = _atom_coord(structure, i2, "CA")
        if c1 and c2:
            payload["measures"].append({"a": {"x": c1[0], "y": c1[1], "z": c1[2]},
                                        "b": {"x": c2[0], "y": c2[1], "z": c2[2]},
                                        "label": f"{i1}-{i2}"})
    return payload


def _atom_coord(structure: dict, index: int, atom: str) -> Optional[List[float]]:
    for res in structure.get("residues", []):
        if int(res.get("index", -1)) == int(index):
            coord = (res.get("atoms") or {}).get(atom)
            return list(coord) if coord else None
    return None


def encode_payload(payload: Dict[str, object]) -> str:
    """将载荷编码为 base64（便于安全嵌入 HTML）。"""
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    return base64.b64encode(raw).decode("ascii")


# ---------------------------------------------------------------------------
# 前端脚本
# ---------------------------------------------------------------------------
# 说明：此脚本在 js_on_load 上下文中执行，可用 element / props / watch / trigger。
# Gradio 6 前端把 js_on_load 源码编译为
# ``Function('element','trigger','props','server','upload','watch', 源码)(...)``，
# 即源码是**函数体**而非 IIFE 表达式；若写成 IIFE 则只会定义函数而永不调用（场景空白）。
VIEWER_JS = r"""
var viewer = null;
var lastKey = null;
var currentBox = null;
var building = false;

function decodePayload(b64) {
  var raw = atob(b64);
  var bytes = new Uint8Array(raw.length);
  for (var i = 0; i < raw.length; i++) { bytes[i] = raw.charCodeAt(i); }
  return JSON.parse(new TextDecoder('utf-8').decode(bytes));
}

function readPayload() {
  var raw = '';
  try { if (props && props.value) { raw = String(props.value).trim(); } } catch (e) {}
  if (!raw) {
    var node = element.querySelector('[data-pf-payload]');
    if (node && node.textContent) { raw = node.textContent.trim(); }
  }
  if (!raw) { return null; }
  try { return decodePayload(raw); } catch (e) { return null; }
}

function setStatus(text) {
  var hud = element.querySelector('[data-pf-hud]');
  if (hud) { hud.textContent = text || ''; }
}

// 载荷指纹：用于判断「同一容器 + 同一份数据」，避免重复构建
function payloadKey(data) {
  if (!data || !data.pdb) { return 'empty'; }
  var h = 7;
  for (var i = 0; i < data.pdb.length; i += 37) {
    h = (h * 31 + data.pdb.charCodeAt(i)) % 1000000007;
  }
  return h + ':' + data.pdb.length + ':' + (data.style ? JSON.stringify(data.style) : '') +
         ':' + (data.overlay_pdb ? data.overlay_pdb.length : 0) +
         ':' + (data.colors ? data.colors.length : 0) +
         ':' + (data.highlight ? data.highlight.length : 0);
}

// 释放旧 viewer：先清模型，再显式交还 WebGL 上下文，避免上下文数量上限被占满
function disposeViewer() {
  var v = viewer;
  viewer = null;
  if (!v) { return; }
  try { v.clear(); } catch (e) {}
  try {
    var cv = v.glDOM || (v.renderer && v.renderer.domElement);
    if (cv && cv.getContext) {
      var ctx = null;
      try { ctx = cv.getContext('webgl2'); } catch (e) {}
      if (!ctx) { try { ctx = cv.getContext('webgl'); } catch (e) {} }
      if (ctx) {
        try {
          var ext = ctx.getExtension('WEBGL_lose_context');
          if (ext) { ext.loseContext(); }
        } catch (e2) {}
      }
    }
  } catch (e) {}
}

function build() {
  if (building) { return; }
  building = true;
  try { buildInner(); } finally { building = false; }
}

function buildInner() {
  var data = readPayload();
  var box = element.querySelector('[data-pf-canvas]');
  if (!box) { return; }
  var key = payloadKey(data);
  // 容器与数据都没变 => 无需重复重建（watch 与 MutationObserver 可能同时触发）
  if (viewer && box === currentBox && key === lastKey) { return; }
  currentBox = box;
  lastKey = null;
  disposeViewer();
  box.innerHTML = '';
  if (!data || !data.pdb) {
    setStatus(data && data.message ? data.message : '等待结构数据');
    return;
  }
  if (typeof $3Dmol === 'undefined') {
    setStatus('3Dmol.js 未加载（请检查网络）');
    return;
  }
  try {
    viewer = $3Dmol.createViewer(box, {
      backgroundColor: data.background || '#11141c',
      antialias: true,
      cartoonQuality: 10
    });
    viewer.setProjection(data.projection || 'orthographic');
    viewer.addModel(data.pdb, 'pdb');

    if (data.style && Object.keys(data.style).length) {
      viewer.setStyle(data.style);
    }

    // 按残基着色（Python 端算好的颜色分组）
    if (data.colors && data.colors.length) {
      for (var i = 0; i < data.colors.length; i++) {
        var g = data.colors[i];
        viewer.addStyle({model: 0, resi: g.resi},
                        {cartoon: {color: g.color},
                         sphere: {color: g.color},
                         stick: {color: g.color}});
      }
    }

    // 表面
    if (data.surface) {
      try { viewer.addSurface('ms', {opacity: 0.55}, {model: 0}); } catch (e) {}
    }

    // 对比结构（第二模型）
    if (data.overlay_pdb) {
      viewer.addModel(data.overlay_pdb, 'pdb', {keepH: false});
      var oc = data.overlay_color || '#FF6B6B';
      viewer.setStyle({model: 1}, {cartoon: {color: oc}, stick: {color: oc}});
    }

    // 高亮残基
    if (data.highlight && data.highlight.length) {
      viewer.addStyle({model: 0, resi: data.highlight},
                      {sphere: {color: '#FFEB3B', scale: 0.28},
                       stick: {color: '#FFEB3B', radius: 0.14}});
    }

    // 氢键（Python 端计算）
    if (data.hbonds && data.hbonds.length) {
      for (var j = 0; j < data.hbonds.length; j++) {
        var h = data.hbonds[j];
        viewer.addCylinder({start: h.a, end: h.b, radius: 0.12,
                            color: '#4FC3F7', dashed: true});
      }
    }

    // 测量线
    if (data.measures && data.measures.length) {
      for (var k = 0; k < data.measures.length; k++) {
        var m = data.measures[k];
        viewer.addCylinder({start: m.a, end: m.b, radius: 0.08,
                            color: '#FF8A65'});
        try {
          viewer.addLabel(m.label, {fontColor: '#FF8A65', backgroundColor: '#11141c',
                                    inFront: true, position: {x: (m.a.x + m.b.x) / 2,
                                                            y: (m.a.y + m.b.y) / 2,
                                                            z: (m.a.z + m.b.z) / 2}});
        } catch (e) {}
      }
    }

    // 残基拾取
    try {
      viewer.setClickable({model: 0}, true, function(atom) {
        if (!atom) { return; }
        var txt = '残基 ' + atom.resn + ' ' + atom.resi + '　原子 ' + atom.atom +
                  '　坐标 (' + atom.x.toFixed(2) + ', ' + atom.y.toFixed(2) + ', ' +
                  atom.z.toFixed(2) + ')';
        setStatus(txt);
        try { trigger('pick', {resi: atom.resi, resn: atom.resn, atom: atom.atom,
                                x: atom.x, y: atom.y, z: atom.z}); } catch (e) {}
      });
    } catch (e) {}

    viewer.zoomTo();
    // 3Dmol.js 2.5.5 没有自动渲染循环，必须显式调用 render() 才会出帧
    try { viewer.render(); } catch (e) {}
    var hb = (data.hbonds && data.hbonds.length) ? '　氢键 ' + data.hbonds.length + ' 条' : '';
    setStatus('已加载 ' + (data.pdb ? '结构' : '') + hb);
    lastKey = key;
    // 布局稳定后再渲染一次，避免首次创建时容器尺寸尚未就绪导致空画面
    setTimeout(function () {
      try {
        if (viewer) { viewer.resize(); viewer.zoomTo(); viewer.render(); }
      } catch (e) {}
    }, 120);
  } catch (err) {
    setStatus('渲染失败：' + err);
  }
}

build();
watch('value', build);

// Gradio 在 value 变化时会重建组件 DOM（画布节点被替换），
// 而 watch 回调与 DOM 重建的先后顺序不固定，因此用 MutationObserver 兜底重建。
if (typeof MutationObserver !== 'undefined') {
  try {
    var mo = new MutationObserver(function() {
      var box = element.querySelector('[data-pf-canvas]');
      if (box && box !== currentBox) { build(); }
    });
    mo.observe(element, {childList: true, subtree: true});
  } catch (e) {}
}
"""


def build_viewer_html(structure: Optional[dict],
                      render_mode: str = "cartoon",
                      show_hbonds: bool = False,
                      highlight_residues: Optional[List[int]] = None,
                      overlay_structure: Optional[dict] = None,
                      overlay_color: str = "#FF6B6B",
                      show_surface: bool = False,
                      clip_planes: Optional[List[Dict[str, float]]] = None,
                      measure_pairs: Optional[List[List[int]]] = None,
                      width: int = 100,
                      height: int = 620,
                      base_url: str = "https://cdn.jsdelivr.net/npm/3dmol@2.5.5/build/3Dmol-min.js") -> str:
    """生成可独立打开的 3Dmol HTML（用于导出；Gradio 内嵌请使用 build_payload）。"""
    payload = build_payload(structure, render_mode=render_mode, show_hbonds=show_hbonds,
                            show_surface=show_surface, highlight_residues=highlight_residues,
                            overlay_structure=overlay_structure, overlay_color=overlay_color,
                            clip_planes=clip_planes, measure_pairs=measure_pairs)
    b64 = encode_payload(payload)
    message = payload.get("message") or ""
    head = f'<script src="{base_url}"></script>'
    body = (
        f'<div id="pf-canvas" data-pf-canvas style="width:{width}%;height:{height}px;'
        f'background:{BACKGROUND};border-radius:8px;position:relative"></div>'
        f'<div data-pf-hud style="color:#9fb6d9;font:12px sans-serif;padding:4px 6px">'
        f'{message}</div>'
        f'<script type="application/octet-stream" data-pf-payload>{b64}</script>'
    )
    # VIEWER_JS 是 Gradio 的「函数体」形式，导出为独立 HTML 时需自行提供上下文变量
    standalone_js = (
        "<script>(function(){"
        "var element=document.body;"
        "var props={value:''};"
        "var trigger=function(){};"
        "var watch=function(){return function(){};};"
        + VIEWER_JS +
        "})();</script>"
    )
    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>" + head +
        "<style>body{margin:0;background:#0b0d12;font-family:sans-serif}</style></head><body>" +
        body + standalone_js +
        "</body></html>"
    )


# ---------------------------------------------------------------------------
# 残基详情
# ---------------------------------------------------------------------------
def residue_details(structure: dict, index: int) -> Dict[str, object]:
    """获取单个残基的详细信息：坐标、φ/ψ、Ramachandran 允许性等。"""
    res = None
    for r in structure.get("residues", []):
        if int(r.get("index", -1)) == int(index):
            res = r
            break
    if res is None:
        return {"error": f"未找到残基 {index}"}
    atoms = res.get("atoms", {})
    info: Dict[str, object] = {
        "index": res.get("index"),
        "code": res.get("code"),
        "resname": res.get("resname"),
        "atom_count": len(atoms),
        "atoms": {k: [round(float(c), 3) for c in v] for k, v in atoms.items()},
        "plddt": res.get("plddt"),
    }
    aa = AA.AA_BY_CODE.get((res.get("code") or "").upper())
    if aa:
        info["name_zh"] = aa.name_zh
        info["side_chain_class"] = aa.class_label
        info["hydropathy"] = aa.hydropathy
        info["pI"] = aa.pI
        info["formula"] = aa.formula
    phi = psi = None
    try:
        from . import geometry
        residues = structure["residues"]
        pos = residues.index(res)
        prev_res = residues[pos - 1] if pos > 0 else None
        next_res = residues[pos + 1] if pos < len(residues) - 1 else None
        if prev_res is not None:
            phi = geometry.torsion_angle(prev_res["atoms"]["C"], res["atoms"]["N"],
                                         res["atoms"]["CA"], res["atoms"]["C"])
        if next_res is not None:
            psi = geometry.torsion_angle(res["atoms"]["N"], res["atoms"]["CA"],
                                         res["atoms"]["C"], next_res["atoms"]["N"])
        info["phi"] = round(phi, 1) if phi is not None else None
        info["psi"] = round(psi, 1) if psi is not None else None
        if phi is not None and psi is not None:
            info["rama_allowed"] = AA.allowed_rama(res.get("code", ""), phi, psi)
            info["rama_penalty"] = AA.rama_penalty(res.get("code", ""), phi, psi)
    except Exception:
        pass
    return info


def measure_distance(structure: dict, idx1: int, idx2: int, atom: str = "CA") -> float:
    """测量两个残基指定原子之间的距离。"""

    def get(idx):
        for r in structure.get("residues", []):
            if int(r.get("index", -1)) == int(idx):
                return (r.get("atoms") or {}).get(atom)
        return None

    a, b = get(idx1), get(idx2)
    if not a or not b:
        return float("nan")
    return round(math.dist(a, b), 3)


def measure_angle(structure: dict, idx1: int, idx2: int, idx3: int) -> float:
    """测量三个残基 Cα 之间的夹角。"""

    def get(idx):
        for r in structure.get("residues", []):
            if int(r.get("index", -1)) == int(idx):
                return (r.get("atoms") or {}).get("CA")
        return None

    a, b, c = get(idx1), get(idx2), get(idx3)
    if not (a and b and c):
        return float("nan")
    v1 = np.array(a) - np.array(b)
    v2 = np.array(c) - np.array(b)
    cos = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9))
    return round(math.degrees(math.acos(max(-1.0, min(1.0, cos)))), 2)


# ---------------------------------------------------------------------------
# 接触图与拓扑
# ---------------------------------------------------------------------------
def contact_map(structure: dict, cutoff: float = 8.0) -> Dict[str, object]:
    """Cα 接触图（热图数据）。"""
    residues = structure.get("residues", [])
    coords = []
    for r in residues:
        ca = (r.get("atoms") or {}).get("CA")
        if ca:
            coords.append(ca)
    if len(coords) < 2:
        return {"n": len(residues), "matrix": [], "max_contact": 0, "cutoff": cutoff}
    arr = np.array(coords, dtype=float)
    d = np.linalg.norm(arr[:, None, :] - arr[None, :, :], axis=-1)
    mask = d <= cutoff
    np.fill_diagonal(mask, False)
    seq = [r.get("code", "") for r in residues]
    return {
        "n": len(residues),
        "matrix": mask.astype(int).tolist(),
        "sequence": seq,
        "max_contact": int(mask.sum()),
        "cutoff": cutoff,
    }


def topology_diagram(structure: dict) -> str:
    """生成二级结构拓扑示意文本。"""
    ss = _secondary_structure(structure)
    symbols = {"H": "H", "E": "E", "C": "-"}
    return "".join(symbols.get(c, "-") for c in ss)


def ramachandran_plot_data(structure: dict) -> Dict[str, object]:
    """Ramachandran 散点图数据。"""
    try:
        from . import geometry
    except Exception:
        return {"phi": [], "psi": [], "codes": [], "labels": []}
    residues = structure.get("residues", [])
    phis: List[Optional[float]] = []
    psis: List[Optional[float]] = []
    codes: List[str] = []
    labels: List[int] = []
    for i, res in enumerate(residues):
        a = res.get("atoms") or {}
        phi = psi = None
        if i > 0:
            prev = residues[i - 1].get("atoms") or {}
            if "C" in prev and all(k in a for k in ("N", "CA", "C")):
                phi = geometry.torsion_angle(prev["C"], a["N"], a["CA"], a["C"])
        if i < len(residues) - 1:
            nxt = residues[i + 1].get("atoms") or {}
            if all(k in a for k in ("N", "CA", "C")) and "N" in nxt:
                psi = geometry.torsion_angle(a["N"], a["CA"], a["C"], nxt["N"])
        phis.append(round(phi, 1) if phi is not None else None)
        psis.append(round(psi, 1) if psi is not None else None)
        codes.append(res.get("code", ""))
        labels.append(res.get("index", 0))
    return {"phi": phis, "psi": psis, "codes": codes, "labels": labels}


def energy_funnel_data(structure: dict, trajectory: Optional[list] = None) -> Dict[str, object]:
    """能量漏斗数据（若 packing 模块提供轨迹则使用，否则返回空）。"""
    if trajectory:
        stages = [t.get("stage", i) for i, t in enumerate(trajectory)]
        energies = [t.get("energy") for t in trajectory]
        return {"stages": stages, "energies": energies}
    return {"stages": [], "energies": []}
