"""Gradio 单页应用：ProteinForge Studio 主界面。

四栏布局：
  左侧栏   —— 项目/氨基酸库/结构域库/工具箱
  中央视口 —— 实时 3D 渲染 + 工具条
  右侧栏   —— 残基详情 / 能量分解 / 约束 / 模拟参数 / 预测结果
  底部面板 —— 序列编辑器 / 日志 / 能量曲线 / 分析图表
"""

from __future__ import annotations

import json
import os
import threading
import traceback
from typing import Dict, List, Optional, Tuple

import gradio as gr
import numpy as np

from . import amino_acids as AA
from . import sequence as SQ
from . import scoring as SC
from . import structure_prediction as SP
from . import viewer as VW

try:
    from . import biosafety as BS
except Exception:  # pragma: no cover - 子模块缺失时降级
    BS = None

try:
    from . import similarity_search as SS
except Exception:  # pragma: no cover
    SS = None

try:
    from . import energy as EN
    from . import packing as PK
except Exception:  # pragma: no cover
    EN = None
    PK = None

try:
    from . import md as MD
except Exception:  # pragma: no cover
    MD = None

try:
    from . import geometry as GEO
except Exception:  # pragma: no cover
    GEO = None

try:
    from . import pipeline as PL
except Exception:  # pragma: no cover
    PL = None

try:
    from . import autonomous as AU
except Exception:  # pragma: no cover
    AU = None

try:
    from . import runlog as RL
except Exception:  # pragma: no cover
    RL = None

THEME_CSS = """
.gradio-container { max-width: 100% !important; }
/* 深色配色规范（文档 §UI/UX）：Gradio 6 移除了 dark=True，改用 CSS 变量强制深色 */
:root, .dark {
  --body-background-fill: #11141c;
  --body-background-fill-dark: #11141c;
  --body-text-color: #e8f1ff;
  --body-text-color-subdued: #9fb6d9;
  --block-background-fill: #161a24;
  --block-background-fill-dark: #161a24;
  --block-border-color: #232a38;
  --block-border-color-dark: #232a38;
  --block-title-text-color: #e8f1ff;
  --block-label-text-color: #9fb6d9;
  --input-background-fill: #1b2130;
  --input-background-fill-dark: #1b2130;
  --input-border-color: #2b3446;
  --input-border-color-dark: #2b3446;
  --table-border-color: #232a38;
  --border-color-primary: #2b3446;
}
#pf-header { background: linear-gradient(90deg,#1a1a2e 0%,#0f3460 100%);
  padding: 14px 18px; border-radius: 10px; margin-bottom: 10px; }
#pf-header h1 { color: #e8f1ff; margin: 0; font-size: 22px; }
#pf-header p { color: #9fb6d9; margin: 4px 0 0; font-size: 13px; }
footer { display: none !important; }
.pf-note { font-size: 12px; color: #8fa3bf; }
"""

STATE_KEY = "pf_state"
_AUTO_LOCK = threading.Lock()
_AUTO_STOP = threading.Event()

# ---------------------------------------------------------------------------
# 3Dmol 前端资源
# ---------------------------------------------------------------------------
# Gradio 6 的 gr.HTML 通过 innerHTML 渲染，内联 <script> 不会执行，
# 因此 3Dmol 由 head 参数加载（head 在 js_on_load 之前加载并 await），
# 场景由 html_template + js_on_load 构建，后端仅下发 base64 载荷。
THREEDMOL_CDN = "https://cdn.jsdelivr.net/npm/3dmol@2.5.5/build/3Dmol-min.js"
VIEWER_HEAD = f'<script src="{THREEDMOL_CDN}"></script>'
VIEWER_TEMPLATE = (
    '<div style="position:relative">'
    '<div data-pf-canvas style="width:100%;height:{height}px;background:#11141c;'
    'border-radius:8px;position:relative;overflow:hidden"></div>'
    '<div data-pf-hud style="color:#9fb6d9;font:12px/1.6 monospace;padding:4px 6px;'
    'min-height:20px"></div>'
    '<div data-pf-payload style="display:none">{payload}</div>'
    "</div>"
)


def viewer_component(value: str = "", height: int = 620) -> gr.HTML:
    """构造 Gradio 6 兼容的 3D 可视化组件。"""
    return gr.HTML(
        value=value,
        head=VIEWER_HEAD,
        html_template=VIEWER_TEMPLATE.format(
            height=height, payload="${value}"),
        js_on_load=VW.VIEWER_JS,
    )



# ---------------------------------------------------------------------------
# 会话状态
# ---------------------------------------------------------------------------
def new_state() -> Dict[str, object]:
    return {
        "sequence": "",
        "structure": None,
        "prediction": None,
        "mutant_structure": None,
        "hits": [],
        "annotations": {},
        "energy": None,
        "audit": [],
        "project_name": "未命名设计",
        "disulfide_bonds": [],
    }


def get_state(st: Optional[dict]) -> Dict[str, object]:
    if not st:
        return new_state()
    base = new_state()
    base.update(st)
    return base


# ---------------------------------------------------------------------------
# 序列编辑回调
# ---------------------------------------------------------------------------
def on_sequence_change(seq_text: str, st: Optional[dict]) -> Tuple[dict, str, str, str]:
    """序列变化时刷新统计信息。"""
    state = get_state(st)
    clean, warns = AA.validate_sequence(seq_text or "")
    state["sequence"] = clean
    if not clean:
        return state, "—", "—", "⚠️ " + ("；".join(warns) if warns else "请输入序列")

    props = SQ.calculate_properties(clean)
    lines = [
        f"**长度** {props.length}　**分子量** {props.molecular_weight:.2f} Da",
        f"**理论 pI** {props.theoretical_pI:.2f}　**GRAVY** {props.gravy:.3f}",
        f"**消光系数** {props.extinction_coefficient} M⁻¹·cm⁻¹（还原态 {props.extinction_coefficient_reduced}）",
        f"**净电荷(pH7)** {props.charge_at_pH7:.2f}　**不稳定指数** {props.instability_index:.1f}",
        f"**平均疏水性** {props.mean_hydropathy:.2f}　**芳香占比** {props.aromaticity:.1%}",
        f"**半衰期估计** {props.half_life_estimate}",
    ]
    stats = "\n".join(lines)
    three = AA.to_three_letter(clean)
    msg = ("⚠️ " + "；".join(warns)) if warns else "序列解析正常"
    return state, stats, three, msg


def on_mutate(seq_text: str, op: str, pos1: str, pos2: str, payload: str,
              st: Optional[dict]) -> Tuple[str, str]:
    """执行序列编辑操作，返回新序列与状态消息。"""
    clean, _ = AA.validate_sequence(seq_text or "")
    try:
        if op == "点突变":
            new = SQ.point_mutation(clean, int(pos1), payload)
        elif op == "插入残基/片段":
            new = SQ.insert_residue(clean, int(pos1), payload)
        elif op == "删除残基":
            new = SQ.delete_residue(clean, int(pos1))
        elif op == "删除区间":
            new = SQ.delete_range(clean, int(pos1), int(pos2))
        elif op == "片段替换":
            new = SQ.replace_fragment(clean, int(pos1), int(pos2), payload)
        elif op == "交换位置":
            new = SQ.swap_residues(clean, int(pos1), int(pos2))
        else:
            return seq_text, f"未知操作：{op}"
    except Exception as exc:
        return seq_text, f"❌ {exc}"
    return new, f"✅ 已执行{op}"


def on_codon_optimize(seq_text: str, host: str, st: Optional[dict]) -> Tuple[str, str]:
    """密码子优化。"""
    clean, _ = AA.validate_sequence(seq_text or "")
    if not clean:
        return "", "请先输入序列"
    res = SQ.codon_optimize(clean, host)
    detail = (f"CAI = {res['cai']}　GC = {res['gc_content']:.1%}　"
              f"长度 = {len(res['dna'])} nt")
    return res["dna"], f"{detail}\n\n{res['note']}"


# ---------------------------------------------------------------------------
# 结构预测回调
# ---------------------------------------------------------------------------
def _backend_of(state: dict) -> str:
    """从当前状态推断应使用的结构预测后端。

    突变体对比必须沿用野生型的方法，否则算出的 RMSD 反映的是
    「两种不同建模方法之间的差异」，而不是突变本身造成的结构变化。
    """
    method = str((state.get("prediction") or {}).get("method", "") or "")
    return {
        "local_geometric": "local",
        "alphafold_db": "alphafold",
        "pdb_template": "template",
    }.get(method, "local")


def on_predict(seq_text: str, backend: str, st: Optional[dict]) -> Tuple[dict, str, str]:
    """执行结构预测。"""
    state = get_state(st)
    clean, _ = AA.validate_sequence(seq_text or "")
    if not clean:
        state["structure"] = None
        return state, "⚠️ 请先输入有效序列", ""
    try:
        result = SP.predict_structure(clean, backend=backend)
    except Exception as exc:
        state["structure"] = None
        return state, f"❌ 预测失败：{exc}", ""
    state["structure"] = result.structure
    state["prediction"] = result.to_dict()
    msg = (f"**{result.method_label}**\n\n"
           f"- 耗时 {result.elapsed:.1f} s\n"
           f"- 置信度 {result.confidence:.2f}\n"
           f"- 模板一致性 {result.identity:.1%}，覆盖度 {result.coverage:.1%}")
    if result.warnings:
        msg += "\n\n" + "\n".join(f"- ⚠️ {w}" for w in result.warnings)
    # 本地理想几何模型不是真实构象，必须在结果顶部醒目提示，
    # 否则使用者可能把演示用的近似结构当作预测结果。
    if result.method == "local_geometric":
        msg = ("⛔ **本结果为理想几何近似模型，不是真实三维构象**\n"
               "该模型由理想键长键角按序列逐残基布点生成，不含真实的折叠信息，"
               "其能量值与 RMSD 均不具备定量意义。\n\n" + msg)
    return state, msg, json.dumps(result.to_dict(), ensure_ascii=False, indent=2)


def on_render(st: Optional[dict], mode: str, hbonds: bool, surface: bool,
              highlight: str) -> str:
    """刷新 3D 视图（返回 base64 载荷，由前端 js_on_load 解码并重建场景）。"""
    state = get_state(st)
    structure = state.get("structure")
    hl: List[int] = []
    for tok in (highlight or "").replace("，", ",").split(","):
        tok = tok.strip()
        if tok.isdigit():
            hl.append(int(tok))
    try:
        payload = VW.build_payload(
            structure, render_mode=mode, show_hbonds=hbonds, show_surface=surface,
            highlight_residues=hl,
            overlay_structure=state.get("mutant_structure"),
        )
    except Exception as exc:
        payload = {"pdb": "", "style": {}, "colors": [], "hbonds": [], "highlight": [],
                   "measures": [], "surface": False, "background": VW.BACKGROUND,
                   "projection": "orthographic", "message": f"可视化失败：{exc}"}
    return VW.encode_payload(payload)


def on_residue_info(st: Optional[dict], index: str) -> str:
    """残基详情面板。"""
    state = get_state(st)
    structure = state.get("structure")
    if not structure:
        return "请先预测结构"
    try:
        idx = int(index)
    except (TypeError, ValueError):
        return "请输入残基编号"
    info = VW.residue_details(structure, idx)
    if "error" in info:
        return str(info["error"])
    out = [f"**残基 {info['index']} · {info.get('resname')} ({info.get('code')})**"]
    if info.get("name_zh"):
        out.append(f"- 中文名：{info['name_zh']}　侧链类别：{info.get('side_chain_class')}")
        out.append(f"- 化学式：{info.get('formula')}　疏水性：{info.get('hydropathy')}")
    if info.get("phi") is not None:
        out.append(f"- φ = {info['phi']}°　ψ = {info['psi']}°")
        out.append(f"- Ramachandran 允许区域：{'是' if info.get('rama_allowed') else '否'}"
                   f"　惩罚 {info.get('rama_penalty')}")
    if info.get("plddt"):
        out.append(f"- pLDDT = {info['plddt']:.1f}")
    out.append(f"- 原子数：{info['atom_count']}")
    return "\n".join(out)


def on_pick(evt: gr.EventData, st: Optional[dict]) -> Tuple[object, str]:
    """3D 视图残基拾取回调：回填残基编号并展示详情。"""
    data = getattr(evt, "_data", None)
    if isinstance(data, dict) and isinstance(data.get("data"), dict):
        data = data["data"]
    if not isinstance(data, dict):
        return None, ""
    try:
        resi = int(data.get("resi"))
    except (TypeError, ValueError):
        return None, ""
    state = get_state(st)
    if not state.get("structure"):
        return resi, "请先预测结构，再拾取残基"
    info = VW.residue_details(state.get("structure"), resi)
    if "error" in info:
        return resi, f"**残基 {resi}**：{info['error']}"
    lines = [f"**拾取到残基 {resi} · {info.get('resname')}（{info.get('code')}）**"]
    if data.get("atom"):
        lines.append(f"- 原子：{data['atom']}")
    if info.get("phi") is not None:
        lines.append(f"- φ = {info['phi']}°　ψ = {info['psi']}°")
    if info.get("plddt"):
        lines.append(f"- pLDDT = {info['plddt']:.1f}")
    lines.append(f"- 原子数：{info.get('atom_count')}")
    return resi, "\n".join(lines)


def _handle_pick(evt: gr.EventData, st: Optional[dict]) -> Tuple[object, str]:
    """3D 视图残基拾取事件入口（Gradio 通过类型注解注入 EventData）。"""
    return on_pick(evt, st)


def on_measure(st: Optional[dict], mode: str, i1: str, i2: str, i3: str) -> str:
    """测量工具。"""
    state = get_state(st)
    structure = state.get("structure")
    if not structure:
        return "请先预测结构"
    try:
        if mode == "距离":
            d = VW.measure_distance(structure, int(i1), int(i2))
            return f"残基 {i1} – {i2} 的 Cα 距离：**{d} Å**"
        if mode == "角度":
            ang = VW.measure_angle(structure, int(i1), int(i2), int(i3))
            return f"残基 {i1} – {i2} – {i3} 的 Cα 夹角：**{ang}°**"
    except Exception as exc:
        return f"测量失败：{exc}"
    return "请选择测量模式"


# ---------------------------------------------------------------------------
# 能量分析与侧链 packing
# ---------------------------------------------------------------------------
def on_energy_analysis(st: Optional[dict]) -> Tuple[dict, str]:
    """能量分析：计算当前结构的六分项总能量并展示。"""
    state = get_state(st)
    structure = state.get("structure")
    if EN is None:
        return state, "⚠️ 能量模块未加载"
    if not structure:
        return state, "⚠️ 请先预测结构"
    try:
        energy = EN.total_energy(structure)
    except Exception as exc:
        return state, f"❌ 能量计算失败：{exc}"
    state["energy"] = energy
    # 复用上面已算好的总能量，避免同一结构被完整求值两次
    md = EN.energy_markdown(structure, energy)
    if GEO is not None:
        try:
            gq = GEO.geometry_quality(structure)
            md += ("\n\n**几何质量**：原子碰撞 "
                   f"{gq.get('clashes', 0)} 处，平均键长误差 "
                   f"{float(gq.get('mean_bond_error', 0.0)):.4f} Å")
        except Exception:
            pass
    return state, md


def on_packing(st: Optional[dict], steps: int, use_dee: bool,
               seed: Optional[int]) -> Tuple[dict, str]:
    """侧链 packing：DEE 预筛选 + 模拟退火，写回结构并刷新能量。"""
    state = get_state(st)
    structure = state.get("structure")
    if PK is None:
        return state, "⚠️ packing 模块未加载"
    if not structure:
        return state, "⚠️ 请先预测结构"
    seq = state.get("sequence") or ""
    try:
        result = PK.pack(seq, structure=structure,
                         steps=int(steps), use_dee=bool(use_dee), seed=seed)
    except Exception as exc:
        return state, f"❌ packing 失败：{exc}"
    if not result.get("ok"):
        return state, f"⚠️ {result.get('message') or '无可打包位点'}"
    packed = result.get("structure")
    if packed:
        state["structure"] = packed
        # packing 内部已做过全量能量复核，直接复用其结果，不再对同一结构求值
        detail = result.get("energy_detail")
        if detail:
            state["energy"] = detail
        else:
            try:
                state["energy"] = EN.total_energy(packed) if EN is not None else None
            except Exception:
                state["energy"] = None
    md = PK.packing_markdown(result)
    if result.get("chosen"):
        rows = [f"- {c['index']} {c['resname']} → {c['rotamer']}"
                + (f"（χ：{', '.join(f'{k}={v}°' for k, v in c['chi'].items())}）"
                   if c.get("chi") else "")
                for c in result["chosen"][:30]]
        md += "\n\n**旋扭子分配（前 30 位点）**\n\n" + "\n".join(rows)
    return state, md


# ---------------------------------------------------------------------------
# 分子动力学模拟（模块三）
# ---------------------------------------------------------------------------
def _md_ready(st: Optional[dict]) -> Tuple[dict, str]:
    """检查 MD 模块与当前结构是否可用，返回 (状态, 错误信息)。"""
    state = get_state(st)
    if MD is None:
        return state, "⚠️ 分子动力学模块未加载（请确认已安装 openmm）"
    if not MD.MD_AVAILABLE:
        return state, "⚠️ 未检测到 OpenMM，无法进行分子动力学模拟；请执行 pip install openmm"
    if not state.get("structure"):
        return state, "⚠️ 请先预测结构"
    return state, ""


def _md_solvent_key(label: str) -> str:
    """把界面上的溶剂名称映射为 md 模块内部标识。"""
    if MD is None:
        return "implicit"
    return MD.SOLVENTS.get(label, "implicit")


def on_md_minimize(st: Optional[dict], forcefield: str, solvent: str,
                    ph: float) -> Tuple[dict, str]:
    """能量最小化：最速下降 + L-BFGS，结果写回结构并刷新 3D 视图。"""
    state, err = _md_ready(st)
    if err:
        return state, err
    try:
        result = MD.minimize(state["structure"], forcefield=forcefield,
                             solvent=_md_solvent_key(solvent), ph=float(ph),
                             disulfides=state.get("disulfide_bonds") or None)
    except Exception as exc:
        return state, f"❌ 能量最小化失败：{exc}"
    if not result.get("ok"):
        return state, str(result.get("message", "⚠️ 最小化失败"))
    if result.get("structure"):
        state["structure"] = result["structure"]
        try:
            state["energy"] = EN.total_energy(state["structure"]) if EN is not None else None
        except Exception:
            state["energy"] = None
    state["md_result"] = MD.md_report(result)
    return state, MD.md_markdown(result)


def on_md_simulate(st: Optional[dict], forcefield: str, solvent: str,
                   ensemble: str, temperature: float, timestep_fs: float,
                   duration_ps: float, equil_ps: float, ph: float):
    """分子动力学模拟：输出结果说明、RMSD/Rg 曲线与逐残基 RMSF。"""
    state, err = _md_ready(st)
    if err:
        return state, err, None, []
    temp = float(temperature)
    if not (MD.MIN_TEMPERATURE <= temp <= MD.MAX_TEMPERATURE):
        return state, (f"⚠️ 温度需在 {MD.MIN_TEMPERATURE}–{MD.MAX_TEMPERATURE} K 之间"
                       f"（当前 {temp} K）"), None, []
    dt = float(timestep_fs)
    if not (MD.MIN_TIMESTEP_FS <= dt <= MD.MAX_TIMESTEP_FS):
        return state, (f"⚠️ 时间步长需在 {MD.MIN_TIMESTEP_FS}–{MD.MAX_TIMESTEP_FS} fs 之间"
                       f"（当前 {dt} fs）"), None, []
    dur = float(duration_ps)
    if dur <= 0 or dur > MD.MAX_DURATION_PS:
        return state, f"⚠️ 模拟时长需在 0–{MD.MAX_DURATION_PS} ps 之间（当前 {dur} ps）", None, []
    eq = float(equil_ps)
    if eq < 0 or eq > MD.MAX_DURATION_PS:
        return state, f"⚠️ 平衡时长需在 0–{MD.MAX_DURATION_PS} ps 之间（当前 {eq} ps）", None, []

    try:
        result = MD.simulate(state["structure"], forcefield=forcefield,
                             solvent=_md_solvent_key(solvent), ensemble=ensemble,
                             temperature=temp, timestep_fs=dt, duration_ps=dur,
                             equil_ps=eq, ph=float(ph),
                             disulfides=state.get("disulfide_bonds") or None)
    except Exception as exc:
        return state, f"❌ 分子动力学模拟失败：{exc}", None, []
    if not result.get("ok"):
        return state, str(result.get("message", "⚠️ 模拟失败")), None, []
    if result.get("structure"):
        state["structure"] = result["structure"]
        try:
            state["energy"] = EN.total_energy(state["structure"]) if EN is not None else None
        except Exception:
            state["energy"] = None
    state["md_result"] = MD.md_report(result)

    # 曲线：RMSD / Rg / 温度随时间变化（gr.Plot 只接受 matplotlib Figure 等绘图对象）
    plot = _md_curve_figure(result)
    rmsf_rows = [[int(i), str(n), float(v)] for i, n, v in result.get("rmsf", [])]
    return state, MD.md_markdown(result), plot, rmsf_rows


def _mpl_pyplot():
    """以 Agg 后端导入 pyplot，并配置中文字体（返回 None 表示 matplotlib 不可用）。"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None
    try:
        from matplotlib import font_manager
        available = {f.name for f in font_manager.fontManager.ttflist}
        for name in ("Microsoft YaHei", "SimHei", "Noto Sans SC", "DengXian"):
            if name in available:
                matplotlib.rcParams["font.sans-serif"] = [name]
                matplotlib.rcParams["axes.unicode_minus"] = False
                break
    except Exception:
        pass
    return plt


def _md_curve_figure(result: dict):
    """把 RMSD / Rg / 温度序列绘制为三联图（matplotlib Figure）。

    ``gr.Plot`` 的 postprocess 只接受 matplotlib/bokeh/plotly/altair 的绘图对象，
    传入普通 dict 会抛 ``AttributeError: 'dict' object has no attribute '__module__'``。
    """
    plt = _mpl_pyplot()
    if plt is None:
        return None

    def _series(key: str):
        pts = []
        for item in result.get(key) or []:
            try:
                pts.append((float(item[0]), float(item[1])))
            except (TypeError, ValueError, IndexError):
                continue
        return pts

    panels = [
        ("rmsd_series", "CA-RMSD (Å)", "#1e88e5"),
        ("rg_series", "回转半径 Rg (Å)", "#43a047"),
        ("temperature_series", "瞬时温度 (K)", "#e53935"),
    ]
    target = result.get("temperature")
    fig, axes = plt.subplots(3, 1, figsize=(6.2, 6.0), sharex=True)
    drew = False
    for ax, (key, label, color) in zip(axes, panels):
        pts = _series(key)
        if pts:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            ax.plot(xs, ys, color=color, linewidth=1.8)
            ax.fill_between(xs, ys, color=color, alpha=0.15)
            drew = True
            if key == "temperature_series" and target:
                ax.axhline(float(target), color="#ffb300", linestyle="--",
                           linewidth=1.0, label=f"目标 {float(target):.0f} K")
                ax.legend(fontsize=7, loc="upper right")
        else:
            ax.text(0.5, 0.5, "无数据", ha="center", va="center",
                    transform=ax.transAxes, color="#9fb6d9")
        ax.set_ylabel(label, fontsize=9)
        ax.grid(alpha=0.25, linewidth=0.6)
        ax.tick_params(labelsize=8)
    axes[-1].set_xlabel("时间 (ps)", fontsize=9)
    fig.suptitle("分子动力学轨迹分析", fontsize=11)
    fig.tight_layout()
    if not drew:
        plt.close(fig)
        return None
    return fig


# ---------------------------------------------------------------------------
# 突变扫描与 RMSD 对比
# ---------------------------------------------------------------------------
def on_mutation_scan(seq_text: str, wt_structure: Optional[dict], target: str,
                     positions: str, st: Optional[dict]) -> Tuple[object, str]:
    """自动丙氨酸扫描：逐位置突变 → 重建模 → RMSD。"""
    state = get_state(st)
    clean, _ = AA.validate_sequence(seq_text or "")
    if not clean:
        return [], "请先输入序列"
    if target.upper() == "A":
        positions_to_scan = [i for i, c in enumerate(clean, start=1) if c != "A"]
    else:
        try:
            positions_to_scan = [int(p) for p in positions.replace("，", ",").split(",") if p.strip()]
        except ValueError:
            return [], "位置格式错误"
    if not positions_to_scan:
        return [], "没有可扫描的位置"

    rows = []
    base = wt_structure if wt_structure is not None else state.get("structure")
    # 丙氨酸扫描最多 60 个位点，若每个位点都联网检索模板，
    # 最坏情况会卡住界面近一小时。扫描统一使用本地几何后端（离线、瞬时），
    # 需要基于真实同源模板的对比请用「②结构设计」中的单个突变体建模。
    for pos in positions_to_scan[:60]:
        if pos < 1 or pos > len(clean):
            continue
        mut_seq = clean[:pos - 1] + target.upper() + clean[pos:]
        try:
            res = SP.predict_structure(mut_seq, backend="local")
        except Exception:
            continue
        if base and res.structure:
            cmp = SP.mutation_impact(base, res.structure, [pos])
        else:
            cmp = {"rmsd": None, "max_affected_shift": None}
        rows.append([
            pos,
            clean[pos - 1],
            target.upper(),
            res.method_label,
            cmp.get("rmsd"),
            cmp.get("max_affected_shift"),
        ])
    rows.sort(key=lambda r: (-(r[4] or 0)))
    msg = (f"扫描 {len(rows)} 个位点（上限 60），按 RMSD 降序排列；"
           f"使用本地几何后端离线计算")
    return rows, msg


# ---------------------------------------------------------------------------
# 全自动设计流水线
# ---------------------------------------------------------------------------
def _pipeline_result_outputs(res: Dict[str, object]) -> Tuple[list, dict]:
    ranked = res.get("ranked") or []
    rows = []
    for r in ranked:
        model = r.get("model") or {}
        func = r.get("function") or {}
        safety = r.get("safety") or {}
        sc = r.get("score") or {}
        parts = sc.get("parts") or {}
        rows.append([
            r.get("rank", 0),
            str(r.get("sequence", "")),
            r.get("length", 0),
            r.get("strategy_label", ""),
            model.get("method_label", "失败") if model.get("ok") else "失败",
            func.get("category", "-"),
            safety.get("risk_level", "-"),
            round(float(parts.get("design", 0.0)), 1),
            round(float(parts.get("functional", 0.0)), 1),
            round(float(parts.get("developability", 0.0)), 1),
            round(float(sc.get("commercial_score", 0.0)), 1),
            round(float(sc.get("total_score", 0.0)), 1),
            r.get("recommendation", "-"),
        ])
    detail = {
        "summary": res.get("summary") or {},
        "elapsed": res.get("elapsed", 0.0),
        "candidates": [{
            "rank": r.get("rank"),
            "sequence": r.get("sequence"),
            "length": r.get("length"),
            "strategy": r.get("strategy_label"),
            "note": r.get("note"),
            "model": {k: v for k, v in (r.get("model") or {}).items()
                      if k not in ("structure",)},
            "energy": {k: v for k, v in (r.get("energy") or {}).items()
                       if k not in ("structure", "worst_residues")},
            "function": {k: v for k, v in (r.get("function") or {}).items()
                         if k not in ("hits", "annotations")},
            "safety": {k: v for k, v in (r.get("safety") or {}).items()
                       if k not in ("hits",)},
            "score": r.get("score"),
            "recommendation": r.get("recommendation"),
        } for r in ranked],
    }
    return rows, detail


def on_pipeline_run(seed_seq: str, n_candidates: int, min_len: int, max_len: int,
                    strategy: str, n_mut: int, backend: str, use_net: bool,
                    do_pack: bool = False, pack_steps: int = 200,
                    progress=None) -> Tuple[list, str, str, dict]:
    """执行全自动设计流水线。

    返回：候选排名表（list of list）、报告 Markdown、状态消息、详细 JSON。
    """
    if PL is None:
        return [], "⚠️ 流水线模块未加载", "", {}
    logger = None
    if RL is not None:
        try:
            logger = RL.RunLog()
        except Exception:
            logger = None
    try:
        res = PL.run_pipeline(
            seed_sequence=seed_seq or "",
            n_candidates=int(n_candidates or 8),
            min_length=int(min_len or 40),
            max_length=int(max_len or 120),
            strategy=strategy or "random_de_novo",
            n_mutations=int(n_mut or 5),
            backend=backend or "local",
            allow_network=bool(use_net),
            do_pack=bool(do_pack),
            pack_steps=int(pack_steps or 200),
            progress=progress,
            logger=logger,
        )
    except Exception as exc:
        if logger is not None:
            try:
                logger.record("ERROR", "pipeline", f"流水线异常：{exc}")
            except Exception:
                pass
        return [], f"❌ 流水线异常：{exc}", "", {}

    if not res.get("ok"):
        return [], f"❌ {res.get('message', '流水线未产出结果')}", "", {}

    rows, detail = _pipeline_result_outputs(res)
    summary = res.get("summary") or {}
    msg = (f"✅ 流水线完成：{summary.get('n_candidates', 0)} 条候选，"
           f"耗时 {summary.get('elapsed', 0.0)} s；"
           f"最高总分 {summary.get('best_total', 0.0)}，"
           f"推荐 {summary.get('n_recommended', 0)} 条，"
           f"高风险 {summary.get('n_high_risk', 0)} 条")
    return rows, res.get("report", ""), msg, detail


def on_autonomous_run(seed_seq: str, n_candidates: int, min_len: int, max_len: int,
                      strategy: str, n_mut: int, backend: str, use_net: bool,
                      do_pack: bool, pack_steps: int, target_total: float,
                      target_commercial: float, max_rounds: int, max_minutes: float,
                      stagnation_rounds: int, state_path: str, resume: bool,
                      progress=None) -> Tuple[list, str, str, dict]:
    if AU is None or PL is None:
        return [], "⚠️ 自治搜索模块未加载", "", {}
    if not _AUTO_LOCK.acquire(blocking=False):
        return [], "已有自治搜索正在运行，请先停止或等待完成", "", {}
    _AUTO_STOP.clear()
    logger = None
    try:
        if RL is not None:
            try:
                logger = RL.RunLog()
            except Exception:
                logger = None
        config = AU.AutonomousConfig(
            seed_sequence=seed_seq or "",
            batch_size=int(n_candidates or 8),
            min_length=int(min_len or 40),
            max_length=int(max_len or 120),
            strategy=strategy or "random_de_novo",
            n_mutations=int(n_mut or 5),
            backend=backend or "local",
            allow_network=bool(use_net),
            do_pack=bool(do_pack),
            pack_steps=int(pack_steps or 200),
            target_total=float(target_total),
            target_commercial=float(target_commercial),
            max_rounds=int(max_rounds),
            max_seconds=float(max_minutes) * 60.0,
            stagnation_rounds=int(stagnation_rounds),
            state_path=state_path or AU.DEFAULT_STATE_PATH,
            resume=bool(resume),
        )
        res = AU.run_autonomous_search(
            config, progress=progress, logger=logger, stop_event=_AUTO_STOP)
    except Exception as exc:
        return [], f"❌ 自治搜索异常：{exc}", "", {}
    finally:
        _AUTO_LOCK.release()
    rows, detail = _pipeline_result_outputs(res)
    detail["stop_reason"] = res.get("stop_reason")
    detail["rounds"] = res.get("rounds")
    detail["evaluated_candidates"] = res.get("evaluated_candidates")
    detail["state_path"] = res.get("state_path")
    icon = "✅" if res.get("ok") else "⏹"
    msg = (f"{icon} {res.get('message')}；完成 {res.get('rounds', 0)} 轮，"
           f"评估 {res.get('evaluated_candidates', 0)} 条；"
           f"状态已保存到 {res.get('state_path')}")
    return rows, res.get("report", ""), msg, detail


def on_autonomous_stop() -> str:
    _AUTO_STOP.set()
    return "已请求停止；当前候选或阶段完成后将保存状态并退出。"


def on_compare_mutant(seq_text: str, pos: str, target: str, st: Optional[dict]) -> Tuple[dict, str, str]:
    """单个突变 → 重建模 → 与野生型对比。"""
    state = get_state(st)
    clean, _ = AA.validate_sequence(seq_text or "")
    if not clean:
        return state, "⚠️ 请先输入有效序列", ""
    try:
        p = int(pos)
    except (TypeError, ValueError):
        return state, "⚠️ 位置必须是数字", ""
    if p < 1 or p > len(clean):
        return state, f"⚠️ 位置越界（序列长 {len(clean)}）", ""
    mut_seq = clean[:p - 1] + target.upper() + clean[p:]
    # 突变体必须用与野生型相同的方法建模，否则 RMSD 反映的是
    # 「两种不同建模方法的差异」而非「突变本身的结构影响」
    backend = _backend_of(state)
    try:
        res = SP.predict_structure(mut_seq, backend=backend)
    except Exception as exc:
        return state, f"❌ 突变体建模失败：{exc}", ""
    state["mutant_structure"] = res.structure
    cmp: Dict[str, object] = {}
    if state.get("structure") and res.structure:
        cmp = SP.mutation_impact(state["structure"], res.structure, [p])
    msg = (f"**突变 {clean[p-1]}{p}{target.upper()} 建模完成**\n\n"
           f"- 方法：{res.method_label}\n"
           f"- 整体 RMSD：**{cmp.get('rmsd')} Å**\n"
           f"- 位点 {p} 局部偏移：**{cmp.get('max_affected_shift')} Å**")
    return state, msg, json.dumps(cmp, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# 相似性与功能预测
# ---------------------------------------------------------------------------
def on_similarity(seq_text: str, st: Optional[dict]) -> Tuple[object, str, dict]:
    """结构/功能相似性搜索。"""
    state = get_state(st)
    clean, _ = AA.validate_sequence(seq_text or "")
    if not clean:
        return [], "请先输入序列", state
    if SS is None:
        return [], "⚠️ 相似性搜索模块未加载", state
    try:
        hits, network_ok = SS.search_by_sequence_ex(clean, max_hits=15)
    except Exception as exc:
        return [], f"⚠️ 搜索失败：{exc}", state
    state["hits"] = hits
    state["search_network_ok"] = network_ok
    if not hits:
        if network_ok:
            return [], ("未检索到同源结构：检索已成功执行，"
                        "该序列在 RCSB 中暂无已知同源（可能确为新颖序列）"), state
        return [], ("⚠️ 同源检索未成功（网络不可达或服务异常），"
                    "**不能据此判断该序列是否具有已知同源**"), state
    rows = [[
        h.get("pdb_id", ""),
        (h.get("description", "") or "")[:60],
        round(float(h.get("seq_identity", 0.0) or 0.0), 3),
        round(float(h.get("coverage", 0.0) or 0.0), 3),
        h.get("uniprot", "") or "",
        (h.get("organism", "") or "")[:30],
        h.get("length", 0),
    ] for h in hits]
    return rows, f"检索到 {len(hits)} 个同源命中", state


def on_function_prediction(seq_text: str, st: Optional[dict]) -> Tuple[str, dict]:
    """基于同源命中做功能推断。"""
    state = get_state(st)
    clean, _ = AA.validate_sequence(seq_text or "")
    if SS is None or not state.get("hits"):
        return "请先执行相似性搜索", state
    try:
        top = state["hits"][0]
        ann = SS.annotate_with_uniprot(top.get("uniprot", "")) if top.get("uniprot") else {}
        state["annotations"] = ann
        pred = SS.predict_function_from_hits(state["hits"], ann)
    except Exception as exc:
        return f"功能推断失败：{exc}", state
    lines = [f"**推断类别**：{pred.get('category')}　置信度 {pred.get('confidence', 0):.2f}",
             "", str(pred.get("description", ""))]
    if pred.get("go_terms"):
        lines.append("")
        lines.append("GO 术语：" + ", ".join(pred["go_terms"][:8]))
    if ann.get("function"):
        lines.append("")
        lines.append("**同源蛋白功能摘要**：" + ann["function"][:400])
    return "\n".join(lines), state


# ---------------------------------------------------------------------------
# 生物安全筛查
# ---------------------------------------------------------------------------
def on_biosafety(seq_text: str, st: Optional[dict]) -> Tuple[str, object, dict]:
    """生物安全筛查。"""
    state = get_state(st)
    clean, _ = AA.validate_sequence(seq_text or "")
    if BS is None:
        return "⚠️ 生物安全模块未加载", [], state
    if not clean:
        return "请先输入序列", [], state
    try:
        result = BS.screen_sequence(clean)
        extra = BS.screen_against_toxin_databases(clean)
        if extra.get("status") == "ok":
            result["database_check"] = extra
    except Exception as exc:
        return f"⚠️ 筛查失败：{exc}", [], state

    risk = result.get("risk_level", "safe")
    icon = {"safe": "✅", "caution": "⚠️", "high": "🛑"}.get(risk, "⚠️")
    lines = [f"{icon} **风险等级：{risk.upper()}**", "", str(result.get("summary", ""))]
    hits = result.get("hits", [])
    if hits:
        lines.append("")
        lines.append("| 家族 | 特征基序 | 位置 | 一致性 |")
        lines.append("| --- | --- | --- | --- |")
        for h in hits[:10]:
            lines.append(f"| {h.get('family')} | {h.get('label')} | {h.get('position')} | "
                         f"{h.get('identity', 0):.0%} |")
    lines.append("")
    lines.append(f"_{BS.DISCLAIMER_TEXT}_")
    # gr.Dataframe 需要 list of list（传 list of dict 会被塌成单列）
    rows = [[
        h.get("family", ""),
        h.get("label", ""),
        h.get("position", 0),
        round(float(h.get("identity", 0.0) or 0.0), 3),
    ] for h in hits[:10]]
    return "\n".join(lines), rows, state


def on_export(seq_text: str, fmt: str, st: Optional[dict]) -> Tuple[object, str, dict]:
    """导出结构文件（受生物安全门控）。"""
    state = get_state(st)
    clean, _ = AA.validate_sequence(seq_text or "")
    if BS is None:
        return None, "⚠️ 生物安全模块未加载，无法导出", state
    try:
        screened = BS.screen_sequence(clean) if clean else {"risk_level": "safe", "hits": []}
    except Exception as exc:
        return None, f"⚠️ 安全筛查失败，已阻止导出：{exc}", state
    try:
        allowed, message = BS.export_guard(screened)
    except Exception as exc:
        return None, f"⚠️ 安全门控异常，已阻止导出：{exc}", state
    if not allowed:
        return None, f"🛑 导出被拦截：{message}", state
    structure = state.get("structure")
    if not structure:
        return None, "⚠️ 尚无结构可导出", state

    if fmt == "PDB":
        content = SP.structure_to_pdb(structure)
        filename = "proteinforge_structure.pdb"
    elif fmt == "序列 (FASTA)":
        content = f">{state.get('project_name', 'design')}\n{clean}\n"
        filename = "proteinforge_sequence.fasta"
    elif fmt == "序列 (三字母)":
        content = AA.to_three_letter(clean) + "\n"
        filename = "proteinforge_sequence_3letter.txt"
    else:
        content = json.dumps(state.get("prediction", {}), ensure_ascii=False, indent=2)
        filename = "proteinforge_prediction.json"

    audit_note = ""
    try:
        BS.AuditLog().record(action=f"export_{fmt}", sequence=clean,
                             risk_level=screened.get("risk_level", "safe"),
                             hits=screened.get("hits", []), exported=True)
    except Exception as exc:
        # 审计写入失败必须让用户知道：否则会留下「导出成功但无记录」的黑洞
        audit_note = f"\n⚠️ 审计日志写入失败（{exc}），本次导出未被记录，请手动留存"
    state["audit"] = state.get("audit", []) + [{"action": f"导出 {fmt}", "risk": screened.get("risk_level")}]

    # gr.File 需要文件路径：写入导出目录后返回
    try:
        out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "exports")
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, filename)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(content)
        return path, message + f"\n✅ 已导出 {filename}" + audit_note, state
    except Exception as exc:
        return None, message + f"\n⚠️ 写入导出文件失败：{exc}", state


# ---------------------------------------------------------------------------
# 氨基酸卡片
# ---------------------------------------------------------------------------
def on_aa_card(code: str) -> Tuple[str, str, str]:
    """氨基酸卡片：3D 缩略图 + 理化性质 + 旋扭子。"""
    aa = AA.get(code)
    if not aa:
        return "未找到该氨基酸", "", ""
    rot = "\n".join(
        f"- {r['name']}: " + ", ".join(f"{k}={v}°" for k, v in dict(r["chi"]).items())
        for r in aa.rotamers
    ) or "（无侧链旋扭子）"
    props = (
        f"**{aa.three} · {aa.name_zh}（{aa.name}）**\n\n"
        f"- 化学式：{aa.formula}\n"
        f"- 分子量：{aa.molecular_weight:.2f} Da（残基 {aa.residue_mass:.2f}）\n"
        f"- 等电点 pI：{aa.pI}\n"
        f"- 疏水性指数（Kyte-Doolittle）：{aa.hydropathy}\n"
        f"- 侧链类别：{aa.class_label}\n"
        f"- SMILES：{aa.smiles}"
    )
    if aa.notes:
        props += f"\n- 备注：{aa.notes}"
    rot_text = f"**可用旋扭子（{len(aa.rotamers)}）**\n\n{rot}"
    return props, rot_text, aa.code


def aa_card_payload(code: str) -> str:
    """构造单个氨基酸的 3D 缩略图载荷（base64，供 gr.HTML 渲染）。"""
    aa = AA.get(code)
    if not aa:
        return ""
    atoms: Dict[str, List[float]] = {}
    for name, xyz in _ideal_residue_coords(aa.code):
        atoms[name] = list(xyz)
    structure = {
        "sequence": aa.code,
        "name": aa.name_zh,
        "residues": [{
            "index": 1, "resname": aa.three, "code": aa.code,
            "atoms": atoms, "plddt": 100.0,
        }],
        "metadata": {},
    }
    payload = VW.build_payload(structure, render_mode="ball_and_stick")
    payload["style"] = {"stick": {"colorscheme": "Jmol", "radius": 0.16},
                        "sphere": {"scale": 0.20, "colorscheme": "Jmol"}}
    return VW.encode_payload(payload)


def on_aa_card_payload(code: str) -> str:
    """氨基酸缩略图载荷（异常时返回空串）。"""
    try:
        return aa_card_payload(code)
    except Exception:
        return ""


def _ideal_residue_coords(code: str) -> List[Tuple[str, List[float]]]:
    """简单理想化残基坐标（主链 + CB），用于卡片缩略图。"""
    base = [("N", [0.0, 0.0, 0.0]), ("CA", [1.458, 0.0, 0.0]),
            ("C", [2.12, 1.05, 0.0]), ("O", [1.85, 2.24, 0.0])]
    if code == "G":
        return base
    cb = [1.98, -0.72, 0.86]
    out = base + [("CB", cb)]
    if code in ("A", "V"):
        return out
    if code in ("S", "C", "T"):
        return out + [("OG1" if code != "C" else "SG", [1.05, -1.31, 1.60])]
    if code in ("L", "I", "M"):
        return out + [("CG1", [1.55, -1.85, 1.80])]
    if code in ("F", "Y", "W"):
        return out + [("CG", [1.60, -1.90, 1.82]), ("CD1", [1.70, -3.30, 1.75])]
    if code in ("D", "N"):
        return out + [("CG", [1.55, -1.90, 1.80]), ("OD1" if code == "D" else "ND2",
                                                      [1.60, -3.32, 1.78])]
    if code in ("E", "Q"):
        return out + [("CG", [1.55, -1.90, 1.80]), ("CD", [1.60, -3.32, 1.78])]
    if code in ("K", "R"):
        return out + [("CG", [1.55, -1.90, 1.80]), ("CD", [1.60, -3.32, 1.78])]
    if code == "H":
        return out + [("CG", [1.60, -1.85, 1.80]), ("ND1", [1.70, -3.28, 1.74])]
    if code == "P":
        return base + [("CB", [1.98, -0.72, 0.86]), ("CG", [0.98, -1.60, 1.60]),
                       ("CD", [-0.10, -0.95, 1.30])]
    return out


# ---------------------------------------------------------------------------
# 界面组装
# ---------------------------------------------------------------------------
def build_app() -> gr.Blocks:
    with gr.Blocks(title="ProteinForge Studio") as demo:
        state = gr.State(new_state())

        with gr.Row():
            with gr.Column(scale=1):
                gr.HTML(
                    "<div id='pf-header'><h1>🧬 ProteinForge Studio</h1>"
                    "<p>蛋白质结构的能量评估与优化平台 · 序列编辑 → 结构获取 → 能量优化 → "
                    "功能预测 → 安全筛查</p>"
                    "<p style='font-size:12px;opacity:.75;margin-top:6px'>"
                    "结构获取采用 AlphaFold DB / PDB 模板同源建模；本地理想几何模型仅供流程演示，"
                    "不代表真实构象</p></div>")

        with gr.Tabs():
            # ---------------- 序列编辑器 ----------------
            with gr.Tab("① 序列编辑器"):
                with gr.Row():
                    with gr.Column(scale=3):
                        seq_input = gr.Textbox(
                            label="蛋白质序列（单字母编码）",
                            placeholder="输入或粘贴氨基酸序列，例如：MALWMRLLPLLALLALWGPDPAAA",
                            lines=8, interactive=True,
                            value="MALWMRLLPLLALLALWGPDPAAAFVNQHLCGSHLVEALYLVCGERGFFYTPKTRREAEDLQVGQVELGGGPGAGSLQPLALEGSLQKRGIVEQCCTSICSLYQLENYCN")
                        seq_status = gr.Markdown("序列解析正常")
                        three_letter = gr.Textbox(label="三字母编码视图", lines=5,
                                                  interactive=False, max_lines=5)
                        stats_md = gr.Markdown("—")
                        with gr.Row():
                            btn_one = gr.Button("统计刷新", variant="primary", size="sm")
                            btn_clear = gr.Button("清空", size="sm")
                    with gr.Column(scale=2):
                        gr.Markdown("### 序列编辑操作")
                        op_type = gr.Dropdown(["点突变", "插入残基/片段", "删除残基",
                                                "删除区间", "片段替换", "交换位置"],
                                               value="点突变", label="操作类型")
                        with gr.Row():
                            pos1 = gr.Number(value=1, label="位置 1", precision=0)
                            pos2 = gr.Number(value=1, label="位置 2", precision=0)
                        payload = gr.Textbox(label="目标残基 / 片段（单字母）", value="A")
                        btn_mutate = gr.Button("执行操作", variant="primary")
                        mutate_msg = gr.Markdown("")
                        gr.Markdown("### 密码子优化")
                        host = gr.Dropdown(list(SQ.CODON_USAGE.keys()), value="E. coli",
                                           label="表达宿主")
                        btn_codon = gr.Button("生成优化序列")
                        codon_out = gr.Textbox(label="优化后 DNA 序列", lines=3,
                                               interactive=False)
                        codon_detail = gr.Markdown("")

            # ---------------- 结构设计与可视化 ----------------
            with gr.Tab("② 结构获取与 3D 可视化"):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### 结构获取")
                        backend = gr.Radio(["auto", "alphafold", "template", "local"],
                                           value="auto", label="获取后端")
                        btn_predict = gr.Button("获取结构", variant="primary")
                        predict_msg = gr.Markdown("")
                        predict_json = gr.JSON(label="获取详情")
                        gr.Markdown("### 渲染设置")
                        render_mode = gr.Dropdown(list(VW.RENDER_MODES.keys()),
                                                  value="cartoon", label="渲染模式")
                        with gr.Row():
                            chk_hb = gr.Checkbox(label="显示氢键", value=False)
                            chk_surf = gr.Checkbox(label="显示表面", value=False)
                        highlight = gr.Textbox(label="高亮残基（逗号分隔）", value="")
                        gr.Markdown("### 测量工具")
                        measure_mode = gr.Radio(["距离", "角度"], value="距离", label="类型")
                        with gr.Row():
                            mi1 = gr.Number(value=1, label="残基 1", precision=0)
                            mi2 = gr.Number(value=2, label="残基 2", precision=0)
                            mi3 = gr.Number(value=3, label="残基 3", precision=0)
                        btn_measure = gr.Button("测量")
                        measure_out = gr.Markdown("")
                        gr.Markdown("### 能量分析与侧链 packing")
                        btn_energy = gr.Button("能量分析", variant="primary")
                        energy_out = gr.Markdown("")
                        with gr.Row():
                            pack_steps = gr.Number(value=800, label="退火步数",
                                                   precision=0, minimum=100, maximum=20000)
                            chk_dee = gr.Checkbox(label="启用 DEE 预筛选", value=True)
                        btn_pack = gr.Button("执行侧链 packing", variant="primary")
                        packing_out = gr.Markdown("")
                    with gr.Column(scale=3):
                        viewer_html = viewer_component(height=620)
                        gr.Markdown("### 残基详情")
                        residue_idx = gr.Number(value=1, label="残基编号", precision=0)
                        btn_residue = gr.Button("查询残基")
                        residue_out = gr.Markdown("")

            # ---------------- 分子动力学模拟 ----------------
            with gr.Tab("③ 分子动力学模拟"):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### 力场与溶剂")
                        md_ff = gr.Dropdown(
                            [k for k, v in MD.FORCE_FIELDS.items()
                             if v.get("available", True)] if MD else [],
                            value="AMBER ff14SB", label="力场")
                        md_ff_note = gr.Markdown(
                            "\n".join(f"- **{k}**：{v.get('note', '')}"
                                      for k, v in MD.FORCE_FIELDS.items()
                                      if v.get("available", True)) if MD else "")
                        md_solvent = gr.Dropdown(list(MD.SOLVENTS.keys()) if MD else [],
                                                 value="隐式溶剂 (GBn2)", label="溶剂模型")
                        gr.Markdown(MD.platform_info() if MD else "")
                        md_ph = gr.Slider(0.0, 14.0, value=7.0, step=0.5, label="pH")
                        gr.Markdown("### 模拟参数")
                        md_ensemble = gr.Radio(["NVT", "NPT"], value="NVT",
                                               label="系综（NPT 需显式溶剂）")
                        md_temp = gr.Slider(200, 500, value=300, step=10, label="温度 (K)")
                        md_dt = gr.Slider(1.0, 2.0, value=2.0, step=0.5,
                                          label="时间步长 (fs)")
                        md_dur = gr.Number(value=30.0, label="采样时长 (ps)",
                                           precision=1, minimum=0.1, maximum=1000)
                        md_equil = gr.Number(value=5.0, label="平衡时长 (ps，最小值)",
                                             precision=1, minimum=0.0, maximum=100)
                        gr.Markdown(
                            "💡 平衡时长为**最小值**：引擎会以 0.5 ps 为块统计平均温度，"
                            "若温度未收敛到目标值附近会自动续延平衡（上限 "
                            f"{MD.MAX_EQUIL_PS:.0f} ps），因此温度未收敛不再需要手工调参。")
                        gr.Markdown("### 操作")
                        btn_md_min = gr.Button("能量最小化", variant="primary")
                        btn_md_run = gr.Button("运行 MD 模拟", variant="primary")
                        md_status = gr.Markdown("—")
                    with gr.Column(scale=2):
                        md_out = gr.Markdown("")
                        gr.Markdown("### 轨迹分析曲线")
                        md_plot = gr.Plot(label="RMSD / Rg / 温度")
                        gr.Markdown("### 逐残基 RMSF")
                        md_rmsf = gr.Dataframe(
                            headers=["残基序号", "残基", "RMSF (Å)"],
                            datatype=["number", "str", "number"],
                            interactive=False)

            # ---------------- 突变与对比 ----------------
            with gr.Tab("④ 突变分析与 RMSD 对比"):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### 单点突变")
                        mut_pos = gr.Number(value=1, label="突变位置", precision=0)
                        mut_target = gr.Textbox(value="A", label="目标残基")
                        btn_mutate_one = gr.Button("建模突变体", variant="primary")
                        one_msg = gr.Markdown("")
                        one_json = gr.JSON(label="RMSD 详情")
                        gr.Markdown("### 丙氨酸扫描")
                        scan_target = gr.Textbox(value="A", label="扫描目标残基")
                        scan_positions = gr.Textbox(label="指定位置（可选，逗号分隔）", value="")
                        btn_scan = gr.Button("自动扫描")
                        scan_msg = gr.Markdown("")
                        scan_table = gr.Dataframe(
                            headers=["位置", "野生型", "突变型", "方法", "RMSD(Å)", "局部位移(Å)"],
                            datatype=["number", "str", "str", "str", "number", "number"],
                            interactive=False)
                    with gr.Column(scale=3):
                        gr.Markdown("### 序列差异")
                        diff_df = gr.Dataframe(
                            headers=["操作", "区间A", "区间B", "序列A", "序列B"],
                            datatype=["str", "str", "str", "str", "str"],
                            interactive=False)

            # ---------------- 功能预测 ----------------
            with gr.Tab("⑤ 功能预测与开发性评估"):
                with gr.Row():
                    with gr.Column(scale=1):
                        btn_search = gr.Button("结构/功能相似性搜索", variant="primary")
                        search_msg = gr.Markdown("")
                        hits_table = gr.Dataframe(
                            headers=["PDB", "描述", "一致性", "覆盖度", "UniProt", "物种", "长度"],
                            datatype=["str", "str", "number", "number", "str", "str", "number"],
                            interactive=False)
                        btn_func = gr.Button("功能推断")
                        func_out = gr.Markdown("")
                    with gr.Column(scale=2):
                        btn_score = gr.Button("生成综合评分", variant="primary")
                        score_md = gr.Markdown("")
                        radar = gr.Plot(label="评分雷达图")
                        detail_md = gr.Markdown("")

            # ---------------- 生物安全 ----------------
            with gr.Tab("⑥ 生物安全筛查"):
                with gr.Row():
                    with gr.Column(scale=2):
                        btn_screen = gr.Button("执行安全筛查", variant="primary")
                        safety_md = gr.Markdown("")
                        safety_table = gr.Dataframe(
                            headers=["家族", "特征基序", "位置", "一致性"],
                            datatype=["str", "str", "number", "number"],
                            interactive=False)
                    with gr.Column(scale=2):
                        gr.Markdown("### 导出")
                        export_fmt = gr.Radio(["PDB", "序列 (FASTA)", "序列 (三字母)", "预测报告 (JSON)"],
                                              value="PDB", label="导出格式")
                        btn_export = gr.Button("导出（受安全门控）", variant="primary")
                        export_msg = gr.Markdown("")
                        export_file = gr.File(label="下载文件")
                        gr.Markdown("### 审计日志")
                        btn_audit = gr.Button("刷新审计日志")
                        audit_table = gr.Dataframe(
                            headers=["时间", "操作", "风险", "长度", "SHA256(前12)"],
                            datatype=["str", "str", "str", "number", "str"],
                            interactive=False)

            # ---------------- 氨基酸库 ----------------
            with gr.Tab("⑦ 氨基酸数据库"):
                with gr.Row():
                    with gr.Column(scale=1):
                        aa_select = gr.Dropdown(
                            choices=[f"{a.code} · {a.three} · {a.name_zh}" for a in AA.ALL_AMINO_ACIDS],
                            value="A · ALA · 丙氨酸", label="氨基酸")
                        btn_aa = gr.Button("查看")
                        aa_props = gr.Markdown("")
                        aa_rot = gr.Markdown("")
                    with gr.Column(scale=2):
                        aa_3d = viewer_component(height=260)
                        aa_table = gr.Dataframe(
                            headers=["单字母", "三字母", "中文名", "分子量", "pI", "疏水性", "侧链类别", "非标准"],
                            datatype=["str", "str", "str", "number", "number", "number", "str", "str"],
                            interactive=False,
                            value=[[a.code, a.three, a.name_zh, a.molecular_weight, a.pI,
                                    a.hydropathy, a.class_label, "是" if a.nonstandard else "否"]
                                   for a in AA.ALL_AMINO_ACIDS])

            # ---------------- 全自动设计流水线 ----------------
            with gr.Tab("⑧ 全自动设计流水线"):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### 候选生成")
                        pipe_seed = gr.Textbox(
                            label="种子序列（可留空，留空则纯从头设计）",
                            value="", lines=3, max_lines=6)
                        pipe_strategy = gr.Radio(
                            list(PL.STRATEGIES.keys()) if PL else ["random_de_novo"],
                            value="random_de_novo", label="生成策略",
                            info="随机从头设计 / 保守点突变 / 功能基序嫁接 / 片段洗牌")
                        pipe_n = gr.Number(value=8, label="候选数量",
                                           precision=0, minimum=1, maximum=60)
                        with gr.Row():
                            pipe_min = gr.Number(value=40, label="最小长度",
                                                 precision=0, minimum=10, maximum=300)
                            pipe_max = gr.Number(value=120, label="最大长度",
                                                 precision=0, minimum=10, maximum=300)
                        pipe_mut = gr.Number(value=5, label="点突变数（保守突变策略）",
                                             precision=0, minimum=1, maximum=50)
                        gr.Markdown("### 流水线设置")
                        pipe_backend = gr.Radio(["local", "auto", "template"], value="local",
                                                label="结构预测后端",
                                                info="local 为本地几何模型（最快）；auto/template 需联网")
                        pipe_net = gr.Checkbox(label="允许联网（同源检索/模板预测）", value=False)
                        pipe_pack = gr.Checkbox(label="能量优化阶段执行侧链 packing", value=False,
                                                info="较慢，但能量更具参考性（推荐对少量候选开启）")
                        pipe_pack_steps = gr.Number(value=200, label="packing 退火步数",
                                                    precision=0, minimum=10, maximum=5000)
                        gr.Markdown(
                            "流程：序列生成 → 序列编辑 → 结构建模 → 能量优化 → "
                            "功能预测 → 安全筛查 → 综合评分排序")
                        btn_pipe = gr.Button("运行单批流水线", variant="primary")
                        pipe_msg = gr.Markdown("")
                        gr.Markdown("### 连续自治搜索")
                        with gr.Row():
                            auto_target_total = gr.Number(value=75, label="目标总分", precision=1,
                                                          minimum=0, maximum=100)
                            auto_target_commercial = gr.Number(value=70, label="目标商业分", precision=1,
                                                                minimum=0, maximum=100)
                        with gr.Row():
                            auto_rounds = gr.Number(value=50, label="最大轮次（0 不限）", precision=0,
                                                    minimum=0, maximum=10000)
                            auto_minutes = gr.Number(value=60, label="累计上限（分钟，0 不限）",
                                                     precision=1, minimum=0)
                        auto_stagnation = gr.Number(value=10, label="连续无改进停止轮数",
                                                    precision=0, minimum=1, maximum=1000)
                        auto_state = gr.Textbox(
                            label="状态文件（留空使用默认路径）", value="",
                            info="恢复时读取此文件；每轮完成后原子保存")
                        auto_resume = gr.Checkbox(label="从已有状态继续", value=False)
                        with gr.Row():
                            btn_auto = gr.Button("开始连续搜索", variant="primary")
                            btn_auto_stop = gr.Button("停止搜索", variant="stop")
                        gr.Markdown(
                            "每轮自动更换种子并排除历史序列；结构建模成功且风险为 safe/low，"
                            "同时达到目标分数时自动停止。所有分数均为计算候选指标，不代表实验验证。")
                    with gr.Column(scale=3):
                        gr.Markdown("### 候选排名")
                        pipe_table = gr.Dataframe(
                            headers=["名次", "序列", "长度", "策略", "结构建模", "功能类别",
                                     "风险", "结构分", "功能分", "开发性", "商业分", "总分", "推荐"],
                            datatype=["number", "str", "number", "str", "str", "str",
                                      "str", "number", "number", "number", "number",
                                      "number", "str"],
                            interactive=False)
                        gr.Markdown("### 自动分析报告")
                        pipe_report = gr.Markdown("")
                        pipe_json = gr.JSON(label="流水线详细结果")

        # ---------------- 底部日志面板 ----------------
        with gr.Accordion("运行日志与审计记录", open=False):
            gr.Markdown(
                "<div class='pf-note'>运行日志记录流水线每个阶段（生成 / 编辑 / 建模 / "
                "能量 / 功能 / 安全 / 评分）的开始、耗时与结论，用于定位"
                "「在哪一步慢、哪一步失败」。审计日志记录安全筛查与导出行为，"
                "属于合规留痕。两者分开存放，清空运行日志不会影响审计日志。</div>")
            with gr.Row():
                with gr.Column(scale=3):
                    with gr.Row():
                        log_level = gr.Dropdown(
                            ["全部", "INFO", "WARN", "ERROR"], value="全部",
                            label="级别过滤", scale=1)
                        log_stage = gr.Dropdown(
                            ["全部"] + (list(PL.STAGE_NAMES.values()) if PL else ["全部"]),
                            value="全部", label="阶段过滤", scale=1)
                        btn_log_refresh = gr.Button("刷新日志", scale=1)
                        btn_log_clear = gr.Button("清空运行日志", scale=1)
                    log_table = gr.Dataframe(
                        headers=["时间", "级别", "阶段", "候选", "耗时(s)", "说明"],
                        datatype=["str", "str", "str", "str", "number", "str"],
                        interactive=False)
                with gr.Column(scale=2):
                    gr.Markdown("### 审计日志（不可清空）")
                    btn_audit2 = gr.Button("刷新审计日志")
                    audit_table2 = gr.Dataframe(
                        headers=["时间", "操作", "风险", "长度", "SHA256(前12)"],
                        datatype=["str", "str", "str", "number", "str"],
                        interactive=False)

        # ---------------- 事件绑定 ----------------
        def _refresh(seq_text, st, mode, hb, surf, hl):
            st, stats, three, msg = on_sequence_change(seq_text, st)
            return st, stats, three, msg, on_render(st, mode, hb, surf, hl)

        seq_input.change(_refresh, [seq_input, state, render_mode, chk_hb, chk_surf, highlight],
                         [state, stats_md, three_letter, seq_status, viewer_html])
        btn_one.click(_refresh, [seq_input, state, render_mode, chk_hb, chk_surf, highlight],
                      [state, stats_md, three_letter, seq_status, viewer_html])
        btn_clear.click(lambda: ("", new_state()), None, [seq_input, state])

        btn_mutate.click(lambda s, o, p1, p2, pay: on_mutate(s, o, str(p1), str(p2), pay, None),
                         [seq_input, op_type, pos1, pos2, payload], [seq_input, mutate_msg])
        btn_codon.click(lambda s, h: on_codon_optimize(s, h, None),
                        [seq_input, host], [codon_out, codon_detail])

        btn_predict.click(lambda s, b, st: on_predict(s, b, st),
                          [seq_input, backend, state], [state, predict_msg, predict_json])
        btn_predict.click(lambda st, m, hb, surf, hl: on_render(st, m, hb, surf, hl),
                          [state, render_mode, chk_hb, chk_surf, highlight], [viewer_html])
        render_mode.change(lambda st, m, hb, surf, hl: on_render(st, m, hb, surf, hl),
                            [state, render_mode, chk_hb, chk_surf, highlight], [viewer_html])
        chk_hb.change(lambda st, m, hb, surf, hl: on_render(st, m, hb, surf, hl),
                      [state, render_mode, chk_hb, chk_surf, highlight], [viewer_html])
        chk_surf.change(lambda st, m, hb, surf, hl: on_render(st, m, hb, surf, hl),
                        [state, render_mode, chk_hb, chk_surf, highlight], [viewer_html])
        btn_residue.click(lambda st, i: on_residue_info(st, str(i)), [state, residue_idx], [residue_out])
        viewer_html.pick(_handle_pick, [state], [residue_idx, residue_out])
        btn_measure.click(lambda st, m, a, b, c: on_measure(st, m, str(a), str(b), str(c)),
                          [state, measure_mode, mi1, mi2, mi3], [measure_out])
        btn_energy.click(lambda st: on_energy_analysis(st), [state], [state, energy_out])
        btn_pack.click(lambda st, s, d: on_packing(st, int(s or 800), bool(d), 42),
                       [state, pack_steps, chk_dee], [state, packing_out])
        btn_pack.click(lambda st, m, hb, surf, hl: on_render(st, m, hb, surf, hl),
                       [state, render_mode, chk_hb, chk_surf, highlight], [viewer_html])

        # ---- 分子动力学 ----
        btn_md_min.click(lambda st, ff, sol, ph: on_md_minimize(st, ff, sol, float(ph)),
                         [state, md_ff, md_solvent, md_ph], [state, md_out])
        btn_md_min.click(lambda st, m, hb, surf, hl: on_render(st, m, hb, surf, hl),
                         [state, render_mode, chk_hb, chk_surf, highlight], [viewer_html])
        btn_md_run.click(lambda st, ff, sol, ens, tp, dt, dur, eq, ph:
                         on_md_simulate(st, ff, sol, ens, float(tp), float(dt),
                                        float(dur), float(eq), float(ph)),
                         [state, md_ff, md_solvent, md_ensemble, md_temp, md_dt,
                          md_dur, md_equil, md_ph],
                         [state, md_out, md_plot, md_rmsf])
        btn_md_run.click(lambda st, m, hb, surf, hl: on_render(st, m, hb, surf, hl),
                         [state, render_mode, chk_hb, chk_surf, highlight], [viewer_html])

        btn_mutate_one.click(lambda s, p, t, st: on_compare_mutant(s, str(p), t, st),
                             [seq_input, mut_pos, mut_target, state], [state, one_msg, one_json])
        btn_mutate_one.click(lambda st, m, hb, surf, hl: on_render(st, m, hb, surf, hl),
                             [state, render_mode, chk_hb, chk_surf, highlight], [viewer_html])
        btn_scan.click(lambda s, t, p, st: on_mutation_scan(s, None, t, p, st),
                       [seq_input, scan_target, scan_positions, state], [scan_table, scan_msg])
        btn_scan.click(lambda st, m, hb, surf, hl: on_render(st, m, hb, surf, hl),
                       [state, render_mode, chk_hb, chk_surf, highlight], [viewer_html])

        btn_search.click(lambda s, st: on_similarity(s, st), [seq_input, state],
                         [hits_table, search_msg, state])
        btn_func.click(lambda s, st: on_function_prediction(s, st), [seq_input, state],
                       [func_out, state])
        btn_score.click(lambda s, st: _score(s, st), [seq_input, state],
                        [score_md, radar, detail_md, state])

        btn_screen.click(lambda s, st: on_biosafety(s, st), [seq_input, state],
                         [safety_md, safety_table, state])
        btn_export.click(lambda s, f, st: on_export(s, f, st), [seq_input, export_fmt, state],
                         [export_file, export_msg, state])
        btn_audit.click(lambda: _audit_rows(), None, [audit_table])
        btn_audit2.click(lambda: _audit_rows(), None, [audit_table2])

        # 底部日志面板
        btn_log_refresh.click(lambda lv, stg: _log_rows(lv, stg),
                              [log_level, log_stage], [log_table])
        log_level.change(lambda lv, stg: _log_rows(lv, stg),
                         [log_level, log_stage], [log_table])
        log_stage.change(lambda lv, stg: _log_rows(lv, stg),
                         [log_level, log_stage], [log_table])
        btn_log_clear.click(lambda: _clear_log_rows(), None, [log_table])

        btn_aa.click(lambda c: on_aa_card(c.split(" ")[0]), [aa_select], [aa_props, aa_rot])
        btn_aa.click(lambda c: on_aa_card_payload(c.split(" ")[0]), [aa_select], [aa_3d])

        # ---- 全自动设计流水线 ----
        def _pipe(seed, n, lo, hi, strat, mut, bk, net, pk, pks):
            pg = gr.Progress()
            table, report, msg, detail = on_pipeline_run(
                seed, n, lo, hi, strat, mut, bk, net,
                do_pack=pk, pack_steps=pks, progress=pg)
            # 流水线结束后顺带刷新底部日志面板
            return table, report, msg, detail, _log_rows()

        btn_pipe.click(
            _pipe,
            [pipe_seed, pipe_n, pipe_min, pipe_max, pipe_strategy, pipe_mut,
             pipe_backend, pipe_net, pipe_pack, pipe_pack_steps],
            [pipe_table, pipe_report, pipe_msg, pipe_json, log_table])

        def _auto(seed, n, lo, hi, strat, mut, bk, net, pk, pks,
                  target_total, target_commercial, rounds, minutes, stagnation,
                  state_path, resume):
            pg = gr.Progress()
            table, report, msg, detail = on_autonomous_run(
                seed, n, lo, hi, strat, mut, bk, net, pk, pks,
                target_total, target_commercial, rounds, minutes, stagnation,
                state_path, resume, progress=pg)
            return table, report, msg, detail, _log_rows()

        btn_auto.click(
            _auto,
            [pipe_seed, pipe_n, pipe_min, pipe_max, pipe_strategy, pipe_mut,
             pipe_backend, pipe_net, pipe_pack, pipe_pack_steps,
             auto_target_total, auto_target_commercial, auto_rounds, auto_minutes,
             auto_stagnation, auto_state, auto_resume],
            [pipe_table, pipe_report, pipe_msg, pipe_json, log_table])
        btn_auto_stop.click(on_autonomous_stop, None, [pipe_msg])

        gr.Markdown(
            "<div class='pf-note'>本工具输出的所有预测与评分均为计算模型结果，"
            "不构成实验指导；涉及生物活性序列的操作须经机构生物安全委员会(IBC)审批。"
            "所有导出操作均经过内置毒素基序筛查并记入审计日志。</div>")

    return demo


def _score(seq_text: str, st: Optional[dict]):
    """生成综合评分与雷达图。"""
    state = get_state(st)
    clean, _ = AA.validate_sequence(seq_text or "")
    if not clean:
        return "请先输入序列", None, "", state
    energy = state.get("energy")
    if energy is None and EN is not None and state.get("structure"):
        try:
            energy = EN.total_energy(state["structure"])
        except Exception:
            energy = None
    report = SC.full_report(clean, state.get("structure"), state.get("hits"),
                             state.get("annotations"), energy)
    state["energy"] = energy

    md = [f"## 综合得分：**{report['overall_score']}** / 100", ""]
    md.append(f"- 设计质量分：{report['design_quality']['score']}")
    md.append(f"- 功能潜力分：{report['functional_potential']['score']}")
    md.append(f"- 可开发性分：{report['developability']['score']}")
    md.append("")
    md.append("### 维度明细")
    md.append("")
    md.append("| 维度 | 得分 |")
    md.append("| --- | --- |")
    for k, v in report["developability"]["components"].items():
        md.append(f"| {k} | {v} |")

    fig = None
    try:
        plt = _mpl_pyplot()
        if plt is None:
            raise RuntimeError("matplotlib 不可用")
        comps = report["developability"]["components"]
        labels = list(comps.keys())
        values = [comps[k] for k in labels]
        angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
        vals = values + values[:1]
        angs = angles + angles[:1]
        fig, ax = plt.subplots(figsize=(5.2, 5.2), subplot_kw={"polar": True})
        ax.plot(angs, vals, color="#1e88e5", linewidth=2)
        ax.fill(angs, vals, color="#1e88e5", alpha=0.25)
        ax.set_xticks(angles)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylim(0, 100)
        ax.set_title("可开发性雷达图", fontsize=12)
        fig.tight_layout()
    except Exception:
        fig = None

    return "\n".join(md), fig, SC.report_markdown(report), state


def _audit_rows() -> List[List[object]]:
    """读取审计日志。"""
    if BS is None:
        return []
    try:
        rows = BS.AuditLog().query(limit=100)
    except Exception:
        return []
    out = []
    for r in rows:
        out.append([r.get("timestamp", ""), r.get("action", ""), r.get("risk_level", ""),
                    r.get("length", 0), str(r.get("sha256", ""))[:12]])
    return out


def _log_rows(level: str = "全部", stage: str = "全部",
              limit: int = 200) -> List[List[object]]:
    """读取流水线运行日志。

    ``level`` / ``stage`` 为「全部」时不过滤。阶段过滤用的是
    ``pipeline.STAGE_NAMES`` 里的中文名，与日志中记录的阶段名一致。
    """
    if RL is None:
        return []
    try:
        rows = RL.RunLog().query(
            limit=limit,
            stage=None if stage in ("全部", "", None) else stage,
            level=None if level in ("全部", "", None) else level)
    except Exception:
        return []
    out = []
    for r in rows:
        out.append([
            str(r.get("timestamp", ""))[:19].replace("T", " "),
            r.get("level", ""),
            r.get("stage", ""),
            r.get("candidate", ""),
            r.get("elapsed") if r.get("elapsed") is not None else "",
            str(r.get("message", "")),
        ])
    return out


def _clear_log_rows() -> List[List[object]]:
    """清空运行日志并返回空表（审计日志不受影响）。"""
    if RL is not None:
        try:
            RL.RunLog().clear()
        except Exception:
            pass
    return []


def launch(server_name: str = "127.0.0.1", server_port: int = 7860, share: bool = False):
    """启动应用。"""
    demo = build_app()
    # Gradio 6：theme / css 已迁移到 launch() 参数
    demo.launch(server_name=server_name, server_port=server_port, share=share,
                theme=gr.themes.Base(primary_hue=gr.themes.colors.blue,
                                     neutral_hue=gr.themes.colors.slate),
                css=THEME_CSS)
