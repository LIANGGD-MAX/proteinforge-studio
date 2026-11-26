# ProteinForge Studio —— 技术设计与 API 规范

本文档对应《设计文档.md》模块六「系统架构与工程规范」，说明当前实现的架构选型、
核心算法、数据结构与对外接口。Phase 3 将把本文的 Gradio 同步接口替换为
FastAPI + Celery 的异步流水线，接口语义保持不变。

> **项目定位**：蛋白质结构的**能量评估与优化平台**。
>
> 本文档描述的接口中，与结构「获取」相关的部分（`structure_prediction`、
> `predict_structure`）优先使用 AlphaFold DB 模型与 PDB 实验结构模板；
> 本地理想几何回退仅供流程演示，不代表真实三维构象，接口返回中带有
> `method = "local_geometric"` 与 `confidence = 0.15` 的明确标注。
>
> 能量相关的接口（`total_energy`、`energy_report`、`per_residue_energy`、
> `packing`）是本项目的核心能力，其参数有文献出处并通过真实结构上的
> 诱饵判别测试验证，详见 §4.2。

---

## 一、技术选型与理由

| 层 | 选型 | 理由 |
| --- | --- | --- |
| 计算语言 | Python 3.11+ | 科学计算生态成熟（NumPy/Biopython/SciPy/MDAnalysis） |
| 界面 | Gradio 6 | 单页应用、免前端构建、内嵌 py3Dmol HTML 与交互组件，MVP 交付最快 |
| 3D 渲染 | py3Dmol + 3Dmol.js（CDN） | 纯前端渲染 10 万原子级场景无压力，风格切换与拾取开箱即用 |
| 几何/能量 | 纯 NumPy | 无编译依赖，CPU 即可完成片段级 packing 与退火 |
| 序列分析 | Biopython | ProtParam 直接给出 MW/pI/GRAVY/消光系数/不稳定指数，标准可靠 |
| 外部结构源 | AlphaFold DB + RCSB PDB | 无需本地权重文件；AFDB 提供 pLDDT 置信度，RCSB 提供实验结构与 BLAST 检索 |
| 功能注释 | UniProt REST | 条目结构稳定，字段齐全（GO/EC/功能描述） |
| 持久化 | SQLite | 单文件、零运维，满足审计日志（`audit_log`）与运行日志（`run_log`）分表的写入与检索需求 |

> **Gradio 6 兼容性说明**：`gr.HTML` 注入的内联 `<script>` 在 Gradio 6 中不再执行，
> 因此 3Dmol 场景改用 `gr.HTML(value=..., html_template=...)` 配合 `js_on_load`
> 构建：3Dmol.js 由 `<head>` 注入，场景脚本在 `js_on_load` 中运行。

**明确不选型的方案及原因**

- *ESMFold 在线 API / Hugging Face 权重*：当前部署环境 DNS 不可达（实测
  `api.esmatology.com` 解析失败、`huggingface.co` 连接超时），且 `esmfold_v1.pth`
  在官方 CDN 返回 403。故结构获取改走「AFDB 复用 + PDB 模板同源建模 + 本地几何回退」
  三级降级链，接口预留 ESM 后端插入位。
  本地推理路径同样不通：实测 `import esm` 失败（包未安装），
  `Efacebook/esmfold_v1` 权重 403，且已安装的 torch 为 CPU-only 构建
  （`torch.cuda.is_available() = False`）。因此精度基准
  （`tests/benchmark_structure_accuracy.py`）的 ESMFold 一侧标注为「缺失」，
  不用推测值填充。
- *Foldseek 在线服务*：`search.foldseek.org` DNS 不可达；PyPI 亦无官方包。
  已实现**本地 foldseek 可执行文件检测**，并用环境变量 `PF_FOLDSEEK_DB` 指定本地
  结构库路径；两者齐备时 `search_by_sequence_ex` 优先走本地 `easy-search`
  （更快且不依赖网络），否则降级到 RCSB BLAST 序列检索 + Kabsch 叠合 RMSD 计算。

---

## 二、系统架构

```
┌───────────────────────────────────────────────────────────────────┐
│  表现层  Gradio 6 单页应用 (proteinforge/ui.py)                    │
│  ① 序列编辑器  ② 结构设计与3D可视化（能量分析 / 侧链 packing）        │
│  ③ 突变分析与RMSD对比  ④ 功能预测与开发性评估                        │
│  ⑤ 生物安全筛查  ⑥ 氨基酸数据库                                    │
│  ⑧ 全自动设计流水线 + 底部「运行日志与审计记录」面板                │
├───────────────────────────────────────────────────────────────────┤
│  应用服务层                                                        │
│  sequence.py    序列编辑 / 理化性质 / 密码子优化 / 修饰 / 二硫键     │
│  structure_prediction.py  结构获取降级链 / 局部比对 / RMSD          │
│  scoring.py     溶解度 / 聚集 / 免疫原性 / 表达 / 降解热点 / 评分    │
│  biosafety.py   毒素基序筛查 / UniProt+PDB 家族检查 / 审计 / 导出门控 │
│  similarity_search.py  RCSB BLAST 检索 / UniProt 注释 / 功能推断     │
│  pipeline.py    候选生成 / 七阶段筛选 / 商业前景排名（阶段级日志埋点）│
│  runlog.py      运行日志（阶段 / 级别 / 耗时 / 结构化 detail）        │
├───────────────────────────────────────────────────────────────────┤
│  算法层                                                          │
│  geometry.py    NeRF 内部坐标 / 主链侧链构建 / 二级结构 / 扭转角     │
│  energy.py      vdW / 氢键 / Coulomb+Debye-Hückel / 溶剂化 / Rama   │
│  packing.py     旋扭图 / DEE(Goldstein 旋扭子级) / Metropolis 退火   │
│  md.py          OpenMM 能量最小化 / NVT-NPT 模拟 / RMSD-RMSF-Rg 分析 │
│  pdb_format.py  PDB v3 列位写出规范（ATOM/TER 记录，md/viewer/导出共用）│
├───────────────────────────────────────────────────────────────────┤
│  数据层                                                          │
│  amino_acids.py  氨基酸主数据（32 条目，含旋扭库与 Rama 区域）       │
│  data/audit.db   SQLite：audit_log（审计）+ run_log（运行日志）分表  │
│  data/pdb_cache/ PDB 坐标本地缓存                                  │
└───────────────────────────────────────────────────────────────────┘
```

Phase 3 目标架构（本文档已给出接口语义）：
`React/Next.js + Mol*` 前端 → `FastAPI` REST + WebSocket → `Celery/Redis`
异步任务（长时 MD） → `OpenMM/GROMACS` 计算节点 → `PostgreSQL + MinIO`。

---

## 三、核心数据结构

### 3.1 统一结构对象

全系统唯一的结构表示，JSON 可序列化：

```python
structure = {
    "sequence": "MALWM...",
    "name": "model",
    "residues": [
        {
            "index": 1,               # 1-based 残基编号
            "resname": "MET",         # 三字母
            "code": "M",              # 单字母
            "atoms": {                # 原子名 -> [x, y, z]
                "N": [...], "CA": [...], "C": [...], "O": [...], "CB": [...],
            },
            "plddt": 92.4             # 可选：AlphaFold 置信度
        }
    ],
    "metadata": {"method": "alphafold_db", "uniprot": "P01308", ...}
}
```

设计要点：原子名统一使用 IUPAC 大写；`plddt` 挂在残基级而非原子级，
便于 3Dmol 的 `colorValue: "plddt"` 直接消费。

### 3.2 预测结果对象

```python
PredictionResult:
    structure     : Optional[dict]
    method        : "alphafold_db" | "pdb_template" | "local_geometric" | "failed"
    method_label  : str            # 中文说明，直接上界面
    confidence    : float          # 0-1
    plddt         : Optional[float]
    template_id   : str            # UniProt accession 或 PDB ID
    alignment     : List[(q_idx, t_idx, len)]   # 局部比对块
    identity      : float          # 比对一致性
    coverage      : float          # 查询序列被覆盖比例
    warnings      : List[str]
    elapsed       : float
```

### 3.3 理化性质对象

```python
PhysicochemicalProperties:
    length, molecular_weight, theoretical_pI, gravy, instability_index,
    extinction_coefficient, extinction_coefficient_reduced, charge_at_pH7,
    aromaticity, net_charge{pH→charge}, composition{aa→count}, by_class{class→count},
    mean_hydropathy, fraction_hydrophobic, half_life_estimate, molar_extinction
```

### 3.4 安全筛查结果对象

```python
{
  "risk_level": "safe" | "caution" | "high",
  "hits": [{"family", "category", "motif", "label", "position", "identity", "coverage"}],
  "summary": "中文结论",
  "screened_at": ISO8601,
  "sequence_length": N,
  "database_check": {"status": "ok"|"skipped", "toxicity_hit_ratio": float, ...}
}
```

---

## 四、核心算法说明

### 4.1 NeRF 内部坐标几何

由已定位的三个原子 a、b、c 与内坐标 (键长 d、键角 θ、二面角 φ) 计算第四原子：

```
b' = b/|b|,  c' = c/|c|
m  = b' × c'                    # 垂直于 b'c' 平面的法向
d' = -d·cosθ·b' + d·sinθ·(cosφ·m + sinφ·(b'×m))
p_d = a + d'
```

主链按 N-CA-C(=O)-N 的理想键长键角（1.458 / 1.525 / 1.329 / 1.231 Å，
111.2° / 116.2° / 120.8°）与 ω=180° 逐残基延展；侧链自 CB 起按 chi1–chi4
设定二面角生长，芳香环末端原子回贴以保证共面性与键长误差 < 0.05 Å。

**关键几何约定**（已由 1CRN / 1UBQ / 1MBO 实测结构标定）：

- CB 布点的参考框架为 `(C, N, CA)`，对应等效扭转角 `CB_NERF_TAU = -117.16333°`，
  使 `t(N, CA, C, CB) = -120°`（L-型氨基酸）。若误用 `(N, CA, C)` 框架，
  CB 会落到错误半空间，实测 RMSD 偏差可达数 Å。
- 二面角采用 IUPAC 约定（与 Biopython 一致）：
  `b0 = -(p1-p0)`、`b1 = unit(p2-p1)`、`v = b0 - b1(b0·b1)`、`w = b2 - b1(b2·b1)`，
  `atan2(dot(cross(b1,v),w), dot(v,w))`。
- 芳环 χ2 标定：`geometry` 内部 χ2 即标准 χ2（PHE/TYR/TRP 用 `t(CA,CB,CG,CD1)`，
  HIS 用 `t(CA,CB,CG,ND1)`），标定系数 1.0000。
- 侧链 χ 反算：`geometry._SIDECHAIN_SPECS` 每条为
  `(原子名, 父原子, 框架(A,B,C), 键长, 角度, "chi", 索引, 偏移)`，
  实际生成的是 `t(a,b,parent,name)`，故 χ = 该值 − 偏移；
  同一 χ 索引只取**首次出现**的原子（偏移为 0），
  分支原子（Val 的 CG2、Thr 的 CG2 等）不污染 χ 值。

### 4.2 Rosetta 风格全原子能量函数

总分 `E_total = E_vdw + E_hbond + E_elec + E_solv + E_rama + E_rotamer`（单位 kcal/mol）。

- **van der Waals**：Lennard-Jones 12-6
  `E = 4ε[(σ/r)¹² − (σ/r)⁶]`，元素对 σ/ε 查表；对 `r < 0.5σ` 的区域做能量上限截断
  防止数值爆炸；截断半径 8 Å 并做 shift 平滑。
- **氢键**：方向依赖双项
  `E = −w · f(r_DA) · f(r_HA) · g(θ_DHA) · g(θ_AHX)`（`w = 0.9`），其中
  - `f(r_DA)`：供体-受体距离项，`r_DA ≤ 2.9 Å` 取 1，`2.9 < r_DA ≤ 3.5 Å` 线性衰减；
  - `f(r_HA)`：H-受体距离项，`r_HA ≤ 2.5 Å` 取 1，`2.5 < r_HA ≤ 2.6 Å` 线性衰减；
  - `g(θ_DHA) = max(0, cos θ_DHA)²`：H 指向受体时取 1，背向时取 0；
  - `g(θ_AHX)`：受体所连重原子 X 与 H 的夹角 `∠X–A–H`，120° 取 1、90° 取 0，
    对受体的全部重原子邻居取最优。

  **供体 H 方向估计**（本模块的关键几何步骤，决定氢键能否被正确识别）：
  - 平面 sp² 供体（主链酰胺 N、ARG NE、TRP NE1、HIS ND1）有两个重原子邻居，
    三个取代基共面且夹角约 120°，故 H 位于两重原子方向的**反向平分线**上：
    `h = −(u₁ + u₂)/|u₁ + u₂|`，该方向落在肽平面内，正是反式肽键 N–H 的正确朝向；
  - 单重原子邻居供体（SER OG、THR OG1、TYR OH、CYS SG、LYS NZ、ASN ND2、
    GLN NE2、ARG NH1/NH2 及残基首位的主链 N）借邻居 X 的另一重原子 Y 组成参考系，
    按理想键角与扭转角用 NeRF 布点得到 H 位置；
  - 含多个 H 的基团（酰胺 NH₂、胍基 NH₂、铵基 NH₃）返回多个候选方向，
    逐个候选计算后取最有利者。

  **共价对排除**：肽键 N(i+1)···O(i) 仅隔约 2.25 Å，但属共轭的一对原子而非氢键，
  必须按 1-2/1-3 关系排除，否则会产生大量假阳性。

  3D 视图与能量表共用同一套判据（`energy.hbond_list`），保证两者显示的氢键一致；
  视图中虚线画在「估计的 H」与「受体」之间（H···A）。
- **静电**：Coulomb + Debye-Hückel 屏蔽
  `E = q_i q_j /(ε r) · exp(−κ r)`，`κ = 0.329·√I`（Å⁻¹，默认 I = 0.15 M）。
- **溶剂化**：隐式溶剂 GB/SA 近似，按溶剂可及面积与原子极性/疏水性系数加权。
- **Ramachandran**：由 `amino_acids.rama_penalty(code, φ, ψ)` 给出统计势，
  另加 ω 项与手性检查。
- **旋扭子**：按残基类别给经验堆积能（疏水堆积为负、极性带电组合为正）。

**参数来源与单位**。能量单位统一为 **kcal/mol**（AMBER ff99SB 的原始单位）；
Rosetta 的 REU 与 kcal/mol 的换算为 1 REU ≈ 0.443 kcal/mol（×2.26），
代码中以 `energy.REU_PER_KCAL = 2.26` 常量记录。

范德华 σ / ε 逐元素取自 **AMBER ff99SB 蛋白力场**
（Cornell et al. 1995, J. Am. Chem. Soc. 117:5179-5189；
Maier et al. 1995, J. Chem. Theory Comput. 11:3696-3721；
OpenMM 分发的 `amber99sb.xml` 与 AmberTools 的 `parm99.dat` 一致）：

| 元素 | σ (Å) | ε (kcal/mol) | AMBER 原子类型 |
|---|---|---|---|
| C  | 3.4000 | 0.086 | C（羰基碳） |
| N  | 3.2500 | 0.170 | N / N2 / N3（酰胺氮） |
| O  | 2.9600 | 0.210 | O / O2（羰基氧） |
| S  | 3.5636 | 0.250 | S / SH（硫醚、巯基硫） |
| SE | 3.9000 | 0.300 | AMBER 未收录硒，按 Se 比 S 更大更极化的常规外推取值（占位用） |

部分电荷取自 **AMBER ff14SB 逐残基逐原子电荷**
（`proteinforge/amber_charges.py`，Maier et al. 2015 JCTC 11:3696-3713，
由 `tools/gen_amber_charges.py` 从 OpenMM 分发的 `amber14/protein.ff14SB.xml`
抽取）。本项目是重原子模型，故按 united-atom 把氢的电荷合并到母重原子；
残基净电荷恰等于形式电荷（ASP/GLU −1、LYS/ARG +1、N 端 +1、C 端 −1）；
首残基用 N 端模板、末残基用 C 端模板，二硫键半胱氨酸用 CYX 模板，
HIS 取 HID（与本项目氢键供体表一致）；ff14SB 未收录的非标准残基
（SEC/PYL/MLY 等）才回退到旧的粗粒化近似电荷。
代价是静电项仍只到量级正确：重原子 united-atom + 无显式溶剂 +
HIS 互变异构固定为 HID，不能用于计算真实 pKa 或结合自由能。

溶剂化项的极性/疏水系数、Ramachandran 统计势、旋扭子堆积能在 AMBER / CHARMM 中
均无对应量，属本项目的经验权重。

参数表由 `tests/test_forcefield_provenance.py` 逐项对照 OpenMM 的 `amber99sb.xml`
校验，防止无声漂移。

**实现要点：原子间距离与共价关系只算一次**。vdW、静电、溶剂化、氢键四个分项都需要
原子间距离，1-2/1-3/1-4 共价关系也要按原子对判定；若各分项各自遍历，同一对原子的距离
会被重复计算（1002 原子的结构实测超过 100 万次），共价关系也被重复判定十万次以上。
本模块用 `_PairTable` 统一提供：

- 以**空间网格**（cell list）一次性枚举原子对，网格边长取 12 Å（不小于近程截断半径 8 Å，
  故「距离 < 8 Å 的对必然落在索引相差 ≤1 的格子」这一前提成立）。网格索引相差 ≤1 的对
  距离可能 < 8 Å（近程区，供 vdW / 氢键 / 溶剂化使用）；相差更大的对距离必然 > 8 Å
  （长程壳层，8~20 Å，仅带电原子对参与静电项）；两者互不重叠，故**同一对原子的距离
  只计算一次**。网格边长只影响建表效率、不影响结果：实测 1UBQ 建表耗时
  cell=8 → 42.9 ms、10 → 31.5 ms、12 → 26.9 ms、16 → 27.4 ms。
- 1-2/1-3（排除）与 1-4（缩放）是纯拓扑量，建表时按原子整理成集合，判定由 O(邻居数)
  降为 O(1)。
- 溶剂化的埋藏度（6 Å 内邻居数）直接由原子对表统计；旋扭子的局部密度（残基质心 8 Å 内
  原子数）用 KD 树做精确球查询，每个残基只统计自己球内的原子，不枚举残基对
  （实测 1UBQ：网格取回 20994 个原子，实际在球内仅 5610 个）。
- 氢键候选对直接在原子对表上向量化筛选（距离落在 2.2~3.5 Å、非共价、一端供体一端受体），
  不必对「供体 × 受体」做组合枚举（1UBQ：112×120 = 13440 次组合 → 实际候选 2316 次）。

实测 120 残基（1002 原子）结构：距离计算次数 169 万 → 5.6 万（约 30 倍减少），
总能量耗时 1.55 s → 0.14 s；数值结果与改造前完全一致。

**重原子模型的边界处理**。本模块是重原子能量模型（氢的位置由几何估计，不显式建氢），
因此进入原子对表的必须是重原子。真实 PDB 中的三类结构细节若不处理，会产生
数量级可观的假排斥——这些缺陷只有在真实结构上验证才会暴露：

- **显式氢原子**：PDB 中氢原子名可以是 `HG1`/`HH`，也可以带数字前缀（`1HB`/`2HB1`）。
  若被误判为碳，1 Å 的 X–H 共价键会被当成两个碳原子之间的接触，产生上万 kcal/mol 假排斥。
  故 `_element_of()` 识别出氢后一律跳过（`_collect_atoms`）。
- **末端氧 OXT**：羧基末端残基的 `OXT` 与 `C` 成键（1.24 Å）。若骨架键表缺少这一条，
  该原子对会被当成普通接触，单对贡献可达 3 万~5 万 kcal/mol。
- **二硫键 SG–SG**：结构字典中没有二硫键记录，而真实二硫键的 SG–SG 距离约 2.05 Å。
  故按「跨残基且 SG–SG ≤ 2.5 Å」判定为共价键并排除，否则 1CRN 的 3 对半胱氨酸
  会凭空多出 700~950 kcal/mol 假排斥。

**能量评分的标定与判别力**。`scoring` / `pipeline` 用「每残基平均总能量」映射到
0~100 分，标定区间取 `[−4.0, +4.0]` kcal/mol/残基。依据是真实实验结构的实测值：
天然折叠构象每残基能量区间约 −4.10 ~ −0.00 kcal/mol（1MBO −4.10 / 1A3N −3.85 /
1CRN −3.71 / 1UBQ −3.35 / 1SHG −3.10），侧链自碰撞构象 > +3.9 kcal/mol/残基。

标定下限取得过窄是有害的：原先取 −2.5 时，多数天然结构的每残基能量被截断到
满分，天然与诱饵的得分差异被抹平。实测（`tests/benchmark_decoy.py`，
保持主链不动、随机旋转侧链生成同序列诱饵）：

| 标定下限 | 天然得分均值 | 诱饵得分均值 | 天然判优率 |
|---|---|---|---|
| −2.5 | 87.6 | 80.5 | 43/90（≈随机） |
| −3.5 | 83.8 | 73.6 | 85/90 |
| **−4.0** | **79.9** | **69.1** | **90/90** |

**PDB 解析的 MODEL 约定**。NMR 条目含多个 MODEL（2PTL 有 21 个），每个 MODEL 是
同一结构的独立构象（模型间 Cα RMSD 可达 4 Å）。若不区分，各 MODEL 的原子会按残基号
互相覆盖，最终留下的是最后一个 MODEL 的坐标——结果随文件版本漂移。
`structure_prediction.parse_pdb_atoms` / `parse_pdb_resnames` 约定**只取第一个 MODEL**。

**同一结构不被求值两次**。除分项内部共享原子对表外，接口层还做了三处收敛：

- `energy_report(structure, energy=None)` 与 `energy_markdown(structure, energy=None)`
  接受已算好的总能量结果。界面「能量分析」此前先调 `total_energy` 再调
  `energy_markdown`（内部又算一次），现改为复用同一份结果。
- 原子对表**按结构内容摘要缓存**（`_get_pair_table`，最多保留 4 张表，LRU 淘汰），
  `total_energy` 与 `hbond_list` 共用同一张表，氢键计算结果也随表缓存。
  3D 视图每次刷新都会调用 `hbond_list`，此前它会另建一张 3.5 Å 轻量表，
  其近程对 100% 是完整表近程对的子集，等于把同一批原子距离再算一遍；
  现改为复用完整表，实测 1UBQ 连续 10 次 `hbond_list` 合计 9.5 ms
  （此前每次约 30 ms），氢键条目与完整表逐条一致。
- `packing.pack` 在全量复核时会对**打包构象**与**输入构象**各求值一次（两个不同
  结构，必须各算一次），并把两份完整能量分解随结果返回
  （`energy_detail` / `initial_energy_detail`）。界面「执行侧链 packing」与
  全自动流水线此前会在此之后再调一次 `total_energy`，等于把打包结构重算第三遍；
  现改为直接复用 `energy_detail`。实测 `on_packing` 触发的完整求值次数
  由 3 次降为 2 次，且能量数值不变。

### 4.3 Dead-End Elimination（Goldstein 判据）

实现采用**旋扭子级**的 Goldstein 判据，而非位点级近似。

设位点 i 的旋扭子 r、r'，i 的邻居为 j、k，则三元组能量

```
E(i, r; j, k) = env(i,r) + P_ij(r,r_j) + P_ik(r,r_k) + P_jk(r_j,r_k)
```

要求对**所有** r_j、r_k 都有 `E(i,r; j,k) > E(i,r'; j,k)`。其中
`P_jk(r_j,r_k)` 与 r 无关，比较时抵消；对 r_j、r_k 分别取最小值后得判据

```
min_{r_j}[P_ij(r,r_j) − P_ij(r',r_j)]
+ min_{r_k}[P_ik(r,r_k) − P_ik(r',r_k)]
+ env(i,r) − env(i,r')  >  0
```

该式对 r_j、r_k 相互独立，可用成对能量矩阵的列间最小值一次性判定，
复杂度 O(邻居数²)。若存在 r' 使上式对**所有**三元组 (j,k)（j、k 互为邻居）
同时成立，则 r 在任何最优解中都不可能出现，可安全淘汰。

两条判定规则：

1. **Goldstein 三元判据**：对所有成三元组的邻居对 (j,k)，上式均成立 → 淘汰 r。
2. **总能量判据**（单点支配）：所有邻居上的最小能量差之和为正，
   即无论邻居如何取旋扭子，r' 都比 r 更优 → 淘汰 r。

约束：每个位点的「原始构象」候选（索引 0）永不淘汰，保证 packing 结果
不劣于输入构象。迭代至不动点（最多 6 轮）后转入模拟退火。

### 4.4 模拟退火 packing

Metropolis 准则 `P_accept = exp(−ΔE/T)`，温度按几何级数降温
（`T: 2.0 → 0.02`，步数内插出 `decay = (T_end/T_start)^(1/steps)`）；
ΔE 用**自能 + 成对能量矩阵**做增量计算（O(位点度数)），不重复做全量能量评估。

初始解取每个位点的原始构象候选，故退火轨迹单调不劣。退火结束后用
`energy.total_energy()` 做**全量复核**：若打包后总能量高于打包前，
自动回退到输入构象（`reverted=True`），保证「结果不劣于输入」。

性能实测（65 位点 / 800 步）：约 1.5 s，其中 DEE 约 0.1 s、退火约 1.2 s，
满足「≤ 3 s / 50 残基」的规范。

### 4.5 结构获取的三级降级链

```
序列 → RCSB BLAST 检索
        ├─ 命中实体有 UniProt → AlphaFold DB 拉取预测模型（含 pLDDT）→ 模板建模
        └─ 否则               → PDB 实验结构下载 → 局部比对 → 主链搬运 + 侧链重建
无任何命中 → 本地理想几何模型（Chou-Fasman 二级结构 + NeRF 延展）
```

局部比对采用 Smith-Waterman（纯 NumPy，打分 +2/−1，gap −2），
回溯得到比对块序列 `(q_idx, t_idx, len)`，据此完成坐标搬运。

**残基编号映射（搬运正确性的关键）**

比对块给出的是「实体序列位置」，而坐标文件用的残基编号各不相同，
三者不能混用：

| 坐标来源 | 残基编号含义 | 换算依据 |
| --- | --- | --- |
| PDB 实验结构 | PDB `auth` 编号（常带跳号/插入码） | `auth_to_entity_poly_seq_mapping`（`/core/polymer_entity_instance/{pdb}/{asym_id}`） |
| AlphaFold DB 模型 | UniProt **全长**编号（1..N） | SIFTS `rcsb_polymer_entity_align[0].aligned_regions`（`entity_beg_seq_id`/`length`/`ref_beg_seq_id`） |

映射接口不可用时退化为「观测序列 + 局部比对」推断，作为兜底。
**必须走这层换算**：直接把实体序列下标当作残基编号，实测产生恒定约 3.8 Å 的
偏差（恰好是一次 CA–CA 距离），结构对比会被这个系统误差完全掩盖。

**RCSB 序列检索的服务端行为**（`_rcsb_sequence_search` 已处理）

1. 服务端内部 30s 上限，超时返回 **HTTP 500**（不是 4xx）——属可重试的临时失败；
2. 失败结果按查询内容缓存，同一查询串恒得同一失败 ticketId，原样重试无效，
   改动查询串一个字符即分配新 ticket 并正常返回。

实现策略为「原样重试 3 次 → 等价扰动查询（去首残基 / 末尾追加 X）再试」。
检索失败与「检索成功但无同源」分别以 `network_ok` 区分。

**精度实测**（`tests/benchmark_structure_accuracy.py`，8 个实验结构）：

| 降级级别 | 平均 Cα RMSD |
| --- | --- |
| 第 1 级 AlphaFold DB 复用 | 0.894 Å |
| 第 2 级 PDB 实验结构模板 | 0.000 Å（搬运保真度自检） |
| 第 3 级 本地理想几何 | 30.363 Å |

pLDDT 分档与实际 Cα 偏差单调对应（very high 0.474 Å → confident 0.830 Å
→ low 1.760 Å → very low 4.452 Å），共 840 个配对残基平均 0.591 Å。
ESMFold 一侧本机不可用，基准中标注为缺失。

### 4.6 RMSD 比较

Kabsch 最小二乘叠合：中心化 → 协方差矩阵 `H = Pᵀ·Q` → SVD `H = U·S·Vᵀ` →
手性修正 `D = diag(1, 1, sign(det(U·Vᵀ)))` → **最优旋转 `R = U·D·Vᵀ`**
→ 叠合后计算 RMSD 与逐残基偏移，用于突变扫描排序。

> 注意：`R = Vᵀ·D·Uᵀ` 求的是**逆旋转**，会把刚体变换误判为形变
> （实测刚体变换 RMSD 0.97 Å 而非 0）。工程内共四处 Kabsch 实现
> （`structure_prediction.kabsch_rmsd` / `compare_structures`、
> `similarity_search._kabsch_rmsd`、`md._kabsch_rotation`）均已按上式修正，
> 并由 `tests/test_structure_mapping.py` 覆盖（刚体变换 RMSD = 0.000000）。

### 4.7 分子动力学模拟引擎

实现文件 `proteinforge/md.py`，底层依赖 OpenMM。

**流水线**：结构字典 → 标准 PDB 文本 → `app.PDBFile` 解析 → `Modeller.addHydrogens(ff, pH)`
分配质子化状态 → `ForceField.createSystem` → `openmm.Context` → 积分器推进。

**结构准备要点**

- 非标准残基（SEC/PYL/…）映射为标准残基并同步改原子名，否则力场模板匹配失败
- C 端补 `OXT` 帽基：羧基碳为 sp2 杂化，`OXT` 绕 C—CA 轴由 C→O 旋转 123° 构造，
  放在 C—O 反方向会形成 180° 错误键角并产生 7.3×10⁶ kJ/mol/nm 的伪力
- 二硫键以 `CONECT` 记录写出；原子名 → 元素符号映射用于 PDB 第 77–78 列

**能量最小化**（两级）

1. 自研最速下降：下降方向取**力方向** `F = −∇E` 并按原子限幅（单步位移 ≤ 0.002 nm），
   Armijo 回溯线搜索（失败 ×0.5），相对下降阈值 `1e-4·|E|`（OpenCL 为单精度，
   绝对阈值会低于数值噪声而使线搜索永不收敛）
2. OpenMM `LocalEnergyMinimizer`（L-BFGS）收尾，容差 5 kJ/mol/nm

**接触距离下限保护**：隐式溶剂（GBn2/OBC）无空间截断，异号电荷靠近时库仑项按
`−1/r` 发散，坐标轻微重叠即产生虚假的大负能量。因此以初始构型建立接触原子对集合
（截断 3.2 Å），要求最小化过程中任意原子对距离不低于 `max(0.9 Å, 0.85·d₀)`。

**系综与积分器**

| 系综 | 积分器 | 附加力 | 溶剂要求 |
| --- | --- | --- | --- |
| NVT | `LangevinMiddleIntegrator` | — | 隐式 / 显式均可 |
| NPT | `LangevinMiddleIntegrator` | `MonteCarloBarostat`（1 bar） | 仅显式溶剂（需周期性水盒） |

参数范围：温度 200–500 K、时间步长 1–2 fs、采样时长 ≤ 1000 ps、
平衡阶段默认 5 ps（用于消除初始结构残余应变，不计入分析）。

**自适应平衡（温度收敛保证）**：能量最小化会把结构压入较深的能量阱
（GB 隐式溶剂下尤其明显），动力学初期势能快速回升，这部分能量取自动能，
导致瞬时温度先明显低于目标值（实测约 240 K），需数 ps 才能被 Langevin 恒温器拉回。

因此平衡阶段采用**自适应续延**策略：

1. 以 0.5 ps 为一个统计块，块内多点采样求**块平均温度**（抵消瞬时涨落噪声）；
2. 先跑满用户请求的 `equil_ps`（视为**最小值**，默认 5 ps）；
3. 判据同时满足三条才判定收敛：最近两个滑动窗口（各 4 块）的平均温度都在
   目标 ±15% 容差内、末块温度也在容差内；
4. 未收敛则自动续延，上限 `MAX_EQUIL_PS = 100 ps`（实际预算为
   `max(4·equil_ps, 20 ps)`，并受 `MAX_STEPS` 硬上限约束）。

结果字典新增字段 `equil_ps`（实际平衡时长）、`equil_ps_requested`（用户设定值）、
`equil_converged`（是否收敛）、`equil_temperature`（平衡末滑动窗口平均温度）、
`equil_temp_series`（平衡期块平均温度序列）。

**分析输出**：CA-RMSD（Kabsch 叠合）、逐残基 RMSF（对全蛋白原子施加由 CA 求得的
刚体变换）、回转半径 Rg、氢键统计（d(D,A) < 3.5 Å 且 ∠D–H···A > 90°，
供体/受体由拓扑键连关系判定）、势能与瞬时温度。

瞬时温度按自由度 `3N − n_constraints` 计算：`T = 2·KE / ((3N − n_constraints)·k_B)`，
`k_B = 0.008314462618 kJ/mol/K`；若误用 `N − constraints` 会高估约 3 倍。

**资源保护**：模拟任务以模块级互斥锁串行化（多任务并发会占满硬件导致系统卡死）；
默认使用 **CPU 平台**且限制线程数（默认 4，可用 `PF_MD_THREADS` 调整）——
OpenCL/CUDA 在集成显卡上执行 PME 可能挂死驱动导致整机无响应，
故 GPU 平台需通过环境变量 `PF_MD_PLATFORM=OpenCL` 显式开启；
显式溶剂体系设有原子数上限（60 000），超出时提示缩短序列或减小水盒边距；
隐式溶剂体系另有原子数上限（20 000）—— GB 没有空间截断，每步能量按 O(N²) 计算，
原子数一多每步耗时成平方增长；另设残基数上限（800），在**建立体系之前**就拒绝
明显跑不动的规模，避免先加完水/力场再失败而白白消耗时间与内存。

**降级**：未安装 OpenMM 时 `MD_AVAILABLE = False`，对外函数抛出带中文说明的
`RuntimeError`，界面层按既有 try/except 模式降级并给出中文提示。

### 4.8 全自动设计流水线（模块八）

把「候选自动生成 → 序列编辑 → 结构建模 → 能量优化 → 功能预测 → 安全筛查
→ 综合评分排序」串成一条批处理管线，见 `proteinforge/pipeline.py`。

**阶段定义**（`STAGE_ORDER`，可按需裁剪执行）：

| 阶段 | 关键实现 | 降级路径 |
| --- | --- | --- |
| `generate` | 受约束随机采样（疏水片段、Pro 聚集、净电荷、半胱氨酸数约束）+ 去重 + 合法性校验 | 无（生成失败则整体退出） |
| `edit` | 逐位差异记录 + 密码子优化 CAI/GC | 密码子优化失败仅丢弃该字段 |
| `model` | `structure_prediction.predict_structure` | 失败则该候选结构分记 0，其余阶段继续 |
| `energy` | `energy.total_energy` + 可选 `packing.pack`（DEE + 退火） | packing 失败回退为未优化结构 |
| `function` | `similarity_search` 同源检索 → `scoring.functional_potential_score` | 无网络时降级为序列特征粗分类，置信度按特征强度给出 |
| `safety` | `biosafety.screen_sequence` 离线基序筛查 | 失败则风险等级记 `unknown`，安全分按惩罚 25 处理 |
| `score` | 五维加权 | 任一分项失败仅该项取默认值 |

**评分模型**：

- 商业前景分 = 可开发性 × 0.35 + 功能潜力 × 0.30 + 结构质量 × 0.20 + 安全性 × 0.15
- 综合总分 = 商业前景分 × 0.65 + 功能潜力 × 0.20 + 结构质量 × 0.15
- 能量分沿用 `scoring` 的标定（每残基 −4 kcal/mol 满分、+4 kcal/mol 零分）
- 推荐等级阈值：总分 ≥ 75 且商业分 ≥ 70 为「强烈推荐」，≥ 60 为「推荐」，
  ≥ 45 为「可考虑」，其余「不建议」；安全等级 `high` **一票否决**为「淘汰」

**资源保护**：候选数硬上限 60；单阶段异常不中断整条管线（记录为阶段失败信息）；
`local` 后端且关闭 packing 时实测 4 条候选约 4 s、含 packing 约 2 s/3 条。

**报告**：候选排名表 + 最优候选详情 + 前 3 名对比 + 结论与后续动作，
输出为 Markdown；JSON 明细剔除结构坐标以控制体积。

### 4.9 运行日志（阶段级工程诊断）

见 `proteinforge/runlog.py`。与审计日志（`biosafety.AuditLog`）**分工明确**：

| | 审计日志 `audit_log` | 运行日志 `run_log` |
| --- | --- | --- |
| 目的 | 合规留痕（谁、何时、对什么序列做了什么操作） | 工程诊断（每个阶段跑了多久、在哪一步失败） |
| 字段 | 时间、操作、风险等级、序列长度、SHA256、命中明细、是否导出 | 时间、级别、阶段、候选编号、耗时、说明、`detail_json` |
| 可清空 | **否**（合规要求） | 是 |

- 两表同处 `proteinforge/data/audit.db`（SQLite WAL 模式），分表存储，
  `RunLog.clear()` 只清 `run_log`，不影响 `audit_log`
- `RunLog` 接口：`record(level, stage, message, candidate, elapsed, detail) -> int`
  （写失败不抛异常，返回 0）、`query(limit, stage, level) -> List[Dict]`、
  `clear() -> int`、`stats() -> Dict`（按阶段统计次数/失败数/总耗时/平均耗时）
- 流水线埋点：`run_pipeline(..., logger=RunLog())`；每个阶段经 `_run_stage()` 统一计时，
  成功记 INFO、异常记 ERROR 且不中断整条管线；阶段名落库时经
  `pipeline.STAGE_NAMES` 转为中文。`logger` 为 `None` 时不记录

### 4.10 评测基准与实测结论

| 基准 | 脚本 | 结论 |
| --- | --- | --- |
| 诱饵判别力 | `tests/benchmark_decoy.py` | 天然结构对侧链扰动诱饵判优率 **96/96，AUC = 1.000** |
| 二级结构预测精度 | `tests/benchmark_secondary_structure.py` | Q3 = 0.52–0.54、Q2 ≈ 0.60，β-折叠召回 0.11–0.17 → **粗略参考级** |
| 能量 vs OpenMM AMBER ff14SB | `tests/benchmark_openmm_energy.py` | vdW 总量差 9.1%–24.9%，**逐残基 Pearson r = 0.996–0.999**；静电差改造前 134%–178% → 逐残基参数化改造后 **0.0%–1.0%**（q RMSE 0.1989 e → 0.0260 e，非 HIS 残基 0.0000 e） |

OpenMM 对照的实验设计：固定同一对原子集合、同一排除规则、同一能量函数形式，
**只替换参数来源**，把「粗粒化」这唯一一个变量隔离出来。

---

## 五、对外接口（当前 Gradio 回调即接口语义）

| 接口 | 入参 | 出参 | 说明 |
| --- | --- | --- | --- |
| `on_sequence_change` | seq_text | (state, stats_md, three_letter, msg) | 序列变更 → 统计刷新 |
| `on_mutate` | seq, op, pos1, pos2, payload | (new_seq, msg) | 点突变/插入/删除/替换/交换 |
| `on_codon_optimize` | seq, host | (dna, detail, note) | 密码子优化 + CAI/GC |
| `on_predict` | seq, backend | (state, msg, json) | 结构预测三级降级链 |
| `on_render` | state, mode, hbonds, surface, highlight | html | 3Dmol 视图 HTML |
| `on_residue_info` | state, index | markdown | 残基 φ/ψ、Ramachandran 判定、pLDDT |
| `on_measure` | state, mode, i1, i2, i3 | markdown | 距离/角度测量 |
| `on_energy_analysis` | state | (state, markdown) | 能量六分项 + 几何质量报告 |
| `on_packing` | state, steps, use_dee, seed | (state, markdown) | 侧链 packing（DEE + 退火），写回结构 |
| `on_md_minimize` | state, forcefield, solvent, ph | (state, markdown) | MD 能量最小化（最速下降 + L-BFGS），写回结构 |
| `on_md_simulate` | state, forcefield, solvent, ensemble, temperature, timestep_fs, duration_ps, equil_ps, ph | (state, markdown, plot, rmsf_rows) | MD 模拟（NVT/NPT），输出曲线与逐残基 RMSF |
| `on_mutation_scan` | seq, wt_struct, target, positions | (rows, msg) | 丙氨酸扫描（上限 60 位点） |
| `on_compare_mutant` | seq, pos, target | (state, msg, json) | 单突变建模 + RMSD |
| `on_similarity` | seq | (rows, msg, state) | RCSB 相似性检索 |
| `on_function_prediction` | seq, state | (markdown, state) | 同源注释驱动的功能推断 |
| `on_biosafety` | seq | (markdown, hits, state) | 毒素基序 + 数据库检查 |
| `on_export` | seq, fmt | (file, msg, state) | **安全门控**导出 + 审计 |
| `on_aa_card` | code | (props_md, rot_md, code) | 氨基酸理化性质卡片 |
| `on_pipeline_run` | seed, n, min_len, max_len, strategy, n_mut, backend, use_net, do_pack, pack_steps | (rows, report_md, msg, json) | **模块八** 全自动设计流水线：候选生成 → 七阶段筛选 → 商业前景排名 |
| `_log_rows` | level, stage, limit | List[List] | 运行日志表格数据（按级别/阶段筛选，阶段名为中文） |
| `_clear_log_rows` | — | List[List] | 清空运行日志（不影响审计日志），返回空表 |
| `_audit_rows` | — | List[List] | 审计日志表格数据（只读，不可清空） |

Phase 3 的 REST 映射（语义等价）：

```
POST   /api/sequence/mutate          {seq, op, pos1, pos2, payload} -> {seq, message}
POST   /api/sequence/codon-optimize  {seq, host}                   -> {dna, cai, gc}
POST   /api/structure/predict        {seq, backend}                -> {method, confidence, pdb}
POST   /api/structure/compare        {pdbA, pdbB}                  -> {rmsd, per_residue}
POST   /api/design/scan              {seq, target}                 -> [{position, rmsd}]
POST   /api/design/energy           {pdb}                         -> {vdw,hbond,elec,solv,rama,rotamer,total}
POST   /api/design/pack             {pdb, steps, use_dee, seed}   -> {structure, energy, chosen, dee_log}
POST   /api/md/minimize             {pdb, forcefield, solvent, ph} -> {structure, energy, iterations}
POST   /api/md/simulate             {pdb, forcefield, solvent, ensemble, temperature, timestep_fs, duration_ps, equil_ps}
                                                           -> {rmsd, rmsf, rg, hbond, temperature, energy}
GET    /api/amino-acids              ?code=X                       -> 氨基酸档案
POST   /api/biosafety/screen         {seq}                         -> 风险等级与命中
POST   /api/export                   {seq, format}                 -> 文件（受门控）
GET    /api/audit                    ?limit=100                    -> 审计日志
POST   /api/pipeline/run             {seed, n, strategy, backend, allow_network, do_pack}
                                                -> {ranked:[...], report, summary}
WS     /api/tasks/{id}/stream                                        → 进度推送
```

---

## 六、性能与工程规范

- **性能**：本地几何建模 ≤ 1 s/100 残基；packing（DEE+退火）≤ 3 s/50 残基；
  3D 渲染为浏览器端，10 万原子场景保持 60 fps（3Dmol.js）。
  实测（2026-11，65 位点 / 800 步）：packing 约 1.5 s（DEE 约 0.1 s、退火约 1.2 s、
  全量能量复核约 0.2 s），100 位点约 2.9 s，均满足规范。
- **健壮性**：所有外部网络调用带 15–60 s 超时并 try/except 降级，
  网络故障绝不导致程序崩溃；结构获取失败自动降级到下一级。
  MD 模拟额外加资源保护：任务串行化（互斥锁）、CPU 平台单线程、
  显式体系原子数上限，避免多任务并发或超大体系耗尽硬件资源。
- **安全**：导出前强制生物安全筛查，`high` 风险拦截并写审计日志；
  序列以 SHA256 摘要入日志；界面全局挂载免责声明。
- **数据**：PDB 坐标本地缓存于 `data/pdb_cache/`，避免重复下载。
- **编码**：核心数据与算法模块（`amino_acids.py` / `geometry.py` / `energy.py` /
  `packing.py` / `md.py`）与展示层（`ui.py` / `viewer.py`）严格分离，便于 Phase 3
  直接以 FastAPI 服务层复用。

---

## 七、安全与合规

1. 所有设计序列在导出前自动比对内置毒素基序表（BoNT/A-E、蓖麻毒素、
   葡萄球菌肠毒素、炭疽 lethal factor、破伤风毒素、白喉毒素、霍乱毒素、
   志贺毒素等）与 UniProt/PDB 家族检索。
2. 命中一致性超阈值时触发警告；`high` 风险阻止导出并记录审计日志。
3. 功能预测模块不提供任何增强病原体毒力或传播性的优化建议。
4. 界面与导出文件均声明：本工具禁止用于生物武器研发。
5. 所有 AI/计算模型结果附带免责声明：
   *本预测仅供研究参考，不构成实验指导，实际实验需遵循机构生物安全委员会(IBC)审批。*
