# ProteinForge Studio

**蛋白质结构的能量评估与优化平台**（桌面端 / Web 端）。

按《设计文档.md》六大模块实现，当前版本包含本地科研工作台 **ProteinForge Studio**
与外部真实模型驱动的 **ProteinForge Design SaaS MVP**。Studio 的结构计算在本地完成
（纯 numpy / Biopython）；SaaS 通过管理员配置的 HTTPS Provider 调用真实模型，
不内置或分发第三方模型权重。

## 开发方式披露

本项目的主要代码、测试、文档与部署配置由 **AI 编程助手在用户需求与决策指导下完成**，
属于 **AI 主导开发（纯 AI 编程）** 的项目。它不是由专业蛋白质设计团队、临床团队或
湿实验团队独立研发和认证的产品。

AI 参与开发不代表科学结论已经同行评审或实验验证。真实科研与商业使用前，请由领域专家
审查代码、复现基准并进行实验验证。欢迎通过 Issue 或 Pull Request 指出问题、补充证据。

---

## 项目定位与能力边界

这一节写在最前面，是为了说明本软件**真正做到了什么**、**没有做到什么**，
避免使用者把演示效果误当成定量结论。

### 核心能力：有实测数据支撑

| 能力 | 状态 | 实测证据 |
|---|---|---|
| **全原子能量函数** | 可用，参数有文献出处 | 范德华 σ/ε 取自 AMBER ff99SB（Cornell 1995 / Maier 1995）；天然结构对侧链扰动诱饵**判优率 96/96，AUC = 1.000**（随机 50%）；与 OpenMM AMBER ff14SB 对照，**逐残基 vdW Pearson r ≥ 0.996** |
| **侧链 packing** | 可用 | DEE 预筛选 + 模拟退火，增量 ΔE；打包后全量能量复核，能量变差自动回退 |
| **实验结构获取** | 可用 | AlphaFold DB 模型复用（含 pLDDT）/ PDB 模板同源建模 / 本地几何回退三级降级 |
| **分子动力学** | 可用 | 基于 OpenMM，AMBER ff14SB 等官方力场，NVT/NPT、隐式/显式溶剂 |
| **三维可视化** | 可用 | 3Dmol.js，Cartoon/表面/接触图/Ramachandran 散点/距离角度测量 |
| **生物安全筛查** | 可用 | 离线毒素基序特征表 + UniProt/RCSB 检索，high 风险阻止导出并留审计日志 |
| **可开发性评估** | 启发式 | 溶解度、聚集倾向、免疫原性、表达可行性、降解热点（均为简化实现） |

### 明确不具备的能力

这些是本软件**做不到**的事，使用时不应依赖：

- **不能从头生成可用的新蛋白**。本项目的结构生成是理想几何 NeRF 布点
  （`geometry.py` 自述「不具备真实三维结构精度」），产出的骨架只用于让流程跑通，
  **不是真实构象**。真正的从头设计需要扩散模型（RFdiffusion）或逆折叠模型
  （ProteinMPNN），当前环境无法达其权重（见下文「环境依赖与网络可达性」）。
- **不能替代实验结构测定**。能量、MD、二级结构预测均为计算模型结果。
- **静电项只到量级正确**。部分电荷已换成 AMBER ff14SB 逐残基电荷
  （`proteinforge/amber_charges.py`），与 OpenMM ff14SB 的逐原子电荷在
  非 HIS 残基上逐位一致；但仍是重原子 united-atom 模型、没有显式溶剂，
  不能用于计算真实 pKa 或结合自由能。
- **溶剂化项、Ramachandran 统计势、旋扭子堆积能是经验权重**，不是标准力场项。
- **功能预测依赖同源**。无同源时退化为序列特征粗分类，界面会标注置信度来源。

> 一句话：**这个软件能可靠地评估和优化一个已知序列的结构质量，
> 不能凭空创造出一个能用的新蛋白。**

---

## 快速开始

```bash
pip install -r requirements.txt
python app.py
# 浏览器打开 http://127.0.0.1:7860
```

Windows 后台常驻（关闭终端窗口后服务继续运行）：

```powershell
powershell -ExecutionPolicy Bypass -File run_server.ps1          # 启动
powershell -ExecutionPolicy Bypass -File run_server.ps1 -Status  # 查看状态与日志
powershell -ExecutionPolicy Bypass -File run_server.ps1 -Stop    # 停止
powershell -ExecutionPolicy Bypass -File run_server.ps1 -Restart # 重启
```

日志写入 `.run/server.log`，PID 记录在 `.run/server.pid`。
若浏览器报 `ERR_CONNECTION_REFUSED` 或静态资源 404，说明服务未在运行，先执行上面的 `-Status` 确认。
若启动时报 `httpx.InvalidURL: Invalid port ':1]'`，检查环境变量 `NO_PROXY`；
将其中格式不完整的 IPv6 条目改为 `localhost,127.0.0.1` 后重启即可。

连续自治搜索（无需打开 Web，每轮自动更换种子并排除历史序列）：

```bash
python app.py --autonomous
python app.py --autonomous --resume                 # 从默认状态文件继续
python app.py --autonomous --batch-size 12 --max-rounds 200 --max-minutes 240
python app.py --autonomous --network --backend auto # 联网同源检索与结构预测
python app.py --autonomous --state runs/search.json --output runs/result.json
```

默认在候选同时满足 **总分 ≥ 75、商业分 ≥ 70、结构建模成功、风险为 safe/low** 时停止。
每轮完成后原子保存搜索状态；若触发最大轮次、累计时长、连续无改进或连续失败上限，
进程会安全停止，可用 `--resume` 继续。Web 界面的“⑧ 全自动设计流水线”页也提供
开始/停止控制。这里的“有价值候选”只是计算筛选结果，不代表实验功能或结构已验证。

## 商业设计 SaaS（单节点 MVP）

面向生物科技研发团队的异步设计任务服务，入口为 `python -m proteinforge.saas_api`。
与科研演示模式的关键区别是：**商业任务禁止本地理想几何模型作为候选证据**，
只能调用管理员配置的外部设计与结构模型，且默认要求模型置信度 ≥ 0.7、风险为 safe/low。

### 1. 创建租户与 Provider

```bash
python -m proteinforge.saas_admin create-tenant --name "Acme Biotech" --quota 10000 --max-active-jobs 2
python -m proteinforge.saas_admin create-provider \
  --name "production-models" \
  --design-url https://design.example.test \
  --structure-url https://fold.example.test \
  --model customer-model-v1 \
  --api-key-env PROTEINFORGE_PROVIDER_KEY
python -m proteinforge.saas_admin list-providers
```

API Key 只在创建时显示一次，数据库仅保存 SHA256 哈希。Provider 密钥不写入数据库，
由服务进程通过 `PROTEINFORGE_PROVIDER_KEY` 等环境变量注入。租户不能自定义 Provider URL，
避免把服务变成任意内网请求代理。

### 2. 启动服务

```bash
export PROTEINFORGE_PROVIDER_KEY='replace-with-secret'
export PROTEINFORGE_SAAS_DB='./data/saas.db'
export PROTEINFORGE_SAAS_WORKERS=2
python -m proteinforge.saas_api
```

Windows PowerShell 使用 `$env:PROTEINFORGE_PROVIDER_KEY='replace-with-secret'`。
生产部署应在 API 前配置 HTTPS 反向代理，并限制数据库与密钥的宿主访问权限。

### 3. 提交与查询任务

```bash
curl http://127.0.0.1:8000/v1/design-jobs \
  -H "Authorization: Bearer $API_KEY" \
  -H "Idempotency-Key: campaign-2026-001" \
  -H "Content-Type: application/json" \
  -d '{
    "title": "stable enzyme candidates",
    "objective": "Design stable benign enzyme candidates for research",
    "provider_id": "PROVIDER_ID",
    "batch_size": 8,
    "max_rounds": 10,
    "target_total": 75,
    "target_commercial": 70,
    "min_model_confidence": 0.7,
    "max_minutes": 120
  }'

curl http://127.0.0.1:8000/v1/design-jobs/JOB_ID \
  -H "Authorization: Bearer $API_KEY"
curl http://127.0.0.1:8000/v1/design-jobs/JOB_ID/result \
  -H "Authorization: Bearer $API_KEY"
curl -X POST http://127.0.0.1:8000/v1/design-jobs/JOB_ID/cancel \
  -H "Authorization: Bearer $API_KEY"
curl http://127.0.0.1:8000/v1/usage -H "Authorization: Bearer $API_KEY"
```

任务状态为 `queued / running / succeeded / failed / cancelled`。提交时按
`batch_size × max_rounds` 预留配额，结束时按实际评估候选数结算；失败任务只结算已经发生的计算量。
同一租户的相同幂等键重复提交返回同一任务，不同请求复用同一键会被拒绝。

### 4. 真实模型 Provider 协议

设计接口接收 `model / seed_sequence / n_candidates / objective / constraints /
exclude_sequences / seed / policy`，返回：

```json
{"sequences": [{"sequence": "ACDEFGHIKL", "provider_model": "model-v1"}]}
```

结构接口接收 `model / sequence / policy`，可返回 PDB：

```json
{"pdb": "ATOM ...\nEND\n", "mean_plddt": 88.0}
```

也可直接返回 `{"structure": {"residues": [...]}, "confidence": 0.88}`。
服务会校验残基数与序列一致性，拒绝低置信度、安全高风险和本地几何候选。
`evidence_tier` 只表示计算证据等级，所有交付候选仍标记为需要实验验证。

### 5. 当前边界

这是可用于试点部署的商业 MVP，不是完整多租户云平台：任务与配额使用单节点 SQLite，
尚未包含支付、SSO、组织权限、发票、对象存储、多区域部署和模型权重管理。
在扩大并发前，应将任务存储迁移到 PostgreSQL，队列迁移到 Redis/Celery，
并将候选结构交付迁移到私有对象存储。

Docker 部署：

```bash
docker build -f Dockerfile.saas -t proteinforge-saas .
docker run -p 8000:8000 --env-file .env proteinforge-saas
```

Docker：

```bash
docker build -t proteinforge .
docker run -p 7860:7860 proteinforge
```

测试与基准：

```bash
python tests/test_regression.py                 # 回归测试（10 项，无需网络）
python tests/test_forcefield_provenance.py      # 力场参数出处校验（9 项）
python tests/test_structure_mapping.py          # 残基编号映射与 Kabsch 单测（11 项，无需网络）
python tests/test_autonomous.py                 # 自治循环/去重/恢复/取消（12 项，无需网络）
python tests/test_saas.py                       # SaaS 异步/租户/配额/幂等/Provider（12 项，无需网络）
python tests/benchmark_decoy.py                 # 能量判别力基准（需联网下载 PDB）
python tests/benchmark_secondary_structure.py   # 二级结构预测精度基准（需联网下载 PDB）
python tests/benchmark_openmm_energy.py         # 能量 vs OpenMM AMBER 逐原子对照（需联网下载 PDB）
python tests/benchmark_structure_accuracy.py    # 结构获取精度基准（需联网下载 PDB）
```

**基准一：诱饵判别力**（`benchmark_decoy.py`）
Rosetta 式的诱饵判别测试：保持主链不动、随机旋转侧链生成同序列诱饵，
检查天然构象的能量是否系统性更低。当前实测 8 个实验结构
（1CRN/1UBQ/1SHG/2PTL/1E0L/1BTA/1A3N/1MBO）**判优率 96/96，AUC = 1.000**；
随机猜测为 50%，Rosetta 等成熟力场在同类诱饵集上通常 > 90%。

**基准二：二级结构预测精度**（`benchmark_secondary_structure.py`）
用两套**互相独立**的参考标注评估 Chou-Fasman 预测：
参考 A 取自 PDB 作者标注（`HELIX`/`SHEET` 记录），参考 B 由坐标 φ/ψ 直接判定。
实测 7 个结构（1CRN/1UBQ/1SHG/1E0L/1BTA/1A3N/1MBO）：

| 参考 | Q3（三态一致率） | Q2（二态一致率） |
| --- | --- | --- |
| A：PDB 作者标注 | 0.5426 | 0.6010 |
| B：坐标 φ/ψ | 0.5159 | 0.5993 |

其中 β-折叠（E）召回率仅 0.11–0.17。**结论：二级结构预测属「粗略参考级」**，
仅用于生成骨架的理想几何走向，不作为结构真实性依据。
（参照：单序列二级结构预测方法的 Q3 通常在 0.50–0.65，Chou-Fasman 属早期方法，
处于该区间下沿。）

**基准三：能量 vs OpenMM AMBER ff14SB**（`benchmark_openmm_energy.py`）
设计要点：**固定同一对原子集合、同一排除规则、同一能量函数形式，只替换参数来源**，
从而把「粗粒化」这唯一一个变量隔离出来。

| 对照 | 结果 |
| --- | --- |
| A 范德华（本项目元素级 σ/ε vs AMBER 逐原子类型） | 总量相对差 9.1%–24.9% |
| A 范德华**逐残基**分布 | Pearson r = 0.996 – 0.999 |
| B 静电（仅电荷来源不同，改造前粗粒化 vs 改造后 ff14SB 逐残基） | 改造前相对差 134%–178% → **改造后 0.0%–1.0%** |
| B 参数 RMSE | σ 0.0147 Å、ε 0.0148 kcal/mol；q 改造前 0.1989 e（最大 1.1369 e）→ **改造后 0.0260 e（最大 0.6271 e），剔除 HIS 后 0.0000 e** |

结论：**粗粒化不破坏残基级的判别力**（逐残基 r ≥ 0.996，判别力基准已另行验证）。
逐残基参数化改造完成后，静电项的参数偏差基本清零——改造后本项目的逐原子电荷
与 OpenMM ff14SB **在非 HIS 残基上逐位完全一致**（q RMSE = 0.0000 e），
说明能量函数形式本身没有问题，偏差全部落在参数来源上。
剩余差异只有三处：①HIS 互变异构（OpenMM 按氢键几何在 HID/HIE 间择优，
本项目固定 HID）——属质子化状态预测，尚未实现；②本项目是重原子 united-atom，
氢位置由几何估计；③C 端羧基的 O/OXT 处理。
因此静电项现在可用于**定性**判断（电荷分布、离子对、盐桥），但绝对数值仍不能
当作 pKa 或结合自由能。
本对照不含溶剂化、氢原子、氢键与 Rama/rotamer 项，不构成完整自由能比较。

**基准四：结构获取精度**（`benchmark_structure_accuracy.py`）
衡量「三级降级链」各级的实际收益，并与 AlphaFold DB 的 pLDDT 做定量对照。
ESMFold 一侧**本机不可用**（`esm` 包缺失、HuggingFace 权重 403、torch 为 CPU-only），
基准中如实标注缺失，不推测填数。

| 降级级别 | 实现 | 8 个实验结构的平均 Cα RMSD |
| --- | --- | --- |
| 第 1 级 | AlphaFold DB 模型复用 | **0.894 Å** |
| 第 2 级 | PDB 实验结构模板建模 | 0.000 Å（搬运保真度自检，见下） |
| 第 3 级 | 本地理想几何近似 | **30.363 Å** |

pLDDT 与实际 Cα 偏差单调相关，可作置信度代理：

| pLDDT 分档 | 残基数 | 平均 Cα 偏差 | 最大偏差 |
| --- | --- | --- | --- |
| very high（≥90） | 684 | 0.474 Å | 6.270 Å |
| confident（70–90） | 133 | 0.830 Å | 6.444 Å |
| low（50–70） | 15 | 1.760 Å | 4.519 Å |
| very low（<50） | 8 | 4.452 Å | 8.398 Å |

全部 840 个配对残基：平均 0.591 Å、中位数 0.368 Å、P90 1.094 Å、最大 8.398 Å；
偏差 < 1.0 Å 占 87.7%，< 2.0 Å 占 96.1%。

第 2 级用的是条目自身的实验结构，其 RMSD = 0.000 Å 衡量的是**坐标搬运是否无损**
（编号映射是否正确），不是预测精度——预测精度看第 1 级。
结论：只要同源检索能命中，模板建模就是最精确的路径；第 3 级仅供流程演示，
其误差比第 1 级高出一个数量级以上。

---

## 功能与模块对照

| 设计文档模块 | 实现文件 | 状态 |
| --- | --- | --- |
| 一、氨基酸基础数据库与编辑器 | `proteinforge/amino_acids.py`、`proteinforge/sequence.py` | 完成 |
| 二、结构自主组合设计引擎 | `proteinforge/geometry.py`、`proteinforge/amber_charges.py`、`proteinforge/energy.py`、`proteinforge/packing.py` | 完成（能量与 packing 可用；片段装配为理想几何近似，见下文说明） |
| 三、分子动力学模拟引擎 | `proteinforge/md.py` | 完成（基于 OpenMM，隐式/显式溶剂、NVT/NPT） |
| 四、实时 3D 可视化系统 | `proteinforge/viewer.py` | 完成 |
| 五、功能预测与用途评估 | `proteinforge/similarity_search.py`、`proteinforge/scoring.py` | 完成（启发式评分） |
| 六、系统架构与工程规范 | `proteinforge/ui.py`、`app.py`、`requirements.txt`、`Dockerfile` | 完成 |
| 扩展：全自动设计流水线 | `proteinforge/pipeline.py` | 完成（模块八，批量候选生成 → 七阶段筛选 → 商业前景排名报告） |
| 商业扩展：设计 SaaS MVP | `proteinforge/saas_api.py`、`proteinforge/saas_service.py`、`proteinforge/saas_store.py` | 完成（异步任务、真实模型 Provider、租户隔离、配额、幂等、取消、证据策略） |
| 商业扩展：运营与部署 | `proteinforge/saas_admin.py`、`Dockerfile.saas` | 完成（租户/Provider 管理、单节点容器部署） |
| 扩展：测试与基准 | `tests/test_regression.py`、`tests/test_forcefield_provenance.py`、`tests/test_structure_mapping.py`、`tests/benchmark_decoy.py`、`tests/benchmark_secondary_structure.py`、`tests/benchmark_openmm_energy.py`、`tests/benchmark_structure_accuracy.py` | 完成（回归 10 项 + 力场出处 9 项 + 编号映射/Kabsch 11 项 + 诱饵判别 / 二级结构 / OpenMM 能量 / 结构精度四项基准） |
| 扩展：运行日志 | `proteinforge/runlog.py` | 完成（阶段级工程日志，SQLite 分表持久化，界面底部可查可筛可清空） |

### 模块一：氨基酸数据库

- 20 种标准氨基酸 + 12 种非标准/修饰氨基酸（硒代半胱氨酸、吡咯赖氨酸、磷酸丝/苏/酪氨酸、
  甲基赖氨酸、乙酰化赖氨酸、甲硫氨酸亚砜等）
- 每种含：化学式、平均分子量、等电点、Kyte-Doolittle 疏水性指数、侧链分类（极性/非极性/
  酸性/碱性/芳香族/含硫/特殊）、各 pH 下净电荷近似、消光系数贡献
- 旋扭子库：21 类残基的 chi1–chi4 常用旋扭构象
- Ramachandran 允许区域：一般区域 + Gly/Pro 特化区域 + 统计势简化实现 `rama_penalty()`
- 序列编辑器：单字母 ↔ 三字母切换、点突变 / 插入 / 缺失 / 区间删除 / 片段替换 / 交换位置、
  密码子优化（大肠杆菌 / 酵母 / 哺乳动物，输出 CAI 与 GC 含量）、修饰位点标记、
  二硫键手动指定与自动预测

### 模块二：结构设计引擎

- `geometry.py`：NeRF 内部坐标几何、主链与侧链构建、芳香环闭合、理想 φ/ψ 二级结构生成、
  Chou-Fasman 二级结构预测、扭转角计算
- `amber_charges.py`：**AMBER ff14SB 逐残基逐原子电荷表**（自动生成，勿手改）。
  20 种标准氨基酸 + 二硫键半胱氨酸 CYX，每种残基三套上下文
  （链中 / N 端 / C 端）；氢的电荷按 united-atom 合并到母重原子，
  合并后残基净电荷恰等于形式电荷。可由 `python tools/gen_amber_charges.py` 重新生成。
- `energy.py`：Rosetta 风格全原子能量函数 —— van der Waals（Lennard-Jones 12-6，含排斥软化、
  截断与 shift）、方向依赖氢键项、Coulomb + Debye-Hückel 静电、隐式溶剂（GB/SA 近似）、
  Ramachandran 统计势、旋扭子堆积能、每项独立可查。
  氢键项按化学几何估计供体 H 方向（平面 sp² 供体取两重原子方向的反向平分线，
  单重原子邻居供体按理想键角/扭转角用 NeRF 布点，多 H 基团取多个候选举优），
  并排除 1-2/1-3 共价对（含肽键共轭）；3D 视图与能量表共用同一套判据。
  四个需要原子间距离的分项共用同一张**原子对表**（空间网格一次性枚举 + 共价关系集合），
  同一对原子的距离只算一次：120 残基（1002 原子）结构距离计算次数 169 万 → 5.6 万，
  总能量耗时 1.55 s → 0.14 s，数值结果不变。
  同一结构也不会被求值两次：`energy_markdown` / `energy_report` 可复用已算好的总能量，
  原子对表按结构内容摘要缓存，`total_energy` 与 3D 视图用的 `hbond_list` 共用同一张表
  （实测 1UBQ 连续 10 次 `hbond_list` 合计 9.5 ms，此前每次约 30 ms），氢键条目逐条一致；
  `packing.pack` 全量复核后把完整能量分解随结果返回（`energy_detail` /
  `initial_energy_detail`），界面与流水线直接复用，
  「执行侧链 packing」触发的完整求值次数由 3 次降为 2 次（打包构象 + 输入构象各一次）
  重原子模型的三条边界约定（否则真实结构上会出现上万 kcal/mol 的假排斥）：
  显式氢原子（含 `1HB`/`2HB1` 这类带数字前缀的写法）不进原子对表；
  末端氧 `OXT` 与 `C` 识别为共价键；跨残基 `SG–SG` ≤ 2.5 Å 识别为二硫键
- **能量函数的参数有明确出处**（`tests/test_forcefield_provenance.py` 逐项校验）：
  范德华 σ/ε 逐元素取自 AMBER ff99SB 蛋白力场（C 3.4000/0.086、N 3.2500/0.170、
  O 2.9600/0.210、S 3.5636/0.250、Se 3.9000/0.300 为外推占位），
  引用 Cornell et al. 1995 JACS 117:5179 与 Maier et al. 1995 JCTC 11:3696；
  部分电荷取自 **AMBER ff14SB 逐残基逐原子电荷**
  （`proteinforge/amber_charges.py`，Maier et al. 2015 JCTC 11:3696-3713，
  由 `tools/gen_amber_charges.py` 从 OpenMM 分发的 `amber14/protein.ff14SB.xml` 抽取）：
  氢的电荷按 united-atom 合并到母重原子，残基净电荷恰为形式电荷
  （ASP/GLU −1、LYS/ARG +1、N 端 +1、C 端 −1），二硫键半胱氨酸用 CYX 模板，
  ff14SB 未收录的非标准残基才回退到旧的粗粒化近似；
  溶剂化极性系数、Ramachandran 统计势、旋扭子堆积能为本项目经验权重。
  能量单位统一为 **kcal/mol**（AMBER 原始单位），Rosetta REU 的换算为 ×2.26
- 能量评分的标定区间为每残基 `[−5.0, +4.0]` kcal/mol，依据是真实实验结构的实测值
  （ff14SB 逐残基电荷改造后：天然折叠构象 −4.71 ~ −0.74 kcal/mol/残基，
  侧链扰动诱饵 −4.31 ~ +2.74 kcal/mol/残基）。
  下限若取得太窄会把多数天然结构截断到满分、抹平与诱饵的差异：实测下限 −4.0 时
  4 个条目被截断、天然得分差异被抹平；取 −5.0 时无截断，天然均值 78.5 / 诱饵均值 69.4，
  判优率 120/120（历史 GROMOS 电荷时期的标定为 `[−4.0, +4.0]`）
- `packing.py`：旋扭图构建、**Dead-End Elimination**（旋扭子级 Goldstein 三元判据 +
  单点支配判据）+ 模拟退火 Metropolis 准则的侧链 packing。
  内部用「旋扭子自能 + 位点间成对能量矩阵」做增量 ΔE，实测 65 位点 / 800 步约 1.5 s；
  扩展性实测为线性（600 残基 / 521 位点约 7 s）；
  打包后做全量能量复核，若能量变差则自动回退，保证结果不劣于输入
- `structure_prediction.py`：三级结构获取的**三级降级链**
  1. AlphaFold DB 模型复用（经 RCSB 序列检索定位 UniProt → 拉取 AFDB PDB，含 pLDDT）
  2. PDB 实验结构模板建模（局部比对 → 主链坐标搬运 + 侧链本地重建）
  3. 本地理想几何回退（无网络时保证流程可跑通，界面明确标注为近似模型）

### 模块三：分子动力学模拟引擎

基于 OpenMM 实现，入口 `md.py`，界面 Tab「③ 分子动力学模拟」。

- **能量最小化**：自研最速下降法（Armijo 回溯线搜索 + 原子位移限幅 + 接触距离下限保护）
  → OpenMM L-BFGS（`LocalEnergyMinimizer`）收尾；最小化后的坐标写回结构字典并刷新 3D 视图
- **力场**：AMBER ff14SB（默认）/ ff19SB / ff99SB / CHARMM36m；
  隐式溶剂用 GBn2 / OBC，显式溶剂用 TIP3P 周期性水盒（PME）
- **系综**：NVT（Langevin Middle 恒温器）与 NPT（NPT 需显式溶剂，附加 Monte Carlo 气压耦合）
- **参数范围**：温度 200–500 K、时间步长 1–2 fs、时长可调（≤1000 ps）、pH 可调（质子化状态由 `Modeller.addHydrogens` 分配）
- **自适应平衡（温度收敛保证）**：最小化会把结构压入较深的能量阱，动力学初期势能回升
  消耗动能，瞬时温度会先掉到 ~240 K 再缓慢回升。因此平衡时长视为**最小值**（默认 5 ps），
  引擎以 0.5 ps 为块统计块平均温度，未收敛时自动续延（上限 100 ps），
  直到连续两个滑动窗口的块平均温度都进入目标 ±15% 容差
- **分析输出**：CA-RMSD 曲线、逐残基 RMSF、回转半径 Rg、氢键数量统计、势能与瞬时温度曲线
- **稳定性保护**：隐式溶剂 GB 模型无空间截断，原子靠近时库仑项发散，故最小化阶段引入
  接触距离下限（0.9 Å）与最大收缩比例约束，避免坐标塌陷导致的虚假能量；
  模拟任务串行化执行（同一时刻只允许一个 MD 任务），默认使用 **CPU 平台**并限制线程数
  （`PF_MD_THREADS`，默认 4）；GPU 平台需通过环境变量 `PF_MD_PLATFORM=OpenCL` 显式开启
  （集成显卡执行 PME 可能挂死驱动）；显式体系设有原子数上限（60 000），
  隐式体系另设原子数上限（20 000，GB 无截断、每步 O(N²)）与残基数上限（800），
  且在建立体系之前就拒绝跑不动的规模，防止资源耗尽
- **降级策略**：未安装 OpenMM 时 `MD_AVAILABLE = False`，界面给出中文提示并禁用相关操作

### 模块四：3D 可视化

基于 py3Dmol / 3Dmol.js，输出可嵌入 Gradio 的自包含 HTML：

- 渲染模式：Cartoon、Ball-and-Stick、Space-filling、Molecular Surface、按侧链性质着色、
  pLDDT 置信度热图、二级结构着色
- 叠加：氢键虚线、表面、残基高亮、双结构对比（野生型 vs 突变体）
- 交互：轨道控制、残基点击拾取（回填到属性栏）、距离/角度测量、截面切割
- 辅助图表：接触图数据、Ramachandran 散点数据、拓扑示意图

> Gradio 6 兼容性：`gr.HTML` 内联 `<script>` 不再执行，故 3Dmol 场景改用
> `html_template` + `js_on_load` 构建，3Dmol.js 由 `<head>` 注入。

**渲染不出画面的两个坑（已修复）**

1. **PDB 列位**：3Dmol.js 按标准列位解析（原子名 13-16、残基名 18-20、链 22、
   残基号 23-26、坐标 31-54），原子名与残基名之间少一个空格会导致残基名被截断
   （`LYS`→`YS`）、大量原子被丢弃，表现为「状态栏显示已加载但画面空白」。
   本项目所有 PDB 写出（`md.py` / `viewer.py` / `structure_prediction.py`）共用
   `proteinforge/pdb_format.py` 中的唯一列位实现，输出与 OpenMM `writeFile`
   逐字节一致（ATOM 行 80 列、TER 行 26 列、元素符号写入 77-78 列）；
   HELIX/SHEET 记录同样按 RCSB 现行布局排列（链 20 列、起始号 22-25 列、
   终止号 34-37 列），以保证二级结构着色生效。
2. **无自动渲染循环**：3Dmol.js 2.5.5 的 `addModel`/`setStyle`/`zoomTo` 都不会
   自动出帧，必须显式调用 `viewer.render()`；容器尺寸未就绪时还需在
   `resize()` + `zoomTo()` 后补一次渲染。前端脚本已按此处理，并在重建场景前
   释放旧 WebGL 上下文、用载荷指纹去重，避免重复构建产生双 canvas。

### 界面操作流（②结构设计）

1. 载入序列 → 触发结构预测（三级降级链）
2. **能量分析** 按钮：输出六分项能量表 + 原子碰撞数 + 平均键长误差
3. **执行侧链 packing** 按钮：DEE 预筛选 + 模拟退火，打包结果写回结构并刷新 3D 视图，
   同时列出各位点的旋扭子分配与 χ 角

### 模块五：功能预测与开发性评估

- 相似性检索：RCSB 序列相似性检索（BLAST）+ UniProt 注释整合；
  若本机装有 `foldseek` 且配置了本地结构库（环境变量 `PF_FOLDSEEK_DB` 指向库路径），
  会优先走本地 foldseek 检索（更快且不依赖网络），未配置时自动回退到 RCSB
- 功能推断：依据同源蛋白功能注释输出类别（酶/受体/抗体/结构蛋白）、置信度、GO 术语、EC 号
- 可开发性：溶解度（CamSol 思路）、聚集倾向（TANGO/AGGRESCAN 思路）、
  免疫原性（MHC-II 基序启发式）、表达可行性（CAI）、化学降解热点
  （脱酰胺 NG/NS、氧化 Met/Trp、异构化 DG）、翻译后修饰位点、蛋白酶切点
- 综合报告：设计质量分 / 功能潜力分 / 可开发性分（0–100）+ 雷达图 + Markdown 报告

### 生物安全筛查（贯穿全流程）

- 序列筛查：内置 10+ 管制毒素/病原体效应蛋白家族的保守基序特征表，
  按局部比对计算一致性与覆盖度，输出 safe / caution / high 三级风险
- 数据库级检查：UniProt 关键词检索 + RCSB 同源检索，统计管制家族命中比例
- 导出门控：`high` 风险**阻止导出**，`caution` 允许但强制附加警告
- 审计日志：SQLite 持久化（时间、操作、序列、SHA256、风险等级、命中明细、是否导出），
  支持 CSV 导出
- 全流程附带免责声明

### 模块八：全自动设计流水线（`proteinforge/pipeline.py`）

把「自动生成候选序列 → 七阶段筛选 → 商业前景排名报告」串成一条批处理管线，
对应界面上的 **⑧ 全自动设计流水线** 标签页。

> 注意：这条流水线产出的是**候选序列**及其**评分排名**，不是已验证的三维结构。
> 第 3 阶段用 `local` 后端时得到的是理想几何近似模型，其能量只作为参考指标，
> 不构成对折叠结构的定量预测，也不计入结构质量分和综合总分。

**候选生成策略**（可单选或混合使用）：

| 策略 | 说明 |
| --- | --- |
| `random_de_novo` | 受约束随机序列采样：无连续疏水片段、无 Pro 聚集、pH7 净电荷平衡、可控半胱氨酸数 |
| `conservative_mutation` | 围绕种子序列做理化类别内的保守替换，保留整体折叠 |
| `motif_grafting` | 嫁接功能基序（HExxH 催化、Cys2His2 锌指、RGD、核酸结合、磷酸化位点等） |
| `segment_shuffle` | 片段重排，探索新构象组合 |

**流水线阶段**（`STAGE_ORDER`，可按需裁剪）：

1. `generate` 序列生成 —— 受约束采样 + 去重 + 合法性校验
2. `edit` 序列编辑 —— 记录逐位差异、密码子优化 CAI/GC、二硫键位点
3. `model` 结构建模 —— `local` 本地几何近似模型 / `auto`、`template` 需联网
4. `energy` 能量优化 —— Rosetta 式能量分解；可选执行侧链 packing（DEE + 模拟退火）
5. `function` 功能预测 —— 同源检索推断功能；无网络时降级为序列特征粗分类并标注置信度来源
6. `safety` 安全筛查 —— 离线毒素基序筛查，输出 safe / low / caution / high；联网时补充毒素数据库筛查
7. `score` 综合评分 —— 结构分 / 功能分 / 开发性分 / 安全性分；能量仅作参考

安全筛查在运行时前移为预筛查：high 候选不进入建模、能量和功能评估；
其他候选复用同一次筛查结果，不重复联网查询。

**综合评分与商业前景**：

- 商业前景分 = 可开发性 35% + 功能潜力 30% + 结构质量 20% + 安全性 15%
- 综合总分 = 商业前景 × 0.65 + 功能潜力 × 0.20 + 结构质量 × 0.15
- 推荐等级：强烈推荐 / 推荐 / 可考虑 / 不建议 / 淘汰（高风险，一票否决）

**报告输出**：候选排名表 + 最优候选详情 + 前 3 名对比 + 结论与后续动作（Markdown），
以及剔除结构坐标后的精简 JSON 明细。

**资源保护**：候选数上限 60；单阶段异常不中断整条管线（记录为阶段失败）；
`local` 后端 + 关闭 packing 时，4 条候选约 4 s 完成。

**连续搜索编排**（`proteinforge/autonomous.py`）：每轮使用推进后的随机种子，
把历史序列传入生成器进行跨轮去重；累积最佳候选并原子保存状态。
除达标停止外，还支持最大轮次、累计时长、连续无改进、连续失败和用户取消。
取消与时间上限在候选及阶段边界生效，正在执行的单个网络请求或计算需完成后才响应。

### 运行日志与审计日志（`proteinforge/runlog.py`）

两者分工明确，互不混淆：

| | 审计日志（`biosafety.AuditLog`） | 运行日志（`runlog.RunLog`） |
| --- | --- | --- |
| 目的 | 合规留痕（谁、何时、对什么序列做了什么操作） | 工程诊断（每个阶段跑了多久、在哪一步失败） |
| 记录内容 | 操作、风险等级、序列长度、SHA256、命中明细、是否导出 | 时间、级别、阶段、候选编号、耗时、说明、结构化 detail |
| 是否可清空 | **不可清空**（合规要求） | 可一键清空 |

- 两者同处 `proteinforge/data/audit.db`，但分表存放（`audit_log` / `run_log`），
  SQLite 采用 WAL 模式，读写并发安全
- 流水线每个阶段（序列生成 / 编辑 / 建模 / 能量 / 功能 / 安全 / 评分）经
  `_run_stage()` 统一计时与埋点：成功记 INFO，异常记 ERROR 且不中断整条管线；
  阶段名在落库时统一转为中文
- 界面底部「运行日志与审计记录」折叠面板：运行日志支持按**级别**（INFO/WARN/ERROR）
  与**阶段**筛选、刷新、清空；审计日志只读，两张表并排显示

---

## 环境依赖与网络可达性

| 外部服务 | 用途 | 本机实测 |
| --- | --- | --- |
| AlphaFold DB `alphafold.ebi.ac.uk` | 取回预测结构与 pLDDT | 可达 |
| RCSB `search.rcsb.org` / `data.rcsb.org` / `files.rcsb.org` | 序列检索、实体元数据、坐标下载 | 可达 |
| UniProt `rest.uniprot.org` | 功能注释 | 可达 |
| 3Dmol.js CDN `cdn.jsdelivr.net` | 浏览器端 3D 渲染 | 可达 |
| ESM API `api.esmatology.com` | ESMFold 在线预测 | **不可达**（DNS 解析失败） |
| Hugging Face | 模型权重下载 | **不可达**（`Efacebook/esmfold_v1` 返回 403） |
| `search.foldseek.org` | 在线 Foldseek | **不可达**（已内置本地 foldseek 检测 + RCSB 降级） |

因 ESM API 与 HF 不可达，**在线 ESMFold 逆折叠 / RFdiffusion 骨架生成暂未接入**；
结构获取改由 AlphaFold DB + PDB 模板同源建模实现，功能上覆盖了「设计 → 预测 → 评分 → 比较」
闭环。若部署环境恢复 ESM API 可达性，可在 `structure_prediction.py` 的
`predict_structure()` 优先链首位插入 ESMFold 后端。

**ESMFold 本地推理同样不可用**：本机 `import esm` 失败（包未安装），
HuggingFace 权重下载 403，且已安装的 torch 为 CPU-only 构建
（`torch.cuda.is_available() = False`），即使拿到权重也无法在合理时间内完成
单序列折叠。因此精度基准中 ESMFold 一侧标注为「缺失」，不做任何推测填数。

**RCSB 序列检索的两个已知行为**（`structure_prediction._rcsb_sequence_search` 已处理）：

1. 服务端是排队式后台服务，内部有 30s 上限，超时返回 **HTTP 500**（不是 4xx）——
   这是一次可重试的临时失败，不是「网络不可达」。
2. 失败结果按查询内容缓存：同一查询串恒定拿到同一个失败的 ticketId，原样重试无效；
   但改动查询串一个字符即分配新 ticket 并正常返回。

因此检索实现为「原样重试 3 次 → 等价扰动查询（去首残基 / 末尾追加 X）再试」，
两类失败都会如实回报为 `network_ok = False`，与「检索成功但确实无同源」区分开。

---

## 目录结构

```
d:\导出数据库记录\
├── app.py                     # 应用入口（命令行参数）
├── requirements.txt
├── Dockerfile
├── README.md
├── 设计文档.md                 # 原始需求文档（顶部附实现现状说明）
├── run_server.ps1             # Windows 后台常驻启动脚本
├── tools/
│   └── gen_amber_charges.py   # 从 OpenMM ff14SB XML 抽取逐残基电荷（生成 amber_charges.py）
├── tests/
│   ├── test_regression.py             # 回归测试（10 项，无需网络）
│   ├── test_forcefield_provenance.py  # 力场参数出处校验（9 项）
│   ├── test_structure_mapping.py      # 残基编号映射与 Kabsch 单测（11 项，无需网络）
│   ├── benchmark_decoy.py             # 能量判别力基准（需联网）
│   ├── benchmark_secondary_structure.py # 二级结构预测精度基准（需联网）
│   ├── benchmark_openmm_energy.py     # 能量 vs OpenMM AMBER 对照（需联网）
│   └── benchmark_structure_accuracy.py# 结构获取精度基准（需联网）
└── proteinforge/
    ├── __init__.py
    ├── amino_acids.py         # 模块一：氨基酸数据库
    ├── sequence.py            # 模块一：序列编辑器 + 理化性质
    ├── geometry.py            # 模块二：NeRF 几何 / 二级结构
    ├── amber_charges.py       # 模块二：AMBER ff14SB 逐残基电荷表（自动生成，勿手改）
    ├── energy.py              # 模块二：Rosetta 式能量函数
    ├── packing.py             # 模块二：DEE + 退火 packing
    ├── structure_prediction.py# 模块二/五：结构获取降级链 + RMSD
    ├── viewer.py              # 模块四：3D 可视化
    ├── similarity_search.py   # 模块五：相似性搜索与功能推断
    ├── scoring.py             # 模块五：可开发性评分
    ├── biosafety.py           # 生物安全筛查 + 审计日志
    ├── pipeline.py            # 模块八：全自动设计流水线
    ├── runlog.py              # 运行日志（阶段级工程日志）
    ├── ui.py                  # 模块六：Gradio 单页应用
    └── data/
        ├── audit.db           # 审计日志 + 运行日志（自动创建，分表）
        └── pdb_cache/         # PDB 坐标缓存
```

---

## 已知局限

诚实列出当前实现的边界，避免误用：

1. **结构生成非真实构象**。`geometry.build_structure` 按理想键长键角逐残基布点，
   不含折叠信息；界面在 `local` 后端结果顶部会显示醒目警告。
2. **二级结构预测是简化实现，精度为「粗略参考级」**。`geometry.secondary_structure_guess`
   用 Chou-Fasman 成核—延展规则，与 DSSP 的二级结构定义和判定阈值并不等价。
   定量结论（`tests/benchmark_secondary_structure.py`，7 个实验结构、两套独立参考）：
   Q3 = 0.52–0.54、Q2 ≈ 0.60，β-折叠召回率仅 0.11–0.17。
   因此二级结构只用于生成骨架的理想几何走向，**不作为结构真实性依据**。
3. **局部回退模型的置信度是硬编码的 0.15**，不随实际几何质量变化；
   若要用于真实场景，应以 RMSD 或分数代替。
4. **功能预测依赖同源**。无同源时退化为序列特征粗分类。
5. **可开发性评分是启发式**。溶解度、聚集、免疫原性等均为简化模型，
   不对应实验测值。
6. **能量函数为重原子模型**。氢位置由几何估计，不做显式氢；不适用于
   定量自由能计算。
7. **静电项只有量级正确，不能算真实 pKa**。与 OpenMM AMBER ff14SB 的对照
   （`tests/benchmark_openmm_energy.py`）显示：范德华项总量相对差 9.1%–24.9%、
   逐残基 Pearson r ≥ 0.996；静电项在逐残基参数化改造后相对差已从 134%–178%
   降到 0.0%–1.0%，逐原子电荷 RMSE 从 0.1989 e 降到 0.0260 e（非 HIS 残基
   与 OpenMM 逐位一致，RMSE = 0.0000 e）。但仍不能算真实 pKa：本项目是重原子
   united-atom 模型（氢位置由几何估计）、没有显式溶剂、且 HIS 互变异构固定为 HID
   而 OpenMM 按氢键几何择优（最大残余偏差 0.6271 e）。
8. **MD 轨迹不写盘**，结果以内存指标返回。
9. **结构获取的精度天花板由同源检索决定**。第 1/2 级都要求先在 PDB 中命中同源；
   检索失败或无同源时只能退到第 3 级（理想几何，平均 Cα RMSD 30.4 Å），
   该结果仅供流程演示，不具备真实三维结构精度。
10. **精度基准不含 ESMFold 一侧**。本机无法运行 ESMFold（见「环境依赖与网络可达性」），
    因此「AlphaFold vs ESMFold」的对比缺一半，基准中标注为缺失而非填数。
    目前可用的是 AlphaFold DB 一侧的 pLDDT–实际偏差定量关系
    （very high 档平均 0.474 Å，very low 档 4.452 Å）。

---

## 后续路线

按「提升可验证性」优先于「堆叠新功能」排序：

- ~~**逐残基参数化**~~（**已完成**）：电荷已换成 AMBER ff14SB 逐残基逐原子电荷
  （`proteinforge/amber_charges.py`，united-atom 氢合并 + N/C 端上下文 + CYX）。
  改造效果（同一套基准量化）：逐原子电荷 RMSE 0.1989 e → 0.0260 e
  （非 HIS 残基 0.0000 e），静电项相对差 134%–178% → 0.0%–1.0%，
  诱饵判别力保持 100% / AUC 1.000。
  **下一步**：要真正用于 pKa 与结合自由能，还需显式溶剂 + HIS 互变异构预测
  （当前固定 HID）
- ~~**结构获取精度基准**~~（**已完成**）：`tests/benchmark_structure_accuracy.py`，
  8 个实验结构实测第 1/2/3 级平均 Cα RMSD = **0.894 / 0.000 / 30.363 Å**；
  pLDDT 分档与实际偏差单调对应（very high 0.474 Å → very low 4.452 Å，
  共 840 个配对残基平均 0.591 Å）。ESMFold 一侧本机不可用，基准中如实标注缺失。
  过程中修掉了四处系统性缺陷：模板搬运的残基编号 off-by-one（约 3.8 Å 偏差）、
  AlphaFold DB 编号按 UniProt 全长而实体序列按局部的错位、
  Kabsch 旋转方向取逆（`R = Vtᵀ·D·Uᵀ` → `R = U·D·Vtᵀ`，
  涉及 `structure_prediction.kabsch_rmsd` / `compare_structures`、
  `similarity_search._kabsch_rmsd`、`md._kabsch_rotation` 四处），
  以及 RCSB 序列检索 500 失败导致降级链误退到第 3 级
- **ESMFold 对照补齐**：ESM API / HuggingFace 恢复可达，或本机装上 `esm` 包
  与可用 GPU 后，补 AlphaFold vs ESMFold 的双侧对比（pLDDT 与 RMSD）
- **二级结构预测升级**：当前 Q3 ≈ 0.52，若要提升需引入 DSSP 的氢键判据与
  多序列比对信息，而不是继续调 Chou-Fasman 阈值
- **MD 分析扩展**：在现有能量最小化与 NVT/NPT 模拟之上补 DSSP 二级结构演化、
  主成分分析（PCA）、自由能面（FEL）与 MM-PBSA 结合自由能
- **AI 设计后端**：ESM API / HF 恢复可达后接入 ProteinMPNN（逆折叠）、
  RFdiffusion（骨架生成）、ESMFold（预测验证），形成 Design → Predict → Score → Refine 迭代环；
  这将使「从头设计」定位具备技术前提
- **云端化**：FastAPI + Celery + Redis 替换 Gradio 同步调用，承载长时任务与 50+ 并发
- **插件系统**：新力场 / 新模型 / 新分析工具的注册式接入

---

## 免责声明

本软件输出的所有结构、能量与功能预测均为计算模型结果，不构成实验指导；
实际实验需遵循机构生物安全委员会（IBC）审批。本工具禁止用于生物武器研发。
