"""ProteinForge Studio —— 蛋白质结构的能量评估与优化平台。

六大核心模块：
1. 氨基酸基础数据库与编辑器   -> amino_acids.py, sequence.py
2. 蛋白质结构自主组合设计引擎 -> geometry.py, energy.py, packing.py
3. 分子动力学模拟实验引擎     -> (Phase 2/3)
4. 实时3D可视化系统           -> viewer.py
5. 功能预测与用途评估系统     -> similarity_search.py, scoring.py
6. 系统架构与工程规范         -> app.py (Gradio 单页应用)

定位说明：本软件的核心是**评估与优化给定序列的结构质量**（能量函数有文献力场
参数支撑并通过 Rosetta 式诱饵判别测试），而不是凭空生成新蛋白——结构生成使用
理想几何 NeRF 布点，不具备真实三维结构精度。
"""

__version__ = "1.0.0"
__all__ = ["amino_acids", "sequence", "viewer", "scoring"]
