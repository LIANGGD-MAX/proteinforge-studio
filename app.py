"""ProteinForge Studio —— 应用入口。

用法：
    python app.py                              # 启动 Web 服务
    python app.py --autonomous                 # 连续搜索，直到达标或触发保护上限
    python app.py --autonomous --resume        # 从上次状态继续搜索
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="ProteinForge Studio 蛋白质结构的能量评估与优化平台")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址")
    parser.add_argument("--port", type=int, default=7860, help="监听端口")
    parser.add_argument("--share", action="store_true", help="生成公网分享链接")
    parser.add_argument("--autonomous", action="store_true", help="不启动 Web，连续搜索候选分子")
    parser.add_argument("--seed-sequence", default="", help="候选搜索的种子序列，可留空")
    parser.add_argument("--batch-size", type=int, default=8, help="每轮候选数（1–60）")
    parser.add_argument("--min-length", type=int, default=40, help="候选最小长度")
    parser.add_argument("--max-length", type=int, default=120, help="候选最大长度")
    parser.add_argument("--strategy", default="random_de_novo", help="候选生成策略")
    parser.add_argument("--strategies", nargs="+", default=[], help="混合策略列表，可覆盖 --strategy")
    parser.add_argument("--n-mutations", type=int, default=5, help="保守突变数量")
    parser.add_argument("--backend", choices=["local", "auto", "template"], default="local")
    parser.add_argument("--network", action="store_true", help="允许同源检索、模板建模和毒素数据库筛查")
    parser.add_argument("--pack", action="store_true", help="每轮执行侧链 packing")
    parser.add_argument("--pack-steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42, help="初始随机种子，每轮自动推进")
    parser.add_argument("--target-total", type=float, default=75.0, help="目标总分")
    parser.add_argument("--target-commercial", type=float, default=70.0, help="目标商业分")
    parser.add_argument("--allowed-risks", nargs="+", default=["safe", "low"],
                        choices=["safe", "low", "caution"], help="可接受的安全等级")
    parser.add_argument("--max-rounds", type=int, default=100, help="最大轮次，0 表示不限")
    parser.add_argument("--max-minutes", type=float, default=120.0, help="累计最大分钟数，0 表示不限")
    parser.add_argument("--stagnation-rounds", type=int, default=10, help="连续无改进后停止")
    parser.add_argument("--max-consecutive-failures", type=int, default=3, help="连续失败后停止")
    parser.add_argument("--round-delay", type=float, default=0.0, help="轮间延迟秒数")
    parser.add_argument("--state", default="", help="搜索状态 JSON 路径")
    parser.add_argument("--resume", action="store_true", help="恢复指定状态文件")
    parser.add_argument("--output", default="", help="额外保存本次搜索摘要 JSON")
    args = parser.parse_args()

    if args.autonomous:
        from proteinforge.autonomous import AutonomousConfig, run_autonomous_search

        config = AutonomousConfig(
            seed_sequence=args.seed_sequence,
            batch_size=args.batch_size,
            min_length=args.min_length,
            max_length=args.max_length,
            strategy=args.strategy,
            strategies=tuple(args.strategies),
            n_mutations=args.n_mutations,
            backend=args.backend,
            allow_network=args.network,
            do_pack=args.pack,
            pack_steps=args.pack_steps,
            seed=args.seed,
            target_total=args.target_total,
            target_commercial=args.target_commercial,
            allowed_risks=tuple(args.allowed_risks),
            max_rounds=args.max_rounds,
            max_seconds=args.max_minutes * 60.0,
            stagnation_rounds=args.stagnation_rounds,
            max_consecutive_failures=args.max_consecutive_failures,
            round_delay=args.round_delay,
            state_path=args.state,
            resume=args.resume,
        )
        stop_event = threading.Event()
        try:
            result = run_autonomous_search(
                config, stop_event=stop_event,
                progress=lambda frac, desc: print(f"[{frac:6.1%}] {desc}", flush=True))
        except KeyboardInterrupt:
            stop_event.set()
            print("已请求停止；使用 --resume 可从最近保存的轮次继续。", file=sys.stderr)
            return 130
        except Exception as exc:
            print(f"自治搜索启动失败：{exc}", file=sys.stderr)
            return 1
        if args.output:
            output = os.path.abspath(os.path.expanduser(args.output))
            os.makedirs(os.path.dirname(output), exist_ok=True)
            with open(output, "w", encoding="utf-8") as handle:
                json.dump(result, handle, ensure_ascii=False, indent=2, default=str)
        print(result["report"])
        print(result["message"])
        return 0 if result.get("ok") else 2

    from proteinforge.ui import build_app

    app = build_app()
    print("=" * 62)
    print("  ProteinForge Studio 已启动")
    print(f"  本地访问: http://{args.host}:{args.port}")
    print("  模块：序列编辑 / 结构建模 / 能量优化 / 分子动力学 / 3D 可视化 / 功能预测 / 安全筛查")
    print("=" * 62)
    app.launch(server_name=args.host, server_port=args.port, share=args.share,
               show_error=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
