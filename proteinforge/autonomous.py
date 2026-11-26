"""跨轮候选搜索：持续调用流水线，直到达到计算候选目标或资源上限。"""

from __future__ import annotations

import json
import os
import tempfile
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from . import pipeline as PL

DEFAULT_STATE_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "data", "autonomous_search.json")
ALLOWED_RISKS = ("safe", "low", "caution")
_STATE_VERSION = 1
_BULKY_KEYS = {"structure", "worst_residues", "per_residue", "codon_dna"}


@dataclass(frozen=True)
class AutonomousConfig:
    seed_sequence: str = ""
    batch_size: int = 8
    min_length: int = PL.DEFAULT_MIN_LENGTH
    max_length: int = PL.DEFAULT_MAX_LENGTH
    strategy: str = "random_de_novo"
    strategies: Tuple[str, ...] = ()
    n_mutations: int = 5
    backend: str = "local"
    allow_network: bool = False
    do_pack: bool = False
    pack_steps: int = 200
    seed: int = 42
    target_total: float = 75.0
    target_commercial: float = 70.0
    allowed_risks: Tuple[str, ...] = ("safe", "low")
    min_model_confidence: float = 0.0
    require_real_structure: bool = False
    max_rounds: int = 100
    max_seconds: float = 7200.0
    stagnation_rounds: int = 10
    max_consecutive_failures: int = 3
    round_delay: float = 0.0
    state_path: str = DEFAULT_STATE_PATH
    resume: bool = False


def _validated_config(config: AutonomousConfig) -> AutonomousConfig:
    strategies = tuple(dict.fromkeys(str(s) for s in (config.strategies or ()) if s))
    invalid = [s for s in strategies if s not in PL.STRATEGIES]
    if invalid:
        raise ValueError(f"未知生成策略：{', '.join(invalid)}")
    risks = tuple(dict.fromkeys(str(r).lower() for r in config.allowed_risks))
    if not risks or any(r not in ALLOWED_RISKS for r in risks):
        raise ValueError("allowed_risks 只能包含 safe、low、caution")
    if not 1 <= int(config.batch_size) <= PL.MAX_CANDIDATES:
        raise ValueError(f"batch_size 必须在 1–{PL.MAX_CANDIDATES} 之间")
    if int(config.min_length) < 10 or int(config.max_length) < int(config.min_length):
        raise ValueError("序列长度范围无效")
    if not 0 <= float(config.target_total) <= 100 or not 0 <= float(config.target_commercial) <= 100:
        raise ValueError("目标分数必须在 0–100 之间")
    if not 0 <= float(config.min_model_confidence) <= 1:
        raise ValueError("min_model_confidence 必须在 0–1 之间")
    if int(config.max_rounds) < 0 or float(config.max_seconds) < 0:
        raise ValueError("轮次和时间上限不能为负数；0 表示不限制")
    if int(config.stagnation_rounds) < 1 or int(config.max_consecutive_failures) < 1:
        raise ValueError("停滞轮数和连续失败上限至少为 1")
    if float(config.round_delay) < 0:
        raise ValueError("轮间延迟不能为负数")
    path = os.path.abspath(os.path.expanduser(config.state_path or DEFAULT_STATE_PATH))
    return replace(config, strategies=strategies, allowed_risks=risks, state_path=path)


def _new_state(config: AutonomousConfig) -> Dict[str, object]:
    now = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    return {
        "version": _STATE_VERSION,
        "created_at": now,
        "updated_at": now,
        "config": asdict(config),
        "rounds_completed": 0,
        "elapsed_seconds": 0.0,
        "consecutive_failures": 0,
        "stagnation_rounds": 0,
        "seen_sequences": [],
        "top_candidates": [],
        "valuable_candidates": [],
        "best_candidate": None,
        "last_round": None,
        "last_error": "",
        "stop_reason": None,
    }


def _load_state(path: str, config: AutonomousConfig) -> Dict[str, object]:
    if not config.resume or not os.path.exists(path):
        return _new_state(config)
    with open(path, "r", encoding="utf-8") as handle:
        state = json.load(handle)
    if not isinstance(state, dict) or int(state.get("version", 0)) != _STATE_VERSION:
        raise ValueError(f"搜索状态文件版本无效：{path}")
    if not isinstance(state.get("seen_sequences", []), list):
        raise ValueError("搜索状态文件中的 seen_sequences 无效")
    state.setdefault("rounds_completed", 0)
    state.setdefault("elapsed_seconds", 0.0)
    state.setdefault("consecutive_failures", 0)
    state.setdefault("stagnation_rounds", 0)
    state.setdefault("top_candidates", [])
    state.setdefault("valuable_candidates", [])
    state.setdefault("best_candidate", None)
    state["config"] = asdict(config)
    return state


def _write_state(path: str, state: Dict[str, object]) -> None:
    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)
    state["updated_at"] = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    temp_path = ""
    try:
        with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=directory,
                prefix=".autonomous-", suffix=".tmp", delete=False) as handle:
            temp_path = handle.name
            json.dump(state, handle, ensure_ascii=False, indent=2, default=str)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def _candidate_record(row: Dict[str, object], round_number: int) -> Dict[str, object]:
    record: Dict[str, object] = {}
    for key, value in row.items():
        if key in _BULKY_KEYS:
            continue
        if key == "hits" and isinstance(value, list):
            record[key] = value[:5]
        elif isinstance(value, dict):
            record[key] = {k: v for k, v in value.items() if k not in _BULKY_KEYS}
        else:
            record[key] = value
    record["search_round"] = round_number
    record["discovered_at"] = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    return record


def _score(row: Optional[Dict[str, object]]) -> Tuple[float, float]:
    score = (row or {}).get("score") or {}
    return float(score.get("total_score", 0.0) or 0.0), float(
        score.get("commercial_score", 0.0) or 0.0)


def _risk(row: Dict[str, object]) -> str:
    score = row.get("score") or {}
    safety = row.get("safety") or {}
    return str(score.get("risk_level") or safety.get("risk_level") or "unknown").lower()


def _eligible(row: Dict[str, object], config: AutonomousConfig) -> bool:
    model = row.get("model") or {}
    if not model.get("ok") or _risk(row) not in config.allowed_risks:
        return False
    if float(model.get("confidence", 0.0) or 0.0) < config.min_model_confidence:
        return False
    if config.require_real_structure and model.get("method") == "local_geometric":
        return False
    return True


def _meets_target(row: Optional[Dict[str, object]], config: AutonomousConfig) -> bool:
    if row is None or not _eligible(row, config):
        return False
    total, commercial = _score(row)
    return total >= config.target_total and commercial >= config.target_commercial


def _rank_records(records: Sequence[Dict[str, object]], limit: int = 100) -> List[Dict[str, object]]:
    ordered = sorted(records, key=lambda row: (_score(row), _risk(row)), reverse=True)
    out: List[Dict[str, object]] = []
    for rank, row in enumerate(ordered[:limit], start=1):
        item = dict(row)
        item["rank"] = rank
        out.append(item)
    return out


def _emit(progress: Optional[Callable[[float, str], None]], fraction: float, message: str) -> None:
    if progress is None:
        return
    try:
        progress(max(0.0, min(1.0, fraction)), message)
    except Exception:
        pass


def _log(logger: Optional[object], level: str, message: str,
         detail: Optional[Dict[str, object]] = None) -> None:
    if logger is None:
        return
    try:
        logger.record(level, "自治搜索", message, detail=detail)
    except Exception:
        pass


def _stopped(stop_event: Optional[object]) -> bool:
    return bool(stop_event is not None and stop_event.is_set())


def _render_report(state: Dict[str, object], config: AutonomousConfig,
                   stop_reason: str) -> str:
    reasons = {
        "target_met": "已达到候选目标，停止搜索",
        "max_rounds": "已达到最大轮次",
        "time_limit": "已达到总时长上限",
        "stagnation": "连续多轮没有产生更优候选",
        "consecutive_failures": "连续失败次数达到上限",
        "stopped": "用户请求停止",
    }
    best = state.get("best_candidate") or {}
    total, commercial = _score(best)
    lines = [
        "## 自治搜索报告", "",
        f"- 停止原因：**{reasons.get(stop_reason, stop_reason)}**",
        f"- 完成轮次：**{state.get('rounds_completed', 0)}**",
        f"- 已评估候选：**{len(state.get('seen_sequences') or [])}**",
        f"- 累计耗时：**{float(state.get('elapsed_seconds', 0.0)):.1f} s**",
        f"- 目标：总分 ≥ {config.target_total:g}，商业分 ≥ {config.target_commercial:g}，"
        f"风险 ∈ {'/'.join(config.allowed_risks)}，结构建模成功且置信度 ≥ {config.min_model_confidence:g}"
        + ("，仅允许真实结构模型" if config.require_real_structure else ""),
        f"- 当前最佳：总分 **{total:.2f}**，商业分 **{commercial:.2f}**，"
        f"风险 **{_risk(best) if best else '无'}**",
        f"- 状态文件：`{config.state_path}`", "",
        "### 累计最佳候选", "",
        "| 名次 | 序列 | 轮次 | 策略 | 功能 | 风险 | 商业分 | 总分 |",
        "|---:|---|---:|---|---|---|---:|---:|",
    ]
    for row in state.get("top_candidates") or []:
        seq = str(row.get("sequence", ""))
        seq_display = f"`{seq[:32]}{'…' if len(seq) > 32 else ''}`"
        lines.append(
            f"| {row.get('rank')} | {seq_display} | {row.get('search_round')} "
            f"| {row.get('strategy_label', '-')} | {(row.get('function') or {}).get('category', '-')} "
            f"| {_risk(row)} | {_score(row)[1]:.1f} | {_score(row)[0]:.1f} |")
    if not state.get("top_candidates"):
        lines.append("| - | 暂无通过安全与建模门槛的候选 | - | - | - | - | - | - |")
    lines.extend([
        "", "### 结果边界", "",
        "“有价值候选”仅表示达到本项目设定的计算评分与安全门槛，"
        "不代表已证明三维折叠、生物功能、可表达性或实验有效性。"
        "local 后端仍为理想几何近似模型；进入实验前需人工复核、独立结构预测和实验验证。",
    ])
    if state.get("last_error"):
        lines.extend(["", f"最近错误：{state['last_error']}"])
    return "\n".join(lines)


def run_autonomous_search(
        config: AutonomousConfig,
        runner: Optional[Callable[..., Dict[str, object]]] = None,
        progress: Optional[Callable[[float, str], None]] = None,
        logger: Optional[object] = None,
        stop_event: Optional[object] = None,
        ) -> Dict[str, object]:
    """连续运行多批候选筛选，持久化状态并在达标或触发保护条件时停止。"""
    config = _validated_config(config)
    state = _load_state(config.state_path, config)
    runner = runner or PL.run_pipeline
    seen = {str(seq).strip().upper() for seq in state.get("seen_sequences") or []}
    started = time.monotonic()
    prior_elapsed = float(state.get("elapsed_seconds", 0.0) or 0.0)
    remaining = max(0.0, config.max_seconds - prior_elapsed) if config.max_seconds > 0 else None
    deadline = started + remaining if remaining is not None else None
    stop_reason = ""

    def finish(reason: str) -> Dict[str, object]:
        state["stop_reason"] = reason
        state["seen_sequences"] = sorted(seen)
        best = state.get("best_candidate") or {}
        valuable = [row for row in (state.get("valuable_candidates") or [])
                    if _meets_target(row, config)]
        if _meets_target(best, config):
            best_seq = str(best.get("sequence", ""))
            if not any(str(row.get("sequence", "")) == best_seq for row in valuable):
                valuable.append(best)
        state["valuable_candidates"] = valuable
        _write_state(config.state_path, state)
        _emit(progress, 1.0, "自治搜索已停止")
        total, commercial = _score(best)
        messages = {
            "target_met": f"找到有价值候选：总分 {total:.2f}，商业分 {commercial:.2f}",
            "max_rounds": "已达到最大轮次，未找到达标候选",
            "time_limit": "已达到总时长上限，未找到达标候选",
            "stagnation": "搜索连续停滞，未找到更优候选",
            "consecutive_failures": "连续失败次数达到上限，搜索已暂停",
            "stopped": "搜索已由用户停止",
        }
        return {
            "ok": reason == "target_met",
            "message": messages.get(reason, reason),
            "stop_reason": reason,
            "rounds": int(state.get("rounds_completed", 0)),
            "evaluated_candidates": len(seen),
            "elapsed": round(float(state.get("elapsed_seconds", 0.0)), 2),
            "state_path": config.state_path,
            "best_candidate": best,
            "valuable_candidates": state.get("valuable_candidates") or [],
            "ranked": state.get("top_candidates") or [],
            "report": _render_report(state, config, reason),
            "summary": {
                "rounds": int(state.get("rounds_completed", 0)),
                "evaluated_candidates": len(seen),
                "best_total": round(total, 2),
                "best_commercial": round(commercial, 2),
                "n_valuable": len(state.get("valuable_candidates") or []),
                "stop_reason": reason,
            },
        }

    if _meets_target(state.get("best_candidate"), config):
        return finish("target_met")
    if _stopped(stop_event):
        return finish("stopped")
    if config.max_rounds > 0 and int(state.get("rounds_completed", 0)) >= config.max_rounds:
        return finish("max_rounds")
    if remaining is not None and remaining <= 0:
        return finish("time_limit")

    while True:
        if _stopped(stop_event):
            return finish("stopped")
        round_number = int(state.get("rounds_completed", 0)) + 1
        if config.max_rounds > 0 and round_number > config.max_rounds:
            return finish("max_rounds")
        elapsed = prior_elapsed + time.monotonic() - started
        if config.max_seconds > 0 and elapsed >= config.max_seconds:
            return finish("time_limit")

        if config.max_rounds > 0:
            fraction = min(0.99, round_number / float(config.max_rounds))
        elif config.max_seconds > 0:
            fraction = min(0.99, elapsed / config.max_seconds)
        else:
            fraction = min(0.95, 1.0 - 0.5 ** (round_number / 5.0))
        _emit(progress, fraction, f"第 {round_number} 轮：生成并评估新候选")
        _log(logger, PL.RL.LEVEL_INFO if PL.RL else "INFO",
             f"开始第 {round_number} 轮搜索", {"seed": config.seed + round_number * 1000003})
        round_started = time.monotonic()
        round_elapsed = 0.0
        fresh: List[Dict[str, object]] = []
        failure = ""

        try:
            result = runner(
                seed_sequence=config.seed_sequence,
                n_candidates=config.batch_size,
                min_length=config.min_length,
                max_length=config.max_length,
                strategy=config.strategy,
                strategies=list(config.strategies) or None,
                n_mutations=config.n_mutations,
                backend=config.backend,
                allow_network=config.allow_network,
                do_pack=config.do_pack,
                pack_steps=config.pack_steps,
                seed=config.seed + round_number * 1000003,
                exclude_sequences=sorted(seen),
                cancel_event=stop_event,
                deadline=deadline,
                logger=logger,
                progress=lambda frac, desc: _emit(
                    progress, fraction + min(frac, 1.0) * (0.99 - fraction) / 10.0,
                    f"第 {round_number} 轮：{desc}"),
            )
            rows = list(result.get("ranked") or result.get("candidates") or [])
            batch_seen = set()
            for row in rows:
                seq = str(row.get("sequence", "")).strip().upper()
                if not seq or seq in seen or seq in batch_seen:
                    continue
                batch_seen.add(seq)
                seen.add(seq)
                fresh.append(_candidate_record(row, round_number))
            if not result.get("ok"):
                failure = str(result.get("message") or "流水线未返回成功结果")
            elif not fresh:
                failure = "本轮没有产生新的候选序列"
        except PL.PipelineCancelled as exc:
            stop_reason = "time_limit" if "时间上限" in str(exc) else "stopped"
            failure = str(exc)
        except Exception as exc:
            failure = f"本轮流水线异常：{exc}"
        finally:
            round_elapsed = time.monotonic() - round_started
            state["rounds_completed"] = round_number
            state["elapsed_seconds"] = round(prior_elapsed + time.monotonic() - started, 3)

        if stop_reason:
            state["last_error"] = failure
            _write_state(config.state_path, state)
            return finish(stop_reason)

        if failure:
            state["consecutive_failures"] = int(state.get("consecutive_failures", 0)) + 1
            state["stagnation_rounds"] = int(state.get("stagnation_rounds", 0)) + 1
            state["last_error"] = failure
            state["last_round"] = {
                "round": round_number, "new_candidates": 0,
                "elapsed": round(round_elapsed, 3), "error": failure,
            }
            _log(logger, PL.RL.LEVEL_WARN if PL.RL else "WARN",
                 f"第 {round_number} 轮失败：{failure}")
        else:
            state["consecutive_failures"] = 0
            state["last_error"] = ""
            previous_best = state.get("best_candidate")
            previous_key = _score(previous_best) if previous_best else (-1.0, -1.0)
            eligible_records = []
            improved = False
            for row in fresh:
                if not _eligible(row, config):
                    continue
                eligible_records.append(row)
                if _score(row) > previous_key:
                    state["best_candidate"] = row
                    previous_key = _score(row)
                    improved = True
                if _meets_target(row, config):
                    state.setdefault("valuable_candidates", []).append(row)
            top = list(state.get("top_candidates") or []) + eligible_records
            state["top_candidates"] = _rank_records(top)
            state["stagnation_rounds"] = 0 if improved else int(
                state.get("stagnation_rounds", 0)) + 1
            state["last_round"] = {
                "round": round_number, "new_candidates": len(fresh),
                "eligible_candidates": len(eligible_records),
                "elapsed": round(round_elapsed, 3),
                "best_total": round(_score(state.get("best_candidate"))[0], 2),
            }
            _log(logger, PL.RL.LEVEL_INFO if PL.RL else "INFO",
                 f"第 {round_number} 轮完成：新增 {len(fresh)} 条候选，"
                 f"通过门槛 {len(eligible_records)} 条",
                 state["last_round"])

        _write_state(config.state_path, state)
        if _meets_target(state.get("best_candidate"), config):
            return finish("target_met")
        if int(state.get("consecutive_failures", 0)) >= config.max_consecutive_failures:
            return finish("consecutive_failures")
        if int(state.get("stagnation_rounds", 0)) >= config.stagnation_rounds:
            return finish("stagnation")
        if config.max_rounds > 0 and round_number >= config.max_rounds:
            return finish("max_rounds")
        if config.max_seconds > 0 and float(state["elapsed_seconds"]) >= config.max_seconds:
            return finish("time_limit")
        if config.round_delay > 0:
            if stop_event is not None and hasattr(stop_event, "wait"):
                if stop_event.wait(config.round_delay):
                    return finish("stopped")
            else:
                time.sleep(config.round_delay)


__all__ = ["AutonomousConfig", "DEFAULT_STATE_PATH", "run_autonomous_search"]
