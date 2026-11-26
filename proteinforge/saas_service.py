"""商业设计任务工作流：真实 Provider、连续筛选、配额结算与证据分级。"""

from __future__ import annotations

import os
import re
import tempfile
import threading
from concurrent.futures import Executor, ThreadPoolExecutor
from typing import Callable, Dict, List, Optional, Tuple

from . import amino_acids as AA
from . import autonomous as AU
from . import pipeline as PL
from . import providers as PR
from .saas_store import SaaSStore

_BLOCKED_OBJECTIVE = re.compile(
    r"toxin|venom|pathogen|virulence|bioweapon|biological weapon|weaponize|weaponise",
    re.IGNORECASE)


def _validate_request(request: Dict[str, object]) -> Dict[str, object]:
    objective = str(request.get("objective") or "").strip()
    if not objective:
        raise ValueError("objective 不能为空")
    if len(objective) > 2000:
        raise ValueError("objective 不能超过 2000 个字符")
    if _BLOCKED_OBJECTIVE.search(objective):
        raise ValueError("该目标超出 benign research 使用政策，请转入人工合规审查")
    seed_sequence = str(request.get("seed_sequence") or "").strip().upper()
    if seed_sequence:
        seed_sequence, _ = AA.validate_sequence(seed_sequence)
        if not seed_sequence:
            raise ValueError("seed_sequence 包含无效氨基酸")
    batch_size = int(request.get("batch_size", 8))
    max_rounds = int(request.get("max_rounds", 10))
    if not 1 <= batch_size <= PL.MAX_CANDIDATES:
        raise ValueError(f"batch_size 必须在 1–{PL.MAX_CANDIDATES} 之间")
    if not 1 <= max_rounds <= 100:
        raise ValueError("商业任务的 max_rounds 必须在 1–100 之间")
    target_total = float(request.get("target_total", 75.0))
    target_commercial = float(request.get("target_commercial", 70.0))
    if not 0 <= target_total <= 100 or not 0 <= target_commercial <= 100:
        raise ValueError("目标分数必须在 0–100 之间")
    confidence = float(request.get("min_model_confidence", 0.7))
    if not 0.5 <= confidence <= 0.95:
        raise ValueError("min_model_confidence 必须在 0.5–0.95 之间")
    max_minutes = float(request.get("max_minutes", 120.0))
    if not 1 <= max_minutes <= 1440:
        raise ValueError("max_minutes 必须在 1–1440 之间")
    constraints = request.get("constraints") or {}
    if not isinstance(constraints, dict):
        raise ValueError("constraints 必须是 JSON 对象")
    provider_id = str(request.get("provider_id") or "").strip()
    if not provider_id:
        raise ValueError("provider_id 不能为空")
    return {
        "title": str(request.get("title") or "Untitled design job")[:120],
        "objective": objective,
        "seed_sequence": seed_sequence,
        "batch_size": batch_size,
        "max_rounds": max_rounds,
        "target_total": target_total,
        "target_commercial": target_commercial,
        "min_model_confidence": confidence,
        "max_minutes": max_minutes,
        "constraints": constraints,
        "provider_id": provider_id,
    }


def _providers_from_record(record: Dict[str, object]) -> Tuple[PR.HttpDesignProvider, PR.HttpStructureProvider]:
    settings = PR.ProviderSettings(
        design_url=str(record["design_url"]),
        structure_url=str(record["structure_url"]),
        api_key_env=str(record.get("api_key_env") or ""),
        model=str(record["model"]),
        timeout=float(record.get("timeout", 120.0)),
    )
    return (
        PR.HttpDesignProvider(settings, str(record.get("design_path") or "/design")),
        PR.HttpStructureProvider(settings, str(record.get("structure_path") or "/structure")),
    )


def _evidence_tier(row: Dict[str, object]) -> str:
    model = row.get("model") or {}
    confidence = float(model.get("confidence", 0.0) or 0.0)
    plddt = model.get("plddt")
    plddt = float(plddt) if plddt is not None else confidence * 100.0
    if confidence >= 0.85 and plddt >= 80:
        return "high_confidence_computational"
    return "model_supported_computational"


class DesignJobService:
    def __init__(self, store: SaaSStore, executor: Optional[Executor] = None,
                 provider_factory: Optional[Callable[[Dict[str, object]], Tuple[object, object]]] = None):
        self.store = store
        self.executor = executor
        self.provider_factory = provider_factory or _providers_from_record
        self._active: Dict[str, threading.Event] = {}
        self._lock = threading.Lock()

    def recover(self) -> int:
        interrupted = self.store.recover_interrupted_jobs()
        for job_id in self.store.queued_job_ids():
            self._dispatch(job_id)
        return interrupted

    def _dispatch(self, job_id: str) -> None:
        if self.executor is not None:
            self.executor.submit(self.run_job, job_id)

    def submit(self, tenant_id: str, request: Dict[str, object],
               idempotency_key: str) -> Dict[str, object]:
        if not re.fullmatch(r"[A-Za-z0-9._:-]{8,128}", idempotency_key or ""):
            raise ValueError("Idempotency-Key 必须是 8–128 位字母、数字或 . _ : -")
        clean = _validate_request(request)
        reserved = clean["batch_size"] * clean["max_rounds"]
        job = self.store.create_job(tenant_id, idempotency_key, clean, reserved)
        if job["status"] == "queued":
            self._dispatch(str(job["id"]))
        return job

    def cancel(self, job_id: str, tenant_id: str) -> Optional[Dict[str, object]]:
        job = self.store.request_cancel(job_id, tenant_id)
        if job is not None:
            with self._lock:
                event = self._active.get(job_id)
            if event is not None:
                event.set()
        return job

    def run_job(self, job_id: str) -> Dict[str, object]:
        job = self.store.mark_running(job_id)
        if job is None:
            return self.store.get_job(job_id) or {}
        if int(job.get("cancel_requested", 0)):
            return self.store.finish_job(job_id, "cancelled")
        request = job.get("request") or {}
        provider_record = self.store.get_provider(str(request.get("provider_id", "")))
        if provider_record is None:
            return self.store.finish_job(
                job_id, "failed", error="指定的设计 Provider 不存在或已停用")
        stop_event = threading.Event()
        provider_errors: List[str] = []
        last_result: Optional[Dict[str, object]] = None
        with self._lock:
            self._active[job_id] = stop_event
        try:
            design_provider, structure_provider = self.provider_factory(provider_record)

            class TrackingStructureProvider:
                def predict(self, sequence: str) -> Dict[str, object]:
                    try:
                        return structure_provider.predict(sequence)
                    except Exception as exc:
                        provider_errors.append(str(exc))
                        raise
            with tempfile.TemporaryDirectory(prefix="proteinforge-job-") as temp_dir:
                config = AU.AutonomousConfig(
                    seed_sequence=str(request.get("seed_sequence") or ""),
                    batch_size=int(request["batch_size"]),
                    target_total=float(request["target_total"]),
                    target_commercial=float(request["target_commercial"]),
                    allowed_risks=("safe", "low"),
                    min_model_confidence=float(request["min_model_confidence"]),
                    require_real_structure=True,
                    max_rounds=int(request["max_rounds"]),
                    max_seconds=float(request["max_minutes"]) * 60.0,
                    stagnation_rounds=max(3, int(request["max_rounds"])),
                    max_consecutive_failures=3,
                    state_path=os.path.join(temp_dir, "search.json"),
                    resume=False,
                )

                def progress(fraction: float, desc: str) -> None:
                    self.store.update_progress(job_id, fraction, desc)

                def runner(**kwargs):
                    if stop_event.is_set():
                        raise PL.PipelineCancelled("用户请求停止搜索")
                    try:
                        designed = design_provider.generate(
                            seed_sequence=kwargs["seed_sequence"],
                            n_candidates=kwargs["n_candidates"],
                            objective=request["objective"],
                            constraints=request.get("constraints") or {},
                            exclude_sequences=kwargs["exclude_sequences"],
                            seed=kwargs["seed"],
                            request_id=f"{job_id}:{kwargs['seed']}",
                        )
                    except Exception as exc:
                        provider_errors.append(str(exc))
                        raise
                    safe_candidates = []
                    for candidate in designed:
                        if stop_event.is_set():
                            raise PL.PipelineCancelled("用户请求停止搜索")
                        screened = PL._stage_safety(str(candidate["sequence"]))
                        if screened.get("risk_level") != "high":
                            safe_candidates.append(candidate)
                    return PL.run_pipeline(
                        candidates=safe_candidates,
                        n_candidates=kwargs["n_candidates"],
                        model_provider=TrackingStructureProvider(),
                        backend="external",
                        allow_network=False,
                        exclude_sequences=kwargs["exclude_sequences"],
                        cancel_event=stop_event,
                        deadline=kwargs.get("deadline"),
                        progress=kwargs.get("progress"),
                    )

                result = AU.run_autonomous_search(
                    config, runner=runner, progress=progress, stop_event=stop_event)
                last_result = result
                if not result.get("ok") and provider_errors:
                    raise RuntimeError(provider_errors[-1])
            for row in result.get("ranked") or []:
                row["evidence_tier"] = _evidence_tier(row)
                row["requires_experimental_validation"] = True
            result["product"] = "ProteinForge Design SaaS"
            result["evidence_policy"] = {
                "local_models_allowed": False,
                "minimum_model_confidence": config.min_model_confidence,
                "allowed_risks": list(config.allowed_risks),
            }
            result["disclaimer"] = (
                "计算候选仅供研发优先级排序；未证明折叠、表达、功能或体内有效性。"
                "进入实验前必须进行独立结构预测、人工安全审查和实验验证。")
            cancelled = bool(stop_event.is_set() or int(job.get("cancel_requested", 0)))
            return self.store.finish_job(
                job_id, "cancelled" if cancelled else "succeeded", result=result,
                candidates_evaluated=int(result.get("evaluated_candidates", 0)))
        except Exception as exc:
            cancelled = bool(stop_event.is_set() or int(job.get("cancel_requested", 0)))
            evaluated = int((last_result or {}).get("evaluated_candidates", 0))
            return self.store.finish_job(
                job_id, "cancelled" if cancelled else "failed",
                error=f"{type(exc).__name__}: {exc}", candidates_evaluated=evaluated)
        finally:
            with self._lock:
                self._active.pop(job_id, None)


__all__ = ["DesignJobService"]
