"""ProteinForge Design SaaS 的异步 REST API。"""

from __future__ import annotations

import os
from concurrent.futures import Executor, ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from .saas_service import DesignJobService
from .saas_store import (
    ActiveJobLimit,
    IdempotencyConflict,
    QuotaExceeded,
    SaaSStore,
    StoreError,
)


class DesignJobRequest(BaseModel):
    title: str = Field(default="Untitled design job", max_length=120)
    objective: str = Field(min_length=1, max_length=2000)
    seed_sequence: str = Field(default="", max_length=1000)
    provider_id: str = Field(min_length=1, max_length=128)
    batch_size: int = Field(default=8, ge=1, le=60)
    max_rounds: int = Field(default=10, ge=1, le=100)
    target_total: float = Field(default=75.0, ge=0, le=100)
    target_commercial: float = Field(default=70.0, ge=0, le=100)
    min_model_confidence: float = Field(default=0.7, ge=0.5, le=0.95)
    max_minutes: float = Field(default=120.0, ge=1, le=1440)
    constraints: Dict[str, Any] = Field(default_factory=dict)


def _public_job(job: Dict[str, object]) -> Dict[str, object]:
    out = dict(job)
    result = out.pop("result", None)
    out["has_result"] = isinstance(result, dict) and bool(result)
    return out


def create_app(store: Optional[SaaSStore] = None, service: Optional[DesignJobService] = None,
               executor: Optional[Executor] = None) -> FastAPI:
    owns_executor = service is None
    store = store or SaaSStore(os.environ.get("PROTEINFORGE_SAAS_DB", ""))
    if service is None:
        executor = executor or ThreadPoolExecutor(
            max_workers=max(1, int(os.environ.get("PROTEINFORGE_SAAS_WORKERS", "2"))),
            thread_name_prefix="proteinforge-design")
        service = DesignJobService(store, executor=executor)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        service.recover()
        yield
        if owns_executor and executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)

    app = FastAPI(
        title="ProteinForge Design SaaS",
        version="0.1.0",
        description="面向生物科技研发团队的真实模型候选设计任务 API",
        lifespan=lifespan,
    )
    bearer = HTTPBearer(auto_error=False)

    def tenant(credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer)) -> Dict[str, object]:
        if credentials is None or not credentials.credentials:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="缺少 API Key")
        record = store.get_tenant_by_key(credentials.credentials)
        if record is None or not record.get("active"):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="API Key 无效或已停用")
        return record

    @app.get("/health")
    def health() -> Dict[str, str]:
        return {"status": "ok", "service": "proteinforge-design-saas"}

    @app.post("/v1/design-jobs", status_code=status.HTTP_202_ACCEPTED)
    def create_job(payload: DesignJobRequest, current: Dict[str, object] = Depends(tenant),
                   idempotency_key: str = Header(..., alias="Idempotency-Key")):
        try:
            job = service.submit(
                str(current["id"]), payload.model_dump(), idempotency_key)
        except QuotaExceeded as exc:
            raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=str(exc)) from exc
        except ActiveJobLimit as exc:
            raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=str(exc)) from exc
        except IdempotencyConflict as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        except (StoreError, ValueError) as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        return _public_job(job)

    @app.get("/v1/design-jobs")
    def list_jobs(limit: int = 50, current: Dict[str, object] = Depends(tenant)):
        return [_public_job(job) for job in store.list_jobs(str(current["id"]), limit=limit)]

    @app.get("/v1/design-jobs/{job_id}")
    def get_job(job_id: str, current: Dict[str, object] = Depends(tenant)):
        job = store.get_job(job_id, str(current["id"]))
        if job is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="任务不存在")
        return _public_job(job)

    @app.get("/v1/design-jobs/{job_id}/result")
    def get_result(job_id: str, current: Dict[str, object] = Depends(tenant)):
        job = store.get_job(job_id, str(current["id"]))
        if job is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="任务不存在")
        if job["status"] != "succeeded":
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="任务尚未成功完成")
        result = job.get("result") or {}
        if not result:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="任务没有可交付结果")
        return result

    @app.post("/v1/design-jobs/{job_id}/cancel")
    def cancel_job(job_id: str, current: Dict[str, object] = Depends(tenant)):
        job = service.cancel(job_id, str(current["id"]))
        if job is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="任务不存在")
        return _public_job(job)

    @app.get("/v1/usage")
    def usage(current: Dict[str, object] = Depends(tenant)):
        return store.get_usage(str(current["id"]))

    return app


def main() -> None:
    import uvicorn

    uvicorn.run(
        create_app(),
        host=os.environ.get("PROTEINFORGE_SAAS_HOST", "0.0.0.0"),
        port=int(os.environ.get("PROTEINFORGE_SAAS_PORT", "8000")),
    )


if __name__ == "__main__":
    main()
