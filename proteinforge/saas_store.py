"""SaaS 租户、Provider、任务、配额与结果的 SQLite 持久化。"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import sqlite3
import threading
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

DEFAULT_SAAS_DB = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "data", "saas.db")
ACTIVE_STATUSES = ("queued", "running")


class StoreError(RuntimeError):
    pass


class QuotaExceeded(StoreError):
    pass


class ActiveJobLimit(StoreError):
    pass


class IdempotencyConflict(StoreError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _period() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m")


def _hash_key(api_key: str) -> str:
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()


class SaaSStore:
    def __init__(self, db_path: str = DEFAULT_SAAS_DB):
        self.db_path = os.path.abspath(os.path.expanduser(db_path or DEFAULT_SAAS_DB))
        directory = os.path.dirname(self.db_path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS tenants (
                        id TEXT PRIMARY KEY,
                        name TEXT NOT NULL,
                        api_key_hash TEXT NOT NULL UNIQUE,
                        plan TEXT NOT NULL DEFAULT 'research',
                        monthly_candidate_quota INTEGER NOT NULL,
                        max_active_jobs INTEGER NOT NULL DEFAULT 2,
                        active INTEGER NOT NULL DEFAULT 1,
                        created_at TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS providers (
                        id TEXT PRIMARY KEY,
                        name TEXT NOT NULL,
                        design_url TEXT NOT NULL,
                        structure_url TEXT NOT NULL,
                        design_path TEXT NOT NULL DEFAULT '/design',
                        structure_path TEXT NOT NULL DEFAULT '/structure',
                        api_key_env TEXT NOT NULL DEFAULT '',
                        model TEXT NOT NULL,
                        timeout REAL NOT NULL DEFAULT 120,
                        active INTEGER NOT NULL DEFAULT 1,
                        created_at TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS jobs (
                        id TEXT PRIMARY KEY,
                        tenant_id TEXT NOT NULL REFERENCES tenants(id),
                        idempotency_key TEXT NOT NULL,
                        status TEXT NOT NULL,
                        request_json TEXT NOT NULL,
                        result_json TEXT,
                        error TEXT,
                        progress REAL NOT NULL DEFAULT 0,
                        candidates_evaluated INTEGER NOT NULL DEFAULT 0,
                        quota_reserved INTEGER NOT NULL,
                        quota_period TEXT NOT NULL,
                        cancel_requested INTEGER NOT NULL DEFAULT 0,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        started_at TEXT,
                        finished_at TEXT,
                        UNIQUE(tenant_id, idempotency_key)
                    );
                    CREATE TABLE IF NOT EXISTS usage (
                        tenant_id TEXT NOT NULL REFERENCES tenants(id),
                        period TEXT NOT NULL,
                        candidates_used INTEGER NOT NULL DEFAULT 0,
                        PRIMARY KEY(tenant_id, period)
                    );
                    CREATE INDEX IF NOT EXISTS idx_jobs_tenant_status
                        ON jobs(tenant_id, status, created_at);
                    """
                )
                conn.commit()
            finally:
                conn.close()

    @staticmethod
    def _job_dict(row: sqlite3.Row) -> Dict[str, object]:
        job = dict(row)
        for field in ("request_json", "result_json"):
            try:
                job[field[:-5]] = json.loads(job.get(field) or "{}")
            except Exception:
                job[field[:-5]] = {}
        job.pop("request_json", None)
        job.pop("result_json", None)
        return job

    def create_tenant(self, name: str, monthly_candidate_quota: int = 10000,
                      max_active_jobs: int = 2, plan: str = "research") -> Tuple[str, str]:
        if not str(name or "").strip():
            raise StoreError("租户名称不能为空")
        if monthly_candidate_quota < 1 or max_active_jobs < 1:
            raise StoreError("配额和并发任务数必须大于 0")
        tenant_id = secrets.token_urlsafe(12)
        api_key = "pf_live_" + secrets.token_urlsafe(32)
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    "INSERT INTO tenants (id,name,api_key_hash,plan,monthly_candidate_quota,"
                    "max_active_jobs,active,created_at) VALUES (?,?,?,?,?,?,1,?)",
                    (tenant_id, str(name).strip(), _hash_key(api_key), plan,
                     int(monthly_candidate_quota), int(max_active_jobs), _now()))
                conn.commit()
            finally:
                conn.close()
        return tenant_id, api_key

    def get_tenant_by_key(self, api_key: str) -> Optional[Dict[str, object]]:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT * FROM tenants WHERE api_key_hash=?", (_hash_key(api_key),)).fetchone()
            finally:
                conn.close()
        return dict(row) if row else None

    def get_tenant(self, tenant_id: str) -> Optional[Dict[str, object]]:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute("SELECT * FROM tenants WHERE id=?", (tenant_id,)).fetchone()
            finally:
                conn.close()
        return dict(row) if row else None

    def set_tenant_active(self, tenant_id: str, active: bool) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("UPDATE tenants SET active=? WHERE id=?",
                             (1 if active else 0, tenant_id))
                conn.commit()
            finally:
                conn.close()

    def create_provider(self, name: str, design_url: str, structure_url: str,
                        model: str, api_key_env: str = "", design_path: str = "/design",
                        structure_path: str = "/structure", timeout: float = 120.0) -> str:
        if not all(str(value or "").strip() for value in (name, design_url, structure_url, model)):
            raise StoreError("Provider 名称、URL 和模型名称不能为空")
        if not str(design_url).startswith(("http://", "https://")) or not str(structure_url).startswith(("http://", "https://")):
            raise StoreError("Provider URL 必须是完整的 http/https 地址")
        if not 1 <= float(timeout) <= 600:
            raise StoreError("Provider timeout 必须在 1–600 秒之间")
        provider_id = secrets.token_urlsafe(12)
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    "INSERT INTO providers (id,name,design_url,structure_url,design_path,"
                    "structure_path,api_key_env,model,timeout,active,created_at)"
                    " VALUES (?,?,?,?,?,?,?,?,?,1,?)",
                    (provider_id, str(name).strip(), str(design_url).strip().rstrip("/"),
                     str(structure_url).strip().rstrip("/"), design_path, structure_path,
                     str(api_key_env or "").strip(), str(model).strip(), float(timeout), _now()))
                conn.commit()
            finally:
                conn.close()
        return provider_id

    def get_provider(self, provider_id: str, active_only: bool = True) -> Optional[Dict[str, object]]:
        sql = "SELECT * FROM providers WHERE id=?"
        args = [provider_id]
        if active_only:
            sql += " AND active=1"
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(sql, tuple(args)).fetchone()
            finally:
                conn.close()
        return dict(row) if row else None

    def list_providers(self, active_only: bool = True) -> List[Dict[str, object]]:
        sql = "SELECT * FROM providers"
        if active_only:
            sql += " WHERE active=1"
        sql += " ORDER BY created_at DESC"
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(sql).fetchall()
            finally:
                conn.close()
        return [dict(row) for row in rows]

    def create_job(self, tenant_id: str, idempotency_key: str,
                   request: Dict[str, object], quota_reserved: int) -> Dict[str, object]:
        request_json = json.dumps(request, ensure_ascii=False, sort_keys=True, default=str)
        period = _period()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                tenant = conn.execute("SELECT * FROM tenants WHERE id=?", (tenant_id,)).fetchone()
                if tenant is None or not tenant["active"]:
                    raise StoreError("租户不存在或已停用")
                existing = conn.execute(
                    "SELECT * FROM jobs WHERE tenant_id=? AND idempotency_key=?",
                    (tenant_id, idempotency_key)).fetchone()
                if existing is not None:
                    if existing["request_json"] != request_json:
                        raise IdempotencyConflict("同一幂等键不能用于不同请求")
                    conn.commit()
                    return self._job_dict(existing)
                usage = conn.execute(
                    "SELECT candidates_used FROM usage WHERE tenant_id=? AND period=?",
                    (tenant_id, period)).fetchone()
                used = int(usage["candidates_used"]) if usage else 0
                reserved = conn.execute(
                    "SELECT COALESCE(SUM(quota_reserved),0) AS total FROM jobs"
                    " WHERE tenant_id=? AND quota_period=? AND status IN ('queued','running')",
                    (tenant_id, period)).fetchone()
                reserved = int(reserved["total"])
                if used + reserved + int(quota_reserved) > int(tenant["monthly_candidate_quota"]):
                    raise QuotaExceeded("月度候选配额不足")
                active_jobs = conn.execute(
                    "SELECT COUNT(*) AS total FROM jobs WHERE tenant_id=? AND status IN ('queued','running')",
                    (tenant_id,)).fetchone()
                if int(active_jobs["total"]) >= int(tenant["max_active_jobs"]):
                    raise ActiveJobLimit("租户并发任务数已达上限")
                job_id = secrets.token_urlsafe(16)
                now = _now()
                conn.execute(
                    "INSERT INTO jobs (id,tenant_id,idempotency_key,status,request_json,"
                    "quota_reserved,quota_period,created_at,updated_at)"
                    " VALUES (?,?,?,'queued',?,?,?,?,?)",
                    (job_id, tenant_id, idempotency_key, request_json,
                     int(quota_reserved), period, now, now))
                conn.commit()
                row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
                return self._job_dict(row)
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def get_job(self, job_id: str, tenant_id: Optional[str] = None) -> Optional[Dict[str, object]]:
        sql = "SELECT * FROM jobs WHERE id=?"
        args = [job_id]
        if tenant_id is not None:
            sql += " AND tenant_id=?"
            args.append(tenant_id)
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(sql, tuple(args)).fetchone()
            finally:
                conn.close()
        return self._job_dict(row) if row else None

    def list_jobs(self, tenant_id: str, limit: int = 50) -> List[Dict[str, object]]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT * FROM jobs WHERE tenant_id=? ORDER BY created_at DESC LIMIT ?",
                    (tenant_id, max(1, min(int(limit), 200)))).fetchall()
            finally:
                conn.close()
        return [self._job_dict(row) for row in rows]

    def mark_running(self, job_id: str) -> Optional[Dict[str, object]]:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
                if row is None or row["status"] != "queued":
                    conn.commit()
                    return None
                now = _now()
                conn.execute(
                    "UPDATE jobs SET status='running',started_at=?,updated_at=? WHERE id=?",
                    (now, now, job_id))
                conn.commit()
                return self.get_job(job_id)
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def update_progress(self, job_id: str, progress: float, message: str = "") -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    "UPDATE jobs SET progress=?,updated_at=? WHERE id=? AND status='running'",
                    (max(0.0, min(0.99, float(progress))), _now(), job_id))
                conn.commit()
            finally:
                conn.close()

    def request_cancel(self, job_id: str, tenant_id: str) -> Optional[Dict[str, object]]:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    "UPDATE jobs SET cancel_requested=1,updated_at=? WHERE id=? AND tenant_id=?"
                    " AND status IN ('queued','running')", (_now(), job_id, tenant_id))
                conn.commit()
            finally:
                conn.close()
        return self.get_job(job_id, tenant_id)

    def finish_job(self, job_id: str, status: str, result: Optional[Dict[str, object]] = None,
                   error: str = "", candidates_evaluated: int = 0) -> Dict[str, object]:
        if status not in ("succeeded", "failed", "cancelled"):
            raise StoreError("无效的任务结束状态")
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
                if row is None:
                    raise StoreError("任务不存在")
                if row["status"] not in ACTIVE_STATUSES:
                    conn.commit()
                    return self._job_dict(row)
                actual = max(0, min(int(candidates_evaluated), int(row["quota_reserved"])))
                if actual:
                    conn.execute(
                        "INSERT INTO usage (tenant_id,period,candidates_used) VALUES (?,?,?)"
                        " ON CONFLICT(tenant_id,period) DO UPDATE SET"
                        " candidates_used=candidates_used+excluded.candidates_used",
                        (row["tenant_id"], row["quota_period"], actual))
                now = _now()
                conn.execute(
                    "UPDATE jobs SET status=?,result_json=?,error=?,candidates_evaluated=?,"
                    "quota_reserved=0,progress=1,updated_at=?,finished_at=? WHERE id=?",
                    (status, json.dumps(result or {}, ensure_ascii=False, default=str),
                     str(error or ""), actual, now, now, job_id))
                conn.commit()
                return self.get_job(job_id)
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def get_usage(self, tenant_id: str) -> Dict[str, object]:
        tenant = self.get_tenant(tenant_id) or {}
        period = _period()
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT candidates_used FROM usage WHERE tenant_id=? AND period=?",
                    (tenant_id, period)).fetchone()
                reserved = conn.execute(
                    "SELECT COALESCE(SUM(quota_reserved),0) AS total FROM jobs"
                    " WHERE tenant_id=? AND quota_period=? AND status IN ('queued','running')",
                    (tenant_id, period)).fetchone()
            finally:
                conn.close()
        used = int(row["candidates_used"]) if row else 0
        reserved = int(reserved["total"])
        quota = int(tenant.get("monthly_candidate_quota", 0))
        return {
            "period": period,
            "candidates_used": used,
            "candidates_reserved": reserved,
            "monthly_candidate_quota": quota,
            "remaining": max(0, quota - used - reserved),
        }

    def queued_job_ids(self) -> List[str]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT id FROM jobs WHERE status='queued' ORDER BY created_at").fetchall()
            finally:
                conn.close()
        return [str(row["id"]) for row in rows]

    def recover_interrupted_jobs(self) -> int:
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    "UPDATE jobs SET status='failed',error=?,quota_reserved=0,progress=1,"
                    "updated_at=?,finished_at=? WHERE status='running'",
                    ("服务重启中断了任务，请使用新的幂等键重新提交", _now(), _now()))
                conn.commit()
                return int(cur.rowcount or 0)
            finally:
                conn.close()


__all__ = [
    "SaaSStore", "DEFAULT_SAAS_DB", "StoreError", "QuotaExceeded",
    "ActiveJobLimit", "IdempotencyConflict",
]
