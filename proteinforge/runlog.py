"""运行日志模块：流水线阶段事件的持久化记录。

与 ``biosafety.AuditLog`` 的区别
--------------------------------
- **审计日志**（``audit_log`` 表）记录的是**合规行为**：谁在什么时间
  对哪条序列做了安全筛查、导出了什么。属于合规留痕，不可随意删除。
- **运行日志**（本模块）记录的是**流水线执行过程**：每个候选在每个阶段
  的开始/结束、耗时、成败与关键结论。属于工程诊断，用于回答
  「这次运行到底在哪一步慢、哪一步失败了」。

两者共用同一个 SQLite 文件（``proteinforge/data/audit.db``）但分表存放，
共用一个连接管理方式（WAL 模式，支持多标签页并发读写）。

对外接口
--------
- :class:`RunLog` —— 运行日志的读写接口
  - ``record(level, stage, message, candidate=None, elapsed=None, detail=None)``
  - ``query(limit=200, stage=None, level=None)`` —— 按时间倒序读取
  - ``clear()`` —— 清空运行日志（不影响审计日志）
  - ``stats()`` —— 统计各阶段的次数、失败数与总耗时
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from datetime import datetime, timezone
from typing import Dict, List, Optional

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA_DIR, exist_ok=True)

RUNLOG_DB_PATH = os.path.join(DATA_DIR, "audit.db")

# 日志级别
LEVEL_INFO = "INFO"
LEVEL_WARN = "WARN"
LEVEL_ERROR = "ERROR"


class RunLog:
    """流水线运行日志（SQLite 持久化）。

    表结构：``run_log(id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT,
    level TEXT, stage TEXT, candidate TEXT, elapsed REAL, message TEXT,
    detail_json TEXT)``
    """

    _lock = threading.Lock()

    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path or RUNLOG_DB_PATH
        directory = os.path.dirname(os.path.abspath(self.db_path))
        if directory:
            os.makedirs(directory, exist_ok=True)
        self._ensure_schema()

    # ---- 内部 ----
    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
        except Exception:
            pass
        return conn

    def _ensure_schema(self) -> None:
        conn = self._connect()
        try:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS run_log (
                       id INTEGER PRIMARY KEY AUTOINCREMENT,
                       timestamp TEXT NOT NULL,
                       level TEXT NOT NULL,
                       stage TEXT NOT NULL,
                       candidate TEXT,
                       elapsed REAL,
                       message TEXT,
                       detail_json TEXT)"""
            )
            conn.commit()
        finally:
            conn.close()

    # ---- 公开 API ----
    def record(self, level: str, stage: str, message: str,
               candidate: Optional[str] = None,
               elapsed: Optional[float] = None,
               detail: Optional[Dict[str, object]] = None,
               timestamp: Optional[str] = None) -> int:
        """写入一条运行日志，返回自增 id。

        写入失败**不抛出异常**：日志是辅助设施，不能因为它坏了而
        让整条流水线失败。
        """
        ts = timestamp or datetime.now(timezone.utc).astimezone().isoformat(
            timespec="seconds")
        try:
            detail_json = json.dumps(detail or {}, ensure_ascii=False, default=str)
        except Exception:
            detail_json = "{}"
        try:
            with self._lock:
                conn = self._connect()
                try:
                    cur = conn.execute(
                        "INSERT INTO run_log (timestamp, level, stage, candidate,"
                        " elapsed, message, detail_json) VALUES (?,?,?,?,?,?,?)",
                        (ts, str(level), str(stage),
                         str(candidate) if candidate is not None else None,
                         float(elapsed) if elapsed is not None else None,
                         str(message), detail_json),
                    )
                    conn.commit()
                    return int(cur.lastrowid)
                finally:
                    conn.close()
        except Exception:
            return 0

    def query(self, limit: int = 200, stage: Optional[str] = None,
              level: Optional[str] = None) -> List[Dict[str, object]]:
        """按时间倒序读取运行日志（dict 列表）。"""
        sql = "SELECT * FROM run_log"
        clauses = []
        args: List[object] = []
        if stage:
            clauses.append("stage = ?")
            args.append(stage)
        if level:
            clauses.append("level = ?")
            args.append(level)
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY id DESC LIMIT ?"
        args.append(int(limit))
        try:
            conn = self._connect()
            try:
                rows = conn.execute(sql, tuple(args)).fetchall()
            finally:
                conn.close()
        except Exception:
            return []
        out: List[Dict[str, object]] = []
        for r in rows:
            try:
                detail = json.loads(r["detail_json"] or "{}")
            except Exception:
                detail = {}
            out.append({
                "id": r["id"],
                "timestamp": r["timestamp"],
                "level": r["level"],
                "stage": r["stage"],
                "candidate": r["candidate"] or "",
                "elapsed": r["elapsed"],
                "message": r["message"],
                "detail": detail,
            })
        return out

    def clear(self) -> int:
        """清空运行日志（不影响审计日志），返回删除条数。"""
        try:
            with self._lock:
                conn = self._connect()
                try:
                    cur = conn.execute("DELETE FROM run_log")
                    conn.commit()
                    return int(cur.rowcount or 0)
                finally:
                    conn.close()
        except Exception:
            return 0

    def stats(self) -> Dict[str, Dict[str, object]]:
        """按阶段统计：次数、失败数、总耗时、平均耗时。"""
        try:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT stage, level, COUNT(*) AS n, SUM(COALESCE(elapsed,0)) AS t"
                    " FROM run_log GROUP BY stage, level").fetchall()
            finally:
                conn.close()
        except Exception:
            return {}
        out: Dict[str, Dict[str, object]] = {}
        for r in rows:
            st = out.setdefault(r["stage"], {"n": 0, "errors": 0, "elapsed": 0.0})
            st["n"] = int(st["n"]) + int(r["n"])
            st["elapsed"] = float(st["elapsed"]) + float(r["t"] or 0.0)
            if str(r["level"]).upper() == LEVEL_ERROR:
                st["errors"] = int(st["errors"]) + int(r["n"])
        for st in out.values():
            n = max(1, int(st["n"]))
            st["avg_elapsed"] = round(float(st["elapsed"]) / n, 3)
        return out


__all__ = ["RunLog", "RUNLOG_DB_PATH", "LEVEL_INFO", "LEVEL_WARN", "LEVEL_ERROR"]
