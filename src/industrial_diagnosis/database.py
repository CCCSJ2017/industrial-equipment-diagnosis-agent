from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .schemas import FaultRule


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class OperationDatabase:
    """Parameterized SQLite adapter for simulated equipment operations.

    The database is intentionally local and file-based. It demonstrates the
    equipment/alarm/work-order/session boundary without claiming integration
    with a real MES, PLC, SCADA, or production database.
    """

    def __init__(self, path: str | Path = ":memory:", rules: list[FaultRule] | None = None) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.connection = sqlite3.connect(
            self.path,
            check_same_thread=False,
            detect_types=sqlite3.PARSE_DECLTYPES,
        )
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys = ON")
        self._init_schema()
        self.seed_equipment_data(rules or [])

    def close(self) -> None:
        with self._lock:
            self.connection.close()

    def _init_schema(self) -> None:
        with self._lock, self.connection:
            self.connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS equipment (
                    equipment_id TEXT PRIMARY KEY,
                    model TEXT NOT NULL,
                    subsystem TEXT NOT NULL,
                    run_status TEXT NOT NULL,
                    spindle_temperature TEXT NOT NULL,
                    coolant_pressure TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS alarm_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    equipment_id TEXT NOT NULL,
                    alarm_code TEXT NOT NULL,
                    subsystem TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    status TEXT NOT NULL,
                    message TEXT NOT NULL,
                    occurred_at TEXT NOT NULL,
                    FOREIGN KEY(equipment_id) REFERENCES equipment(equipment_id)
                );

                CREATE TABLE IF NOT EXISTS work_orders (
                    work_order_id TEXT PRIMARY KEY,
                    equipment_id TEXT NOT NULL,
                    alarm_code TEXT,
                    title TEXT NOT NULL,
                    status TEXT NOT NULL,
                    priority TEXT NOT NULL,
                    opened_at TEXT NOT NULL,
                    closed_at TEXT,
                    summary TEXT NOT NULL,
                    FOREIGN KEY(equipment_id) REFERENCES equipment(equipment_id)
                );

                CREATE INDEX IF NOT EXISTS idx_alarm_equipment_time
                    ON alarm_events(equipment_id, occurred_at DESC);
                CREATE INDEX IF NOT EXISTS idx_work_order_equipment_status
                    ON work_orders(equipment_id, status);

                CREATE TABLE IF NOT EXISTS chat_sessions (
                    session_id TEXT PRIMARY KEY,
                    equipment_id TEXT,
                    context_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chat_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(session_id) REFERENCES chat_sessions(session_id)
                );

                CREATE INDEX IF NOT EXISTS idx_message_session_id
                    ON chat_messages(session_id, id);
                """
            )

    def seed_equipment_data(self, rules: list[FaultRule]) -> None:
        alarm_subsystem: dict[str, tuple[str, str]] = {}
        for rule in rules:
            for code in rule.alarm_codes:
                alarm_subsystem[code.upper()] = (rule.subsystem, rule.severity)

        with self._lock, self.connection:
            existing = self.connection.execute(
                "SELECT equipment_id FROM equipment WHERE equipment_id = ?",
                ("SIM-CNC-001",),
            ).fetchone()
            if existing is None:
                self.connection.execute(
                    """
                    INSERT INTO equipment (
                        equipment_id, model, subsystem, run_status,
                        spindle_temperature, coolant_pressure, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        "SIM-CNC-001",
                        "SIM-VMC-850",
                        "machining_center",
                        "auto_hold",
                        "elevated",
                        "normal",
                        "2026-12-31T05:50:00+00:00",
                    ),
                )

            alarm_rows = [
                (
                    "SIM-CNC-001",
                    "ALM-420",
                    alarm_subsystem.get("ALM-420", ("coolant", "medium"))[0],
                    alarm_subsystem.get("ALM-420", ("coolant", "medium"))[1],
                    "active",
                    "切削液循环压力或流量异常",
                    "2026-12-31T05:42:00+00:00",
                ),
                (
                    "SIM-CNC-001",
                    "ALM-510",
                    alarm_subsystem.get("ALM-510", ("tool_changer", "critical"))[0],
                    alarm_subsystem.get("ALM-510", ("tool_changer", "critical"))[1],
                    "acknowledged",
                    "自动换刀超时，机械手停在中间位置",
                    "2026-12-31T05:58:00+00:00",
                ),
            ]
            for row in alarm_rows:
                exists = self.connection.execute(
                    """
                    SELECT 1 FROM alarm_events
                    WHERE equipment_id=? AND alarm_code=? AND occurred_at=?
                    """,
                    (row[0], row[1], row[6]),
                ).fetchone()
                if exists is None:
                    self.connection.execute(
                        """
                        INSERT INTO alarm_events (
                            equipment_id, alarm_code, subsystem, severity,
                            status, message, occurred_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        row,
                    )

            work_orders = [
                (
                    "WO-SIM-0001",
                    "SIM-CNC-001",
                    "ALM-420",
                    "检查切削液泵、过滤器和管路压力",
                    "closed",
                    "medium",
                    "2026-12-20T02:10:00+00:00",
                    "2026-12-20T03:05:00+00:00",
                    "清理堵塞过滤器并恢复冷却液压力，记录为仿真维修历史。",
                ),
                (
                    "WO-SIM-0002",
                    "SIM-CNC-001",
                    "ALM-510",
                    "自动换刀机构卡滞现场排查",
                    "open",
                    "critical",
                    "2026-12-31T05:59:00+00:00",
                    None,
                    "待授权维修人员确认机械手位置、气源压力、夹爪和传感器状态。",
                ),
            ]
            for order in work_orders:
                exists = self.connection.execute(
                    "SELECT 1 FROM work_orders WHERE work_order_id=?",
                    (order[0],),
                ).fetchone()
                if exists is None:
                    self.connection.execute(
                        """
                        INSERT INTO work_orders (
                            work_order_id, equipment_id, alarm_code, title,
                            status, priority, opened_at, closed_at, summary
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        order,
                    )

    def get_equipment_status(self, equipment_id: str) -> dict[str, Any]:
        equipment_id = str(equipment_id or "SIM-CNC-001").strip()
        with self._lock:
            equipment = self.connection.execute(
                """
                SELECT equipment_id, model, subsystem, run_status,
                       spindle_temperature, coolant_pressure, updated_at
                FROM equipment
                WHERE equipment_id = ?
                """,
                (equipment_id,),
            ).fetchone()
            if equipment is None:
                return {"equipment_id": equipment_id, "known": False, "status": {}}

            alarms = self.connection.execute(
                """
                SELECT alarm_code, subsystem, severity, status, message, occurred_at
                FROM alarm_events
                WHERE equipment_id = ?
                ORDER BY occurred_at DESC, id DESC
                LIMIT 5
                """,
                (equipment_id,),
            ).fetchall()
            orders = self.connection.execute(
                """
                SELECT work_order_id, alarm_code, title, status, priority, opened_at
                FROM work_orders
                WHERE equipment_id = ? AND status IN ('open', 'in_progress')
                ORDER BY opened_at DESC
                LIMIT 5
                """,
                (equipment_id,),
            ).fetchall()

        recent_codes = [row["alarm_code"] for row in alarms]
        status = {
            "mode": "simulation_sqlite",
            "model": equipment["model"],
            "subsystem": equipment["subsystem"],
            "run_status": equipment["run_status"],
            "spindle_temperature": equipment["spindle_temperature"],
            "coolant_pressure": equipment["coolant_pressure"],
            "updated_at": equipment["updated_at"],
            "recent_alarms": recent_codes,
            "alarm_details": [dict(row) for row in alarms],
            "active_work_orders": [dict(row) for row in orders],
        }
        return {"equipment_id": equipment_id, "known": True, "status": status}

    def get_maintenance_history(
        self,
        equipment_id: str,
        limit: int = 5,
        alarm_code: str | None = None,
    ) -> dict[str, Any]:
        equipment_id = str(equipment_id or "SIM-CNC-001").strip()
        limit = max(1, min(int(limit), 20))
        sql = """
            SELECT work_order_id, equipment_id, alarm_code, title, status,
                   priority, opened_at, closed_at, summary
            FROM work_orders
            WHERE equipment_id = ?
        """
        params: list[Any] = [equipment_id]
        if alarm_code:
            code = str(alarm_code).strip().upper()
            sql += " AND alarm_code = ?"
            params.append(code)
        sql += " ORDER BY opened_at DESC LIMIT ?"
        params.append(limit)

        with self._lock:
            rows = self.connection.execute(sql, params).fetchall()
        return {
            "equipment_id": equipment_id,
            "alarm_code": str(alarm_code or "").upper(),
            "count": len(rows),
            "work_orders": [dict(row) for row in rows],
        }

    def create_session(self, equipment_id: str | None = None) -> dict[str, Any]:
        session_id = uuid.uuid4().hex
        now = _now()
        context = {"equipment_id": equipment_id or "SIM-CNC-001"}
        with self._lock, self.connection:
            self.connection.execute(
                """
                INSERT INTO chat_sessions (
                    session_id, equipment_id, context_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (session_id, context["equipment_id"], json.dumps(context, ensure_ascii=False), now, now),
            )
        return {"session_id": session_id, "equipment_id": context["equipment_id"], "created_at": now}

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self.connection.execute(
                "SELECT * FROM chat_sessions WHERE session_id = ?",
                (str(session_id),),
            ).fetchone()
        if row is None:
            return None
        result = dict(row)
        result["context"] = json.loads(result.pop("context_json") or "{}")
        return result

    def update_session_context(self, session_id: str, context: dict[str, Any]) -> None:
        current = self.get_session(session_id)
        if current is None:
            raise KeyError(f"unknown session_id: {session_id}")
        merged = {**current.get("context", {}), **context}
        with self._lock, self.connection:
            self.connection.execute(
                """
                UPDATE chat_sessions
                SET equipment_id = ?, context_json = ?, updated_at = ?
                WHERE session_id = ?
                """,
                (
                    merged.get("equipment_id"),
                    json.dumps(merged, ensure_ascii=False),
                    _now(),
                    session_id,
                ),
            )

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if self.get_session(session_id) is None:
            raise KeyError(f"unknown session_id: {session_id}")
        with self._lock, self.connection:
            self.connection.execute(
                """
                INSERT INTO chat_messages (
                    session_id, role, content, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    role,
                    content,
                    json.dumps(metadata or {}, ensure_ascii=False),
                    _now(),
                ),
            )
            self.connection.execute(
                "UPDATE chat_sessions SET updated_at = ? WHERE session_id = ?",
                (_now(), session_id),
            )

    def list_messages(self, session_id: str, limit: int = 12) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 50))
        with self._lock:
            rows = self.connection.execute(
                """
                SELECT role, content, metadata_json, created_at
                FROM chat_messages
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (str(session_id), limit),
            ).fetchall()
        messages = []
        for row in reversed(rows):
            item = dict(row)
            item["metadata"] = json.loads(item.pop("metadata_json") or "{}")
            messages.append(item)
        return messages
