from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import (
    Column,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    event,
    text,
)
from sqlalchemy.pool import StaticPool

from .schemas import FaultRule


metadata = MetaData()

equipment = Table(
    "equipment", metadata,
    Column("equipment_id", String(64), primary_key=True),
    Column("model", String(128), nullable=False),
    Column("subsystem", String(64), nullable=False),
    Column("run_status", String(32), nullable=False),
    Column("spindle_temperature", String(32), nullable=False),
    Column("coolant_pressure", String(32), nullable=False),
    Column("updated_at", String(40), nullable=False),
)

alarm_events = Table(
    "alarm_events", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("equipment_id", String(64), nullable=False, index=True),
    Column("alarm_code", String(64), nullable=False, index=True),
    Column("subsystem", String(64), nullable=False),
    Column("severity", String(32), nullable=False),
    Column("status", String(32), nullable=False),
    Column("message", Text, nullable=False),
    Column("occurred_at", String(40), nullable=False, index=True),
)

work_orders = Table(
    "work_orders", metadata,
    Column("work_order_id", String(64), primary_key=True),
    Column("equipment_id", String(64), nullable=False, index=True),
    Column("alarm_code", String(64), index=True),
    Column("title", Text, nullable=False),
    Column("status", String(32), nullable=False, index=True),
    Column("priority", String(32), nullable=False),
    Column("opened_at", String(40), nullable=False, index=True),
    Column("closed_at", String(40)),
    Column("summary", Text, nullable=False),
)

chat_sessions = Table(
    "chat_sessions", metadata,
    Column("session_id", String(64), primary_key=True),
    Column("equipment_id", String(64), index=True),
    Column("context_json", Text, nullable=False, default="{}"),
    Column("created_at", String(40), nullable=False),
    Column("updated_at", String(40), nullable=False),
)

chat_messages = Table(
    "chat_messages", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("session_id", String(64), nullable=False, index=True),
    Column("role", String(32), nullable=False),
    Column("content", Text, nullable=False),
    Column("metadata_json", Text, nullable=False, default="{}"),
    Column("created_at", String(40), nullable=False),
)

agent_runs = Table(
    "agent_runs", metadata,
    Column("run_id", String(64), primary_key=True),
    Column("session_id", String(64), index=True),
    Column("status", String(32), nullable=False, index=True),
    Column("query_text", Text, nullable=False),
    Column("final_status", String(64)),
    Column("error_type", String(64)),
    Column("result_json", Text),
    Column("created_at", String(40), nullable=False),
    Column("updated_at", String(40), nullable=False),
)

tool_call_audit = Table(
    "tool_call_audit", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("run_id", String(64), index=True),
    Column("step_index", Integer, nullable=False),
    Column("tool_name", String(64), nullable=False, index=True),
    Column("source", String(64)),
    Column("safe_arguments_json", Text, nullable=False, default="{}"),
    Column("summary_json", Text, nullable=False, default="{}"),
    Column("latency_ms", Integer),
    Column("ok", Integer, nullable=False, default=0),
    Column("error_type", String(64)),
    Column("error_message", Text),
    Column("created_at", String(40), nullable=False),
)

human_handoffs = Table(
    "human_handoffs", metadata,
    Column("handoff_id", String(64), primary_key=True),
    Column("run_id", String(64), index=True),
    Column("session_id", String(64), index=True),
    Column("status", String(32), nullable=False, index=True),
    Column("reason", String(128), nullable=False, index=True),
    Column("query_text", Text, nullable=False),
    Column("payload_json", Text, nullable=False, default="{}"),
    Column("resolution_note", Text),
    Column("resumed_run_id", String(64)),
    Column("created_at", String(40), nullable=False),
    Column("updated_at", String(40), nullable=False),
    Column("resolved_at", String(40)),
)

public_records = Table(
    "public_records", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("dataset", String(64), nullable=False, index=True),
    Column("source_record_id", String(128), nullable=False, index=True),
    Column("equipment_id", String(128), index=True),
    Column("record_type", String(64), nullable=False, index=True),
    Column("label", String(128)),
    Column("payload_json", Text, nullable=False, default="{}"),
    Column("observed_at", String(40)),
    Column("created_at", String(40), nullable=False),
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class OperationDatabase:
    """SQLAlchemy-backed operations store.

    SQLite is the zero-service default. The same parameterized SQL can point to
    PostgreSQL or MySQL through DATABASE_URL. Equipment/work-order seed rows are
    explicit rule/demo fixtures; runtime chat messages are generated by the app
    and must not be described as historical factory data.
    """

    def __init__(
        self,
        path: str | Path = ":memory:",
        rules: list[FaultRule] | None = None,
        database_url: str = "",
        seed_demo: bool = True,
    ) -> None:
        self.path = str(path)
        if database_url:
            self.database_url = database_url
        elif self.path == ":memory:":
            self.database_url = "sqlite://"
        else:
            path_obj = Path(self.path)
            path_obj.parent.mkdir(parents=True, exist_ok=True)
            self.database_url = f"sqlite:///{path_obj.as_posix()}"

        engine_kwargs: dict[str, Any] = {"future": True}
        if self.database_url.startswith("sqlite"):
            engine_kwargs["connect_args"] = {"check_same_thread": False}
            if self.path == ":memory:":
                engine_kwargs["poolclass"] = StaticPool
        self.engine = create_engine(self.database_url, **engine_kwargs)
        if self.engine.dialect.name == "sqlite":
            @event.listens_for(self.engine, "connect")
            def _enable_fk(dbapi_connection, _connection_record):  # noqa: ANN001
                cursor = dbapi_connection.cursor()
                cursor.execute("PRAGMA foreign_keys=ON")
                cursor.close()

        metadata.create_all(self.engine)
        if seed_demo:
            self.seed_equipment_data(rules or [])

    @property
    def dialect(self) -> str:
        return self.engine.dialect.name

    def close(self) -> None:
        self.engine.dispose()

    def _one(self, sql: str, params: dict[str, Any] | None = None) -> dict[str, Any] | None:
        with self.engine.connect() as conn:
            row = conn.execute(text(sql), params or {}).mappings().first()
        return dict(row) if row else None

    def _all(self, sql: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        with self.engine.connect() as conn:
            rows = conn.execute(text(sql), params or {}).mappings().all()
        return [dict(row) for row in rows]

    def _execute(self, sql: str, params: dict[str, Any] | None = None) -> None:
        with self.engine.begin() as conn:
            conn.execute(text(sql), params or {})

    def seed_equipment_data(self, rules: list[FaultRule]) -> None:
        alarm_subsystem: dict[str, tuple[str, str]] = {}
        for rule in rules:
            for code in rule.alarm_codes:
                alarm_subsystem[code.upper()] = (rule.subsystem, rule.severity)

        if self._one("SELECT equipment_id FROM equipment WHERE equipment_id=:id", {"id": "SIM-CNC-001"}) is None:
            self._execute(
                """
                INSERT INTO equipment (
                    equipment_id, model, subsystem, run_status,
                    spindle_temperature, coolant_pressure, updated_at
                ) VALUES (:equipment_id, :model, :subsystem, :run_status,
                          :spindle_temperature, :coolant_pressure, :updated_at)
                """,
                {
                    "equipment_id": "SIM-CNC-001",
                    "model": "SIM-VMC-850",
                    "subsystem": "machining_center",
                    "run_status": "auto_hold",
                    "spindle_temperature": "elevated",
                    "coolant_pressure": "normal",
                    "updated_at": "2026-12-31T05:50:00+00:00",
                },
            )

        alarm_rows = [
            {
                "equipment_id": "SIM-CNC-001", "alarm_code": "ALM-420",
                "subsystem": alarm_subsystem.get("ALM-420", ("coolant", "medium"))[0],
                "severity": alarm_subsystem.get("ALM-420", ("coolant", "medium"))[1],
                "status": "active", "message": "切削液循环压力或流量异常",
                "occurred_at": "2026-12-31T05:42:00+00:00",
            },
            {
                "equipment_id": "SIM-CNC-001", "alarm_code": "ALM-510",
                "subsystem": alarm_subsystem.get("ALM-510", ("tool_changer", "critical"))[0],
                "severity": alarm_subsystem.get("ALM-510", ("tool_changer", "critical"))[1],
                "status": "acknowledged", "message": "自动换刀超时，机械手停在中间位置",
                "occurred_at": "2026-12-31T05:58:00+00:00",
            },
        ]
        for row in alarm_rows:
            exists = self._one(
                """
                SELECT id FROM alarm_events
                WHERE equipment_id=:equipment_id AND alarm_code=:alarm_code
                  AND occurred_at=:occurred_at
                """,
                row,
            )
            if exists is None:
                self._execute(
                    """
                    INSERT INTO alarm_events (
                        equipment_id, alarm_code, subsystem, severity, status, message, occurred_at
                    ) VALUES (:equipment_id, :alarm_code, :subsystem, :severity,
                             :status, :message, :occurred_at)
                    """,
                    row,
                )

        work_orders = [
            {
                "work_order_id": "WO-SIM-0001", "equipment_id": "SIM-CNC-001",
                "alarm_code": "ALM-420", "title": "检查切削液泵、过滤器和管路压力",
                "status": "closed", "priority": "medium",
                "opened_at": "2026-12-20T02:10:00+00:00",
                "closed_at": "2026-12-20T03:05:00+00:00",
                "summary": "清理堵塞过滤器并恢复冷却液压力；该记录为规则演示夹具，不是真实工单。",
            },
            {
                "work_order_id": "WO-SIM-0002", "equipment_id": "SIM-CNC-001",
                "alarm_code": "ALM-510", "title": "自动换刀机构卡滞现场排查",
                "status": "open", "priority": "critical",
                "opened_at": "2026-12-31T05:59:00+00:00", "closed_at": None,
                "summary": "待授权维修人员确认机械手位置、气源压力、夹爪和传感器状态；演示夹具。",
            },
        ]
        for order in work_orders:
            if self._one("SELECT work_order_id FROM work_orders WHERE work_order_id=:id", {"id": order["work_order_id"]}) is None:
                self._execute(
                    """
                    INSERT INTO work_orders (
                        work_order_id, equipment_id, alarm_code, title, status, priority,
                        opened_at, closed_at, summary
                    ) VALUES (:work_order_id, :equipment_id, :alarm_code, :title, :status,
                             :priority, :opened_at, :closed_at, :summary)
                    """,
                    order,
                )

    def get_equipment_status(self, equipment_id: str) -> dict[str, Any]:
        equipment_id = str(equipment_id or "SIM-CNC-001").strip()
        equipment = self._one(
            """
            SELECT equipment_id, model, subsystem, run_status,
                   spindle_temperature, coolant_pressure, updated_at
            FROM equipment WHERE equipment_id=:id
            """,
            {"id": equipment_id},
        )
        if equipment is None:
            return {"equipment_id": equipment_id, "known": False, "status": {}}

        alarms = self._all(
            """
            SELECT alarm_code, subsystem, severity, status, message, occurred_at
            FROM alarm_events WHERE equipment_id=:id
            ORDER BY occurred_at DESC, id DESC LIMIT 5
            """,
            {"id": equipment_id},
        )
        orders = self._all(
            """
            SELECT work_order_id, alarm_code, title, status, priority, opened_at
            FROM work_orders
            WHERE equipment_id=:id AND status IN ('open', 'in_progress')
            ORDER BY opened_at DESC LIMIT 5
            """,
            {"id": equipment_id},
        )
        status = {
            "mode": f"sqlalchemy_{self.dialect}",
            "model": equipment["model"],
            "subsystem": equipment["subsystem"],
            "run_status": equipment["run_status"],
            "spindle_temperature": equipment["spindle_temperature"],
            "coolant_pressure": equipment["coolant_pressure"],
            "updated_at": equipment["updated_at"],
            "recent_alarms": [row["alarm_code"] for row in alarms],
            "alarm_details": alarms,
            "active_work_orders": orders,
        }
        return {"equipment_id": equipment_id, "known": True, "status": status}

    def get_maintenance_history(
        self, equipment_id: str, limit: int = 5, alarm_code: str | None = None
    ) -> dict[str, Any]:
        equipment_id = str(equipment_id or "SIM-CNC-001").strip()
        limit = max(1, min(int(limit), 20))
        sql = """
            SELECT work_order_id, equipment_id, alarm_code, title, status,
                   priority, opened_at, closed_at, summary
            FROM work_orders WHERE equipment_id=:equipment_id
        """
        params: dict[str, Any] = {"equipment_id": equipment_id, "limit": limit}
        if alarm_code:
            code = str(alarm_code).strip().upper()
            sql += " AND alarm_code=:alarm_code"
            params["alarm_code"] = code
        sql += " ORDER BY opened_at DESC LIMIT :limit"
        rows = self._all(sql, params)
        return {
            "equipment_id": equipment_id,
            "alarm_code": str(alarm_code or "").upper(),
            "count": len(rows),
            "work_orders": rows,
        }

    def create_session(self, equipment_id: str | None = None) -> dict[str, Any]:
        session_id = uuid.uuid4().hex
        now = _now()
        equipment_id = equipment_id or "SIM-CNC-001"
        context = {"equipment_id": equipment_id}
        self._execute(
            """
            INSERT INTO chat_sessions(session_id, equipment_id, context_json, created_at, updated_at)
            VALUES (:session_id, :equipment_id, :context_json, :created_at, :updated_at)
            """,
            {
                "session_id": session_id, "equipment_id": equipment_id,
                "context_json": json.dumps(context, ensure_ascii=False),
                "created_at": now, "updated_at": now,
            },
        )
        return {"session_id": session_id, "equipment_id": equipment_id, "created_at": now}

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        row = self._one("SELECT * FROM chat_sessions WHERE session_id=:id", {"id": str(session_id)})
        if row is None:
            return None
        row["context"] = json.loads(row.pop("context_json") or "{}")
        return row

    def update_session_context(self, session_id: str, context: dict[str, Any]) -> None:
        current = self.get_session(session_id)
        if current is None:
            raise KeyError(f"unknown session_id: {session_id}")
        merged = {**current.get("context", {}), **context}
        self._execute(
            """
            UPDATE chat_sessions
            SET equipment_id=:equipment_id, context_json=:context_json, updated_at=:updated_at
            WHERE session_id=:session_id
            """,
            {
                "equipment_id": merged.get("equipment_id"),
                "context_json": json.dumps(merged, ensure_ascii=False),
                "updated_at": _now(),
                "session_id": session_id,
            },
        )

    def add_message(self, session_id: str, role: str, content: str, metadata: dict[str, Any] | None = None) -> None:
        if self.get_session(session_id) is None:
            raise KeyError(f"unknown session_id: {session_id}")
        now = _now()
        self._execute(
            """
            INSERT INTO chat_messages(session_id, role, content, metadata_json, created_at)
            VALUES (:session_id, :role, :content, :metadata_json, :created_at)
            """,
            {
                "session_id": session_id, "role": role, "content": content,
                "metadata_json": json.dumps(metadata or {}, ensure_ascii=False),
                "created_at": now,
            },
        )
        self._execute(
            "UPDATE chat_sessions SET updated_at=:now WHERE session_id=:session_id",
            {"now": now, "session_id": session_id},
        )

    def list_messages(self, session_id: str, limit: int = 12) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 50))
        rows = self._all(
            """
            SELECT role, content, metadata_json, created_at
            FROM chat_messages WHERE session_id=:id
            ORDER BY id DESC LIMIT :limit
            """,
            {"id": str(session_id), "limit": limit},
        )
        messages = []
        for row in reversed(rows):
            row["metadata"] = json.loads(row.pop("metadata_json") or "{}")
            messages.append(row)
        return messages

    def start_agent_run(self, query: str, session_id: str | None = None) -> str:
        run_id = uuid.uuid4().hex
        now = _now()
        self._execute(
            """
            INSERT INTO agent_runs(run_id, session_id, status, query_text, created_at, updated_at)
            VALUES (:run_id, :session_id, 'running', :query, :now, :now)
            """,
            {"run_id": run_id, "session_id": session_id, "query": query[:4000], "now": now},
        )
        return run_id

    def record_tool_audit(self, run_id: str, step_index: int, trace_item: dict[str, Any]) -> None:
        self._execute(
            """
            INSERT INTO tool_call_audit(
                run_id, step_index, tool_name, source, safe_arguments_json,
                summary_json, latency_ms, ok, error_type, error_message, created_at
            ) VALUES (:run_id, :step_index, :tool_name, :source, :arguments,
                      :summary, :latency, :ok, :error_type, :error_message, :now)
            """,
            {
                "run_id": run_id,
                "step_index": int(step_index),
                "tool_name": str(trace_item.get("tool") or trace_item.get("name") or "unknown")[:64],
                "source": str(trace_item.get("source") or "")[:64],
                "arguments": json.dumps(trace_item.get("arguments", {}), ensure_ascii=False)[:4000],
                "summary": json.dumps(trace_item.get("summary", {}), ensure_ascii=False)[:4000],
                "latency": int(float(trace_item.get("latency_ms") or 0)),
                "ok": 1 if trace_item.get("ok") else 0,
                "error_type": str(trace_item.get("error_type") or "")[:64],
                "error_message": str(trace_item.get("error") or "")[:1000],
                "now": _now(),
            },
        )

    def finish_agent_run(
        self,
        run_id: str,
        status: str,
        final_status: str = "",
        error_type: str = "",
        result: dict[str, Any] | None = None,
    ) -> None:
        self._execute(
            """
            UPDATE agent_runs
            SET status=:status, final_status=:final_status, error_type=:error_type,
                result_json=:result_json, updated_at=:now
            WHERE run_id=:run_id
            """,
            {
                "run_id": run_id,
                "status": status[:32],
                "final_status": final_status[:64],
                "error_type": error_type[:64],
                "result_json": json.dumps(result or {}, ensure_ascii=False)[:20000],
                "now": _now(),
            },
        )

    def create_human_handoff(
        self,
        query: str,
        reason: str,
        run_id: str = "",
        session_id: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> str:
        handoff_id = uuid.uuid4().hex
        now = _now()
        self._execute(
            """
            INSERT INTO human_handoffs(
                handoff_id, run_id, session_id, status, reason, query_text,
                payload_json, created_at, updated_at
            ) VALUES (:handoff_id, :run_id, :session_id, 'pending', :reason, :query,
                      :payload, :now, :now)
            """,
            {
                "handoff_id": handoff_id,
                "run_id": run_id,
                "session_id": session_id,
                "reason": reason[:128],
                "query": query[:4000],
                "payload": json.dumps(payload or {}, ensure_ascii=False)[:20000],
                "now": now,
            },
        )
        return handoff_id

    @staticmethod
    def _decode_handoff(row: dict[str, Any]) -> dict[str, Any]:
        decoded = dict(row)
        for field in ("payload_json",):
            try:
                decoded["payload"] = json.loads(decoded.pop(field) or "{}")
            except json.JSONDecodeError:
                decoded["payload"] = {}
        return decoded

    def get_human_handoff(self, handoff_id: str) -> dict[str, Any] | None:
        row = self._one(
            "SELECT * FROM human_handoffs WHERE handoff_id=:handoff_id",
            {"handoff_id": handoff_id},
        )
        return self._decode_handoff(row) if row else None

    def list_human_handoffs(self, status: str = "", limit: int = 50) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 200))
        if status:
            rows = self._all(
                """
                SELECT * FROM human_handoffs
                WHERE status=:status
                ORDER BY created_at DESC
                LIMIT :limit
                """,
                {"status": status[:32], "limit": limit},
            )
        else:
            rows = self._all(
                "SELECT * FROM human_handoffs ORDER BY created_at DESC LIMIT :limit",
                {"limit": limit},
            )
        return [self._decode_handoff(row) for row in rows]

    def resolve_human_handoff(
        self,
        handoff_id: str,
        action: str,
        note: str = "",
        resumed_run_id: str = "",
        status: str = "",
    ) -> dict[str, Any] | None:
        current = self.get_human_handoff(handoff_id)
        if current is None:
            return None
        if current["status"] != "pending":
            raise ValueError(f"handoff is already {current['status']}")
        if action not in {"approve", "reject"}:
            raise ValueError("action must be approve or reject")
        resolved_status = status or ("approved" if action == "approve" else "rejected")
        self._execute(
            """
            UPDATE human_handoffs
            SET status=:status, resolution_note=:note, resumed_run_id=:resumed_run_id,
                resolved_at=:now, updated_at=:now
            WHERE handoff_id=:handoff_id AND status='pending'
            """,
            {
                "handoff_id": handoff_id,
                "status": resolved_status[:32],
                "note": note[:2000],
                "resumed_run_id": resumed_run_id[:64],
                "now": _now(),
            },
        )
        return self.get_human_handoff(handoff_id)

    def upsert_public_record(
        self,
        dataset: str,
        source_record_id: str,
        record_type: str,
        payload: dict[str, Any],
        equipment_id: str = "",
        label: str = "",
        observed_at: str = "",
    ) -> None:
        now = _now()
        existing = self._one(
            "SELECT id FROM public_records WHERE dataset=:dataset AND source_record_id=:source_id",
            {"dataset": dataset, "source_id": str(source_record_id)},
        )
        params = {
            "dataset": dataset, "source_id": str(source_record_id),
            "equipment_id": equipment_id[:128], "record_type": record_type[:64],
            "label": label[:128], "payload": json.dumps(payload, ensure_ascii=False),
            "observed_at": observed_at[:40], "now": now,
        }
        if existing is None:
            self._execute(
                """
                INSERT INTO public_records(
                    dataset, source_record_id, equipment_id, record_type, label,
                    payload_json, observed_at, created_at
                ) VALUES (:dataset, :source_id, :equipment_id, :record_type, :label,
                          :payload, :observed_at, :now)
                """,
                params,
            )
        else:
            self._execute(
                """
                UPDATE public_records
                SET equipment_id=:equipment_id,
                    record_type=:record_type,
                    label=:label,
                    payload_json=:payload,
                    observed_at=:observed_at
                WHERE dataset=:dataset AND source_record_id=:source_id
                """,
                params,
            )
