from __future__ import annotations

import json
import logging
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Literal

from . import __version__
from .assistant import DiagnosticAssistant
from .public_data import milling_wear_summary
from .tools import DiagnosticAgent

try:
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.exceptions import RequestValidationError
    from fastapi.responses import JSONResponse
    from pydantic import BaseModel, Field
except ImportError:  # pragma: no cover - optional web dependency
    FastAPI = None
    HTTPException = Exception
    Request = Any
    RequestValidationError = Exception
    JSONResponse = None
    BaseModel = object
    Field = None


logger = logging.getLogger("industrial_diagnosis.api")


if FastAPI is not None:

    class DiagnoseRequest(BaseModel):
        query: str = Field(min_length=1, max_length=2000)
        top_k: int = Field(default=5, ge=1, le=50)
        mode: Literal["hybrid", "vector", "semantic", "lexical", "bm25"] = "hybrid"
        filters: dict[str, str | list[str]] | None = None
        session_id: str | None = Field(default=None, max_length=64)

    class SessionCreateRequest(BaseModel):
        equipment_id: str | None = Field(default="SIM-CNC-001", max_length=64)

    class HandoffResolveRequest(BaseModel):
        action: Literal["approve", "reject"]
        note: str = Field(default="", max_length=2000)

    class HealthResponse(BaseModel):
        status: str
        service: str
        request_id: str

    class MetricsResponse(BaseModel):
        service: str
        version: str
        uptime_seconds: float
        request_count: int
        error_count: int
        llm_enabled: bool
        agent_enabled: bool
        planner_type: str
        cache_backend: str

    class DiagnoseResponse(BaseModel):
        # The diagnosis payload intentionally contains many optional evaluation
        # fields; allow them while still providing a named response schema.
        model_config = {"extra": "allow"}

        query: str | None = None
        answer: str | None = None
        request_id: str | None = None

else:  # pragma: no cover - only used when optional API dependencies are absent.
    DiagnoseRequest = None
    SessionCreateRequest = None
    HandoffResolveRequest = None
    HealthResponse = None
    MetricsResponse = None
    DiagnoseResponse = None


def configure_logging(level: str = "INFO") -> None:
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=getattr(logging, level.upper(), logging.INFO),
            format="%(asctime)s %(levelname)s %(name)s %(message)s",
        )
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))


class _DiagnosticHandler(BaseHTTPRequestHandler):
    assistant: DiagnosticAssistant

    def _write_json(
        self,
        status: int,
        payload: dict[str, Any],
        request_id: str = "",
    ) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        if request_id:
            self.send_header("X-Request-ID", request_id)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        # Do not emit query text, prompts, or request bodies to the access log.
        return

    def do_GET(self) -> None:
        request_id = uuid.uuid4().hex
        if self.path == "/health":
            self._write_json(
                200,
                {"status": "ok", "service": "industrial-diagnosis", "request_id": request_id},
                request_id,
            )
            return
        self._write_json(404, {"error": "not_found", "request_id": request_id}, request_id)

    def do_POST(self) -> None:
        request_id = uuid.uuid4().hex
        if self.path != "/diagnose":
            self._write_json(404, {"error": "not_found", "request_id": request_id}, request_id)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            query = str(payload.get("query", ""))
            result = self.assistant.ask(
                query=query,
                top_k=int(payload.get("top_k", 5)),
                mode=str(payload.get("mode", "hybrid")),
                filters=payload.get("filters"),
            )
            result["request_id"] = request_id
            self._write_json(200, result, request_id)
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self._write_json(
                400,
                {
                    "error": {
                        "code": "invalid_request",
                        "message": str(exc),
                        "request_id": request_id,
                    },
                    "detail": str(exc),
                    "request_id": request_id,
                },
                request_id,
            )


def create_app(
    assistant: DiagnosticAssistant,
    agent: DiagnosticAgent | None = None,
    log_level: str = "INFO",
    cache: Any | None = None,
):
    if FastAPI is None:
        raise RuntimeError("FastAPI and uvicorn are required for the web API")

    configure_logging(log_level)

    app = FastAPI(title="Industrial Equipment Diagnosis Agent", version=__version__)
    started_at = time.time()
    request_count = 0
    error_count = 0
    logger.info(
        "api_initialized version=%s agent_enabled=%s llm_enabled=%s",
        app.version,
        agent is not None,
        assistant.llm_client is not None,
    )

    def error_body(
        request: Request,
        code: str,
        message: str,
        status_code: int,
        details: Any = None,
    ) -> JSONResponse:
        request_id = getattr(request.state, "request_id", uuid.uuid4().hex)
        error: dict[str, Any] = {
            "code": code,
            "message": message,
            "request_id": request_id,
        }
        if details is not None:
            error["details"] = details
        return JSONResponse(
            status_code=status_code,
            content={
                "error": error,
                "detail": message,
                "request_id": request_id,
            },
            headers={"X-Request-ID": request_id},
        )

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        nonlocal request_count, error_count
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        request.state.request_id = request_id
        started = time.perf_counter()
        request_count += 1
        try:
            response = await call_next(request)
        except Exception:
            error_count += 1
            elapsed_ms = (time.perf_counter() - started) * 1000
            logger.exception(
                "request_failed request_id=%s method=%s path=%s latency_ms=%.1f",
                request_id,
                request.method,
                request.url.path,
                elapsed_ms,
            )
            raise
        elapsed_ms = (time.perf_counter() - started) * 1000
        response.headers["X-Request-ID"] = request_id
        if response.status_code >= 500:
            error_count += 1
        logger.info(
            "request_completed request_id=%s method=%s path=%s status=%s latency_ms=%.1f",
            request_id,
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
        )
        return response

    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException):
        return error_body(
            request,
            code="http_error",
            message=str(exc.detail),
            status_code=exc.status_code,
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        return error_body(
            request,
            code="validation_error",
            message="request parameters failed validation",
            status_code=422,
            details=exc.errors(),
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        request_id = getattr(request.state, "request_id", uuid.uuid4().hex)
        logger.exception("unhandled_error request_id=%s error_type=%s", request_id, type(exc).__name__)
        return error_body(
            request,
            code="internal_error",
            message="internal diagnostic service error",
            status_code=500,
        )

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> dict[str, str]:
        return {
            "status": "ok",
            "service": "industrial-diagnosis",
            "request_id": request.state.request_id,
        }

    @app.post("/diagnose", response_model=DiagnoseResponse)
    def diagnose_endpoint(request: DiagnoseRequest, http_request: Request) -> dict[str, Any]:
        try:
            result = assistant.ask(
                request.query,
                request.top_k,
                request.mode,
                request.filters,
            )
            result["request_id"] = http_request.state.request_id
            return result
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/agent/diagnose", response_model=DiagnoseResponse)
    def agent_endpoint(request: DiagnoseRequest, http_request: Request) -> dict[str, Any]:
        if agent is None:
            raise HTTPException(status_code=503, detail="agent is not configured")
        try:
            result = agent.run(
                request.query,
                request.top_k,
                request.mode,
                session_id=request.session_id,
            )
            result["request_id"] = http_request.state.request_id
            return result
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc).strip("'")) from exc
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/sessions")
    def create_session(request: SessionCreateRequest) -> dict[str, Any]:
        if agent is None or agent.session_store is None:
            raise HTTPException(status_code=503, detail="session store is not configured")
        return agent.create_session(request.equipment_id)

    @app.get("/sessions/{session_id}")
    def get_session(session_id: str) -> dict[str, Any]:
        if agent is None or agent.session_store is None:
            raise HTTPException(status_code=503, detail="session store is not configured")
        session = agent.session_store.get_session(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="session not found")
        session["messages"] = agent.session_store.list_messages(session_id)
        return session

    @app.get("/handoffs")
    def list_handoffs(status: str = "pending", limit: int = 50) -> dict[str, Any]:
        if agent is None or agent.handoff_store is None:
            raise HTTPException(status_code=503, detail="handoff store is not configured")
        if status not in {"pending", "approved", "rejected", "resumed", "resume_failed", ""}:
            raise HTTPException(status_code=422, detail="invalid handoff status")
        if limit < 1 or limit > 200:
            raise HTTPException(status_code=422, detail="limit must be between 1 and 200")
        items = agent.handoff_store.list_human_handoffs(status=status, limit=limit)
        return {"items": items, "count": len(items)}

    @app.get("/handoffs/{handoff_id}")
    def get_handoff(handoff_id: str) -> dict[str, Any]:
        if agent is None or agent.handoff_store is None:
            raise HTTPException(status_code=503, detail="handoff store is not configured")
        handoff = agent.handoff_store.get_human_handoff(handoff_id)
        if handoff is None:
            raise HTTPException(status_code=404, detail="handoff not found")
        return handoff

    @app.post("/handoffs/{handoff_id}/resolve")
    def resolve_handoff(
        handoff_id: str,
        request: HandoffResolveRequest,
        http_request: Request,
    ) -> dict[str, Any]:
        if agent is None:
            raise HTTPException(status_code=503, detail="agent is not configured")
        try:
            result = agent.resolve_handoff(handoff_id, request.action, request.note)
            result["request_id"] = http_request.state.request_id
            return result
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc).strip("'")) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/public/milling-wear")
    def public_milling_wear(limit: int = 5) -> dict[str, Any]:
        if limit < 1 or limit > 20:
            raise HTTPException(status_code=422, detail="limit must be between 1 and 20")
        cache_key = f"public:milling-wear:{limit}"
        if cache is not None:
            cached = cache.get_json(cache_key)
            if cached is not None:
                cached["cache_hit"] = True
                return cached
        csv_path = Path(__file__).resolve().parents[2] / "data" / "public" / "nasa_milling_wear_features.csv"
        if not csv_path.exists():
            raise HTTPException(status_code=404, detail="public milling dataset is not packaged")
        result = milling_wear_summary(csv_path, limit=limit)
        result["cache_hit"] = False
        if cache is not None:
            cache.set_json(cache_key, result)
        return result

    @app.get("/metrics", response_model=MetricsResponse)
    def metrics() -> dict[str, Any]:
        return {
            "service": "industrial-diagnosis",
            "version": app.version,
            "uptime_seconds": round(time.time() - started_at, 3),
            "request_count": request_count,
            "error_count": error_count,
            "llm_enabled": assistant.llm_client is not None,
            "agent_enabled": agent is not None,
            "planner_type": agent.planner_type if agent is not None else "none",
            "cache_backend": getattr(cache, "backend", "none") if cache is not None else "none",
        }

    return app


def serve(
    assistant: DiagnosticAssistant,
    host: str = "127.0.0.1",
    port: int = 8000,
    agent: DiagnosticAgent | None = None,
    log_level: str = "INFO",
    cache: Any | None = None,
) -> None:
    configure_logging(log_level)
    try:
        import uvicorn
    except ImportError:  # pragma: no cover - fallback for minimal environments
        handler = type(
            "DiagnosticHandler",
            (_DiagnosticHandler,),
            {"assistant": assistant},
        )
        server = ThreadingHTTPServer((host, port), handler)
        logger.info("fallback_api_listening host=%s port=%s", host, port)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
        return

    uvicorn.run(
        create_app(assistant, agent, log_level=log_level, cache=cache),
        host=host,
        port=port,
        log_level=log_level.lower(),
    )
