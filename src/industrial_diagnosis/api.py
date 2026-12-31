from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .assistant import DiagnosticAssistant
from .tools import DiagnosticAgent

try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, Field
except ImportError:  # pragma: no cover - optional web dependency
    FastAPI = None
    HTTPException = Exception
    BaseModel = object
    Field = None


class _DiagnosticHandler(BaseHTTPRequestHandler):
    assistant: DiagnosticAssistant

    def _write_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        return

    def do_GET(self) -> None:
        if self.path == "/health":
            self._write_json(200, {"status": "ok", "service": "industrial-diagnosis"})
            return
        self._write_json(404, {"error": "not_found"})

    def do_POST(self) -> None:
        if self.path != "/diagnose":
            self._write_json(404, {"error": "not_found"})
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
            self._write_json(200, result)
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self._write_json(400, {"error": "invalid_request", "message": str(exc)})


def create_app(assistant: DiagnosticAssistant, agent: DiagnosticAgent | None = None):
    if FastAPI is None:
        raise RuntimeError("FastAPI and uvicorn are required for the web API")

    class DiagnoseRequest(BaseModel):
        query: str
        top_k: int = 5
        mode: str = "hybrid"
        filters: dict[str, str | list[str]] | None = None

    app = FastAPI(title="Industrial Equipment Diagnosis", version="0.6.0")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "industrial-diagnosis"}

    @app.post("/diagnose")
    def diagnose_endpoint(request: DiagnoseRequest) -> dict[str, Any]:
        try:
            return assistant.ask(request.query, request.top_k, request.mode, request.filters)
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/agent/diagnose")
    def agent_endpoint(request: DiagnoseRequest) -> dict[str, Any]:
        if agent is None:
            raise HTTPException(status_code=503, detail="agent is not configured")
        try:
            return agent.run(request.query, request.top_k, request.mode)
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/metrics")
    def metrics() -> dict[str, Any]:
        return {"service": "industrial-diagnosis", "llm_enabled": assistant.llm_client is not None}

    return app


def serve(assistant: DiagnosticAssistant, host: str = "127.0.0.1", port: int = 8000, agent: DiagnosticAgent | None = None) -> None:
    try:
        import uvicorn
    except ImportError:
        handler = type(
            "DiagnosticHandler",
            (_DiagnosticHandler,),
            {"assistant": assistant},
        )
        server = ThreadingHTTPServer((host, port), handler)
        print(f"Diagnostic API listening on http://{host}:{port}")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
        return
    uvicorn.run(create_app(assistant, agent), host=host, port=port, log_level="info")

