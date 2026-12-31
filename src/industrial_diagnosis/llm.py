from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol


class ChatTransport(Protocol):
    def complete(
        self,
        messages: list[dict[str, str]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> "GenerationResult": ...


@dataclass(frozen=True)
class GenerationResult:
    text: str
    provider: str
    model: str
    request_id: str = ""
    latency_ms: float = 0.0
    usage: dict[str, Any] | None = None
    error: str = ""
    tool_calls: list[dict[str, Any]] | None = None

    @property
    def ok(self) -> bool:
        return (bool(self.text) or bool(self.tool_calls)) and not self.error


class ZhipuChatClient:
    provider = "zhipu"

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str = "https://open.bigmodel.cn/api/paas/v4",
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.max_retries = max(0, max_retries)

    def complete(
        self,
        messages: list[dict[str, str]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> GenerationResult:
        if not self.api_key:
            raise RuntimeError("ZHIPU_API_KEY is required")
        request_payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.1,
        }
        if tools:
            request_payload["tools"] = tools
            request_payload["tool_choice"] = tool_choice or "auto"
            # Planning responses only contain a short tool call/JSON plan.
            # Bound generation to avoid a slow model response hanging the eval.
            request_payload["max_tokens"] = 1024
        payload = json.dumps(request_payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        last_error = ""
        for attempt in range(self.max_retries + 1):
            started = time.perf_counter()
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                    body = json.loads(response.read().decode("utf-8"))
                    choice = (body.get("choices") or [{}])[0]
                    message = choice.get("message") or {}
                    return GenerationResult(
                        text=str(message.get("content") or "").strip(),
                        provider="zhipu",
                        model=str(body.get("model", self.model)),
                        request_id=str(response.headers.get("X-Request-Id", "")),
                        latency_ms=(time.perf_counter() - started) * 1000,
                        usage=body.get("usage"),
                        tool_calls=_parse_tool_calls(message.get("tool_calls")),
                    )
            except urllib.error.HTTPError as exc:
                try:
                    detail = exc.read().decode("utf-8", errors="replace")
                    parsed = json.loads(detail)
                    detail = json.dumps(parsed, ensure_ascii=False)
                except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                    detail = ""
                last_error = _safe_error(f"HTTP {exc.code}: {detail}")
                if attempt < self.max_retries and _retryable(exc):
                    time.sleep(0.25 * (2**attempt))
                    continue
                return GenerationResult(
                    text="",
                    provider="zhipu",
                    model=self.model,
                    latency_ms=(time.perf_counter() - started) * 1000,
                    error=last_error,
                )
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                last_error = _safe_error(exc)
                if attempt < self.max_retries and _retryable(exc):
                    time.sleep(0.25 * (2**attempt))
                    continue
                return GenerationResult(
                    text="",
                    provider="zhipu",
                    model=self.model,
                    latency_ms=(time.perf_counter() - started) * 1000,
                    error=last_error,
                )
        return GenerationResult(text="", provider="zhipu", model=self.model, error=last_error)


class MockChatClient:
    def __init__(
        self,
        text: str | None = None,
        tool_calls: list[dict[str, Any]] | None = None,
    ) -> None:
        self.text = text
        self.tool_calls = tool_calls or []
        self.calls: list[list[dict[str, str]]] = []
        self.tool_requests: list[dict[str, Any]] = []

    def complete(
        self,
        messages: list[dict[str, str]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> GenerationResult:
        self.calls.append(messages)
        if tools is not None:
            self.tool_requests.append({"tools": tools, "tool_choice": tool_choice})
        user_message = messages[-1]["content"] if messages else ""
        text = self.text or ("" if self.tool_calls else _mock_answer(user_message))
        return GenerationResult(
            text=text,
            provider="mock",
            model="mock-grounded-v1",
            request_id="mock-request",
            latency_ms=0.1,
            usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            tool_calls=[dict(item) for item in self.tool_calls] if tools is not None else None,
        )


def _mock_answer(prompt: str) -> str:
    import re

    match = re.search(r"\[(DOC-[^/]+)/(DOC-[^\]]+)\]", prompt)
    citation = f"[{match.group(1)}/{match.group(2)}]" if match else "[DOC-UNKNOWN/DOC-UNKNOWN]"
    return (
        "风险等级：需结合现场确认。\n"
        "初步判断：依据候选故障和检索证据进行辅助判断。\n"
        "立即动作：如存在安全风险，停止运行并按现场安全规程处理。\n"
        f"证据引用：{citation}\n"
        "需要补充的信息：请提供设备型号、报警码和最近一次异常现象。"
    )


def _parse_tool_calls(raw_calls: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_calls, list):
        return []
    parsed: list[dict[str, Any]] = []
    for index, call in enumerate(raw_calls):
        if not isinstance(call, dict):
            continue
        function = call.get("function") if isinstance(call.get("function"), dict) else {}
        name = str(function.get("name") or call.get("name") or "").strip()
        raw_arguments = function.get("arguments", call.get("arguments", {}))
        arguments: Any = raw_arguments
        argument_error = ""
        if isinstance(raw_arguments, str):
            try:
                arguments = json.loads(raw_arguments) if raw_arguments.strip() else {}
            except json.JSONDecodeError as exc:
                arguments = {}
                argument_error = f"invalid_json_arguments: {exc.msg}"
        if not isinstance(arguments, dict):
            argument_error = "arguments_must_be_object"
            arguments = {}
        if name:
            parsed.append(
                {
                    "id": str(call.get("id") or f"call_{index + 1}"),
                    "name": name,
                    "arguments": arguments,
                    "argument_error": argument_error,
                }
            )
    return parsed


def _safe_error(exc: Exception) -> str:
    text = str(exc)
    return text[:300].replace("Authorization", "[redacted]")


def _retryable(exc: Exception) -> bool:
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code == 429 or exc.code >= 500
    return isinstance(exc, (urllib.error.URLError, TimeoutError))
