# Changelog

## 0.7.0

- Added a SQLite equipment operations database for simulated equipment status, alarm events, work orders, chat sessions and persisted messages.
- Added parameterized SQL queries and a `query_maintenance_history` allow-listed tool with alarm-code and limit validation.
- Added persistent multi-turn sessions, follow-up coreference expansion, conversation context, and `POST /sessions`, `GET /sessions/{id}` APIs.
- Added OpenAI/Zhipu-compatible function tool schemas and an optional guarded model function-calling planner.
- Model-generated tool requests still pass through local allow-list, JSON argument validation, parameter validation, timeout, audit trace and mandatory evidence/alarm guardrails; invalid plans fall back to the deterministic planner.
- Added `session_id` support to `/agent/diagnose`, request/response metadata for query rewrites and planning decisions, and `AGENT_TOOL_PLANNER` / `EQUIPMENT_DATABASE_PATH` configuration.
- Added offline tests for SQL injection-safe lookups, work-order history, tool schemas, rejected tool calls, planner fallback, SQLite session persistence and multi-turn HTTP APIs.

## 0.6.0

- Added optional Zhipu Chat Completions generation with environment-only API key configuration.
- Added grounded generation validation and rule-based safety fallback.
- Added an allow-listed diagnostic Agent with alarm lookup, knowledge search, and simulated equipment status tools.
- Added FastAPI endpoints for health, diagnosis, Agent diagnosis, and service metrics.
- Added Docker packaging and model behavior evaluation with mock and optional online modes.
- Added request success, format compliance, citation validity, safety behavior, and latency outputs.
- Added P50 latency, token usage, relevant-document coverage, safety coverage, abstention, tool trace, tool success/parameter rates, request IDs, and baseline-answer comparison fields.
- Added negation-aware safety phrase detection so instructions such as “严禁继续运行” are not counted as affirmative unsafe recommendations.
- Added per-tool timeout, structured error types, result summaries, deterministic planner metadata, and human-confirmation/safety-guidance agent states.
- Added FastAPI request IDs, validation/unified error responses, access/error logging, and expanded `/metrics`.
- Added automated tests for safety negation, tool timeout/errors, Agent handoff, FastAPI behavior, model evaluation aggregation, and upstream API error handling.
- Restored GitHub Actions CI and clarified Docker environment-variable and outputs-volume usage.
- Added a dedicated labeled model-behavior JSONL set with required citations, expected tools, allowed faults, abstention and safety expectations.
- Added OOD abstention Precision/Recall, tool-selection accuracy, required-citation hit rate, parse-result and answer-length comparison fields.
- Passed Agent tool traces into grounded model messages and added explicit FastAPI response models/startup initialization logs.
- Added an opt-in `online` pytest marker and a final one-case `glm-5.4` smoke record; default test runs remain offline.
- Reran the final labeled 10-case `glm-5.4` evaluation and preserved the honest 90% format/required-behavior result caused by an E001 citation-heading format drift.
- Added a GitHub Actions Docker build/run smoke job for `/health` and `/agent/diagnose`.

## 0.5.0

- Added public UCI AI4I 2020 sensor-failure risk evaluation with chronological splits.
- Expanded evidence retrieval pool before claim-level citation selection.
- Added public data provenance and benchmark outputs.

## 0.2.0

- Added explicit alarm-code to subsystem mapping.
- Added zero-score retrieval filtering and keyword-aware chunks.
- Added signal negation handling and candidate confidence thresholding.
- Added safe abstention for unknown and evidence-insufficient queries.
- Added claim-level evidence references to diagnostic answers.
- Added OOD evaluation, safety Precision/Recall/F1, document Recall and evidence coverage.
- Added regression tests for unknown queries, alarm codes, negation and citations.
- Updated documentation and removed latency claims that could be read as production benchmarks.

## 0.3.0

- Added BM25 retrieval and configurable query synonym expansion.
- Added alarm and subsystem conflict detection with unknown-alarm safety caution.
- Added signal aliases and stronger negative-expression handling.
- Added independent holdout cases, golden evidence annotations, data-quality overlap checks and repeated latency benchmarks.
- Added local JSON API endpoints for health checks and diagnosis requests.
- Added dependency lock file and GitHub Actions test workflow.

## 0.4.0

- Added startup validation for knowledge-base assets, evaluation labels and evidence references.
- Added request bounds for the local diagnostic assistant.
- Added an evidence-boundary audit document.
