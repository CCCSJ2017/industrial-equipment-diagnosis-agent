from pathlib import Path

import pytest

from industrial_diagnosis.assistant import DiagnosticAssistant
from industrial_diagnosis.ingestion import build_knowledge_base
from industrial_diagnosis.tools import DiagnosticAgent, DiagnosticToolRegistry


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def knowledge_base(tmp_path: Path):
    return build_knowledge_base(PROJECT_ROOT / "data", tmp_path / "outputs")


@pytest.fixture
def assistant(knowledge_base) -> DiagnosticAssistant:
    return DiagnosticAssistant(knowledge_base.retriever, knowledge_base.rules)


@pytest.fixture
def tool_registry(knowledge_base) -> DiagnosticToolRegistry:
    return DiagnosticToolRegistry(
        knowledge_base.retriever,
        knowledge_base.rules,
        timeout_seconds=5.0,
    )


@pytest.fixture
def agent(assistant: DiagnosticAssistant, tool_registry: DiagnosticToolRegistry) -> DiagnosticAgent:
    return DiagnosticAgent(assistant, tool_registry)
