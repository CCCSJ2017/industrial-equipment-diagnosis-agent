from pathlib import Path

import pytest

from industrial_diagnosis.assistant import DiagnosticAssistant
from industrial_diagnosis.database import OperationDatabase
from industrial_diagnosis.ingestion import build_knowledge_base
from industrial_diagnosis.tools import DiagnosticAgent, DiagnosticToolRegistry


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def knowledge_base(tmp_path: Path):
    return build_knowledge_base(PROJECT_ROOT / "data", tmp_path / "outputs")


@pytest.fixture
def operation_db(tmp_path: Path, knowledge_base):
    database = OperationDatabase(tmp_path / "test_operations.db", rules=knowledge_base.rules)
    yield database
    database.close()


@pytest.fixture
def assistant(knowledge_base) -> DiagnosticAssistant:
    return DiagnosticAssistant(knowledge_base.retriever, knowledge_base.rules)


@pytest.fixture
def tool_registry(knowledge_base, operation_db: OperationDatabase) -> DiagnosticToolRegistry:
    return DiagnosticToolRegistry(
        knowledge_base.retriever,
        knowledge_base.rules,
        timeout_seconds=5.0,
        database=operation_db,
    )


@pytest.fixture
def agent(
    assistant: DiagnosticAssistant,
    tool_registry: DiagnosticToolRegistry,
    operation_db: OperationDatabase,
) -> DiagnosticAgent:
    return DiagnosticAgent(assistant, tool_registry, session_store=operation_db)
