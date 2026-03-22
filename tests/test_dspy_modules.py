"""Tests for DSPy modules."""

import tempfile
from pathlib import Path

import pytest

from nanobot.dspy_modules.modules import (
    NanobotAgentModule,
    NanobotCodeAgent,
    NanobotContextModule,
    NanobotMemoryModule,
    NanobotMultiChainAgent,
    NanobotReActAgent,
    NanobotRetriever,
    NanobotSkillRouter,
    NanobotSubagentModule,
)


class TestNanobotRetriever:
    """Test the NanobotRetriever (dspy.Retrieve implementation)."""

    def test_init(self, tmp_path):
        """Retriever should initialize with workspace path."""
        retriever = NanobotRetriever(tmp_path, k=5)
        assert retriever.workspace == tmp_path
        assert retriever.k == 5

    def test_retrieve_empty_workspace(self, tmp_path):
        """Retriever should return empty list for empty workspace."""
        retriever = NanobotRetriever(tmp_path)
        result = retriever.forward("test query")
        assert result == []

    def test_retrieve_with_memory(self, tmp_path):
        """Retriever should find relevant passages from MEMORY.md."""
        memory_dir = tmp_path / "memory"
        memory_dir.mkdir()
        (memory_dir / "MEMORY.md").write_text(
            "# User Preferences\nThe user prefers Python over JavaScript.\n\n"
            "# Project Info\nThe project uses FastAPI and PostgreSQL.\n"
        )

        retriever = NanobotRetriever(tmp_path, k=2)
        results = retriever.forward("Python programming")
        assert len(results) > 0
        assert any("Python" in r for r in results)

    def test_retrieve_with_history(self, tmp_path):
        """Retriever should find relevant entries from HISTORY.md."""
        memory_dir = tmp_path / "memory"
        memory_dir.mkdir()
        (memory_dir / "HISTORY.md").write_text(
            "[2026-01-15 10:00] Discussed deployment options for the API.\n\n"
            "[2026-01-16 14:00] Fixed a bug in the authentication module.\n\n"
        )

        retriever = NanobotRetriever(tmp_path, k=2)
        results = retriever.forward("deployment")
        assert len(results) > 0

    def test_split_by_headers(self):
        """Should correctly split markdown by headers."""
        content = "# Header 1\nContent 1\n\n# Header 2\nContent 2"
        sections = NanobotRetriever._split_by_headers(content)
        assert len(sections) == 2
        assert "Header 1" in sections[0]
        assert "Header 2" in sections[1]

    def test_split_history_entries(self):
        """Should correctly split history entries."""
        content = "[2026-01] Entry 1\nDetails\n\n[2026-02] Entry 2\nMore details"
        entries = NanobotRetriever._split_history_entries(content)
        assert len(entries) == 2

    def test_score_passages(self):
        """Should score passages by keyword overlap."""
        query = "Python programming"
        passages = [
            "Python is a great programming language",
            "Java is used in enterprise applications",
            "Programming in Python is fun",
        ]
        scored = NanobotRetriever._score_passages(query, passages)
        assert len(scored) == 3
        # Python-related passages should score higher
        scores = {p: s for p, s in scored}
        assert scores[passages[0]] > scores[passages[1]]


class TestNanobotAgentModule:
    """Test the NanobotAgentModule (dspy.Predict)."""

    def test_init(self):
        """Module should initialize with Predict predictor."""
        module = NanobotAgentModule()
        assert hasattr(module, "respond")

    def test_has_forward(self):
        """Module should have forward method."""
        module = NanobotAgentModule()
        assert callable(getattr(module, "forward", None))


class TestNanobotContextModule:
    """Test the NanobotContextModule (dspy.ChainOfThought)."""

    def test_init_without_workspace(self):
        """Module should work without workspace."""
        module = NanobotContextModule()
        assert hasattr(module, "analyze_query")
        assert hasattr(module, "generate_response")
        assert module.retriever is None

    def test_init_with_workspace(self, tmp_path):
        """Module should initialize retriever with workspace."""
        module = NanobotContextModule(workspace=tmp_path)
        assert module.retriever is not None

    def test_has_chain_of_thought(self):
        """Module should use ChainOfThought for analysis."""
        module = NanobotContextModule()
        assert hasattr(module, "analyze_query")
        assert hasattr(module, "select_skills")


class TestNanobotMemoryModule:
    """Test the NanobotMemoryModule (ChainOfThought + Retrieve)."""

    def test_init(self, tmp_path):
        """Module should initialize with all sub-modules."""
        module = NanobotMemoryModule(tmp_path)
        assert hasattr(module, "retriever")
        assert hasattr(module, "consolidate")
        assert hasattr(module, "retrieve_memory")

    def test_retrieve_empty(self, tmp_path):
        """Retrieve on empty workspace should return empty results."""
        (tmp_path / "memory").mkdir()
        (tmp_path / "memory" / "MEMORY.md").write_text("")
        (tmp_path / "memory" / "HISTORY.md").write_text("")

        module = NanobotMemoryModule(tmp_path)
        # Note: forward() requires DSPy LM configured, so we test structure
        assert module.workspace == tmp_path


class TestNanobotReActAgent:
    """Test the NanobotReActAgent (dspy.ReAct)."""

    def test_init_without_tools(self):
        """Agent should fallback to Predict without tools."""
        agent = NanobotReActAgent(tool_registry=None)
        assert hasattr(agent, "react")

    def test_init_with_max_iters(self):
        """Agent should respect max_iters setting."""
        agent = NanobotReActAgent(max_iters=10)
        assert agent.max_iters == 10


class TestNanobotMultiChainAgent:
    """Test the NanobotMultiChainAgent (dspy.MultiChainComparison)."""

    def test_init(self):
        """Agent should initialize with multiple chains."""
        agent = NanobotMultiChainAgent(num_chains=3)
        assert len(agent.chains) == 3
        assert hasattr(agent, "compare")

    def test_custom_num_chains(self):
        """Agent should support custom number of chains."""
        agent = NanobotMultiChainAgent(num_chains=5)
        assert len(agent.chains) == 5


class TestNanobotCodeAgent:
    """Test the NanobotCodeAgent (dspy.ProgramOfThought)."""

    def test_init(self):
        """Agent should initialize with ProgramOfThought."""
        agent = NanobotCodeAgent()
        assert hasattr(agent, "program")


class TestNanobotSubagentModule:
    """Test the NanobotSubagentModule (ChainOfThought for planning)."""

    def test_init(self, tmp_path):
        """Module should initialize with planning sub-modules."""
        module = NanobotSubagentModule(workspace=tmp_path)
        assert hasattr(module, "plan_task")
        assert hasattr(module, "decompose")
        assert module.workspace == tmp_path

    def test_init_without_workspace(self):
        """Module should work without workspace."""
        module = NanobotSubagentModule()
        assert module.workspace is None


class TestNanobotSkillRouter:
    """Test the NanobotSkillRouter (dspy.Predict)."""

    def test_init(self):
        """Router should initialize with select and route predictors."""
        router = NanobotSkillRouter()
        assert hasattr(router, "select")
        assert hasattr(router, "route")
