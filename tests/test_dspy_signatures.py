"""Tests for DSPy signatures."""

import pytest

from dspyagent.dspy_modules.signatures import (
    AgentResponse,
    ContextualResponse,
    MemoryConsolidation,
    MemoryRetrieval,
    MessageRouting,
    QueryAnalysis,
    SkillSelection,
    SubagentTaskPlanning,
    TaskDecomposition,
    ToolSelection,
)


class TestSignatureDefinitions:
    """Test that all signatures have proper field definitions."""

    def test_query_analysis_fields(self):
        """QueryAnalysis should have correct input/output fields."""
        sig = QueryAnalysis
        # Check input fields
        assert "user_message" in sig.input_fields
        assert "conversation_history" in sig.input_fields
        assert "system_context" in sig.input_fields
        # Check output fields
        assert "intent" in sig.output_fields
        assert "requires_tools" in sig.output_fields
        assert "tool_hints" in sig.output_fields
        assert "complexity" in sig.output_fields

    def test_agent_response_fields(self):
        """AgentResponse should have correct input/output fields."""
        sig = AgentResponse
        assert "user_message" in sig.input_fields
        assert "conversation_history" in sig.input_fields
        assert "system_context" in sig.input_fields
        assert "tool_results" in sig.input_fields
        assert "response" in sig.output_fields

    def test_contextual_response_fields(self):
        """ContextualResponse should have memory and skill fields."""
        sig = ContextualResponse
        assert "long_term_memory" in sig.input_fields
        assert "active_skills" in sig.input_fields
        assert "runtime_context" in sig.input_fields
        assert "response" in sig.output_fields
        assert "should_update_memory" in sig.output_fields
        assert "memory_facts" in sig.output_fields

    def test_tool_selection_fields(self):
        """ToolSelection should have tool-related fields."""
        sig = ToolSelection
        assert "task_description" in sig.input_fields
        assert "available_tools" in sig.input_fields
        assert "tool_name" in sig.output_fields
        assert "tool_arguments" in sig.output_fields
        assert "reasoning" in sig.output_fields

    def test_memory_consolidation_fields(self):
        """MemoryConsolidation should have memory fields."""
        sig = MemoryConsolidation
        assert "current_memory" in sig.input_fields
        assert "conversation_chunk" in sig.input_fields
        assert "history_entry" in sig.output_fields
        assert "memory_update" in sig.output_fields

    def test_memory_retrieval_fields(self):
        """MemoryRetrieval should have query and retrieval fields."""
        sig = MemoryRetrieval
        assert "query" in sig.input_fields
        assert "long_term_memory" in sig.input_fields
        assert "relevant_facts" in sig.output_fields
        assert "relevance_score" in sig.output_fields

    def test_task_decomposition_fields(self):
        """TaskDecomposition should have task planning fields."""
        sig = TaskDecomposition
        assert "task" in sig.input_fields
        assert "available_tools" in sig.input_fields
        assert "subtasks" in sig.output_fields
        assert "estimated_tool_calls" in sig.output_fields
        assert "can_parallelize" in sig.output_fields

    def test_skill_selection_fields(self):
        """SkillSelection should have skill-related fields."""
        sig = SkillSelection
        assert "user_request" in sig.input_fields
        assert "available_skills" in sig.input_fields
        assert "skills_to_load" in sig.output_fields
        assert "reasoning" in sig.output_fields

    def test_subagent_task_planning_fields(self):
        """SubagentTaskPlanning should have execution planning fields."""
        sig = SubagentTaskPlanning
        assert "task" in sig.input_fields
        assert "workspace_path" in sig.input_fields
        assert "execution_plan" in sig.output_fields
        assert "expected_output" in sig.output_fields

    def test_message_routing_fields(self):
        """MessageRouting should have routing fields."""
        sig = MessageRouting
        assert "response_content" in sig.input_fields
        assert "channel" in sig.input_fields
        assert "delivery_method" in sig.output_fields
        assert "should_split" in sig.output_fields

    def test_all_signatures_have_docstrings(self):
        """All signatures should have descriptive docstrings."""
        signatures = [
            QueryAnalysis, AgentResponse, ContextualResponse,
            ToolSelection, MemoryConsolidation, MemoryRetrieval,
            TaskDecomposition, SkillSelection, SubagentTaskPlanning,
            MessageRouting,
        ]
        for sig in signatures:
            assert sig.__doc__ is not None, f"{sig.__name__} missing docstring"
            assert len(sig.__doc__) > 20, f"{sig.__name__} docstring too short"
