"""Tests for DSPy optimizers and evaluation."""

import pytest
import dspy

from dspyagent.dspy_modules.optimizers import (
    DspyagentOptimizer,
    create_training_set,
    evaluate_agent,
    memory_consolidation_metric,
    response_quality_metric,
    tool_selection_metric,
)


class TestResponseQualityMetric:
    """Test the response quality evaluation metric."""

    def test_empty_response_scores_zero(self):
        """Empty responses should score 0."""
        example = dspy.Example(user_message="Hello")
        prediction = dspy.Prediction(response="")
        assert response_quality_metric(example, prediction) == 0.0

    def test_none_response_scores_zero(self):
        """None responses should score 0."""
        example = dspy.Example(user_message="Hello")
        prediction = dspy.Prediction(response=None)
        assert response_quality_metric(example, prediction) == 0.0

    def test_good_response_scores_high(self):
        """A good, reasonable response should score well."""
        example = dspy.Example(user_message="Hello")
        prediction = dspy.Prediction(
            response="Hello! I'm dspyagent, your AI assistant. How can I help you today?"
        )
        score = response_quality_metric(example, prediction)
        assert score > 0.3

    def test_error_response_penalized(self):
        """Error responses should be penalized."""
        example = dspy.Example(user_message="Hello")
        prediction = dspy.Prediction(
            response="Error: Failed to process your request"
        )
        score = response_quality_metric(example, prediction)
        # Should still get partial score for being non-empty
        assert 0 < score < 0.7

    def test_matching_keywords_boost_score(self):
        """Responses matching expected keywords should score higher."""
        example = dspy.Example(
            user_message="What is Python?",
            response="Python is a programming language known for simplicity.",
        )
        prediction = dspy.Prediction(
            response="Python is a versatile programming language that emphasizes simplicity and readability."
        )
        score = response_quality_metric(example, prediction)
        assert score > 0.5


class TestMemoryConsolidationMetric:
    """Test the memory consolidation evaluation metric."""

    def test_good_consolidation(self):
        """Proper consolidation with timestamp should score well."""
        example = dspy.Example(
            current_memory="# Facts\nUser likes Python.",
            conversation_chunk="User asked about deployment.",
        )
        prediction = dspy.Prediction(
            history_entry="[2026-03-15 10:00] User discussed deployment strategies for their Python application.",
            memory_update="# Facts\nUser likes Python.\nUser is interested in deployment.",
        )
        score = memory_consolidation_metric(example, prediction)
        assert score >= 0.8

    def test_empty_entry_scores_low(self):
        """Empty history entry should score low."""
        example = dspy.Example(current_memory="")
        prediction = dspy.Prediction(history_entry="", memory_update="Some update")
        score = memory_consolidation_metric(example, prediction)
        assert score < 0.5

    def test_preserves_existing_memory(self):
        """Score bonus for preserving existing memory."""
        existing = "User prefers Python."
        example = dspy.Example(current_memory=existing)
        prediction = dspy.Prediction(
            history_entry="[2026-03-15] Session update",
            memory_update=f"{existing}\nNew fact: user likes testing.",
        )
        score = memory_consolidation_metric(example, prediction)
        assert score >= 0.6


class TestToolSelectionMetric:
    """Test the tool selection evaluation metric."""

    def test_exact_match(self):
        """Exact tool name match should score 1.0."""
        example = dspy.Example(tool_name="read_file")
        prediction = dspy.Prediction(tool_name="read_file")
        assert tool_selection_metric(example, prediction) == 1.0

    def test_no_match(self):
        """Completely different tool should score 0.0."""
        example = dspy.Example(tool_name="read_file")
        prediction = dspy.Prediction(tool_name="web_search")
        assert tool_selection_metric(example, prediction) == 0.0

    def test_family_match(self):
        """Same tool family should get partial score."""
        example = dspy.Example(tool_name="read_file")
        prediction = dspy.Prediction(tool_name="read_dir")
        assert tool_selection_metric(example, prediction) == 0.5

    def test_empty_fields(self):
        """Empty tool names should score 0."""
        example = dspy.Example(tool_name="")
        prediction = dspy.Prediction(tool_name="read_file")
        assert tool_selection_metric(example, prediction) == 0.0


class TestCreateTrainingSet:
    """Test training set creation."""

    def test_default_training_set(self):
        """Should create default training examples."""
        training_data = create_training_set()
        assert len(training_data) > 0
        assert all(isinstance(ex, dspy.Example) for ex in training_data)

    def test_default_examples_have_required_fields(self):
        """Default examples should have all required fields."""
        training_data = create_training_set()
        for ex in training_data:
            assert hasattr(ex, "user_message")
            assert hasattr(ex, "response")

    def test_custom_training_set(self):
        """Should create training set from custom examples."""
        custom = [
            {
                "user_message": "Custom question",
                "conversation_history": "",
                "system_context": "",
                "tool_results": "",
                "response": "Custom answer",
            }
        ]
        training_data = create_training_set(custom)
        assert len(training_data) == 1
        assert training_data[0].user_message == "Custom question"
        assert training_data[0].response == "Custom answer"


class TestDspyagentOptimizer:
    """Test the DspyagentOptimizer."""

    def test_valid_strategies(self):
        """Should accept all valid strategies."""
        for strategy in DspyagentOptimizer.STRATEGIES:
            optimizer = DspyagentOptimizer(strategy=strategy)
            assert optimizer.strategy == strategy

    def test_invalid_strategy_raises(self):
        """Should raise ValueError for invalid strategy."""
        with pytest.raises(ValueError, match="Unknown strategy"):
            DspyagentOptimizer(strategy="nonexistent")

    def test_default_params(self):
        """Should have sensible default parameters."""
        optimizer = DspyagentOptimizer()
        assert optimizer.strategy == "bootstrap_few_shot"
        assert optimizer.max_bootstrapped_demos == 4
        assert optimizer.max_labeled_demos == 8
        assert optimizer.num_candidate_programs == 10

    def test_custom_params(self):
        """Should accept custom parameters."""
        optimizer = DspyagentOptimizer(
            strategy="mipro",
            max_bootstrapped_demos=8,
            max_labeled_demos=16,
        )
        assert optimizer.strategy == "mipro"
        assert optimizer.max_bootstrapped_demos == 8
        assert optimizer.max_labeled_demos == 16
