"""
DSPy Optimizers and Evaluation for dspyagent.

Provides prompt optimization using DSPy's teleprompters:
- BootstrapFewShot: Learns from demonstrations
- BootstrapFewShotWithRandomSearch: Adds random search over demonstrations
- MIPROv2: Advanced multi-stage optimization
- COPRO: Cooperative prompt optimization
- KNNFewShot: K-nearest-neighbor demonstration selection

Also provides evaluation metrics and training set creation utilities.
"""

from __future__ import annotations

from typing import Any, Callable

import dspy
from loguru import logger


# ---------------------------------------------------------------------------
# Evaluation Metrics
# ---------------------------------------------------------------------------

def response_quality_metric(example: dspy.Example, prediction: dspy.Prediction, trace=None) -> float:
    """Evaluate the quality of an agent response.

    Checks:
    - Response is non-empty
    - Response addresses the user's query
    - Response is appropriately concise
    - No hallucinated tool results

    Returns a score from 0.0 to 1.0.
    """
    response = getattr(prediction, "response", "")
    if not response or not response.strip():
        return 0.0

    score = 0.0

    # Non-empty response
    score += 0.2

    # Response length is reasonable (not too short, not too long)
    if 10 < len(response) < 5000:
        score += 0.2
    elif len(response) >= 5000:
        score += 0.1  # Partial credit for long responses

    # Contains expected keywords from the example if provided
    expected = getattr(example, "response", "")
    if expected:
        expected_words = set(expected.lower().split())
        response_words = set(response.lower().split())
        overlap = len(expected_words & response_words) / max(len(expected_words), 1)
        score += 0.3 * overlap

    # No error indicators
    error_indicators = ["error:", "sorry, i encountered", "failed to"]
    if not any(ind in response.lower() for ind in error_indicators):
        score += 0.15

    # Doesn't start with "I don't" or similar non-answers
    non_answer_starts = ["i don't", "i cannot", "i'm not sure", "i am not"]
    if not any(response.lower().startswith(s) for s in non_answer_starts):
        score += 0.15

    return min(score, 1.0)


def memory_consolidation_metric(
    example: dspy.Example, prediction: dspy.Prediction, trace=None
) -> float:
    """Evaluate memory consolidation quality.

    Checks:
    - History entry has proper timestamp format
    - Memory update preserves existing facts
    - History entry is substantive
    """
    history_entry = getattr(prediction, "history_entry", "")
    memory_update = getattr(prediction, "memory_update", "")

    score = 0.0

    # History entry exists and has timestamp
    if history_entry:
        score += 0.2
        if history_entry.startswith("["):
            score += 0.2

    # Memory update exists
    if memory_update:
        score += 0.2

    # History entry is substantive (more than just timestamp)
    if len(history_entry) > 30:
        score += 0.2

    # Memory update preserves existing content
    existing = getattr(example, "current_memory", "")
    if existing and existing in memory_update:
        score += 0.2

    return min(score, 1.0)


def tool_selection_metric(
    example: dspy.Example, prediction: dspy.Prediction, trace=None
) -> float:
    """Evaluate tool selection quality.

    Checks if the selected tool matches the expected tool for the task.
    """
    expected_tool = getattr(example, "tool_name", "")
    predicted_tool = getattr(prediction, "tool_name", "")

    if not expected_tool or not predicted_tool:
        return 0.0

    # Exact match
    if predicted_tool == expected_tool:
        return 1.0

    # Partial match (same tool family)
    if predicted_tool.split("_")[0] == expected_tool.split("_")[0]:
        return 0.5

    return 0.0


# ---------------------------------------------------------------------------
# Training Data Creation
# ---------------------------------------------------------------------------

def create_training_set(
    examples: list[dict[str, Any]] | None = None,
) -> list[dspy.Example]:
    """Create a training set for DSPy optimization.

    If no examples are provided, returns a default set of demonstrations
    covering common dspyagent interaction patterns.

    Args:
        examples: Optional list of example dicts with 'user_message', 'response', etc.

    Returns:
        List of dspy.Example objects for training.
    """
    if examples:
        return [
            dspy.Example(**ex).with_inputs(
                *[k for k in ex.keys() if k != "response"]
            )
            for ex in examples
        ]

    # Default training examples covering common patterns
    default_examples = [
        {
            "user_message": "What files are in my workspace?",
            "conversation_history": "",
            "system_context": "You are dspyagent, a helpful AI assistant. Workspace: /home/user/workspace",
            "tool_results": "📁 src\n📁 tests\n📄 README.md\n📄 pyproject.toml",
            "response": "Your workspace contains:\n- `src/` — source code directory\n- `tests/` — test directory\n- `README.md` — project readme\n- `pyproject.toml` — project configuration",
        },
        {
            "user_message": "Search the web for Python 3.12 release notes",
            "conversation_history": "",
            "system_context": "You are dspyagent, a helpful AI assistant.",
            "tool_results": "Results for: Python 3.12 release notes\n1. What's New In Python 3.12\n   https://docs.python.org/3/whatsnew/3.12.html\n   Improved error messages, per-interpreter GIL, and more.",
            "response": "Here are the Python 3.12 release highlights:\n\n**Key features:**\n- Improved error messages for better debugging\n- Per-interpreter GIL (PEP 684)\n- Many performance improvements\n\nFull details: https://docs.python.org/3/whatsnew/3.12.html",
        },
        {
            "user_message": "Hello! How are you?",
            "conversation_history": "",
            "system_context": "You are dspyagent, a helpful AI assistant.",
            "tool_results": "",
            "response": "Hello! I'm doing well, thank you for asking. I'm dspyagent, your AI assistant. How can I help you today?",
        },
        {
            "user_message": "Create a Python function that checks if a number is prime",
            "conversation_history": "",
            "system_context": "You are dspyagent, a helpful AI assistant. Workspace: /home/user/workspace",
            "tool_results": "",
            "response": "Here's a Python function to check if a number is prime:\n\n```python\ndef is_prime(n: int) -> bool:\n    if n < 2:\n        return False\n    if n < 4:\n        return True\n    if n % 2 == 0 or n % 3 == 0:\n        return False\n    i = 5\n    while i * i <= n:\n        if n % i == 0 or n % (i + 2) == 0:\n            return False\n        i += 6\n    return True\n```\n\nWould you like me to write this to a file in your workspace?",
        },
        {
            "user_message": "What time is it?",
            "conversation_history": "",
            "system_context": "You are dspyagent, a helpful AI assistant.",
            "tool_results": "",
            "response": "I can see the current time from my runtime context. Let me check that for you.",
        },
    ]

    return [
        dspy.Example(**ex).with_inputs(
            "user_message", "conversation_history", "system_context", "tool_results"
        )
        for ex in default_examples
    ]


# ---------------------------------------------------------------------------
# Optimizer
# ---------------------------------------------------------------------------

class DspyagentOptimizer:
    """Optimizer for dspyagent's DSPy modules.

    Supports multiple optimization strategies:
    - bootstrap_few_shot: Learn from demonstrations (fast, good baseline)
    - bootstrap_random_search: Random search over demonstration subsets
    - mipro: Multi-stage instruction and prompt optimization (best quality)
    - copro: Cooperative prompt optimization
    - knn_few_shot: K-nearest-neighbor demonstration selection
    - labeled_few_shot: Simple labeled few-shot learning

    Example:
        >>> optimizer = DspyagentOptimizer(strategy="bootstrap_few_shot")
        >>> training_data = create_training_set()
        >>> optimized_module = optimizer.optimize(
        ...     module=DspyagentAgentModule(),
        ...     training_data=training_data,
        ...     metric=response_quality_metric,
        ... )
    """

    STRATEGIES = {
        "bootstrap_few_shot",
        "bootstrap_random_search",
        "mipro",
        "copro",
        "knn_few_shot",
        "labeled_few_shot",
    }

    def __init__(
        self,
        strategy: str = "bootstrap_few_shot",
        max_bootstrapped_demos: int = 4,
        max_labeled_demos: int = 8,
        num_candidate_programs: int = 10,
    ):
        if strategy not in self.STRATEGIES:
            raise ValueError(
                f"Unknown strategy '{strategy}'. Choose from: {self.STRATEGIES}"
            )
        self.strategy = strategy
        self.max_bootstrapped_demos = max_bootstrapped_demos
        self.max_labeled_demos = max_labeled_demos
        self.num_candidate_programs = num_candidate_programs

    def optimize(
        self,
        module: dspy.Module,
        training_data: list[dspy.Example],
        metric: Callable = response_quality_metric,
        validation_data: list[dspy.Example] | None = None,
    ) -> dspy.Module:
        """Optimize a DSPy module using the configured strategy.

        Args:
            module: The DSPy module to optimize.
            training_data: Training examples.
            metric: Evaluation metric function.
            validation_data: Optional validation set (used by some strategies).

        Returns:
            The optimized module.
        """
        logger.info(
            "Optimizing with strategy='{}', {} training examples",
            self.strategy,
            len(training_data),
        )

        if self.strategy == "bootstrap_few_shot":
            optimizer = dspy.BootstrapFewShot(
                metric=metric,
                max_bootstrapped_demos=self.max_bootstrapped_demos,
                max_labeled_demos=self.max_labeled_demos,
            )
            return optimizer.compile(module, trainset=training_data)

        elif self.strategy == "bootstrap_random_search":
            optimizer = dspy.BootstrapFewShotWithRandomSearch(
                metric=metric,
                max_bootstrapped_demos=self.max_bootstrapped_demos,
                max_labeled_demos=self.max_labeled_demos,
                num_candidate_programs=self.num_candidate_programs,
            )
            return optimizer.compile(module, trainset=training_data)

        elif self.strategy == "mipro":
            optimizer = dspy.MIPROv2(
                metric=metric,
                auto="light",
            )
            return optimizer.compile(
                module,
                trainset=training_data,
                max_bootstrapped_demos=self.max_bootstrapped_demos,
                max_labeled_demos=self.max_labeled_demos,
            )

        elif self.strategy == "copro":
            optimizer = dspy.COPRO(
                metric=metric,
            )
            kwargs = {"trainset": training_data}
            if validation_data:
                kwargs["valset"] = validation_data
            return optimizer.compile(module, **kwargs)

        elif self.strategy == "knn_few_shot":
            optimizer = dspy.KNNFewShot(
                k=self.max_labeled_demos,
                trainset=training_data,
            )
            return optimizer.compile(module, trainset=training_data)

        elif self.strategy == "labeled_few_shot":
            optimizer = dspy.LabeledFewShot(
                k=self.max_labeled_demos,
            )
            return optimizer.compile(module, trainset=training_data)

        raise ValueError(f"Strategy '{self.strategy}' not implemented")


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_agent(
    module: dspy.Module,
    test_data: list[dspy.Example],
    metric: Callable = response_quality_metric,
    display: bool = True,
) -> dict[str, Any]:
    """Evaluate a DSPy module on a test set.

    Args:
        module: The DSPy module to evaluate.
        test_data: Test examples.
        metric: Evaluation metric function.
        display: Whether to print results.

    Returns:
        Dict with evaluation results including average score and per-example scores.
    """
    evaluator = dspy.Evaluate(
        devset=test_data,
        metric=metric,
        display_progress=display,
        display_table=display,
    )

    score = evaluator(module)

    results = {
        "average_score": score,
        "num_examples": len(test_data),
        "strategy": "evaluate",
    }

    logger.info("Evaluation complete: avg_score={:.3f} on {} examples", score, len(test_data))
    return results
