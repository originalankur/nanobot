"""
DSPy modules for nanobot - Complete DSPy-powered AI assistant framework.

This package replaces the raw LLM provider calls with structured DSPy modules,
signatures, and optimizers for improved prompt engineering and reliability.
"""

from nanobot.dspy_modules.signatures import (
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
from nanobot.dspy_modules.modules import (
    NanobotAgentModule,
    NanobotMemoryModule,
    NanobotReActAgent,
    NanobotContextModule,
    NanobotSubagentModule,
    NanobotMultiChainAgent,
    NanobotCodeAgent,
    NanobotSkillRouter,
    NanobotRetriever,
)
from nanobot.dspy_modules.optimizers import (
    NanobotOptimizer,
    create_training_set,
    evaluate_agent,
)
from nanobot.dspy_modules.lm_config import (
    configure_dspy_lm,
    NanobotLMAdapter,
)

__all__ = [
    # Signatures
    "AgentResponse",
    "ContextualResponse",
    "MemoryConsolidation",
    "MemoryRetrieval",
    "MessageRouting",
    "QueryAnalysis",
    "SkillSelection",
    "SubagentTaskPlanning",
    "TaskDecomposition",
    "ToolSelection",
    # Modules
    "NanobotAgentModule",
    "NanobotMemoryModule",
    "NanobotReActAgent",
    "NanobotContextModule",
    "NanobotSubagentModule",
    "NanobotMultiChainAgent",
    "NanobotCodeAgent",
    "NanobotSkillRouter",
    "NanobotRetriever",
    # Optimizers
    "NanobotOptimizer",
    "create_training_set",
    "evaluate_agent",
    # LM Config
    "configure_dspy_lm",
    "NanobotLMAdapter",
]
