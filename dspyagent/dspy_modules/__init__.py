"""
DSPy modules for dspyagent - Complete DSPy-powered AI assistant framework.

This package replaces the raw LLM provider calls with structured DSPy modules,
signatures, and optimizers for improved prompt engineering and reliability.
"""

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
from dspyagent.dspy_modules.modules import (
    DspyagentAgentModule,
    DspyagentMemoryModule,
    DspyagentReActAgent,
    DspyagentContextModule,
    DspyagentSubagentModule,
    DspyagentMultiChainAgent,
    DspyagentCodeAgent,
    DspyagentSkillRouter,
    DspyagentRetriever,
)
from dspyagent.dspy_modules.optimizers import (
    DspyagentOptimizer,
    create_training_set,
    evaluate_agent,
)
from dspyagent.dspy_modules.lm_config import (
    configure_dspy_lm,
    DspyagentLMAdapter,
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
    "DspyagentAgentModule",
    "DspyagentMemoryModule",
    "DspyagentReActAgent",
    "DspyagentContextModule",
    "DspyagentSubagentModule",
    "DspyagentMultiChainAgent",
    "DspyagentCodeAgent",
    "DspyagentSkillRouter",
    "DspyagentRetriever",
    # Optimizers
    "DspyagentOptimizer",
    "create_training_set",
    "evaluate_agent",
    # LM Config
    "configure_dspy_lm",
    "DspyagentLMAdapter",
]
