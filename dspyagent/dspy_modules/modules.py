"""
DSPy Modules for dspyagent.

This module implements all DSPy module types:
- dspy.Predict: Basic prediction (AgentResponse)
- dspy.ChainOfThought: Step-by-step reasoning (QueryAnalysis, TaskDecomposition)
- dspy.ProgramOfThought: Code generation and execution (DspyagentCodeAgent)
- dspy.ReAct: Reason-Act-Observe loop with tools (DspyagentReActAgent)
- dspy.MultiChainComparison: Compare multiple reasoning chains (DspyagentMultiChainAgent)
- dspy.Retrieve: Information retrieval from memory (DspyagentRetriever)
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Callable

import dspy
from loguru import logger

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


# ---------------------------------------------------------------------------
# Retriever — dspy.Retrieve for memory-backed retrieval
# ---------------------------------------------------------------------------

class DspyagentRetriever(dspy.Retrieve):
    """Memory-backed retriever for dspyagent using dspy.Retrieve.

    Retrieves relevant context from MEMORY.md and HISTORY.md files,
    acting as the knowledge store for the agent's long-term memory.
    """

    def __init__(self, workspace: Path, k: int = 5):
        super().__init__(k=k)
        self.workspace = workspace
        self.memory_file = workspace / "memory" / "MEMORY.md"
        self.history_file = workspace / "memory" / "HISTORY.md"

    def forward(self, query: str, k: int | None = None, **kwargs) -> list[str]:
        """Retrieve relevant memory passages for the given query."""
        k = k or self.k
        passages = []

        # Load long-term memory
        if self.memory_file.exists():
            memory_content = self.memory_file.read_text(encoding="utf-8")
            if memory_content.strip():
                # Split memory into sections by markdown headers
                sections = self._split_by_headers(memory_content)
                passages.extend(sections)

        # Load history entries
        if self.history_file.exists():
            history_content = self.history_file.read_text(encoding="utf-8")
            if history_content.strip():
                # Split history into individual entries
                entries = self._split_history_entries(history_content)
                passages.extend(entries)

        # Score and rank passages by query relevance (simple keyword matching)
        scored = self._score_passages(query, passages)
        top_k = sorted(scored, key=lambda x: x[1], reverse=True)[:k]
        return [passage for passage, _score in top_k]

    @staticmethod
    def _split_by_headers(content: str) -> list[str]:
        """Split markdown content by headers into sections."""
        sections = []
        current_section = []
        for line in content.split("\n"):
            if line.startswith("#") and current_section:
                sections.append("\n".join(current_section))
                current_section = [line]
            else:
                current_section.append(line)
        if current_section:
            sections.append("\n".join(current_section))
        return [s for s in sections if s.strip()]

    @staticmethod
    def _split_history_entries(content: str) -> list[str]:
        """Split history content into individual timestamped entries."""
        entries = []
        current_entry: list[str] = []
        for line in content.split("\n"):
            if line.startswith("[") and "]" in line and current_entry:
                entries.append("\n".join(current_entry))
                current_entry = [line]
            else:
                current_entry.append(line)
        if current_entry:
            entries.append("\n".join(current_entry))
        return [e for e in entries if e.strip()]

    @staticmethod
    def _score_passages(query: str, passages: list[str]) -> list[tuple[str, float]]:
        """Score passages by keyword overlap with query."""
        query_words = set(query.lower().split())
        scored = []
        for passage in passages:
            passage_words = set(passage.lower().split())
            overlap = len(query_words & passage_words)
            score = overlap / max(len(query_words), 1)
            scored.append((passage, score))
        return scored


# ---------------------------------------------------------------------------
# Core Agent Module — dspy.Module with dspy.Predict
# ---------------------------------------------------------------------------

class DspyagentAgentModule(dspy.Module):
    """Core agent module using dspy.Predict for basic response generation.

    This is the simplest module — it takes user input and generates a response
    using the AgentResponse signature. Used for straightforward queries that
    don't require tool usage or complex reasoning.
    """

    def __init__(self):
        super().__init__()
        self.respond = dspy.Predict(AgentResponse)

    def forward(
        self,
        user_message: str,
        conversation_history: str = "",
        system_context: str = "",
        tool_results: str = "",
    ) -> dspy.Prediction:
        """Generate a response using basic prediction."""
        return self.respond(
            user_message=user_message,
            conversation_history=conversation_history,
            system_context=system_context,
            tool_results=tool_results,
        )


# ---------------------------------------------------------------------------
# Context Module — dspy.Module with dspy.ChainOfThought
# ---------------------------------------------------------------------------

class DspyagentContextModule(dspy.Module):
    """Context-aware module using dspy.ChainOfThought for reasoning.

    Uses chain-of-thought reasoning to:
    1. Analyze the user's query intent and complexity
    2. Consider memory, skills, and runtime context
    3. Generate a thoughtful, contextual response

    This module is used for queries that benefit from step-by-step reasoning.
    """

    def __init__(self, workspace: Path | None = None):
        super().__init__()
        self.analyze_query = dspy.ChainOfThought(QueryAnalysis)
        self.generate_response = dspy.ChainOfThought(ContextualResponse)
        self.select_skills = dspy.Predict(SkillSelection)
        self.retriever = DspyagentRetriever(workspace) if workspace else None

    def forward(
        self,
        user_message: str,
        conversation_history: str = "",
        system_context: str = "",
        long_term_memory: str = "",
        active_skills: str = "",
        runtime_context: str = "",
        available_skills: str = "",
    ) -> dspy.Prediction:
        """Generate a context-aware response with chain-of-thought reasoning."""
        # Step 1: Analyze the query
        analysis = self.analyze_query(
            user_message=user_message,
            conversation_history=conversation_history,
            system_context=system_context,
        )

        # Step 2: Retrieve relevant memory if retriever is available
        retrieved_memory = long_term_memory
        if self.retriever and user_message:
            retrieved_passages = self.retriever(query=user_message, k=3)
            if retrieved_passages:
                retrieved_memory = (
                    long_term_memory + "\n\n## Retrieved Context\n"
                    + "\n---\n".join(retrieved_passages)
                )

        # Step 3: Select relevant skills if available
        skills_context = active_skills
        if available_skills:
            skill_selection = self.select_skills(
                user_request=user_message,
                available_skills=available_skills,
                active_skills=active_skills.split(", ") if active_skills else [],
            )
            if hasattr(skill_selection, "skills_to_load"):
                skills_context = f"{active_skills}\nSelected: {skill_selection.skills_to_load}"

        # Step 4: Generate contextual response
        response = self.generate_response(
            user_message=user_message,
            conversation_history=conversation_history,
            long_term_memory=retrieved_memory,
            active_skills=skills_context,
            runtime_context=runtime_context,
        )

        return dspy.Prediction(
            response=response.response,
            analysis=analysis,
            should_update_memory=getattr(response, "should_update_memory", False),
            memory_facts=getattr(response, "memory_facts", ""),
        )


# ---------------------------------------------------------------------------
# Memory Module — dspy.Module with ChainOfThought + Retrieve
# ---------------------------------------------------------------------------

class DspyagentMemoryModule(dspy.Module):
    """Memory module combining dspy.Retrieve and dspy.ChainOfThought.

    Handles:
    1. Memory retrieval (finding relevant past context)
    2. Memory consolidation (summarizing conversations into persistent memory)
    3. Memory update decisions (determining when to update long-term memory)
    """

    def __init__(self, workspace: Path):
        super().__init__()
        self.workspace = workspace
        self.retriever = DspyagentRetriever(workspace, k=5)
        self.consolidate = dspy.ChainOfThought(MemoryConsolidation)
        self.retrieve_memory = dspy.Predict(MemoryRetrieval)
        self.memory_file = workspace / "memory" / "MEMORY.md"
        self.history_file = workspace / "memory" / "HISTORY.md"

    def forward(
        self,
        action: str = "retrieve",
        query: str = "",
        conversation_chunk: str = "",
    ) -> dspy.Prediction:
        """Execute memory operations.

        Args:
            action: "retrieve" to find relevant memory, "consolidate" to save memory
            query: Query for retrieval
            conversation_chunk: Conversation to consolidate
        """
        if action == "retrieve":
            return self._retrieve(query)
        elif action == "consolidate":
            return self._consolidate(conversation_chunk)
        else:
            return dspy.Prediction(error=f"Unknown memory action: {action}")

    def _retrieve(self, query: str) -> dspy.Prediction:
        """Retrieve relevant memory for a query."""
        # Use dspy.Retrieve for initial passage retrieval
        passages = self.retriever(query=query, k=5)

        # Use Predict to analyze relevance
        long_term = ""
        if self.memory_file.exists():
            long_term = self.memory_file.read_text(encoding="utf-8")

        recent_history = ""
        if self.history_file.exists():
            content = self.history_file.read_text(encoding="utf-8")
            # Take last 2000 chars of history
            recent_history = content[-2000:] if len(content) > 2000 else content

        result = self.retrieve_memory(
            query=query,
            long_term_memory=long_term,
            recent_history=recent_history,
        )

        return dspy.Prediction(
            relevant_facts=result.relevant_facts,
            relevance_score=result.relevance_score,
            retrieved_passages=passages,
        )

    def _consolidate(self, conversation_chunk: str) -> dspy.Prediction:
        """Consolidate conversation into persistent memory."""
        current_memory = ""
        if self.memory_file.exists():
            current_memory = self.memory_file.read_text(encoding="utf-8")

        result = self.consolidate(
            current_memory=current_memory or "(empty)",
            conversation_chunk=conversation_chunk,
        )

        # Write results to files
        history_entry = result.history_entry
        memory_update = result.memory_update

        if history_entry:
            self.history_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.history_file, "a", encoding="utf-8") as f:
                f.write(history_entry.rstrip() + "\n\n")

        if memory_update and memory_update != current_memory:
            self.memory_file.write_text(memory_update, encoding="utf-8")

        return dspy.Prediction(
            history_entry=history_entry,
            memory_update=memory_update,
            consolidated=True,
        )


# ---------------------------------------------------------------------------
# ReAct Agent — dspy.ReAct with dspyagent tools
# ---------------------------------------------------------------------------

def _make_tool_functions(tool_registry) -> list[Callable]:
    """Convert dspyagent ToolRegistry tools into DSPy-compatible tool functions."""
    from dspyagent.agent.tools.base import Tool as DspyagentTool

    functions = []

    for tool_name in tool_registry.tool_names:
        tool: DspyagentTool = tool_registry.get(tool_name)
        if tool is None:
            continue

        # Create a synchronous wrapper that can be used by DSPy's ReAct
        def make_sync_tool(t: DspyagentTool):
            def tool_func(**kwargs) -> str:
                """Execute the tool synchronously."""
                try:
                    loop = asyncio.get_event_loop()
                    if loop.is_running():
                        import concurrent.futures
                        with concurrent.futures.ThreadPoolExecutor() as executor:
                            future = executor.submit(
                                asyncio.run, t.execute(**kwargs)
                            )
                            return str(future.result(timeout=120))
                    else:
                        return str(asyncio.run(t.execute(**kwargs)))
                except Exception as e:
                    return f"Error executing {t.name}: {e}"

            # Set function metadata for DSPy Tool inference
            tool_func.__name__ = t.name
            tool_func.__doc__ = t.description

            # Build type annotations from JSON schema
            params = t.parameters or {}
            props = params.get("properties", {})
            annotations = {}
            for param_name, param_spec in props.items():
                param_type = param_spec.get("type", "string")
                type_map = {
                    "string": str,
                    "integer": int,
                    "number": float,
                    "boolean": bool,
                    "array": list,
                    "object": dict,
                }
                annotations[param_name] = type_map.get(param_type, str)
            annotations["return"] = str
            tool_func.__annotations__ = annotations

            return tool_func

        functions.append(make_sync_tool(tool))

    return functions


class DspyagentReActAgent(dspy.Module):
    """ReAct agent using dspy.ReAct for tool-augmented reasoning.

    Implements the Reason-Act-Observe loop:
    1. Reason about the current state and what to do next
    2. Act by selecting and executing a tool
    3. Observe the tool's output
    4. Repeat until the task is complete

    This is the primary module for handling user requests that require
    tool usage (file operations, web search, shell commands, etc.).
    """

    def __init__(self, tool_registry=None, max_iters: int = 20):
        super().__init__()
        self.tool_registry = tool_registry
        self.max_iters = max_iters

        # Build tool functions from registry
        if tool_registry:
            tool_functions = _make_tool_functions(tool_registry)
            self.react = dspy.ReAct(
                AgentResponse,
                tools=tool_functions,
                max_iters=max_iters,
            )
        else:
            # Fallback to basic prediction if no tools
            self.react = dspy.Predict(AgentResponse)

    def forward(
        self,
        user_message: str,
        conversation_history: str = "",
        system_context: str = "",
        tool_results: str = "",
    ) -> dspy.Prediction:
        """Execute the ReAct loop to handle a user request."""
        return self.react(
            user_message=user_message,
            conversation_history=conversation_history,
            system_context=system_context,
            tool_results=tool_results,
        )


# ---------------------------------------------------------------------------
# Multi-Chain Agent — dspy.MultiChainComparison
# ---------------------------------------------------------------------------

class DspyagentMultiChainAgent(dspy.Module):
    """Multi-chain comparison agent using dspy.MultiChainComparison.

    Generates multiple reasoning chains for a query and selects the best one.
    Used for complex or ambiguous queries where multiple approaches are viable.
    This helps improve response quality by considering different angles.
    """

    def __init__(self, num_chains: int = 3):
        super().__init__()
        self.num_chains = num_chains
        # Generate multiple chain-of-thought responses
        self.chains = [
            dspy.ChainOfThought(AgentResponse)
            for _ in range(num_chains)
        ]
        # Compare and select the best
        self.compare = dspy.MultiChainComparison(AgentResponse, M=num_chains)

    def forward(
        self,
        user_message: str,
        conversation_history: str = "",
        system_context: str = "",
        tool_results: str = "",
    ) -> dspy.Prediction:
        """Generate multiple response chains and select the best one."""
        # Generate multiple completions
        completions = []
        for chain in self.chains:
            try:
                result = chain(
                    user_message=user_message,
                    conversation_history=conversation_history,
                    system_context=system_context,
                    tool_results=tool_results,
                )
                completions.append(result)
            except Exception as e:
                logger.warning("Chain failed: {}", e)
                continue

        if not completions:
            # Fallback to single prediction
            return dspy.ChainOfThought(AgentResponse)(
                user_message=user_message,
                conversation_history=conversation_history,
                system_context=system_context,
                tool_results=tool_results,
            )

        # Use MultiChainComparison to select the best
        return self.compare(
            completions=completions,
            user_message=user_message,
            conversation_history=conversation_history,
            system_context=system_context,
            tool_results=tool_results,
        )


# ---------------------------------------------------------------------------
# Code Agent — dspy.ProgramOfThought
# ---------------------------------------------------------------------------

class DspyagentCodeAgent(dspy.Module):
    """Code generation agent using dspy.ProgramOfThought.

    Generates Python code to solve tasks, executes it, and returns results.
    Used for computational tasks, data processing, and code generation requests.
    """

    def __init__(self):
        super().__init__()
        self.program = dspy.ProgramOfThought(AgentResponse)

    def forward(
        self,
        user_message: str,
        conversation_history: str = "",
        system_context: str = "",
        tool_results: str = "",
    ) -> dspy.Prediction:
        """Generate and execute code to solve the user's request."""
        return self.program(
            user_message=user_message,
            conversation_history=conversation_history,
            system_context=system_context,
            tool_results=tool_results,
        )


# ---------------------------------------------------------------------------
# Subagent Module — dspy.Module with ChainOfThought + ProgramOfThought
# ---------------------------------------------------------------------------

class DspyagentSubagentModule(dspy.Module):
    """Subagent module for background task execution.

    Combines dspy.ChainOfThought for task planning with tool execution
    for completing background tasks. Uses TaskDecomposition to break
    complex tasks into steps and SubagentTaskPlanning for execution strategy.
    """

    def __init__(self, workspace: Path | None = None, tool_registry=None):
        super().__init__()
        self.workspace = workspace
        self.plan_task = dspy.ChainOfThought(SubagentTaskPlanning)
        self.decompose = dspy.ChainOfThought(TaskDecomposition)
        self.execute_step = dspy.Predict(AgentResponse)
        self.tool_registry = tool_registry

    def forward(
        self,
        task: str,
        workspace_path: str = "",
        available_tools: str = "",
    ) -> dspy.Prediction:
        """Plan and describe execution for a subagent task."""
        workspace_path = workspace_path or str(self.workspace or "")

        # Step 1: Decompose the task
        decomposition = self.decompose(
            task=task,
            available_tools=available_tools,
            workspace_context=f"Workspace: {workspace_path}",
        )

        # Step 2: Create execution plan
        plan = self.plan_task(
            task=task,
            workspace_path=workspace_path,
            available_tools=available_tools,
        )

        return dspy.Prediction(
            execution_plan=plan.execution_plan,
            expected_output=plan.expected_output,
            subtasks=decomposition.subtasks,
            estimated_tool_calls=decomposition.estimated_tool_calls,
            can_parallelize=decomposition.can_parallelize,
        )


# ---------------------------------------------------------------------------
# Skill Router Module — dspy.Module with Predict
# ---------------------------------------------------------------------------

class DspyagentSkillRouter(dspy.Module):
    """Skill routing module using dspy.Predict.

    Routes user requests to the most appropriate skill based on the
    request content and available skills. This implements the progressive
    skill loading pattern where only summaries are in the system prompt.
    """

    def __init__(self):
        super().__init__()
        self.select = dspy.Predict(SkillSelection)
        self.route = dspy.Predict(MessageRouting)

    def forward(
        self,
        user_request: str,
        available_skills: str = "",
        active_skills: str = "",
        channel: str = "cli",
        chat_id: str = "direct",
    ) -> dspy.Prediction:
        """Route a request to appropriate skills and determine delivery method."""
        # Select skills
        skill_result = self.select(
            user_request=user_request,
            available_skills=available_skills,
            active_skills=active_skills.split(", ") if active_skills else [],
        )

        # Determine routing
        route_result = self.route(
            response_content=user_request,
            channel=channel,
            chat_id=chat_id,
            has_media=False,
        )

        return dspy.Prediction(
            skills_to_load=skill_result.skills_to_load,
            skill_reasoning=skill_result.reasoning,
            delivery_method=route_result.delivery_method,
            should_split=route_result.should_split,
        )
