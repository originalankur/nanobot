"""
DSPy Signatures for dspyagent.

Signatures define the input/output specification for each module.
They replace hand-crafted prompts with structured, optimizable declarations.
"""

import dspy


# ---------------------------------------------------------------------------
# Core Agent Signatures
# ---------------------------------------------------------------------------

class QueryAnalysis(dspy.Signature):
    """Analyze a user query to determine intent, required tools, and response strategy.

    Given the user's message and conversation context, classify the query type,
    identify what tools might be needed, and determine the best response approach.
    """

    user_message: str = dspy.InputField(desc="The user's current message")
    conversation_history: str = dspy.InputField(
        desc="Recent conversation history for context"
    )
    system_context: str = dspy.InputField(
        desc="System prompt with agent identity, workspace info, and guidelines"
    )

    intent: str = dspy.OutputField(
        desc="The classified intent: 'question', 'task', 'command', 'conversation', or 'multi_step'"
    )
    requires_tools: bool = dspy.OutputField(
        desc="Whether tools are needed to fulfill this request"
    )
    tool_hints: list[str] = dspy.OutputField(
        desc="Suggested tools that may be useful, e.g. ['read_file', 'exec', 'web_search']"
    )
    complexity: str = dspy.OutputField(
        desc="Estimated complexity: 'simple', 'moderate', or 'complex'"
    )


class AgentResponse(dspy.Signature):
    """Generate a helpful response to the user's message.

    You are dspyagent, a helpful AI assistant. Given the user's message,
    conversation context, and any tool results, produce a clear and helpful response.
    Reply directly with text for conversations. Be concise and accurate.
    """

    user_message: str = dspy.InputField(desc="The user's current message")
    conversation_history: str = dspy.InputField(
        desc="Recent conversation history"
    )
    system_context: str = dspy.InputField(
        desc="System prompt with agent identity and workspace info"
    )
    tool_results: str = dspy.InputField(
        desc="Results from any tool calls executed, or empty if none"
    )

    response: str = dspy.OutputField(
        desc="The assistant's response to the user"
    )


class ContextualResponse(dspy.Signature):
    """Generate a context-aware response considering memory, skills, and runtime state.

    Incorporates long-term memory, active skills, and runtime context (time, channel)
    to produce the most relevant and personalized response.
    """

    user_message: str = dspy.InputField(desc="The user's current message")
    conversation_history: str = dspy.InputField(
        desc="Recent conversation history"
    )
    long_term_memory: str = dspy.InputField(
        desc="Long-term memory facts from MEMORY.md"
    )
    active_skills: str = dspy.InputField(
        desc="Currently active skill descriptions"
    )
    runtime_context: str = dspy.InputField(
        desc="Runtime metadata: current time, channel, chat_id"
    )

    response: str = dspy.OutputField(
        desc="The assistant's contextual response"
    )
    should_update_memory: bool = dspy.OutputField(
        desc="Whether new facts should be saved to long-term memory"
    )
    memory_facts: str = dspy.OutputField(
        desc="New facts to remember, if should_update_memory is True"
    )


# ---------------------------------------------------------------------------
# Tool Selection Signatures
# ---------------------------------------------------------------------------

class ToolSelection(dspy.Signature):
    """Select the most appropriate tool and arguments for the current task step.

    Given the task description and available tools, choose which tool to use
    and what arguments to pass. Consider the workspace context and previous results.
    """

    task_description: str = dspy.InputField(
        desc="What the agent is trying to accomplish in this step"
    )
    available_tools: str = dspy.InputField(
        desc="JSON list of available tools with their names, descriptions, and parameter schemas"
    )
    previous_results: str = dspy.InputField(
        desc="Results from previous tool calls in this chain"
    )
    workspace_path: str = dspy.InputField(
        desc="Current workspace directory path"
    )

    tool_name: str = dspy.OutputField(
        desc="Name of the tool to use (e.g. 'read_file', 'exec', 'web_search')"
    )
    tool_arguments: str = dspy.OutputField(
        desc="JSON object with the tool's arguments"
    )
    reasoning: str = dspy.OutputField(
        desc="Brief explanation of why this tool and these arguments were chosen"
    )


# ---------------------------------------------------------------------------
# Memory Signatures
# ---------------------------------------------------------------------------

class MemoryConsolidation(dspy.Signature):
    """Consolidate conversation messages into persistent memory.

    Process a chunk of conversation and extract important facts for long-term
    memory (MEMORY.md) and a searchable history entry (HISTORY.md).
    Preserve all existing memory facts and add new ones discovered in the conversation.
    """

    current_memory: str = dspy.InputField(
        desc="Current contents of MEMORY.md (long-term facts)"
    )
    conversation_chunk: str = dspy.InputField(
        desc="Conversation messages to consolidate, with timestamps and roles"
    )

    history_entry: str = dspy.OutputField(
        desc="A paragraph summarizing key events/decisions/topics. "
        "Start with [YYYY-MM-DD HH:MM]. Include detail useful for grep search."
    )
    memory_update: str = dspy.OutputField(
        desc="Full updated long-term memory as markdown. Include all existing "
        "facts plus new ones. Return unchanged if nothing new."
    )


class MemoryRetrieval(dspy.Signature):
    """Retrieve relevant memory context for a given query.

    Search through long-term memory and conversation history to find
    facts and context relevant to the current query.
    """

    query: str = dspy.InputField(desc="The query to find relevant memory for")
    long_term_memory: str = dspy.InputField(
        desc="Full contents of long-term memory (MEMORY.md)"
    )
    recent_history: str = dspy.InputField(
        desc="Recent conversation history entries"
    )

    relevant_facts: str = dspy.OutputField(
        desc="Facts from memory relevant to the query"
    )
    relevance_score: float = dspy.OutputField(
        desc="How relevant the retrieved facts are (0.0 to 1.0)"
    )


# ---------------------------------------------------------------------------
# Task Decomposition Signatures
# ---------------------------------------------------------------------------

class TaskDecomposition(dspy.Signature):
    """Decompose a complex user request into ordered sub-tasks.

    Break down a multi-step task into individual, actionable steps that
    the agent can execute sequentially. Consider tool dependencies and ordering.
    """

    task: str = dspy.InputField(desc="The complex task to decompose")
    available_tools: str = dspy.InputField(
        desc="List of available tool names and descriptions"
    )
    workspace_context: str = dspy.InputField(
        desc="Current workspace state and relevant file structure"
    )

    subtasks: list[str] = dspy.OutputField(
        desc="Ordered list of sub-tasks to complete the overall task"
    )
    estimated_tool_calls: int = dspy.OutputField(
        desc="Estimated number of tool calls needed"
    )
    can_parallelize: bool = dspy.OutputField(
        desc="Whether any sub-tasks can be executed in parallel"
    )


# ---------------------------------------------------------------------------
# Skill Selection Signatures
# ---------------------------------------------------------------------------

class SkillSelection(dspy.Signature):
    """Select relevant skills for the current task.

    Given the user's request and available skills, determine which skills
    should be loaded and activated to best handle the request.
    """

    user_request: str = dspy.InputField(desc="What the user is asking for")
    available_skills: str = dspy.InputField(
        desc="XML-formatted list of available skills with descriptions"
    )
    active_skills: list[str] = dspy.InputField(
        desc="Currently active skill names"
    )

    skills_to_load: list[str] = dspy.OutputField(
        desc="Skill names that should be loaded for this request"
    )
    reasoning: str = dspy.OutputField(
        desc="Why these skills were selected"
    )


# ---------------------------------------------------------------------------
# Subagent Signatures
# ---------------------------------------------------------------------------

class SubagentTaskPlanning(dspy.Signature):
    """Plan execution for a background subagent task.

    Given a task to be executed by a subagent, plan the execution strategy
    including which tools to use and in what order.
    """

    task: str = dspy.InputField(desc="The task assigned to the subagent")
    workspace_path: str = dspy.InputField(desc="Workspace directory path")
    available_tools: str = dspy.InputField(
        desc="Tools available to the subagent"
    )

    execution_plan: list[str] = dspy.OutputField(
        desc="Ordered steps to execute the task"
    )
    expected_output: str = dspy.OutputField(
        desc="Description of what the task should produce"
    )


# ---------------------------------------------------------------------------
# Message Routing Signatures
# ---------------------------------------------------------------------------

class MessageRouting(dspy.Signature):
    """Determine how to route an agent response to the appropriate channel.

    Given the response and channel context, decide the best way to deliver
    the message (direct reply, message tool, media attachments, etc.).
    """

    response_content: str = dspy.InputField(
        desc="The agent's response content"
    )
    channel: str = dspy.InputField(desc="Target channel (telegram, discord, etc.)")
    chat_id: str = dspy.InputField(desc="Target chat/user ID")
    has_media: bool = dspy.InputField(
        desc="Whether the response includes media attachments"
    )

    delivery_method: str = dspy.OutputField(
        desc="How to deliver: 'direct_reply', 'message_tool', or 'split_messages'"
    )
    should_split: bool = dspy.OutputField(
        desc="Whether the message should be split into chunks"
    )
    max_chunk_size: int = dspy.OutputField(
        desc="Maximum characters per message chunk for this channel"
    )
