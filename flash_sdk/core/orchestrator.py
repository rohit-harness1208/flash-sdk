"""Multi-tool orchestrator for cascading intelligent responses."""

import asyncio
from typing import Dict, Any, List, AsyncGenerator

from .tool_registry import ToolRegistry
from .tool_pipeline import ToolPipeline
from ..agents import QueryDecomposer, ContextGenerator


class MultiToolOrchestrator:
    """
    Orchestrates execution across multiple tools with cascading interrupt-driven streaming.

    Flow:
    1. Query decomposer determines which tools to use (runs in background)
    2. Global context starts streaming immediately
    3. Tools execute with interrupt-driven streaming
    4. Each tool builds on previous tool's output
    5. Conversation history prevents repetition
    """

    def __init__(
        self,
        tool_registry: ToolRegistry,
        openai_api_key: str,
        global_config: Dict[str, Any]
    ):
        """
        Initialize multi-tool orchestrator.

        Args:
            tool_registry: Registry of all available tools
            openai_api_key: OpenAI API key
            global_config: Global agent configuration
        """
        self.tool_registry = tool_registry
        self.openai_api_key = openai_api_key
        self.global_config = global_config

        # Initialize query decomposer
        self.decomposer = QueryDecomposer(openai_api_key, global_config)

        # Initialize global context generator
        self.global_context_gen = ContextGenerator(openai_api_key, global_config)

    async def process(self, user_query: str) -> AsyncGenerator[str, None]:
        """
        Process user query with cascading multi-tool response.

        Args:
            user_query: User's natural language query

        Yields:
            String tokens of the streaming response
        """
        # Get all tool summaries
        tool_summaries = self.tool_registry.get_all_summaries()

        if not tool_summaries:
            yield "No tools are registered. Please add tools before querying."
            return

        # Fire decomposer in background
        decomposer_task = asyncio.create_task(
            self.decomposer.decompose(user_query, tool_summaries)
        )

        # Stream global context while decomposer runs
        combined_summary = self._create_combined_summary(tool_summaries)
        global_context_generator = self.global_context_gen.generate(
            user_query=user_query,
            data_summary=combined_summary,
            tool_instructions=None
        )

        global_context = ""
        async for token in global_context_generator:
            global_context += token
            yield token

        # Wait for decomposition
        decomposition = await decomposer_task

        # Get tools to execute
        tools_needed = decomposition.get("tools_needed", [])

        if not tools_needed:
            # No tools needed
            return

        # Execute tools sequentially (cascading)
        conversation_history = [global_context]
        accumulated_context = global_context
        total_tools = len(tools_needed)

        for idx, tool_name in enumerate(tools_needed):
            tool = self.tool_registry.get(tool_name)
            if not tool:
                continue

            is_last_tool = (idx == total_tools - 1)

            # Create pipeline with accumulated context and history
            pipeline = ToolPipeline(
                tool=tool,
                user_query=user_query,
                openai_api_key=self.openai_api_key,
                global_config=self.global_config,
                previous_context=accumulated_context,
                conversation_history=conversation_history.copy(),
                is_last_tool=is_last_tool
            )

            # Stream this tool's output
            tool_output = ""
            first_token = True
            async for token in pipeline.run():
                # Add space before first token of non-first tools
                if first_token and idx > 0:
                    yield " "
                    tool_output += " "
                    first_token = False

                tool_output += token
                yield token
                first_token = False

            # Add to history only if it's not an error message
            if tool_output and "unavailable" not in tool_output.lower() and "unable to retrieve" not in tool_output.lower():
                conversation_history.append(tool_output)
                accumulated_context = f"{accumulated_context} {tool_output}"

    def _create_combined_summary(self, tool_summaries: Dict[str, str]) -> str:
        """
        Create combined summary from all tools.

        Args:
            tool_summaries: Dictionary of tool summaries

        Returns:
            Combined summary string
        """
        if not tool_summaries:
            return "No data sources available."

        summary_parts = [f"Available data sources ({len(tool_summaries)} tools):"]

        for tool_name, summary in tool_summaries.items():
            summary_parts.append(f"\n{tool_name}: {summary[:200]}...")

        return "\n".join(summary_parts)
