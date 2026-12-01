"""Tool pipeline for orchestrating per-tool agent execution with interrupt-driven streaming."""

import asyncio
from typing import Dict, Any, AsyncGenerator

from .base_tool import BaseTool
from .stream_coordinator import StreamCoordinator
from ..agents import ContextGenerator, QueryParser, ResponseMerger, FillerGenerator


class ToolPipeline:
    """
    Orchestrates execution of all agents for a single tool with interrupt-driven streaming.

    Features:
    - Context streams word-by-word until tool completes
    - Tool execution runs in parallel with context streaming
    - When tool completes, context stream is interrupted mid-word
    - Merger stream takes over seamlessly from interruption point
    - Filler streams pre-generated in background for retry scenarios
    """

    def __init__(
        self,
        tool: BaseTool,
        user_query: str,
        openai_api_key: str,
        global_config: Dict[str, Any],
        previous_context: str = None,
        conversation_history: list = None,
        is_last_tool: bool = False
    ):
        """
        Initialize tool pipeline.

        Args:
            tool: The tool to execute
            user_query: User's natural language query
            openai_api_key: OpenAI API key
            global_config: Global agent configuration
            previous_context: Previous tool's response to build on
        """
        self.tool = tool
        self.user_query = user_query
        self.global_config = global_config
        self.previous_context = previous_context
        self.is_last_tool = is_last_tool
        # Only keep last 2 responses to avoid overwhelming the merger
        self.conversation_history = conversation_history[-2:] if conversation_history else []

        # Initialize agents for this tool
        self.context_gen = ContextGenerator(openai_api_key, global_config)
        self.parser = QueryParser(openai_api_key, global_config)
        self.merger = ResponseMerger(openai_api_key, global_config)
        self.filler_gen = FillerGenerator(openai_api_key, global_config)
        self.stream_coordinator = StreamCoordinator()

    async def run(self) -> AsyncGenerator[str, None]:
        """
        Run the complete tool pipeline with interrupt-driven streaming.

        Yields:
            String tokens as they're generated
        """
        instructions = self.tool.get_instructions()
        tool_summary = self.tool.get_summary()

        # Use previous context or generate new
        if self.previous_context:
            context_text = self.previous_context

            # Execute tool directly
            params = await self.parser.parse(
                user_query=self.user_query,
                data_summary=tool_summary,
                tool_description=self._get_tool_description(),
                tool_instructions=instructions.get("parser")
            )

            async for token in self._execute_with_streaming(params, context_text, instructions):
                yield token

        else:
            # Fire parser
            parser_task = asyncio.create_task(
                self.parser.parse(
                    user_query=self.user_query,
                    data_summary=tool_summary,
                    tool_description=self._get_tool_description(),
                    tool_instructions=instructions.get("parser")
                )
            )

            # Wait for parser
            params = await parser_task

            # Fire tool execution in background
            tool_execution_task = asyncio.create_task(
                self._execute_tool_with_retry(params, max_retries=2)
            )

            # Fire filler pre-generation in background
            filler_task = asyncio.create_task(
                self._collect_stream(
                    self.filler_gen.generate(
                        previous_text="",
                        data_summary=tool_summary,
                        tool_instructions=instructions.get("context")
                    )
                )
            )

            # Start streaming context
            context_generator = self.context_gen.generate(
                user_query=self.user_query,
                data_summary=tool_summary,
                tool_instructions=instructions.get("context")
            )

            context_text = ""

            # INTERRUPT-DRIVEN: Stream context until tool completes
            async for token in context_generator:
                context_text += token

                # Check if tool completed
                if tool_execution_task.done():
                    # INTERRUPT context stream
                    break

                yield token

            # Tool completed - get result
            result = await tool_execution_task

            # Handle result
            if result["success"]:
                # Cancel filler (not needed)
                if not filler_task.done():
                    filler_task.cancel()

                # Stream merger continuation
                merger_generator = self.merger.merge(
                    incomplete_text=context_text,
                    tool_result=result,
                    tool_instructions=instructions.get("merger"),
                    conversation_history=self.conversation_history,
                    is_last_tool=self.is_last_tool
                )

                async for token in merger_generator:
                    yield token

            else:
                # Tool failed - use filler if syntax error
                error = result.get("error", "")

                if "SyntaxError" in error or "invalid syntax" in error:
                    # Stream pre-generated filler
                    filler_content = await filler_task

                    for char in filler_content:
                        yield char

                    # Try retry (simplified - one retry only)
                    retry_params = await self.parser.parse_with_retry(
                        user_query=self.user_query,
                        data_summary=tool_summary,
                        tool_description=self._get_tool_description(),
                        tool_instructions=instructions.get("parser"),
                        previous_error=error
                    )

                    retry_result = await self._execute_tool_async(retry_params)

                    if retry_result["success"]:
                        # Stream retry result
                        merger_generator = self.merger.merge(
                            incomplete_text=f"{context_text} {filler_content}",
                            tool_result=retry_result,
                            tool_instructions=instructions.get("merger"),
                            conversation_history=self.conversation_history,
                            is_last_tool=self.is_last_tool
                        )

                        async for token in merger_generator:
                            yield token
                    else:
                        # Final failure
                        yield f" Unable to retrieve data: {retry_result.get('error', 'Unknown error')}"
                else:
                    # Non-syntax error
                    yield f" Unable to retrieve data: {error}"

    async def _execute_tool_async(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Execute tool asynchronously."""
        return await asyncio.get_event_loop().run_in_executor(
            None,
            self.tool.execute,
            params
        )

    async def _execute_tool_with_retry(
        self,
        params: Dict[str, Any],
        max_retries: int = 2
    ) -> Dict[str, Any]:
        """
        Execute tool with automatic retry on validation failures.

        Args:
            params: Tool parameters
            max_retries: Maximum retry attempts

        Returns:
            Tool execution result
        """
        for attempt in range(max_retries + 1):
            result = await self._execute_tool_async(params)

            if result["success"]:
                return result

            # Check if we should retry
            error = result.get("error", "")
            if attempt < max_retries and ("SyntaxError" in error or "invalid syntax" in error):
                # Retry with error feedback
                params = await self.parser.parse_with_retry(
                    user_query=self.user_query,
                    data_summary=self.tool.get_summary(),
                    tool_description=self._get_tool_description(),
                    tool_instructions=self.tool.get_instructions().get("parser"),
                    previous_error=error
                )
            else:
                # Final attempt or non-retryable error
                return result

        return result

    async def _collect_stream(self, stream_generator: AsyncGenerator[str, None]) -> str:
        """
        Collect all tokens from a stream into a single string.

        Args:
            stream_generator: Async generator yielding tokens

        Returns:
            Complete collected text
        """
        collected = ""
        async for token in stream_generator:
            collected += token
        return collected

    async def _execute_with_streaming(
        self,
        params: Dict[str, Any],
        context_text: str,
        instructions: Dict[str, str]
    ) -> AsyncGenerator[str, None]:
        """
        Execute tool and stream results.

        Args:
            params: Tool parameters
            context_text: Context to build on
            instructions: Tool instructions

        Yields:
            String tokens
        """
        result = await self._execute_tool_with_retry(params)

        if result["success"]:
            merger_generator = self.merger.merge(
                incomplete_text=context_text,
                tool_result=result,
                tool_instructions=instructions.get("merger"),
                conversation_history=self.conversation_history,
                is_last_tool=self.is_last_tool
            )

            async for token in merger_generator:
                yield token
        else:
            yield f" Unable to retrieve data: {result.get('error', 'Unknown error')}"

    def _get_tool_description(self) -> str:
        """
        Get tool description.

        Returns:
            Tool description string or default
        """
        if hasattr(self.tool, "get_description"):
            return self.tool.get_description()
        else:
            return f"Tool: {self.tool.name}. Execute queries and return results."
