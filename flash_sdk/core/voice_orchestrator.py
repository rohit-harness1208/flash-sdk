"""Voice orchestrator for multi-tool coordination with zero-lag TTS."""

import asyncio
from typing import Dict, Any, AsyncGenerator

from .tool_registry import ToolRegistry
from .voice_pipeline import VoiceToolPipeline
from ..agents import QueryDecomposer, ContextGenerator


class VoiceOrchestrator:
    """
    Orchestrates multi-tool execution with zero-lag voice streaming.

    Features:
    - Parallel text generation and TTS streaming
    - Intelligent filler injection across tools
    - Seamless transitions between tool results
    - Position-aware buffer management
    """

    def __init__(
        self,
        tool_registry: ToolRegistry,
        openai_api_key: str,
        elevenlabs_api_key: str,
        global_config: Dict[str, Any],
        voice_id: str = "21m00Tcm4TlvDq8ikWAM"
    ):
        """
        Initialize voice orchestrator.

        Args:
            tool_registry: Registry of all available tools
            openai_api_key: OpenAI API key
            elevenlabs_api_key: ElevenLabs API key
            global_config: Global agent configuration
            voice_id: ElevenLabs voice ID
        """
        self.tool_registry = tool_registry
        self.openai_api_key = openai_api_key
        self.elevenlabs_api_key = elevenlabs_api_key
        self.global_config = global_config
        self.voice_id = voice_id

        # Initialize decomposer
        self.decomposer = QueryDecomposer(openai_api_key, global_config)

        # Initialize global context generator
        self.global_context_gen = ContextGenerator(openai_api_key, global_config)

    async def process_voice(self, user_query: str) -> AsyncGenerator[bytes, None]:
        """
        Process query with voice-only output.

        Args:
            user_query: User's natural language query

        Yields:
            Audio bytes from TTS
        """
        # Get tool summaries
        tool_summaries = self.tool_registry.get_all_summaries()

        if not tool_summaries:
            # No tools registered - return error audio
            yield b""  # Would generate error TTS here
            return

        # Fire decomposer in background
        decomposer_task = asyncio.create_task(
            self.decomposer.decompose(user_query, tool_summaries)
        )

        # Wait for decomposition
        decomposition = await decomposer_task

        # Get tools to execute
        tools_needed = decomposition.get("tools_needed", [])

        if not tools_needed:
            yield b""  # No tools needed
            return

        # Execute tools sequentially with voice
        conversation_history = []
        accumulated_context = ""
        total_tools = len(tools_needed)

        for idx, tool_name in enumerate(tools_needed):
            tool = self.tool_registry.get(tool_name)
            if not tool:
                continue

            is_last_tool = (idx == total_tools - 1)

            # Create voice pipeline
            pipeline = VoiceToolPipeline(
                tool=tool,
                user_query=user_query,
                openai_api_key=self.openai_api_key,
                elevenlabs_api_key=self.elevenlabs_api_key,
                global_config=self.global_config,
                previous_context=accumulated_context if idx > 0 else None,
                conversation_history=conversation_history.copy(),
                is_last_tool=is_last_tool,
                voice_id=self.voice_id
            )

            # Stream voice output
            async for audio_chunk in pipeline.run_with_voice():
                yield audio_chunk

            # Small pause between tools
            if idx < total_tools - 1:
                await asyncio.sleep(0.2)

    async def process_with_voice(
        self,
        user_query: str
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Process query yielding both text and voice.

        Args:
            user_query: User's natural language query

        Yields:
            Dict with 'text' and 'audio' keys
        """
        # Get tool summaries
        tool_summaries = self.tool_registry.get_all_summaries()

        if not tool_summaries:
            yield {'text': "No tools are registered.", 'audio': None}
            return

        # Fire decomposer
        decomposer_task = asyncio.create_task(
            self.decomposer.decompose(user_query, tool_summaries)
        )

        # Stream global context
        combined_summary = self._create_combined_summary(tool_summaries)
        global_context_generator = self.global_context_gen.generate(
            user_query=user_query,
            data_summary=combined_summary,
            tool_instructions=None
        )

        global_context = ""
        async for token in global_context_generator:
            global_context += token
            yield {'text': token, 'audio': None}

        # Wait for decomposition
        decomposition = await decomposer_task

        # Get tools
        tools_needed = decomposition.get("tools_needed", [])

        if not tools_needed:
            return

        # Execute tools
        conversation_history = [global_context]
        accumulated_context = global_context
        total_tools = len(tools_needed)

        for idx, tool_name in enumerate(tools_needed):
            tool = self.tool_registry.get(tool_name)
            if not tool:
                continue

            is_last_tool = (idx == total_tools - 1)

            # Create pipeline
            pipeline = VoiceToolPipeline(
                tool=tool,
                user_query=user_query,
                openai_api_key=self.openai_api_key,
                elevenlabs_api_key=self.elevenlabs_api_key,
                global_config=self.global_config,
                previous_context=accumulated_context if idx > 0 else None,
                conversation_history=conversation_history.copy(),
                is_last_tool=is_last_tool,
                voice_id=self.voice_id
            )

            # Stream both text and voice
            tool_output = ""
            async for chunk in pipeline.run_with_text_and_voice():
                if chunk['text']:
                    tool_output += chunk['text']

                yield chunk

            # Update history
            if tool_output and "unavailable" not in tool_output.lower():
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
