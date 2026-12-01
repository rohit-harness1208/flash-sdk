"""Voice pipeline for tool execution with zero-lag TTS streaming."""

import asyncio
from typing import Dict, Any, AsyncGenerator, Optional
from collections import deque

from .base_tool import BaseTool
from .tts_coordinator import TTSCoordinator, SmartTokenBuffer
from .predictive_filler import PredictiveFillerEngine, ZeroLagCoordinator
from ..agents import ContextGenerator, QueryParser, ResponseMerger


class VoiceToolPipeline:
    """
    Tool pipeline optimized for voice agents with zero-lag TTS.

    Features:
    - Parallel text generation and TTS streaming
    - Intelligent filler injection during tool execution
    - Position-aware interruption and seamless transitions
    - Real-time buffer management with discard mechanism
    """

    def __init__(
        self,
        tool: BaseTool,
        user_query: str,
        openai_api_key: str,
        elevenlabs_api_key: str,
        global_config: Dict[str, Any],
        previous_context: str = None,
        conversation_history: list = None,
        is_last_tool: bool = False,
        voice_id: str = "21m00Tcm4TlvDq8ikWAM"
    ):
        """
        Initialize voice tool pipeline.

        Args:
            tool: The tool to execute
            user_query: User's natural language query
            openai_api_key: OpenAI API key
            elevenlabs_api_key: ElevenLabs API key
            global_config: Global agent configuration
            previous_context: Previous tool's response
            conversation_history: Conversation history
            is_last_tool: Whether this is the final tool
            voice_id: ElevenLabs voice ID
        """
        self.tool = tool
        self.user_query = user_query
        self.global_config = global_config
        self.previous_context = previous_context
        self.is_last_tool = is_last_tool
        self.conversation_history = conversation_history[-2:] if conversation_history else []

        # Initialize agents
        self.context_gen = ContextGenerator(openai_api_key, global_config)
        self.parser = QueryParser(openai_api_key, global_config)
        self.merger = ResponseMerger(openai_api_key, global_config)

        # Initialize TTS coordinator
        self.tts_coordinator = TTSCoordinator(
            elevenlabs_api_key=elevenlabs_api_key,
            voice_id=voice_id,
            model_id="eleven_turbo_v2_5",
            optimize_streaming_latency=4  # Maximum latency optimization
        )

        # Initialize zero-lag coordinator
        self.zero_lag = ZeroLagCoordinator(openai_api_key, global_config)

        # Token buffer
        self.token_buffer = SmartTokenBuffer(self.tts_coordinator)

        # State
        self.interruption_point = None
        self.filler_active = False

    async def run_with_voice(self) -> AsyncGenerator[bytes, None]:
        """
        Run pipeline with voice output.

        Yields:
            Audio bytes from TTS
        """
        instructions = self.tool.get_instructions()
        tool_summary = self.tool.get_summary()

        # Fire query parser in background
        parser_task = asyncio.create_task(
            self.parser.parse(
                user_query=self.user_query,
                data_summary=tool_summary,
                tool_description=self._get_tool_description(),
                tool_instructions=instructions.get("parser")
            )
        )

        # Start context generation
        context_generator = self.context_gen.generate(
            user_query=self.user_query,
            data_summary=tool_summary,
            tool_instructions=instructions.get("context")
        )

        # Collect context text while streaming to TTS
        context_text = ""
        context_tokens = []

        async for token in context_generator:
            context_text += token
            context_tokens.append(token)

        # Add context to buffer
        await self.token_buffer.add_context_segment(context_tokens)

        # Wait for parser
        params = await parser_task

        # Fire tool execution in background
        tool_task = asyncio.create_task(
            self._execute_tool_with_retry(params)
        )

        # Create coordinated streaming
        text_stream = self._create_coordinated_text_stream(
            context_text=context_text,
            tool_task=tool_task,
            instructions=instructions
        )

        # Stream TTS with coordination
        async for audio_chunk in self.tts_coordinator.stream_with_coordination(
            text_generator=text_stream,
            enable_filler=True
        ):
            yield audio_chunk

    async def run_with_text_and_voice(self) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Run pipeline yielding both text and voice.

        Yields:
            Dict with 'text' and 'audio' keys
        """
        instructions = self.tool.get_instructions()
        tool_summary = self.tool.get_summary()

        # Setup similar to run_with_voice but yield both
        parser_task = asyncio.create_task(
            self.parser.parse(
                user_query=self.user_query,
                data_summary=tool_summary,
                tool_description=self._get_tool_description(),
                tool_instructions=instructions.get("parser")
            )
        )

        # Generate context
        context_generator = self.context_gen.generate(
            user_query=self.user_query,
            data_summary=tool_summary,
            tool_instructions=instructions.get("context")
        )

        context_text = ""
        async for token in context_generator:
            context_text += token
            # Yield text immediately
            yield {'text': token, 'audio': None}

        # Wait for parser and execute tool
        params = await parser_task
        tool_task = asyncio.create_task(
            self._execute_tool_with_retry(params)
        )

        # Start zero-lag coordination
        coordinated_stream = await self.zero_lag.coordinate_streaming(
            text_generator=self._create_merger_stream(context_text, tool_task, instructions),
            tool_execution_task=tool_task,
            initial_context=context_text,
            data_summary=tool_summary
        )

        # Stream both text and audio
        accumulated_text = context_text
        async for token in coordinated_stream:
            accumulated_text += token
            yield {'text': token, 'audio': None}

            # Generate TTS for accumulated text in chunks
            if len(accumulated_text) > 50 and ' ' in accumulated_text:
                async for audio_chunk in self.tts_coordinator._generate_tts(accumulated_text):
                    yield {'text': None, 'audio': audio_chunk}
                accumulated_text = ""

    async def _create_coordinated_text_stream(
        self,
        context_text: str,
        tool_task: asyncio.Task,
        instructions: Dict[str, str]
    ) -> AsyncGenerator[str, None]:
        """
        Create coordinated text stream with filler injection.

        Args:
            context_text: Initial context
            tool_task: Tool execution task
            instructions: Tool instructions

        Yields:
            Text tokens
        """
        # First yield context
        for char in context_text:
            yield char

        # Start filler engine
        await self.zero_lag.filler_engine.start_background_generation(
            initial_context=context_text,
            data_summary=self.tool.get_summary(),
            tool_instructions=instructions.get("context")
        )

        # Monitor tool execution and inject filler as needed
        filler_count = 0
        max_fillers = 3

        while not tool_task.done():
            # Check if we should inject filler
            await asyncio.sleep(0.5)

            if filler_count < max_fillers:
                filler = await self.zero_lag.filler_engine.get_ready_filler()
                if filler:
                    # Mark interruption point
                    self.interruption_point = len(context_text)

                    # Yield filler with space
                    yield " "
                    for char in filler:
                        yield char

                    filler_count += 1
                    context_text += " " + filler

        # Tool completed - get result
        result = await tool_task

        # Stop filler generation
        await self.zero_lag.filler_engine.stop_background_generation()

        if result["success"]:
            # Generate merger continuation
            merger_stream = self.merger.merge(
                incomplete_text=context_text,
                tool_result=result,
                tool_instructions=instructions.get("merger"),
                conversation_history=self.conversation_history,
                is_last_tool=self.is_last_tool
            )

            # Yield merger tokens
            async for token in merger_stream:
                yield token
        else:
            # Error handling
            error_msg = f" Unable to retrieve data: {result.get('error', 'Unknown error')}"
            for char in error_msg:
                yield char

    async def _create_merger_stream(
        self,
        context_text: str,
        tool_task: asyncio.Task,
        instructions: Dict[str, str]
    ) -> AsyncGenerator[str, None]:
        """
        Create merger stream after tool completion.

        Args:
            context_text: Context text
            tool_task: Tool execution task
            instructions: Tool instructions

        Yields:
            Merger tokens
        """
        # Wait for tool
        result = await tool_task

        if result["success"]:
            merger_stream = self.merger.merge(
                incomplete_text=context_text,
                tool_result=result,
                tool_instructions=instructions.get("merger"),
                conversation_history=self.conversation_history,
                is_last_tool=self.is_last_tool
            )

            async for token in merger_stream:
                yield token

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
        Execute tool with retry logic.

        Args:
            params: Tool parameters
            max_retries: Maximum retries

        Returns:
            Tool execution result
        """
        for attempt in range(max_retries + 1):
            result = await self._execute_tool_async(params)

            if result["success"]:
                return result

            error = result.get("error", "")
            if attempt < max_retries and ("SyntaxError" in error or "invalid syntax" in error):
                params = await self.parser.parse_with_retry(
                    user_query=self.user_query,
                    data_summary=self.tool.get_summary(),
                    tool_description=self._get_tool_description(),
                    tool_instructions=self.tool.get_instructions().get("parser"),
                    previous_error=error
                )
            else:
                return result

        return result

    def _get_tool_description(self) -> str:
        """Get tool description."""
        if hasattr(self.tool, "get_description"):
            return self.tool.get_description()
        return f"Tool: {self.tool.name}. Execute queries and return results."


class VoiceStreamMerger:
    """
    Merges multiple voice streams with intelligent buffering.

    Handles:
    - Sequential tool execution with voice
    - Seamless transitions between tools
    - Buffer management across tool boundaries
    """

    def __init__(
        self,
        tts_coordinator: TTSCoordinator,
        zero_lag: ZeroLagCoordinator
    ):
        """
        Initialize voice stream merger.

        Args:
            tts_coordinator: TTS coordinator
            zero_lag: Zero-lag coordinator
        """
        self.tts = tts_coordinator
        self.zero_lag = zero_lag

        # Stream state
        self.active_streams = []
        self.accumulated_context = ""

    async def merge_sequential_streams(
        self,
        voice_pipelines: list
    ) -> AsyncGenerator[bytes, None]:
        """
        Merge sequential voice pipelines.

        Args:
            voice_pipelines: List of VoiceToolPipeline instances

        Yields:
            Audio bytes
        """
        for pipeline in voice_pipelines:
            async for audio_chunk in pipeline.run_with_voice():
                yield audio_chunk

            # Update accumulated context
            # This would be tracked from the pipeline
            await asyncio.sleep(0.1)  # Small gap between tools
