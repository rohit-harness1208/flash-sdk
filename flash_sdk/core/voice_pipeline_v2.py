"""Complete voice pipeline with true parallel coordination and zero-lag."""

import asyncio
from typing import Dict, Any, AsyncGenerator, Optional, List
from collections import deque

from .base_tool import BaseTool
from .tts_coordinator_v2 import (
    ElevenLabsWebSocketTTS,
    IntelligentBufferManager,
    AudioChunk
)
from .predictive_filler import PredictiveFillerEngine
from ..agents import ContextGenerator, QueryParser, ResponseMerger


class ZeroLagVoicePipeline:
    """
    Complete voice pipeline with TRUE zero-lag perception.

    Features:
    - Real-time TTS position tracking using ElevenLabs alignment
    - Parallel tool execution + filler generation + TTS streaming
    - Intelligent interruption at exact word boundaries
    - Buffer management with predictive filler injection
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
        Initialize zero-lag voice pipeline.

        Args:
            tool: Tool to execute
            user_query: User's query
            openai_api_key: OpenAI API key
            elevenlabs_api_key: ElevenLabs API key
            global_config: Global configuration
            previous_context: Previous tool context
            conversation_history: Conversation history
            is_last_tool: Whether this is the last tool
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

        # Initialize TTS with WebSocket
        self.tts = ElevenLabsWebSocketTTS(
            api_key=elevenlabs_api_key,
            voice_id=voice_id,
            model_id="eleven_turbo_v2_5"
        )

        # Initialize filler engine
        self.filler_engine = PredictiveFillerEngine(openai_api_key, global_config)

        # Initialize buffer manager
        self.buffer_manager = IntelligentBufferManager(self.tts.position_tracker)

        # State
        self.accumulated_text = ""
        self.tool_result = None
        self.tool_completed = asyncio.Event()

    async def stream_text_only(self) -> AsyncGenerator[str, None]:
        """
        Stream only text (no TTS generation in pipeline).

        This is used when orchestrator handles TTS centrally.

        Yields:
            Text tokens
        """
        instructions = self.tool.get_instructions()
        tool_summary = self.tool.get_summary()

        # Parse query
        params = await self.parser.parse(
            user_query=self.user_query,
            data_summary=tool_summary,
            tool_description=self._get_tool_description(),
            tool_instructions=instructions.get("parser")
        )

        # Start tool execution
        tool_task = asyncio.create_task(
            self._execute_tool_with_completion(params)
        )

        # Handle context
        context_text = ""

        if self.previous_context:
            # For tool 2+: Just use previous context, NO new generation
            context_text = self.previous_context
            self.accumulated_text = context_text
            # Don't print during streaming
            pass

        else:
            # Generate fresh context
            # Don't print during generation
            context_generator = self.context_gen.generate(
                user_query=self.user_query,
                data_summary=tool_summary,
                tool_instructions=instructions.get("context")
            )

            async for token in context_generator:
                context_text += token
                self.accumulated_text += token
                yield token

        # Start filler engine
        await self.filler_engine.start_background_generation(
            initial_context=context_text,
            data_summary=tool_summary,
            tool_instructions=instructions.get("context")
        )

        # CRITICAL: Inject filler while tool executes
        # This keeps TTS generating audio during tool execution delay
        # (Don't print - it blocks!)

        filler_count = 0
        max_fillers = 3

        # Small initial delay
        await asyncio.sleep(0.2)

        while not tool_task.done():
            if filler_count < max_fillers:
                # Get pre-generated filler
                filler_text = await self.filler_engine.get_ready_filler()

                if filler_text:
                    filler_with_space = " " + filler_text
                    self.accumulated_text += filler_with_space

                    # Don't print - blocks event loop!

                    # Yield filler tokens for display AND TTS
                    for char in filler_with_space:
                        yield char

                    filler_count += 1

            # Check tool status frequently
            await asyncio.sleep(0.2)

        # Generate merger
        if self.tool_result and self.tool_result['success']:
            merger_generator = self.merger.merge(
                incomplete_text=self.accumulated_text,
                tool_result=self.tool_result,
                tool_instructions=instructions.get("merger"),
                conversation_history=self.conversation_history,
                is_last_tool=self.is_last_tool
            )

            async for token in merger_generator:
                self.accumulated_text += token
                yield token

        # Cleanup
        await self.filler_engine.stop_background_generation()

    async def stream_with_voice(self) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Stream both text and voice with zero-lag.

        Yields:
            Dict with 'text', 'audio', 'debug_info'
        """
        instructions = self.tool.get_instructions()
        tool_summary = self.tool.get_summary()

        # Phase 1: Start all parallel tasks
        # ====================================

        # Task 1: Parse query (runs immediately)
        parser_task = asyncio.create_task(
            self.parser.parse(
                user_query=self.user_query,
                data_summary=tool_summary,
                tool_description=self._get_tool_description(),
                tool_instructions=instructions.get("parser")
            )
        )

        # Phase 2: Handle context generation or use previous context
        # ===========================================================

        context_text = ""
        context_tokens = []

        if self.previous_context:
            # For tools 2+: Use previous context, don't generate new
            context_text = self.previous_context
            context_tokens = list(self.previous_context)
            self.accumulated_text = context_text

            print(f"[PIPELINE] Using previous context ({len(context_text)} chars), skipping context generation")
        else:
            # For tool 1: Generate fresh context
            print(f"[PIPELINE] Generating fresh context for tool 1")

            context_generator = self.context_gen.generate(
                user_query=self.user_query,
                data_summary=tool_summary,
                tool_instructions=instructions.get("context")
            )

            # Collect context tokens
            async for token in context_generator:
                context_text += token
                context_tokens.append(token)
                self.accumulated_text += token

            print(f"[PIPELINE] Context generated: '{context_text}'")

        # Start filler engine with current context
        await self.filler_engine.start_background_generation(
            initial_context=context_text,
            data_summary=tool_summary,
            tool_instructions=instructions.get("context")
        )

        # Add context to buffer
        self.buffer_manager.add_context_tokens(context_tokens)

        # Phase 3: Execute tool and stream everything
        # ============================================

        # Wait for parser
        params = await parser_task

        # Start tool execution
        tool_task = asyncio.create_task(
            self._execute_tool_with_completion(params)
        )

        # Create queues for text and audio
        text_queue = asyncio.Queue()

        # Create text generator for TTS
        async def complete_text_stream():
            """Generate complete text stream with filler and real data."""
            print(f"[TTS-TEXT-GEN] Starting text stream. Context length: {len(context_text)}")

            # CRITICAL: Yield the context text to TTS AND queue for display
            if context_text:
                print(f"[TTS-TEXT-GEN] Yielding context to TTS: '{context_text}'")
                yield context_text

                # Queue for text display (if this is tool 1)
                if not self.previous_context:
                    for token in context_text:
                        await text_queue.put(('text', token))

            filler_injected = False
            pending_tokens = ""

            while not tool_task.done():
                # Check if we need filler
                await asyncio.sleep(0.5)

                if not filler_injected:
                    # Inject one filler
                    filler = await self.filler_engine.get_ready_filler()
                    if filler:
                        text = " " + filler
                        yield text  # Yield to TTS
                        self.accumulated_text += text
                        # Queue individual tokens for text display
                        for token in text:
                            await text_queue.put(('text', token))
                        filler_injected = True

            # Tool completed - generate merger
            if self.tool_result and self.tool_result['success']:
                merger_generator = self.merger.merge(
                    incomplete_text=self.accumulated_text,
                    tool_result=self.tool_result,
                    tool_instructions=instructions.get("merger"),
                    conversation_history=self.conversation_history,
                    is_last_tool=self.is_last_tool
                )

                # Collect tokens and batch for TTS
                merger_text = ""
                async for token in merger_generator:
                    self.accumulated_text += token
                    merger_text += token
                    pending_tokens += token
                    await text_queue.put(('text', token))

                    # Batch tokens for TTS (send every 5 tokens or on punctuation)
                    if len(pending_tokens) >= 5 or token in '.!?,;':
                        yield pending_tokens
                        pending_tokens = ""

                # Yield any remaining tokens
                if pending_tokens:
                    yield pending_tokens

            elif self.tool_result:
                error_msg = f" Error: {self.tool_result.get('error', 'Unknown')}"
                yield error_msg
                self.accumulated_text += error_msg
                for token in error_msg:
                    await text_queue.put(('text', token))

            # DON'T signal done here - let audio finish
            pass

        # Start TTS streaming task
        async def stream_audio():
            async for audio_chunk in self.tts.stream_with_alignment(
                text_generator=complete_text_stream(),
                optimization_latency=4
            ):
                if isinstance(audio_chunk, AudioChunk) and audio_chunk.audio_data:
                    await text_queue.put(('audio', audio_chunk.audio_data))

            # Signal complete AFTER audio is done
            await text_queue.put(('done', None))

        audio_task = asyncio.create_task(stream_audio())

        # Yield from queue - wait for both text AND audio to complete
        try:
            text_done = False
            audio_chunks_received = 0

            while True:
                try:
                    # Use timeout to prevent hanging
                    item_type, data = await asyncio.wait_for(text_queue.get(), timeout=5.0)

                    if item_type == 'done':
                        print(f"\n[PIPELINE] Stream complete signal received. Audio chunks so far: {audio_chunks_received}")
                        # Wait a bit more for any pending audio
                        await asyncio.sleep(0.5)
                        break
                    elif item_type == 'text':
                        yield {
                            'text': data,
                            'audio': None,
                            'debug_info': {'stage': 'text', 'accumulated': len(self.accumulated_text)}
                        }
                    elif item_type == 'audio':
                        audio_chunks_received += 1
                        print(f"[PIPELINE] Audio chunk #{audio_chunks_received}: {len(data)} bytes", flush=True)
                        yield {
                            'text': None,
                            'audio': data,
                            'debug_info': {
                                'stage': 'audio',
                                'current_word': self.tts.position_tracker.get_current_word(),
                                'chunk_num': audio_chunks_received
                            }
                        }

                except asyncio.TimeoutError:
                    print(f"[PIPELINE] Queue timeout. Audio chunks received: {audio_chunks_received}")
                    # Check if audio task is still running
                    if audio_task.done():
                        print("[PIPELINE] Audio task completed, exiting")
                        break
                    else:
                        print("[PIPELINE] Audio task still running, waiting...")
                        continue

            print(f"[PIPELINE] Final stats: {len(self.accumulated_text)} chars, {audio_chunks_received} audio chunks")

        finally:
            # Cleanup
            await self.filler_engine.stop_background_generation()
            if not audio_task.done():
                print("[PIPELINE] Cancelling audio task")
                audio_task.cancel()
                try:
                    await audio_task
                except asyncio.CancelledError:
                    pass

    async def _stream_context_to_queue(
        self,
        queue: asyncio.Queue,
        tool_summary: str,
        instructions: Dict[str, str]
    ):
        """Stream context tokens to queue."""
        try:
            context_generator = self.context_gen.generate(
                user_query=self.user_query,
                data_summary=tool_summary,
                tool_instructions=instructions.get("context")
            )

            async for token in context_generator:
                await queue.put(token)

            # Signal completion
            await queue.put(None)

        except Exception as e:
            print(f"Context generation error: {e}")
            await queue.put(None)

    async def _execute_tool_with_completion(self, params: Dict[str, Any]):
        """Execute tool and set completion event."""
        try:
            result = await self._execute_tool_async(params)
            self.tool_result = result
            self.tool_completed.set()
            return result
        except Exception as e:
            self.tool_result = {"success": False, "result": None, "error": str(e)}
            self.tool_completed.set()
            return self.tool_result

    async def _monitor_and_inject_filler(
        self,
        tool_task: asyncio.Task,
        context_text: str,
        instructions: Dict[str, str]
    ):
        """
        Monitor buffer and inject filler when needed.

        This runs in parallel with TTS and tool execution.
        """
        try:
            while not tool_task.done():
                # Check if buffer needs filler
                if self.buffer_manager.needs_filler(threshold=5):
                    # Get ready filler
                    filler_text = await self.filler_engine.get_ready_filler()

                    if filler_text:
                        # Add filler to buffer
                        filler_tokens = list(filler_text)
                        self.buffer_manager.add_filler_tokens(filler_tokens)

                        # Update context
                        self.accumulated_text += " " + filler_text
                        self.filler_engine.update_context(self.accumulated_text)

                # Wait before checking again
                await asyncio.sleep(0.2)

        except asyncio.CancelledError:
            pass

    async def _stream_tts_with_intelligence(
        self,
        initial_text: str,
        tool_task: asyncio.Task,
        instructions: Dict[str, str]
    ):
        """
        Stream TTS with intelligent buffer management.

        Monitors tool completion and injects real data with interruption.
        """
        # Create text generator that pulls from buffer
        async def intelligent_text_generator():
            # First yield initial context
            yield initial_text

            # Then monitor for buffer words and tool completion
            while True:
                # Check if tool completed
                if tool_task.done() and self.tool_result and self.tool_result['success']:
                    # Generate merger continuation
                    merger_generator = self.merger.merge(
                        incomplete_text=self.accumulated_text,
                        tool_result=self.tool_result,
                        tool_instructions=instructions.get("merger"),
                        conversation_history=self.conversation_history,
                        is_last_tool=self.is_last_tool
                    )

                    # Collect merger tokens
                    merger_tokens = []
                    async for token in merger_generator:
                        merger_tokens.append(token)
                        yield token

                    # Inject real data into buffer (triggers interruption)
                    self.buffer_manager.inject_real_data(merger_tokens)

                    break

                # Get next words from buffer
                words = self.buffer_manager.get_next_words(count=5)
                if words:
                    text_chunk = " ".join(words)
                    yield text_chunk
                    await asyncio.sleep(0.1)
                else:
                    # Buffer empty, wait
                    await asyncio.sleep(0.05)

        # Stream to TTS with alignment
        return self.tts.stream_with_alignment(
            text_generator=intelligent_text_generator(),
            optimization_latency=4
        )

    async def _coordinated_audio_stream(
        self,
        tts_task: asyncio.Task
    ) -> AsyncGenerator[bytes, None]:
        """
        Coordinate audio streaming from TTS task.

        Args:
            tts_task: TTS streaming task

        Yields:
            Audio bytes
        """
        try:
            # Get the generator from the task result
            tts_generator = await tts_task

            # Stream audio chunks
            async for audio_chunk in tts_generator:
                if isinstance(audio_chunk, AudioChunk):
                    if audio_chunk.audio_data:
                        yield audio_chunk.audio_data
                else:
                    yield audio_chunk

        except Exception as e:
            print(f"Audio streaming error: {e}")

    async def _execute_tool_async(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Execute tool asynchronously."""
        return await asyncio.get_event_loop().run_in_executor(
            None,
            self.tool.execute,
            params
        )

    def _get_tool_description(self) -> str:
        """Get tool description."""
        if hasattr(self.tool, "get_description"):
            return self.tool.get_description()
        return f"Tool: {self.tool.name}. Execute queries and return results."


class ParallelCoordinationEngine:
    """
    Engine that coordinates all parallel tasks with proper timing.

    Manages:
    - Context generation
    - Tool execution
    - Filler generation
    - TTS streaming
    - Buffer management
    - Intelligent interruption
    """

    def __init__(self):
        """Initialize coordination engine."""
        self.active_tasks = {}
        self.timing_metrics = {}

    async def coordinate(
        self,
        pipelines: List[ZeroLagVoicePipeline]
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Coordinate multiple pipelines sequentially.

        Args:
            pipelines: List of voice pipelines

        Yields:
            Dict with text, audio, debug_info
        """
        for idx, pipeline in enumerate(pipelines):
            async for chunk in pipeline.stream_with_voice():
                yield chunk

            # Small pause between tools
            if idx < len(pipelines) - 1:
                await asyncio.sleep(0.1)
