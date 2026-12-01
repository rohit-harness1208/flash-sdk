"""Voice orchestrator V2 with true zero-lag implementation."""

import asyncio
from typing import Dict, Any, AsyncGenerator

from .tool_registry import ToolRegistry
from .instant_voice_pipeline import InstantVoicePipeline
from .streaming_websocket_tts import StreamingWebSocketTTS
from .multicontext_websocket_tts import MultiContextWebSocketTTS
from ..agents import QueryDecomposer, ContextGenerator


class ZeroLagVoiceOrchestrator:
    """
    Orchestrator using true zero-lag voice pipelines.

    Features:
    - Real-time TTS position tracking with ElevenLabs alignment
    - Intelligent filler injection based on buffer exhaustion prediction
    - Seamless interruption at word boundaries
    - Parallel coordination of all tasks
    """

    def __init__(
        self,
        tool_registry: ToolRegistry,
        openai_api_key: str,
        elevenlabs_api_key: str,
        global_config: Dict[str, Any],
        voice_id: str = "21m00Tcm4TlvDq8ikWAM",
        audio_player_callback = None
    ):
        """
        Initialize zero-lag voice orchestrator.

        Args:
            tool_registry: Tool registry
            openai_api_key: OpenAI API key
            elevenlabs_api_key: ElevenLabs API key
            global_config: Global configuration
            voice_id: Voice ID
            audio_player_callback: Callback function to get real-time bytes played
        """
        self.tool_registry = tool_registry
        self.openai_api_key = openai_api_key
        self.elevenlabs_api_key = elevenlabs_api_key
        self.global_config = global_config
        self.voice_id = voice_id
        self.audio_player_callback = audio_player_callback

        # Initialize decomposer
        self.decomposer = QueryDecomposer(openai_api_key, global_config)

        # Initialize SHARED filler engine that runs across all tools
        from .predictive_filler import PredictiveFillerEngine
        self.shared_filler_engine = PredictiveFillerEngine(openai_api_key, global_config)
        self.filler_engine_started = False

    async def _stream_instant_intro(self, context_gen, user_query, ws_tts, output_queue, start_time):
        """Generate and stream instant intro to TTS and output queue. Returns the intro text."""
        import time
        print(f"⏱️  Calling context_gen.generate: {(time.time() - start_time) * 1000:.0f}ms")
        intro_gen = context_gen.generate(
            user_query=user_query,
            data_summary="",  # No tool data yet - just analyze the question
            tool_instructions={"context": "Generate a brief intro sentence that starts answering the question"}
        )
        print(f"⏱️  Generator created, starting iteration: {(time.time() - start_time) * 1000:.0f}ms")

        word_buffer = ""
        word_count = 0
        tokens_generated = 0
        first_token_received = False
        intro_text = ""

        async for token in intro_gen:
            if not first_token_received:
                first_token_received = True
                print(f"⏱️  First LLM token: {(time.time() - start_time) * 1000:.0f}ms")
            tokens_generated += 1
            intro_text += token
            word_buffer += token

            # Send to output queue for display
            await output_queue.put(('text', token))

            if token == ' ':
                word_count += 1

            # Send to TTS every 3 words for INSTANT audio
            if word_count >= 3 or token in '.,!?;:' or len(word_buffer) >= 20:
                if tokens_generated == word_count * 2:  # First batch
                    print(f"⏱️  First text sent to TTS: {(time.time() - start_time) * 1000:.0f}ms")
                await ws_tts.text_input_queue.put(word_buffer)
                word_buffer = ""
                word_count = 0

            # Stop at natural break point (ellipsis or end of sentence)
            if tokens_generated >= 50 or (token in '.!?' and word_count >= 5):
                break

        # Send remaining buffer
        if word_buffer.strip():
            await ws_tts.text_input_queue.put(word_buffer)

        return intro_text

    async def process_with_voice(
        self,
        user_query: str
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Process query with true zero-lag voice using ONE continuous TTS session.

        Args:
            user_query: User's query

        Yields:
            Dict with 'text', 'audio', 'debug_info'
        """
        import time
        start_time = time.time()
        first_audio_time = None

        output_queue = asyncio.Queue()

        # Get tool summaries
        tool_summaries = self.tool_registry.get_all_summaries()

        if not tool_summaries:
            yield {'text': "No tools registered.", 'audio': None, 'debug_info': {}}
            return

        # Start EVERYTHING in parallel immediately - TRUE parallelism!
        # ===============================================================

        # 1. Start WebSocket connection with MULTI-CONTEXT support (don't wait!)
        # This allows us to stop individual fillers from playing!
        ws_tts = MultiContextWebSocketTTS(
            api_key=self.elevenlabs_api_key,
            voice_id=self.voice_id,
            model_id="eleven_turbo_v2_5"
        )
        # Store for access by test/external code
        self.ws_tts = ws_tts
        # ws_tts._start_time = start_time  # Pass start time for debugging
        ws_start_task = asyncio.create_task(ws_tts.start())

        # 2. Start decomposer (don't wait!)
        decomposer_task = asyncio.create_task(
            self.decomposer.decompose(user_query, tool_summaries)
        )

        # 3. Start intro LLM generation IMMEDIATELY (in parallel with WebSocket!)
        from flash_sdk.agents.context_generator import ContextGenerator
        context_gen = ContextGenerator(self.openai_api_key, self.global_config)

        # Generate intro tokens - this can start before WebSocket is ready
        intro_gen = context_gen.generate(
            user_query=user_query,
            data_summary="",
            tool_instructions={"context": "Generate a brief intro sentence that starts answering the question"}
        )


        # Stream intro tokens with TRUE cascading - send to TTS as tokens arrive!
        async def cascade_stream_intro():
            intro_text = ""
            word_buffer = ""
            word_count = 0
            first_token_time = None
            ws_ready = False
            first_chunk_sent = False

            # Generate intro tokens and send IMMEDIATELY to TTS (true cascading!)
            async for token in intro_gen:
                if first_token_time is None:
                    first_token_time = time.time()
                    print(f"⏱️  First intro token: {(time.time() - start_time) * 1000:.0f}ms")

                intro_text += token
                word_buffer += token
                await output_queue.put(('text', token))

                if token == ' ':
                    word_count += 1

                # Send to TTS after 5-7 words for optimal synthesis start
                # Don't send on punctuation until we have enough words
                should_send = False
                if word_count >= 7:
                    should_send = True
                elif word_count >= 5 and token in '.,!?;:':
                    should_send = True
                elif len(word_buffer) >= 40:
                    should_send = True

                if should_send:
                    # Wait for WebSocket only on first chunk
                    if not ws_ready:
                        await ws_start_task
                        ws_ready = True
                        print(f"⏱️  WebSocket ready: {(time.time() - start_time) * 1000:.0f}ms")

                    # Send immediately (cascading!)
                    await ws_tts.text_input_queue.put(word_buffer)
                    if not first_chunk_sent:
                        first_chunk_sent = True
                        print(f"⏱️  First chunk sent to TTS ('{word_buffer}'): {(time.time() - start_time) * 1000:.0f}ms")

                    word_buffer = ""
                    word_count = 0

                # Stop after first sentence (at least 8 words and ends with punctuation)
                if word_count >= 8 and token in '.!?':
                    break
                # Or stop at ellipsis
                if intro_text.endswith('...'):
                    break
                # Hard limit at 15 words
                if word_count >= 15:
                    break

            # Send remaining
            if word_buffer.strip():
                if not ws_ready:
                    await ws_start_task
                await ws_tts.text_input_queue.put(word_buffer)

            return intro_text

        intro_task = asyncio.create_task(cascade_stream_intro())

        # Wait for WebSocket to be ready before starting audio stream
        await ws_start_task

        # Start audio streaming task
        async def stream_audio_from_ws():
            """Stream audio from WebSocket to output queue."""
            async for audio_bytes in ws_tts.stream_audio():
                await output_queue.put(('audio', audio_bytes))
            # Signal audio streaming is complete
            await output_queue.put(('audio_done', None))

        audio_task = asyncio.create_task(stream_audio_from_ws())

        # Variables for tool context (will be set by orchestration task)
        accumulated_context = ""
        conversation_history = []

        # Start background orchestration (decomposer + intro + tools)
        async def orchestrate_tools():
            """Wait for decomposer/intro, then start tool generation."""
            nonlocal accumulated_context, conversation_history

            # Wait for decomposition
            decomposition = await decomposer_task
            tools_needed = decomposition.get("tools_needed", [])

            if not tools_needed:
                return

            # Wait for intro and get context
            intro_text = await intro_task
            accumulated_context = intro_text
            conversation_history = []

            # Generate text from tools
            for idx, tool_name in enumerate(tools_needed):
                tool = self.tool_registry.get(tool_name)
                if not tool:
                    continue

                pipeline = InstantVoicePipeline(
                    tool=tool,
                    user_query=user_query,
                    ws_tts=ws_tts,
                    openai_api_key=self.openai_api_key,
                    global_config=self.global_config,
                    previous_context=accumulated_context if accumulated_context else None,
                    conversation_history=conversation_history.copy(),
                    is_last_tool=(idx == len(tools_needed) - 1),
                    audio_player_callback=self.audio_player_callback,
                    shared_filler_engine=self.shared_filler_engine,
                    filler_engine_started=self.filler_engine_started
                )

                # Stream tool text token-by-token to BOTH display AND TTS
                tool_output = ""
                text_batch = ""
                word_count_in_batch = 0
                is_first_batch = True

                # Pipeline already sends to TTS - just collect for display
                async for token in pipeline.stream_instant():
                    tool_output += token

                    # Display immediately
                    await output_queue.put(('text', token))

                # Don't print during streaming!
                # print(f"[TEXT-GEN] Tool {idx+1}: {len(tool_output)} chars sent to TTS")

                # Update context
                accumulated_context += " " + tool_output
                conversation_history.append(tool_output)

                # Update shared filler engine state after each tool
                if pipeline.filler_engine_started:
                    self.filler_engine_started = True

            # Signal text done
            await output_queue.put(('text_done', None))

            # Wait for final audio to be synthesized
            print("[ORCHESTRATOR] Waiting for final audio synthesis...")
            await asyncio.sleep(2.0)  # Allow time for last ~30 tokens to synthesize
            print("[ORCHESTRATOR] Audio synthesis complete")

            # CRITICAL: Wait for ALL audio to be PLAYED before closing socket!
            # Don't close the socket while audio is still in the playback queue!
            if self.audio_player_callback:
                print("[ORCHESTRATOR] Waiting for audio playback to complete...")
                max_wait = 10.0
                wait_start = time.time()

                while time.time() - wait_start < max_wait:
                    bytes_played = self.audio_player_callback()
                    bytes_synthesized = ws_tts.total_audio_bytes_sent

                    # Check if all audio has been played
                    if bytes_played >= bytes_synthesized:
                        print(f"[ORCHESTRATOR] All audio played! ({bytes_played}/{bytes_synthesized} bytes)")
                        break

                    # Small wait before checking again
                    await asyncio.sleep(0.1)

                if time.time() - wait_start >= max_wait:
                    print(f"[ORCHESTRATOR] Timeout waiting for playback (played: {bytes_played}/{bytes_synthesized})")

            # Now send EOS to close the WebSocket
            print("[ORCHESTRATOR] Sending EOS to close WebSocket...")
            await ws_tts.text_input_queue.put(None)

        # Start orchestration task (runs in background)
        orchestrate_task = asyncio.create_task(orchestrate_tools())

        # Main drain loop - yield directly (starts immediately!)
        try:
            text_complete = False
            audio_complete = False
            audio_count = 0

            while True:
                try:
                    item_type, data = await asyncio.wait_for(output_queue.get(), timeout=0.2)

                    if item_type == 'text_done':
                        text_complete = True
                        print("[ORCHESTRATOR] Text generation complete")

                    elif item_type == 'audio_done':
                        audio_complete = True
                        print("[ORCHESTRATOR] Audio streaming complete")
                        continue

                    elif item_type == 'text':
                        yield {'text': data, 'audio': None}

                    elif item_type == 'audio':
                        audio_count += 1
                        # Capture first audio timing (only once)
                        if first_audio_time is None:
                            first_audio_time = time.time()
                            latency_ms = (first_audio_time - start_time) * 1000
                            print(f"🎯 First audio latency: {latency_ms:.0f}ms")
                        yield {'text': None, 'audio': data}

                except asyncio.TimeoutError:
                    # If both text and audio are complete and queue is empty, we're done
                    if text_complete and audio_complete and output_queue.empty():
                        print("[ORCHESTRATOR] Stream complete - text and audio done")
                        break
                    # Otherwise, give it more time
                    elif text_complete and output_queue.empty():
                        await asyncio.sleep(0.1)

        finally:
            # Stop WebSocket
            await ws_tts.stop()

            # Cancel tasks
            if not orchestrate_task.done():
                orchestrate_task.cancel()
            if not audio_task.done():
                audio_task.cancel()

    def _create_combined_summary(self, tool_summaries: Dict[str, str]) -> str:
        """Create combined summary."""
        if not tool_summaries:
            return "No data sources available."

        summary_parts = [f"Available data sources ({len(tool_summaries)} tools):"]

        for tool_name, summary in tool_summaries.items():
            summary_parts.append(f"\n{tool_name}: {summary[:200]}...")

        return "\n".join(summary_parts)
