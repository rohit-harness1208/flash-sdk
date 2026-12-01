"""INSTANT voice pipeline - speaks within 1 second with predictive extension."""

import asyncio
from typing import Dict, Any, AsyncGenerator

from .base_tool import BaseTool
from .streaming_websocket_tts import StreamingWebSocketTTS
from .predictive_filler import PredictiveFillerEngine
from ..agents import ContextGenerator, QueryParser, ResponseMerger


class InstantVoicePipeline:
    """
    Pipeline that achieves TRUE instant response (<1 second to first word).

    Strategy:
    1. Generate generic opening context IMMEDIATELY
    2. Send to TTS right away (speaks within 1s)
    3. While speaking, tool executes in parallel
    4. Generate filler extensions while waiting
    5. When tool completes, seamlessly continue with real data
    """

    def __init__(
        self,
        tool: BaseTool,
        user_query: str,
        ws_tts: StreamingWebSocketTTS,
        openai_api_key: str,
        global_config: Dict[str, Any],
        previous_context: str = None,
        conversation_history: list = None,
        is_last_tool: bool = False,
        audio_player_callback = None,
        shared_filler_engine = None,
        filler_engine_started: bool = False
    ):
        """Initialize instant voice pipeline."""
        self.tool = tool
        self.user_query = user_query
        self.ws_tts = ws_tts
        self.global_config = global_config
        self.previous_context = previous_context
        self.conversation_history = conversation_history or []
        self.is_last_tool = is_last_tool
        self.audio_player_callback = audio_player_callback  # Real-time playback position

        # Agents
        self.context_gen = ContextGenerator(openai_api_key, global_config)
        self.parser = QueryParser(openai_api_key, global_config)
        self.merger = ResponseMerger(openai_api_key, global_config)

        # Use SHARED filler engine across all tools (or create new if not provided)
        if shared_filler_engine:
            self.filler_engine = shared_filler_engine
            self.filler_engine_started = filler_engine_started
        else:
            self.filler_engine = PredictiveFillerEngine(openai_api_key, global_config)
            self.filler_engine_started = False

        # State
        self.accumulated_text = previous_context or ""
        self.tool_result = None

    async def stream_instant(self) -> AsyncGenerator[str, None]:
        """
        Stream text with instant response.

        Yields:
            Text tokens
        """
        instructions = self.tool.get_instructions()
        tool_summary = self.tool.get_summary()

        # Phase 1: INSTANT audio start with intelligent filler continuation
        # ==================================================================

        if not self.previous_context:
            # Generate instant intro based ONLY on query (no tool data)
            instant_intro_gen = self.context_gen.generate(
                user_query=self.user_query,
                data_summary="",  # No tool data - just understand the query
                tool_instructions=instructions.get("context")
            )

            # Stream intro tokens immediately
            word_buffer = ""
            word_count = 0

            # Use DEFAULT context (no context_id) for intro to ensure it plays immediately!
            is_multicontext = hasattr(self.ws_tts, 'send_text_to_context')

            async for token in instant_intro_gen:
                self.accumulated_text += token
                word_buffer += token
                yield token

                # Send to TTS every 3 words
                if token == ' ':
                    word_count += 1

                if word_count >= 3 or token in '.,!?;:' or len(word_buffer) >= 20:
                    # Send to DEFAULT context (empty string context_id) for immediate playback
                    if is_multicontext:
                        await self.ws_tts.send_text_to_context("", word_buffer, flush=True)
                    else:
                        await self.ws_tts.send_text(word_buffer)
                    word_buffer = ""
                    word_count = 0

                # Stop at natural break point (ellipsis or end of sentence)
                if token in '.!?' or (token == '.' and self.accumulated_text.endswith('...')):
                    break

            # Send remaining
            if word_buffer:
                if is_multicontext:
                    await self.ws_tts.send_text_to_context("", word_buffer, flush=True)
                else:
                    await self.ws_tts.send_text(word_buffer)

        # Phase 2: Start parser + tool in parallel
        # =========================================

        if not self.previous_context:
            # Already generated intro context above
            pass
        else:
            # Tool 2+: Use previous context
            self.accumulated_text = self.previous_context

        # Parse query
        parser_task = asyncio.create_task(
            self.parser.parse(
                user_query=self.user_query,
                data_summary=tool_summary,
                tool_description=self.tool.get_description() if hasattr(self.tool, 'get_description') else "",
                tool_instructions=instructions.get("parser")
            )
        )

        # Phase 3: Wait for parser and start tool execution
        # ==================================================

        params = await parser_task
        tool_task = asyncio.create_task(self._execute_tool(params))

        # Phase 4: CONTINUOUS filler streaming based on TTS position
        # ===========================================================

        # Start or update filler engine
        # For tool 1: Start it. For tool 2+: Just update context (keep it running!)
        if not self.filler_engine_started:
            # First tool: Start filler engine
            await self.filler_engine.start_background_generation(
                initial_context=self.accumulated_text,
                data_summary=tool_summary,
                tool_instructions=instructions.get("context")
            )
            self.filler_engine_started = True
        else:
            # Subsequent tools: Update context and restart if needed
            # Check if background task is still running
            if hasattr(self.filler_engine, 'background_task') and not self.filler_engine.background_task.done():
                # Engine still running - just update context
                self.filler_engine.current_context = self.accumulated_text
                self.filler_engine.data_summary = tool_summary
            else:
                # Engine stopped - restart it!
                await self.filler_engine.start_background_generation(
                    initial_context=self.accumulated_text,
                    data_summary=tool_summary,
                    tool_instructions=instructions.get("context")
                )

        # Store the "interruption point" - where real data should splice in
        interruption_point_text = self.accumulated_text

        # BUFFERED FILLER SYSTEM WITH PRECISE INTERRUPTION
        # ==================================================
        # Strategy:
        # 1. Generate fillers and hold them in memory (not sent to TTS yet)
        # 2. Send to TTS only when currently playing filler is almost done
        # 3. When tool completes, discard any unsent fillers
        # 4. This ensures we can interrupt precisely without wasting fillers

        # Add initial checkpoint (the accumulated text at start of THIS tool)
        import time
        tool_start_time = time.time()  # Track when this tool started for timing logs

        filler_checkpoints = []  # List of (text_so_far, checkpoint_index, timestamp) tuples
        merger_tasks = {}  # Map: checkpoint_index -> asyncio.Task generating merger
        buffered_fillers = []  # List of filler texts ready to send but not yet sent
        fillers_sent_to_tts = 0  # Track fillers actually sent to TTS
        current_filler_being_spoken = None  # Track which filler is currently playing
        accumulated_text_including_buffered = self.accumulated_text  # Includes buffered fillers

        # Use NAMED context for fillers so we can close it when tool completes!
        # Create UNIQUE context ID for THIS specific tool execution
        # Include tool name to ensure uniqueness across different tool calls
        tool_name = self.tool.get_name() if hasattr(self.tool, 'get_name') else 'unknown'
        filler_context_id = f"fillers_{tool_name}_{time.time()}"
        print(f"[FILLER-CONTEXT] Created new context: {filler_context_id}")

        filler_checkpoints.append((self.accumulated_text, 0, time.time()))
        print(f"[CHECKPOINT-0] Initialized with {len(self.accumulated_text.split())} words at t=0.0s")

        # Continuously stream fillers until tool completes
        # Inject fillers aggressively to maintain buffer
        while not tool_task.done():
            # Check if tool completed BEFORE trying to get a filler
            if tool_task.done():
                break

            # Step 1: Generate fillers and buffer them (don't send to TTS yet!)
            if len(buffered_fillers) < 2:  # Keep 2 fillers pre-generated
                filler_timeout = 2.0 if len(buffered_fillers) == 0 else 0.3
                try:
                    filler = await asyncio.wait_for(
                        self.filler_engine.get_ready_filler(),
                        timeout=filler_timeout
                    )

                    if tool_task.done():
                        break

                    if filler:
                        # Buffer the filler (DON'T send to TTS yet!)
                        buffered_fillers.append(filler)

                        # CRITICAL: Use generation lock to ensure context update happens
                        # BEFORE next filler is generated (prevents repetition)
                        async with self.filler_engine.generation_lock:
                            # Update context INCLUDING buffered fillers
                            accumulated_text_including_buffered += " " + filler
                            self.filler_engine.current_context = accumulated_text_including_buffered

                            # Clear buffer to force fresh generation with NEW context
                            self.filler_engine.filler_buffer.clear()

                        print(f"[FILLER-BUFFER] Generated filler #{len(buffered_fillers)} (buffered)")

                except asyncio.TimeoutError:
                    if tool_task.done():
                        break

            # Step 2: Send buffered filler to TTS only when current filler is almost done playing
            bytes_played = self.audio_player_callback() if self.audio_player_callback else None
            buffer_exhaustion_time = self.ws_tts.estimate_buffer_exhaustion(bytes_played)

            # DEBUG: Log buffer state
            if bytes_played is not None:
                bytes_queued = self.ws_tts.total_audio_bytes_sent - bytes_played
                # print(f"[BUFFER-DEBUG] bytes_sent={self.ws_tts.total_audio_bytes_sent}, bytes_played={bytes_played}, queued={bytes_queued}, exhaustion={buffer_exhaustion_time:.2f}s")

            # JUST-IN-TIME FILLER INJECTION - MINIMAL QUEUE
            # Only send next filler when buffer is CRITICALLY low (< 0.2s)
            # This ensures at most ONE filler is in TTS queue at any moment
            # Goal: Catch tool completion BEFORE sending next filler
            should_send_filler = buffer_exhaustion_time < 0.2 and len(buffered_fillers) > 0

            if should_send_filler:
                if tool_task.done():
                    print(f"[FILLER-SEND] Tool completed! Discarding {len(buffered_fillers)} buffered fillers.")
                    break

                # Pop filler from buffer
                filler = buffered_fillers.pop(0)

                if not filler:
                    continue  # Skip if filler is None/empty

                filler_text = " " + filler
                # Don't add to accumulated_text here - already added during buffering!

                checkpoint_index = fillers_sent_to_tts + 1  # Next checkpoint index
                elapsed_time = time.time() - tool_start_time
                print(f"\n[FILLER-{checkpoint_index}] SENDING at t={elapsed_time:.1f}s (buffer at {buffer_exhaustion_time:.1f}s)")

                # Send to TTS - use multi-context if available
                word_buf = ""
                word_count = 0

                # Check if we're using multi-context TTS
                is_multicontext = hasattr(self.ws_tts, 'send_text_to_context')

                for token in filler_text:
                    if tool_task.done():
                        print(f"[FILLER-{checkpoint_index}] INTERRUPTED mid-send!")
                        if word_buf:
                            if is_multicontext:
                                await self.ws_tts.send_text_to_context(filler_context_id, word_buf, flush=True)
                            else:
                                await self.ws_tts.send_text(word_buf)
                        break

                    word_buf += token
                    yield token

                    if token == ' ':
                        word_count += 1

                    if word_count >= 5 or token in '.,!?;:' or len(word_buf) >= 30:
                        if is_multicontext:
                            await self.ws_tts.send_text_to_context(filler_context_id, word_buf, flush=False)
                        else:
                            await self.ws_tts.send_text(word_buf)
                        word_buf = ""
                        word_count = 0

                if word_buf and not tool_task.done():
                    if is_multicontext:
                        await self.ws_tts.send_text_to_context(filler_context_id, word_buf, flush=True)
                    else:
                        await self.ws_tts.send_text(word_buf)

                # Filler successfully sent!
                # Update accumulated_text to match what's actually been sent
                self.accumulated_text = accumulated_text_including_buffered
                filler_checkpoints.append((self.accumulated_text, checkpoint_index, time.time()))
                fillers_sent_to_tts += 1
                current_filler_being_spoken = checkpoint_index

                print(f"[FILLER-{checkpoint_index}] SENT\n")

                if tool_task.done():
                    break

                # CRITICAL: Wait after sending filler to prevent sending another too soon!
                # This gives time for audio to generate and play, reducing premature sends
                # Estimate: filler is ~20 words = ~6 seconds of audio
                # Wait for ~5 seconds before checking buffer again (increased from 4s)
                # Use shorter sleep intervals to catch tool completion faster
                for _ in range(100):  # 100 * 0.05s = 5 seconds
                    await asyncio.sleep(0.05)
                    if tool_task.done():
                        break  # Tool completed, exit immediately!

            # Check frequently to catch buffer exhaustion
            await asyncio.sleep(0.1)

        # Phase 5: Tool complete - INTERRUPT and stream real data
        # =========================================================

        # Wait for tool to finish
        self.tool_result = await tool_task
        tool_complete_time = time.time() - tool_start_time
        print(f"\n🔧 [TOOL DATA] Received at t={tool_complete_time:.1f}s")

        # CRITICAL: Get the ACTUAL text that was spoken before closing context!
        # Use PRECISE byte-to-text mapping to get EXACTLY what was heard
        actual_filler_text_spoken = ""
        if hasattr(self.ws_tts, 'get_text_from_bytes_played') and filler_context_id:
            # Get bytes actually played from the audio callback
            bytes_played = self.audio_player_callback() if self.audio_player_callback else None

            if bytes_played is not None:
                # Use byte-to-text mapping for PRECISE tracking
                actual_filler_text_spoken = self.ws_tts.get_text_from_bytes_played(filler_context_id, bytes_played)
                print(f"[FILLER ACTUAL - PRECISE] Bytes played: {bytes_played}, Text: \"{actual_filler_text_spoken[-80:]}\"")
            else:
                # Fallback to alignment-based tracking
                actual_filler_text_spoken = self.ws_tts.get_last_spoken_text_for_context(filler_context_id)
                print(f"[FILLER ACTUAL - ALIGNMENT] Text: \"{actual_filler_text_spoken[-80:]}\"")

            # Store the EXACT text at moment of interruption for summary
            # This is what was ACTUALLY heard before the context closed
            self.ws_tts.interrupted_filler_text = actual_filler_text_spoken

            # Also mark that this context was interrupted
            self.ws_tts.interrupted_context_id = filler_context_id

        # Close the filler context to stop queued fillers!
        if hasattr(self.ws_tts, 'close_context') and filler_context_id:
            await self.ws_tts.close_context(filler_context_id)
            print(f"[INTERRUPT] Closed filler context '{filler_context_id}' - stopped queued fillers!")
        else:
            print(f"[INTERRUPT] Tool complete! Merging real data from current position...")

        # DON'T stop filler generation - let it keep running for next tool!

        # INTELLIGENT FILLER INTERRUPTION WITH PRE-GENERATED MERGERS
        # ===========================================================
        # Now that tool is complete, determine which checkpoint TTS is currently at
        # and use the PRE-GENERATED merger for that checkpoint!

        # ACCURATE CHECKPOINT SELECTION USING REAL-TIME PLAYBACK POSITION
        # =================================================================
        # Use actual audio playback position to determine which filler is being spoken

        if self.audio_player_callback:
            # Get ACTUAL bytes played in real-time from audio player
            bytes_actually_played = self.audio_player_callback()

            # Map bytes played to word position using TTS checkpoints
            current_word_position = self.ws_tts.get_current_word_from_audio_bytes(bytes_actually_played)

            # Find which checkpoint we're CURRENTLY IN and extract the EXACT text up to current position
            selected_checkpoint_index = 0
            current_checkpoint_idx = 0

            for idx in range(len(filler_checkpoints)):
                checkpoint_text, checkpoint_idx, _ = filler_checkpoints[idx]
                checkpoint_words = len(checkpoint_text.split())

                # Check if we've FULLY completed this checkpoint
                if current_word_position >= checkpoint_words:
                    selected_checkpoint_index = idx
                    current_checkpoint_idx = idx
                else:
                    # We're IN this checkpoint!
                    current_checkpoint_idx = idx
                    break

            # Extract EXACT text up to current word position from the current checkpoint
            current_checkpoint_text = filler_checkpoints[current_checkpoint_idx][0]
            all_words = current_checkpoint_text.split()
            actual_spoken_text = ' '.join(all_words[:current_word_position])
        else:
            # Fallback: use the simple heuristic
            if current_filler_checkpoint is not None:
                selected_checkpoint_index = max(0, current_filler_checkpoint - 1)
            else:
                selected_checkpoint_index = len(filler_checkpoints) - 1
            actual_spoken_text = filler_checkpoints[selected_checkpoint_index][0]

        # CRITICAL: The merger needs the FULL context (intro + filler) to create smooth continuation
        # But we should emphasize the LAST words spoken (from filler) for grammatical flow
        if actual_filler_text_spoken:
            # We have alignment data - combine intro + actual filler spoken
            # Get the intro text (everything before filler context started)
            intro_text = filler_checkpoints[0][0] if filler_checkpoints else ""

            # Combine intro + filler for full context
            merger_input_text = intro_text + actual_filler_text_spoken

            print(f"\n📍 [MERGER INPUT] Continuing from FILLER (actual alignment):")
            print(f"   Intro: \"{intro_text[-60:] if len(intro_text) > 60 else intro_text}\"")
            print(f"   Filler: \"{actual_filler_text_spoken}\"")
            print(f"   → Merger will continue from: \"{actual_filler_text_spoken[-40:]}\"")
        else:
            # Fallback to estimated position from checkpoint
            merger_input_text = actual_spoken_text
            print(f"\n📍 [MERGER INPUT] Continuing from checkpoint {selected_checkpoint_index}/{len(filler_checkpoints)-1}:")
            print(f"   Estimated text: \"{actual_spoken_text[-100:] if len(actual_spoken_text) > 100 else actual_spoken_text}\"")

        print()

        # Generate merger from actual spoken text
        if self.tool_result and self.tool_result.get('success'):
            merger_gen = self.merger.merge(
                incomplete_text=merger_input_text,
                tool_result=self.tool_result,
                tool_instructions=instructions.get("merger"),
                conversation_history=self.conversation_history,
                is_last_tool=self.is_last_tool
            )
        else:
            merger_gen = None

        # Update accumulated text to ACTUAL spoken position (discard unspoken text)
        if self.audio_player_callback:
            self.accumulated_text = actual_spoken_text
        elif selected_checkpoint_index < len(filler_checkpoints):
            self.accumulated_text = filler_checkpoints[selected_checkpoint_index][0]

        # Stream merger tokens to BOTH display AND TTS
        if merger_gen:
            word_buf = ""
            word_count = 0

            # Use DEFAULT context for merger too - named contexts cause white noise!
            is_multicontext = hasattr(self.ws_tts, 'send_text_to_context')
            merger_context_id = ""

            print(f"[MERGER] Starting to stream merger text...")
            merger_token_count = 0

            async for token in merger_gen:
                merger_token_count += 1
                self.accumulated_text += token
                word_buf += token
                yield token

                # Count words
                if token == ' ':
                    word_count += 1

                # Send to TTS in batches (every 5 words or punctuation)
                if word_count >= 5 or token in '.,!?;:' or len(word_buf) >= 30:
                    if is_multicontext:
                        await self.ws_tts.send_text_to_context(merger_context_id, word_buf, flush=False)
                    else:
                        await self.ws_tts.send_text(word_buf)
                    word_buf = ""
                    word_count = 0

            # Send remaining
            if word_buf.strip():
                if is_multicontext:
                    await self.ws_tts.send_text_to_context(merger_context_id, word_buf, flush=True)
                else:
                    await self.ws_tts.send_text(word_buf)

            # CRITICAL: Force flush any buffered text in ElevenLabs
            # This ensures the last batch (which may have been sent with flush=False) gets synthesized
            if is_multicontext:
                await self.ws_tts.send_text_to_context(merger_context_id, " ", flush=True)

            print(f"[MERGER] Completed streaming {merger_token_count} tokens")

        # Stop filler engine only if this is the last tool
        if self.is_last_tool:
            await self.filler_engine.stop_background_generation()

    async def _pregenerate_merger_for_checkpoint(
        self,
        checkpoint_text: str,
        tool_summary: str,
        instructions: Dict[str, str]
    ) -> list:
        """
        Pre-generate merger continuation for a checkpoint.
        This runs in parallel while TTS is speaking, so when tool completes,
        the merger is already ready!

        Returns: List of tokens
        """
        # Wait for tool result (this task is running in parallel with filler injection)
        while self.tool_result is None:
            await asyncio.sleep(0.1)

        # Tool complete! Generate merger from this checkpoint
        merger_gen = self.merger.merge(
            incomplete_text=checkpoint_text,
            tool_result=self.tool_result,
            tool_instructions=instructions.get("merger"),
            conversation_history=self.conversation_history,
            is_last_tool=self.is_last_tool
        )

        # Collect all tokens
        tokens = []
        async for token in merger_gen:
            tokens.append(token)

        return tokens

    async def _generate_context(self, tool_summary: str, instructions: Dict[str, str]) -> str:
        """Generate context quickly."""
        context_gen = self.context_gen.generate(
            user_query=self.user_query,
            data_summary=tool_summary,
            tool_instructions=instructions.get("context")
        )

        context = ""
        async for token in context_gen:
            context += token

        return context

    async def _execute_tool(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Execute tool asynchronously."""
        return await asyncio.get_event_loop().run_in_executor(
            None,
            self.tool.execute,
            params
        )

    def get_accumulated_text(self) -> str:
        """Get accumulated text."""
        return self.accumulated_text
