"""Predictive filler generation system for zero-lag voice streaming."""

import asyncio
from typing import Dict, Any, List, AsyncGenerator, Optional
from collections import deque
from openai import AsyncOpenAI


class PredictiveFillerEngine:
    """
    Engine that continuously pre-generates filler content in the background.

    Features:
    - Monitors TTS position in real-time
    - Pre-generates multiple filler variations
    - Maintains filler buffer ready for instant injection
    - Adapts filler generation based on context and timing
    """

    def __init__(
        self,
        openai_api_key: str,
        global_config: Dict[str, Any],
        buffer_size: int = 1  # Only 1 filler at a time to prevent repetition
    ):
        """
        Initialize predictive filler engine.

        Args:
            openai_api_key: OpenAI API key
            global_config: Global agent configuration
            buffer_size: Number of filler variations to keep ready
        """
        self.client = AsyncOpenAI(api_key=openai_api_key)
        self.global_config = global_config
        self.buffer_size = buffer_size

        # Filler buffer - keeps pre-generated fillers ready
        self.filler_buffer = deque(maxlen=buffer_size)

        # State tracking
        self.current_context = ""
        self.data_summary = ""
        self.is_generating = False
        self.generation_lock = asyncio.Lock()

        # Background generation task
        self.background_task = None

    async def start_background_generation(
        self,
        initial_context: str,
        data_summary: str,
        tool_instructions: str = None
    ):
        """
        Start background filler generation.

        Args:
            initial_context: Initial context text
            data_summary: Tool data summary
            tool_instructions: Optional tool-specific instructions
        """
        self.current_context = initial_context
        self.data_summary = data_summary
        self.tool_instructions = tool_instructions

        # Start background task
        self.background_task = asyncio.create_task(
            self._continuous_generation_loop()
        )

    async def stop_background_generation(self):
        """Stop background filler generation."""
        if self.background_task and not self.background_task.done():
            self.background_task.cancel()
            try:
                await self.background_task
            except asyncio.CancelledError:
                pass

    async def _continuous_generation_loop(self):
        """
        Continuously generate fillers in the background.

        Monitors buffer and generates new fillers when needed.
        """
        try:
            while True:
                # Aggressively refill buffer - generate multiple at once if needed
                while len(self.filler_buffer) < self.buffer_size:
                    async with self.generation_lock:
                        # Capture CURRENT context (in case it was updated)
                        context_snapshot = self.current_context
                        data_summary_snapshot = self.data_summary

                        # Generate new filler with CURRENT context
                        filler_text = await self._generate_single_filler(context_snapshot, data_summary_snapshot)
                        if filler_text:
                            self.filler_buffer.append(filler_text)
                        else:
                            break  # Stop if generation failed

                # Wait before checking again
                await asyncio.sleep(0.3)  # Check more frequently

        except asyncio.CancelledError:
            pass

    async def _generate_single_filler(self, context: str = None, data_summary: str = None) -> str:
        """
        Generate a single filler continuation.

        Args:
            context: Context to use (if None, uses self.current_context)
            data_summary: Data summary to use (if None, uses self.data_summary)

        Returns:
            Filler text string
        """
        context_to_use = context if context is not None else self.current_context
        summary_to_use = data_summary if data_summary is not None else self.data_summary

        base_prompt = """You are a filler text generator. Generate ONLY the continuation words, NOT the full sentence.

WHAT HAS BEEN SAID SO FAR:
{incomplete_text}

DATA SUMMARY:
{data_summary}

YOUR TASK:
Generate ONLY the next 10-20 words that continue naturally from where it ended.

CRITICAL RULES:
1. Output ONLY the continuation words (do NOT repeat what was already said)
2. Do NOT put output in quotes
3. Use general descriptive context (NO specific numbers or metrics)
4. Make it sound natural and relevant
5. End mid-sentence (use "..." or leave incomplete)
6. NEVER hallucinate data
7. VARY the content - don't repeat previous continuations

Generate continuation (ONLY new words):"""

        # Build prompt
        system_prompt = base_prompt.format(
            incomplete_text=context_to_use,
            data_summary=summary_to_use
        )

        # Add global config
        if self.global_config.get("personality"):
            system_prompt += f"\n\nAGENT PERSONALITY:\n{self.global_config['personality']}"

        try:
            response = await self.client.chat.completions.create(
                model="gpt-4o-mini",  # Fast model for instant filler generation
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": "Generate filler continuation"}
                ],
                temperature=0.4,
                max_tokens=50
            )

            filler_text = response.choices[0].message.content.strip()
            return filler_text

        except Exception as e:
            print(f"Filler generation error: {e}")
            return " and further analysis is being conducted"

    async def get_ready_filler(self) -> Optional[str]:
        """
        Get a ready filler from buffer.

        Returns:
            Filler text or None if buffer empty
        """
        async with self.generation_lock:
            if self.filler_buffer:
                return self.filler_buffer.popleft()
            return None

    async def stream_filler(self) -> AsyncGenerator[str, None]:
        """
        Stream filler token by token.

        Yields:
            Filler tokens
        """
        filler = await self.get_ready_filler()

        if filler:
            for char in filler:
                yield char
                await asyncio.sleep(0.01)  # Simulate streaming

    def update_context(self, new_context: str):
        """
        Update context for filler generation.

        Args:
            new_context: New context text
        """
        self.current_context = new_context


class AdaptiveFillerScheduler:
    """
    Schedules filler generation based on TTS position and timing predictions.

    Intelligently determines:
    - When to trigger filler generation
    - How much filler to generate
    - When to stop filler and inject real data
    """

    def __init__(
        self,
        filler_engine: PredictiveFillerEngine,
        avg_word_duration: float = 0.3
    ):
        """
        Initialize adaptive filler scheduler.

        Args:
            filler_engine: Predictive filler engine
            avg_word_duration: Average duration per word in seconds
        """
        self.filler_engine = filler_engine
        self.avg_word_duration = avg_word_duration

        # Timing predictions
        self.last_token_time = None
        self.estimated_catchup_time = 0.0

    def calculate_trigger_point(
        self,
        current_position: int,
        buffer_length: int,
        tool_eta: float
    ) -> bool:
        """
        Calculate if filler should be triggered.

        Args:
            current_position: Current word position in TTS
            buffer_length: Number of tokens in buffer
            tool_eta: Estimated time until tool completes

        Returns:
            True if filler should be triggered
        """
        # Calculate time until buffer runs out
        time_until_empty = buffer_length * self.avg_word_duration

        # Calculate safety margin (2 seconds)
        safety_margin = 2.0

        # Trigger if we'll run out before tool completes
        will_run_out = (time_until_empty - safety_margin) < tool_eta

        return will_run_out

    def estimate_filler_length(self, tool_eta: float) -> int:
        """
        Estimate how many words of filler to generate.

        Args:
            tool_eta: Estimated time until tool completes

        Returns:
            Number of words to generate
        """
        # Calculate words needed to fill time
        words_needed = int(tool_eta / self.avg_word_duration)

        # Cap at reasonable maximum (30 words)
        return min(words_needed, 30)

    async def schedule_filler_injection(
        self,
        current_position: int,
        buffer_tokens: List[str],
        tool_completion_future: asyncio.Future
    ) -> AsyncGenerator[str, None]:
        """
        Schedule and inject filler intelligently.

        Args:
            current_position: Current TTS position
            buffer_tokens: Current token buffer
            tool_completion_future: Future that completes when tool finishes

        Yields:
            Filler tokens or signals interruption
        """
        # Monitor and inject filler as needed
        while not tool_completion_future.done():
            # Check if we need filler
            needs_filler = self.calculate_trigger_point(
                current_position=current_position,
                buffer_length=len(buffer_tokens),
                tool_eta=1.0  # Assume 1 second ETA
            )

            if needs_filler:
                # Stream filler
                async for token in self.filler_engine.stream_filler():
                    yield token

                    # Check if tool completed during filler
                    if tool_completion_future.done():
                        yield "__INTERRUPT__"  # Signal interruption
                        return

            await asyncio.sleep(0.1)


class ZeroLagCoordinator:
    """
    Master coordinator ensuring zero-lag perception through intelligent orchestration.

    Coordinates:
    - Text generation
    - Predictive filler generation
    - TTS streaming
    - Interruption and seamless transitions
    """

    def __init__(
        self,
        openai_api_key: str,
        global_config: Dict[str, Any]
    ):
        """
        Initialize zero-lag coordinator.

        Args:
            openai_api_key: OpenAI API key
            global_config: Global agent configuration
        """
        self.filler_engine = PredictiveFillerEngine(openai_api_key, global_config)
        self.scheduler = AdaptiveFillerScheduler(self.filler_engine)

        # State tracking
        self.active_streams = {}
        self.interruption_points = {}

    async def coordinate_streaming(
        self,
        text_generator: AsyncGenerator[str, None],
        tool_execution_task: asyncio.Task,
        initial_context: str,
        data_summary: str
    ) -> AsyncGenerator[str, None]:
        """
        Coordinate streaming with zero-lag.

        Args:
            text_generator: Main text generator
            tool_execution_task: Task executing tool
            initial_context: Initial context
            data_summary: Data summary

        Yields:
            Tokens with seamless filler injection
        """
        # Start background filler generation
        await self.filler_engine.start_background_generation(
            initial_context=initial_context,
            data_summary=data_summary
        )

        # Track position
        current_position = 0
        buffer_tokens = []
        accumulated_text = ""

        try:
            # Stream initial text
            async for token in text_generator:
                accumulated_text += token
                buffer_tokens.append(token)
                yield token

                # Update filler engine context
                self.filler_engine.update_context(accumulated_text)

                # Check if tool is still running
                if not tool_execution_task.done():
                    # Check if we need filler
                    if len(buffer_tokens) < 5:  # Low buffer threshold
                        # Inject filler
                        filler = await self.filler_engine.get_ready_filler()
                        if filler:
                            yield " " + filler
                            accumulated_text += " " + filler
                            self.filler_engine.update_context(accumulated_text)

                current_position += 1

        finally:
            # Stop background generation
            await self.filler_engine.stop_background_generation()
