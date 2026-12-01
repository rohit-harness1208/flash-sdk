"""TTS coordinator for cascading streaming with zero-lag perception."""

import asyncio
import time
from typing import AsyncGenerator, Optional, Dict, Any, List
from collections import deque
from dataclasses import dataclass
from elevenlabs import AsyncElevenLabs
from elevenlabs.types import GenerationConfig


@dataclass
class TokenPosition:
    """Tracks position of token in TTS playback."""
    token: str
    index: int
    start_time: float
    duration: float = 0.0
    is_spoken: bool = False


@dataclass
class BufferSegment:
    """Segment of tokens in the buffer."""
    tokens: List[str]
    segment_type: str  # "context", "filler", "real"
    is_discardable: bool = False
    interruption_point: Optional[int] = None


class TTSCoordinator:
    """
    Coordinates TTS streaming with intelligent buffer management and position tracking.

    Features:
    - Real-time position tracking of which word TTS is currently speaking
    - Predictive filler generation to prevent silence
    - Intelligent interruption and discard mechanism
    - Zero-lag perception through continuous token flow
    """

    def __init__(
        self,
        elevenlabs_api_key: str,
        voice_id: str = "21m00Tcm4TlvDq8ikWAM",  # Rachel voice
        model_id: str = "eleven_turbo_v2_5",
        stability: float = 0.5,
        similarity_boost: float = 0.75,
        optimize_streaming_latency: int = 4
    ):
        """
        Initialize TTS coordinator.

        Args:
            elevenlabs_api_key: ElevenLabs API key
            voice_id: Voice ID to use
            model_id: Model ID (use turbo for lowest latency)
            stability: Voice stability (0-1)
            similarity_boost: Voice similarity boost (0-1)
            optimize_streaming_latency: Latency optimization level (0-4, higher = lower latency)
        """
        self.client = AsyncElevenLabs(api_key=elevenlabs_api_key)
        self.voice_id = voice_id
        self.model_id = model_id

        self.generation_config = GenerationConfig(
            stability=stability,
            similarity_boost=similarity_boost,
            optimize_streaming_latency=optimize_streaming_latency
        )

        # Token tracking
        self.token_buffer = deque()  # Queue of tokens waiting to be spoken
        self.position_tracker = []  # List of TokenPosition objects
        self.current_position = 0  # Index of currently speaking token

        # Buffer segments for intelligent interruption
        self.segments = deque()  # Queue of BufferSegment objects

        # Timing
        self.avg_word_duration = 0.3  # Average time per word in seconds
        self.tts_start_time = None

        # State management
        self.is_speaking = False
        self.lock = asyncio.Lock()

    async def stream_with_coordination(
        self,
        text_generator: AsyncGenerator[str, None],
        filler_generator: Optional[AsyncGenerator[str, None]] = None,
        enable_filler: bool = True
    ) -> AsyncGenerator[bytes, None]:
        """
        Stream TTS audio with intelligent coordination.

        Args:
            text_generator: Generator yielding text tokens
            filler_generator: Optional generator for filler tokens
            enable_filler: Whether to use filler generation

        Yields:
            Audio bytes from ElevenLabs TTS
        """
        # Start token collection task
        collection_task = asyncio.create_task(
            self._collect_tokens_with_filler(text_generator, filler_generator, enable_filler)
        )

        # Start TTS streaming task
        async for audio_chunk in self._stream_tts_with_buffer():
            yield audio_chunk

        # Wait for collection to complete
        await collection_task

    async def _collect_tokens_with_filler(
        self,
        text_generator: AsyncGenerator[str, None],
        filler_generator: Optional[AsyncGenerator[str, None]],
        enable_filler: bool
    ):
        """
        Collect tokens from text generator and manage filler injection.

        Args:
            text_generator: Main text generator
            filler_generator: Filler generator for gaps
            enable_filler: Whether to use filler
        """
        accumulated_text = ""

        async for token in text_generator:
            accumulated_text += token

            async with self.lock:
                self.token_buffer.append(token)

            # Check if we need filler (buffer running low)
            if enable_filler and filler_generator and await self._needs_filler():
                # Inject filler tokens
                filler_tokens = []
                async for filler_token in filler_generator:
                    filler_tokens.append(filler_token)
                    async with self.lock:
                        self.token_buffer.append(filler_token)

                # Mark filler as discardable
                segment = BufferSegment(
                    tokens=filler_tokens,
                    segment_type="filler",
                    is_discardable=True
                )
                self.segments.append(segment)

    async def _stream_tts_with_buffer(self) -> AsyncGenerator[bytes, None]:
        """
        Stream TTS audio while managing token buffer.

        Yields:
            Audio bytes
        """
        accumulated_text = ""

        while True:
            # Get tokens from buffer
            async with self.lock:
                if not self.token_buffer:
                    # Check if generation is complete
                    await asyncio.sleep(0.01)
                    continue

                # Collect tokens up to a word boundary
                while self.token_buffer and len(accumulated_text) < 50:
                    token = self.token_buffer.popleft()
                    accumulated_text += token

            # If we have enough text, generate TTS
            if accumulated_text and (' ' in accumulated_text or len(accumulated_text) > 30):
                # Generate TTS for accumulated text
                async for audio_chunk in self._generate_tts(accumulated_text):
                    yield audio_chunk

                # Track position
                self.current_position += len(accumulated_text.split())
                accumulated_text = ""

    async def _generate_tts(self, text: str) -> AsyncGenerator[bytes, None]:
        """
        Generate TTS audio for text.

        Args:
            text: Text to convert to speech

        Yields:
            Audio bytes
        """
        if not text.strip():
            return

        try:
            audio_stream = await self.client.text_to_speech.convert_as_stream(
                voice_id=self.voice_id,
                text=text,
                model_id=self.model_id,
                voice_settings=self.generation_config
            )

            async for chunk in audio_stream:
                if chunk:
                    yield chunk

        except Exception as e:
            print(f"TTS Error: {e}")

    async def _needs_filler(self) -> bool:
        """
        Check if buffer needs filler injection.

        Returns:
            True if filler needed
        """
        async with self.lock:
            # If buffer is low (less than 5 tokens) and TTS is speaking
            return len(self.token_buffer) < 5 and self.is_speaking

    def get_current_position(self) -> int:
        """
        Get current word position in TTS playback.

        Returns:
            Current word index
        """
        return self.current_position

    async def discard_filler_tokens(self, interruption_point: int):
        """
        Discard filler tokens after interruption point.

        Args:
            interruption_point: Token index where interruption occurs
        """
        async with self.lock:
            # Find and remove filler segments after interruption point
            segments_to_keep = []
            for segment in self.segments:
                if segment.segment_type == "filler" and segment.is_discardable:
                    # Discard this filler segment
                    continue
                segments_to_keep.append(segment)

            self.segments = deque(segments_to_keep)

    async def inject_real_continuation(self, tokens: List[str]):
        """
        Inject real tokens from tool results, replacing filler.

        Args:
            tokens: Real tokens to inject
        """
        async with self.lock:
            # Create real segment
            segment = BufferSegment(
                tokens=tokens,
                segment_type="real",
                is_discardable=False
            )

            # Add to front of queue (high priority)
            for token in reversed(tokens):
                self.token_buffer.appendleft(token)

            self.segments.append(segment)


class SmartTokenBuffer:
    """
    Intelligent token buffer with predictive lookahead and interruption support.

    Manages the complex orchestration of:
    - Context tokens (initial response)
    - Filler tokens (generated during wait)
    - Real tokens (actual tool results)
    - Interruption points and seamless transitions
    """

    def __init__(self, tts_coordinator: TTSCoordinator):
        """
        Initialize smart token buffer.

        Args:
            tts_coordinator: TTS coordinator for position tracking
        """
        self.tts = tts_coordinator
        self.segments = []
        self.current_segment_idx = 0
        self.interruption_queue = asyncio.Queue()
        self.lock = asyncio.Lock()

    async def add_context_segment(self, tokens: List[str]):
        """
        Add context tokens (initial response).

        Args:
            tokens: Context tokens
        """
        async with self.lock:
            segment = BufferSegment(
                tokens=tokens,
                segment_type="context",
                is_discardable=False
            )
            self.segments.append(segment)

    async def add_filler_segment(self, tokens: List[str], interruption_point: int):
        """
        Add filler tokens with interruption point.

        Args:
            tokens: Filler tokens
            interruption_point: Index where this filler can be interrupted
        """
        async with self.lock:
            segment = BufferSegment(
                tokens=tokens,
                segment_type="filler",
                is_discardable=True,
                interruption_point=interruption_point
            )
            self.segments.append(segment)

    async def add_real_segment(self, tokens: List[str], interruption_point: int):
        """
        Add real tokens, triggering interruption.

        Args:
            tokens: Real tokens from tool results
            interruption_point: Where to interrupt filler
        """
        # Signal interruption
        await self.interruption_queue.put({
            'type': 'real_data',
            'tokens': tokens,
            'interruption_point': interruption_point
        })

    async def stream_tokens(self) -> AsyncGenerator[str, None]:
        """
        Stream tokens with intelligent interruption handling.

        Yields:
            Tokens in correct order with seamless transitions
        """
        while self.current_segment_idx < len(self.segments):
            segment = self.segments[self.current_segment_idx]

            for i, token in enumerate(segment.tokens):
                # Check for interruption
                if not self.interruption_queue.empty():
                    interruption = await self.interruption_queue.get()

                    if interruption['type'] == 'real_data':
                        # Discard remaining filler tokens
                        if segment.is_discardable:
                            # Skip rest of this segment
                            break

                        # Inject real tokens
                        real_segment = BufferSegment(
                            tokens=interruption['tokens'],
                            segment_type="real",
                            is_discardable=False
                        )

                        # Insert real segment
                        async with self.lock:
                            self.segments.insert(self.current_segment_idx + 1, real_segment)

                yield token

            self.current_segment_idx += 1
