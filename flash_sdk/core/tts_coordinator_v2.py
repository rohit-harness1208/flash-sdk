"""Advanced TTS coordinator with real-time position tracking using ElevenLabs alignment."""

import asyncio
import time
import json
from typing import AsyncGenerator, Optional, Dict, Any, List, Tuple
from collections import deque
from dataclasses import dataclass, field
import websockets
from elevenlabs import AsyncElevenLabs


@dataclass
class CharacterTiming:
    """Character-level timing information from ElevenLabs."""
    char: str
    start_time_ms: float
    duration_ms: float
    end_time_ms: float


@dataclass
class WordTiming:
    """Word-level timing derived from character timings."""
    word: str
    start_time_ms: float
    end_time_ms: float
    duration_ms: float
    char_start_idx: int
    char_end_idx: int


@dataclass
class AudioChunk:
    """Audio chunk with timing information."""
    audio_data: bytes
    alignment: Optional[Dict[str, Any]] = None
    timestamp: float = field(default_factory=time.time)


class RealTimePositionTracker:
    """
    Tracks TTS playback position in real-time using ElevenLabs alignment data.

    Uses character-level timing to derive word-level position and predict
    when buffer will be exhausted.
    """

    def __init__(self, sample_rate: int = 22050):
        """
        Initialize position tracker.

        Args:
            sample_rate: Audio sample rate (ElevenLabs uses 22050 Hz)
        """
        self.sample_rate = sample_rate
        self.bytes_per_second = sample_rate * 2  # 16-bit audio = 2 bytes per sample

        # Timing data
        self.character_timings: List[CharacterTiming] = []
        self.word_timings: List[WordTiming] = []

        # Playback state
        self.playback_start_time: Optional[float] = None
        self.bytes_played: int = 0
        self.current_word_idx: int = 0

        # Text tracking
        self.full_text: str = ""
        self.text_position: int = 0  # Character position in text

    def add_alignment_data(self, alignment: Dict[str, Any], text: str):
        """
        Add alignment data from ElevenLabs.

        Args:
            alignment: Alignment dict with chars, charStartTimesMs, charDurationsMs
            text: The text that was synthesized
        """
        if not alignment:
            return

        chars = alignment.get('chars', [])
        start_times = alignment.get('charStartTimesMs', [])
        durations = alignment.get('charDurationsMs', [])

        # Store character timings
        for i, (char, start_ms, duration_ms) in enumerate(zip(chars, start_times, durations)):
            timing = CharacterTiming(
                char=char,
                start_time_ms=start_ms,
                duration_ms=duration_ms,
                end_time_ms=start_ms + duration_ms
            )
            self.character_timings.append(timing)

        # Derive word timings from character timings
        self._derive_word_timings(text)

        self.full_text += text

    def _derive_word_timings(self, text: str):
        """
        Derive word-level timings from character-level data.

        Args:
            text: Text to parse into words
        """
        if not self.character_timings:
            return

        words = text.split()
        char_idx = len(self.full_text)  # Start from where we left off

        for word in words:
            word_start_char = char_idx
            word_end_char = char_idx + len(word)

            # Find character timings for this word
            word_char_timings = [
                ct for ct in self.character_timings
                if word_start_char <= self.character_timings.index(ct) < word_end_char
            ]

            if word_char_timings:
                word_timing = WordTiming(
                    word=word,
                    start_time_ms=word_char_timings[0].start_time_ms,
                    end_time_ms=word_char_timings[-1].end_time_ms,
                    duration_ms=word_char_timings[-1].end_time_ms - word_char_timings[0].start_time_ms,
                    char_start_idx=word_start_char,
                    char_end_idx=word_end_char
                )
                self.word_timings.append(word_timing)

            char_idx = word_end_char + 1  # +1 for space

    def update_playback_position(self, bytes_count: int):
        """
        Update playback position based on bytes played.

        Args:
            bytes_count: Number of bytes played
        """
        if self.playback_start_time is None:
            self.playback_start_time = time.time()

        self.bytes_played += bytes_count

        # Calculate current playback time in ms
        playback_time_ms = (self.bytes_played / self.bytes_per_second) * 1000

        # Find current word
        for idx, word_timing in enumerate(self.word_timings):
            if word_timing.start_time_ms <= playback_time_ms <= word_timing.end_time_ms:
                self.current_word_idx = idx
                break

    def get_current_word(self) -> Optional[str]:
        """
        Get currently playing word.

        Returns:
            Current word or None
        """
        if self.current_word_idx < len(self.word_timings):
            return self.word_timings[self.current_word_idx].word
        return None

    def get_current_position(self) -> Tuple[int, float]:
        """
        Get current playback position.

        Returns:
            Tuple of (word_index, playback_time_ms)
        """
        if self.playback_start_time is None:
            return (0, 0.0)

        playback_time_ms = (self.bytes_played / self.bytes_per_second) * 1000
        return (self.current_word_idx, playback_time_ms)

    def estimate_buffer_exhaustion_time(self, buffer_word_count: int) -> float:
        """
        Estimate time until buffer will be exhausted.

        Args:
            buffer_word_count: Number of words remaining in buffer

        Returns:
            Estimated seconds until exhaustion
        """
        if not self.word_timings or self.current_word_idx >= len(self.word_timings):
            # Fallback: estimate based on average word duration
            avg_word_duration_ms = 300  # 300ms per word average
            return (buffer_word_count * avg_word_duration_ms) / 1000.0

        # Calculate from actual timing data
        remaining_words = self.word_timings[self.current_word_idx:self.current_word_idx + buffer_word_count]

        if remaining_words:
            total_duration_ms = sum(w.duration_ms for w in remaining_words)
            return total_duration_ms / 1000.0

        return 0.0

    def get_interruption_point(self) -> int:
        """
        Get optimal word index for interruption.

        Returns:
            Word index where interruption should occur
        """
        return self.current_word_idx


class ElevenLabsWebSocketTTS:
    """
    WebSocket-based TTS with real-time alignment data.

    Uses ElevenLabs WebSocket API to get character-level timing
    for precise position tracking.
    """

    def __init__(
        self,
        api_key: str,
        voice_id: str = "21m00Tcm4TlvDq8ikWAM",
        model_id: str = "eleven_turbo_v2_5"
    ):
        """
        Initialize WebSocket TTS.

        Args:
            api_key: ElevenLabs API key
            voice_id: Voice ID
            model_id: Model ID
        """
        self.api_key = api_key
        self.voice_id = voice_id
        self.model_id = model_id
        self.ws_url = f"wss://api.elevenlabs.io/v1/text-to-speech/{voice_id}/stream-input?model_id={model_id}"

        self.position_tracker = RealTimePositionTracker()

    async def stream_with_alignment(
        self,
        text_generator: AsyncGenerator[str, None],
        enable_ssml_parsing: bool = False,
        optimization_latency: int = 4
    ) -> AsyncGenerator[AudioChunk, None]:
        """
        Stream TTS with alignment data.

        Args:
            text_generator: Generator yielding text chunks
            enable_ssml_parsing: Enable SSML parsing
            optimization_latency: Latency optimization (0-4)

        Yields:
            AudioChunk with audio data and alignment
        """
        async with websockets.connect(
            self.ws_url,
            additional_headers={"xi-api-key": self.api_key}
        ) as websocket:
            # Send BOS (Beginning of Stream) message
            bos_message = {
                "text": " ",
                "voice_settings": {
                    "stability": 0.5,
                    "similarity_boost": 0.75
                },
                "generation_config": {
                    "chunk_length_schedule": [120, 160, 250, 290]
                },
                "xi_api_key": self.api_key,
                "authorization": f"Bearer {self.api_key}",
                "enable_ssml_parsing": enable_ssml_parsing,
                "optimize_streaming_latency": optimization_latency,
                "output_format": "pcm_22050"
            }

            await websocket.send(json.dumps(bos_message))

            # Create task for sending text
            send_task = asyncio.create_task(
                self._send_text(websocket, text_generator)
            )

            # Stream audio chunks as they arrive
            try:
                async for chunk in self._receive_audio(websocket):
                    yield chunk

                    # Update position tracker
                    if chunk.audio_data:
                        self.position_tracker.update_playback_position(len(chunk.audio_data))

                    if chunk.alignment:
                        # Extract text from the chunk context if available
                        text = chunk.alignment.get('normalizedAlignment', {}).get('text', '')
                        self.position_tracker.add_alignment_data(chunk.alignment, text)

            finally:
                if not send_task.done():
                    send_task.cancel()
                    try:
                        await send_task
                    except asyncio.CancelledError:
                        pass

    async def _send_text(self, websocket, text_generator: AsyncGenerator[str, None]):
        """Send text chunks to WebSocket."""
        try:
            text_count = 0
            async for text in text_generator:
                text_count += 1
                print(f"[TTS-WS] Sending text chunk #{text_count}: '{text[:100]}...'", flush=True)

                message = {
                    "text": text,
                    "try_trigger_generation": True
                }
                await websocket.send(json.dumps(message))

            # Send EOS (End of Stream)
            print(f"[TTS-WS] Sending EOS. Total text chunks sent: {text_count}", flush=True)
            eos_message = {"text": ""}
            await websocket.send(json.dumps(eos_message))

        except asyncio.CancelledError:
            print("[TTS-WS] Text sending cancelled")
            pass
        except Exception as e:
            print(f"[TTS-WS] Error sending text: {e}")

    async def _receive_audio(self, websocket) -> AsyncGenerator[AudioChunk, None]:
        """Receive audio chunks from WebSocket."""
        try:
            chunk_count = 0
            async for message in websocket:
                data = json.loads(message)

                # Check message type
                if data.get('audio'):
                    # Decode base64 audio
                    import base64
                    audio_bytes = base64.b64decode(data['audio'])
                    chunk_count += 1

                    print(f"[TTS-WS] Received audio chunk #{chunk_count}: {len(audio_bytes)} bytes", flush=True)

                    # Get alignment data if present
                    alignment = data.get('alignment')
                    if alignment:
                        print(f"[TTS-WS] Alignment data present: {list(alignment.keys())}", flush=True)

                    yield AudioChunk(
                        audio_data=audio_bytes,
                        alignment=alignment
                    )

                elif data.get('isFinal'):
                    print(f"[TTS-WS] Received isFinal signal. Total chunks: {chunk_count}", flush=True)
                    break
                else:
                    print(f"[TTS-WS] Unknown message type: {list(data.keys())}", flush=True)

        except asyncio.CancelledError:
            print("[TTS-WS] Audio reception cancelled")
            pass
        except Exception as e:
            print(f"[TTS-WS] Error in receive_audio: {e}")
            pass


class IntelligentBufferManager:
    """
    Manages token buffer with intelligent filler injection and interruption.

    Monitors TTS position in real-time and injects/discards tokens
    based on actual playback state.
    """

    def __init__(self, position_tracker: RealTimePositionTracker):
        """
        Initialize buffer manager.

        Args:
            position_tracker: Real-time position tracker
        """
        self.position_tracker = position_tracker
        self.token_buffer = deque()
        self.word_buffer = deque()  # Buffer of complete words

        # Segment tracking
        self.segments = []  # List of (segment_type, words, is_discardable)
        self.current_segment_idx = 0

        # Interruption state
        self.interruption_point: Optional[int] = None
        self.pending_real_data: Optional[List[str]] = None

    def add_context_tokens(self, tokens: List[str]):
        """Add context tokens to buffer."""
        words = self._tokens_to_words(tokens)
        self.word_buffer.extend(words)
        self.segments.append(('context', words, False))

    def add_filler_tokens(self, tokens: List[str]):
        """Add filler tokens (discardable)."""
        words = self._tokens_to_words(tokens)
        self.word_buffer.extend(words)
        self.segments.append(('filler', words, True))

    def inject_real_data(self, tokens: List[str]):
        """
        Inject real data, triggering intelligent interruption.

        Args:
            tokens: Real tokens from tool results
        """
        # Get current position
        current_word_idx = self.position_tracker.get_interruption_point()

        # Mark interruption point
        self.interruption_point = current_word_idx
        self.pending_real_data = self._tokens_to_words(tokens)

        # Discard filler segments after interruption point
        self._discard_filler_after_position(current_word_idx)

        # Insert real data
        self.word_buffer.extend(self.pending_real_data)
        self.segments.append(('real', self.pending_real_data, False))

    def _discard_filler_after_position(self, position: int):
        """
        Discard filler segments after given position.

        Args:
            position: Word position where interruption occurs
        """
        # Count words up to position
        words_count = 0
        segments_to_keep = []

        for seg_type, words, is_discardable in self.segments:
            if words_count + len(words) <= position:
                # Keep this segment entirely
                segments_to_keep.append((seg_type, words, is_discardable))
                words_count += len(words)
            elif words_count < position:
                # Partial segment keep
                keep_count = position - words_count
                kept_words = words[:keep_count]
                segments_to_keep.append((seg_type, kept_words, is_discardable))
                words_count = position
                break
            else:
                # Discard if it's filler
                if not is_discardable:
                    segments_to_keep.append((seg_type, words, is_discardable))
                    words_count += len(words)

        self.segments = segments_to_keep

        # Rebuild word buffer
        self.word_buffer = deque()
        for _, words, _ in self.segments:
            self.word_buffer.extend(words)

    def get_next_words(self, count: int = 10) -> List[str]:
        """
        Get next N words from buffer.

        Args:
            count: Number of words to get

        Returns:
            List of words
        """
        words = []
        for _ in range(min(count, len(self.word_buffer))):
            if self.word_buffer:
                words.append(self.word_buffer.popleft())
        return words

    def buffer_size(self) -> int:
        """Get current buffer size in words."""
        return len(self.word_buffer)

    def needs_filler(self, threshold: int = 5) -> bool:
        """
        Check if buffer needs filler injection.

        Args:
            threshold: Word count threshold

        Returns:
            True if needs filler
        """
        return self.buffer_size() < threshold

    def _tokens_to_words(self, tokens: List[str]) -> List[str]:
        """Convert tokens to words."""
        text = ''.join(tokens)
        return text.split()
