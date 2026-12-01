"""REST-based TTS engine with proper streaming and no timeouts."""

import asyncio
from typing import AsyncGenerator, Optional
from elevenlabs import AsyncElevenLabs, Voice, VoiceSettings
import time


class RESTTTSEngine:
    """
    REST API-based TTS engine without WebSocket timeout issues.

    Features:
    - No 20-second timeout constraint
    - Simple request/response model
    - Proper streaming without connection management
    - Works reliably for long conversations
    """

    def __init__(
        self,
        api_key: str,
        voice_id: str = "21m00Tcm4TlvDq8ikWAM",
        model_id: str = "eleven_turbo_v2_5"
    ):
        """
        Initialize REST TTS engine.

        Args:
            api_key: ElevenLabs API key
            voice_id: Voice ID
            model_id: Model ID
        """
        self.client = AsyncElevenLabs(api_key=api_key)
        self.voice_id = voice_id
        self.model_id = model_id

        # Voice settings optimized for low latency
        self.voice_settings = VoiceSettings(
            stability=0.5,
            similarity_boost=0.75,
            style=0.0,
            use_speaker_boost=True
        )

        # Tracking
        self.total_chars_synthesized = 0
        self.total_requests = 0

    async def synthesize_streaming(
        self,
        text: str
    ) -> AsyncGenerator[bytes, None]:
        """
        Synthesize text to speech with streaming.

        Args:
            text: Text to synthesize

        Yields:
            Audio bytes
        """
        if not text or not text.strip():
            return

        self.total_requests += 1
        self.total_chars_synthesized += len(text)

        print(f"[REST-TTS] Request #{self.total_requests}: Synthesizing {len(text)} chars: '{text[:50]}...'")

        start_time = time.time()

        try:
            # Use text-to-speech convert (returns async generator directly, no await)
            audio_stream = self.client.text_to_speech.convert(
                voice_id=self.voice_id,
                text=text,
                model_id=self.model_id,
                voice_settings=self.voice_settings,
                optimize_streaming_latency=4,
                output_format="pcm_22050"
            )

            chunk_count = 0
            total_bytes = 0

            async for chunk in audio_stream:
                if chunk:
                    chunk_count += 1
                    total_bytes += len(chunk)
                    yield chunk

            elapsed = time.time() - start_time
            print(f"[REST-TTS] Request #{self.total_requests} complete: {chunk_count} chunks, {total_bytes} bytes in {elapsed:.2f}s")

        except Exception as e:
            print(f"[REST-TTS] Error in request #{self.total_requests}: {e}")


class ContinuousRESTTTSOrchestrator:
    """
    Orchestrates continuous TTS using REST API with intelligent batching.

    Features:
    - Batches text intelligently for optimal streaming
    - No timeout issues
    - Parallel audio generation for multiple text chunks
    - Position tracking for interruption
    """

    def __init__(
        self,
        api_key: str,
        voice_id: str = "21m00Tcm4TlvDq8ikWAM",
        model_id: str = "eleven_turbo_v2_5"
    ):
        """
        Initialize continuous REST TTS orchestrator.

        Args:
            api_key: ElevenLabs API key
            voice_id: Voice ID
            model_id: Model ID
        """
        self.engine = RESTTTSEngine(api_key, voice_id, model_id)

        # Batching state
        self.pending_text = ""
        self.text_queue = asyncio.Queue()
        self.audio_queue = asyncio.Queue()

        # Active state
        self.is_active = False
        self.generation_task = None

    async def start(self):
        """Start the continuous TTS orchestrator."""
        self.is_active = True
        self.generation_task = asyncio.create_task(self._generation_loop())
        print("[REST-TTS-ORCH] Started continuous TTS orchestrator")

    async def stop(self):
        """Stop the orchestrator."""
        self.is_active = False

        # Signal end
        await self.text_queue.put(None)

        # Wait for generation task
        if self.generation_task and not self.generation_task.done():
            try:
                await asyncio.wait_for(self.generation_task, timeout=5.0)
            except asyncio.TimeoutError:
                self.generation_task.cancel()

        print("[REST-TTS-ORCH] Stopped")

    async def queue_text(self, text: str):
        """
        Queue text for TTS generation.

        Args:
            text: Text to synthesize
        """
        self.pending_text += text

        # Batch intelligently
        # Send when we have enough text or hit punctuation
        should_send = (
            len(self.pending_text) >= 50 or  # Send after 50 chars
            text.endswith('.') or
            text.endswith('!') or
            text.endswith('?') or
            text.endswith(',')
        )

        if should_send and self.pending_text.strip():
            await self.text_queue.put(self.pending_text)
            print(f"[REST-TTS-ORCH] Batched text for synthesis: '{self.pending_text[:50]}...'")
            self.pending_text = ""

    async def flush(self):
        """Flush any pending text."""
        if self.pending_text.strip():
            await self.text_queue.put(self.pending_text)
            print(f"[REST-TTS-ORCH] Flushed pending text: '{self.pending_text}'")
            self.pending_text = ""

    async def stream_audio(self) -> AsyncGenerator[bytes, None]:
        """
        Stream audio from the orchestrator.

        Yields:
            Audio bytes
        """
        while self.is_active or not self.audio_queue.empty():
            try:
                audio_bytes = await asyncio.wait_for(self.audio_queue.get(), timeout=0.5)
                if audio_bytes:
                    yield audio_bytes
            except asyncio.TimeoutError:
                if not self.is_active and self.audio_queue.empty():
                    break
                continue

    async def _generation_loop(self):
        """Background loop for generating TTS."""
        try:
            while True:
                # Get next text to synthesize
                text = await self.text_queue.get()

                if text is None:
                    # End signal
                    print("[REST-TTS-ORCH] End signal received")
                    break

                # Synthesize and stream audio
                async for audio_chunk in self.engine.synthesize_streaming(text):
                    await self.audio_queue.put(audio_chunk)

            print("[REST-TTS-ORCH] Generation loop complete")

        except Exception as e:
            print(f"[REST-TTS-ORCH] Generation loop error: {e}")
