"""Seamless TTS engine using ElevenLabs context continuation features."""

import asyncio
from typing import AsyncGenerator, Optional, List
from elevenlabs import AsyncElevenLabs, VoiceSettings
import time
import uuid


class SeamlessTTSEngine:
    """
    TTS engine that uses ElevenLabs previous_text/next_text for seamless continuation.

    This creates TRULY continuous audio without breaks between requests.
    """

    def __init__(
        self,
        api_key: str,
        voice_id: str = "21m00Tcm4TlvDq8ikWAM",
        model_id: str = "eleven_turbo_v2_5"
    ):
        """
        Initialize seamless TTS engine.

        Args:
            api_key: ElevenLabs API key
            voice_id: Voice ID
            model_id: Model ID
        """
        self.client = AsyncElevenLabs(api_key=api_key)
        self.voice_id = voice_id
        self.model_id = model_id

        self.voice_settings = VoiceSettings(
            stability=0.5,
            similarity_boost=0.75,
            style=0.0,
            use_speaker_boost=True
        )

        # Request tracking for context continuation
        self.request_ids: List[str] = []
        self.previous_texts: List[str] = []
        self.request_count = 0

    async def synthesize_with_context(
        self,
        text: str,
        is_first: bool = False,
        is_last: bool = False
    ) -> AsyncGenerator[bytes, None]:
        """
        Synthesize text with context from previous requests for seamless continuation.

        Args:
            text: Text to synthesize
            is_first: Whether this is the first request
            is_last: Whether this is the last request

        Yields:
            Audio bytes
        """
        if not text or not text.strip():
            return

        self.request_count += 1
        request_id = str(uuid.uuid4())

        print(f"[SEAMLESS-TTS] Request #{self.request_count}: {len(text)} chars")
        print(f"[SEAMLESS-TTS] Text: '{text}'")

        # Build context parameters
        previous_text = None
        previous_request_ids = None

        if not is_first and self.previous_texts:
            # Use previous text for context
            previous_text = self.previous_texts[-1] if self.previous_texts else None
            previous_request_ids = self.request_ids[-3:] if self.request_ids else None  # Last 3 requests

            print(f"[SEAMLESS-TTS] Using context from previous request")
            if previous_text:
                print(f"[SEAMLESS-TTS] Previous text: '{previous_text[:50]}...'")

        start_time = time.time()

        try:
            audio_stream = self.client.text_to_speech.convert(
                voice_id=self.voice_id,
                text=text,
                model_id=self.model_id,
                voice_settings=self.voice_settings,
                optimize_streaming_latency=4,
                output_format="pcm_22050",
                previous_text=previous_text,
                previous_request_ids=previous_request_ids
            )

            chunk_count = 0
            total_bytes = 0

            async for chunk in audio_stream:
                if chunk:
                    chunk_count += 1
                    total_bytes += len(chunk)
                    yield chunk

            elapsed = time.time() - start_time
            print(f"[SEAMLESS-TTS] Request #{self.request_count} complete: {chunk_count} chunks, {total_bytes} bytes, {elapsed:.2f}s")

            # Store for context
            self.request_ids.append(request_id)
            self.previous_texts.append(text)

            # Keep only last 5 for memory
            if len(self.request_ids) > 5:
                self.request_ids.pop(0)
                self.previous_texts.pop(0)

        except Exception as e:
            print(f"[SEAMLESS-TTS] Error: {e}")
            import traceback
            traceback.print_exc()
