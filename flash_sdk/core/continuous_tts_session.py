"""Continuous TTS session that maintains ONE connection across all tools."""

import asyncio
import json
import base64
from typing import AsyncGenerator, Dict, Any
from collections import deque
import websockets

from .tts_coordinator_v2 import AudioChunk, RealTimePositionTracker


class ContinuousTTSSession:
    """
    Maintains a single WebSocket connection for continuous TTS across multiple tools.

    Features:
    - ONE WebSocket connection for entire conversation
    - Continuous text streaming without gaps
    - Real-time audio generation and playback
    - Zero-lag perception through uninterrupted flow
    """

    def __init__(
        self,
        api_key: str,
        voice_id: str = "21m00Tcm4TlvDq8ikWAM",
        model_id: str = "eleven_turbo_v2_5"
    ):
        """
        Initialize continuous TTS session.

        Args:
            api_key: ElevenLabs API key
            voice_id: Voice ID
            model_id: Model ID
        """
        self.api_key = api_key
        self.voice_id = voice_id
        self.model_id = model_id
        self.ws_url = f"wss://api.elevenlabs.io/v1/text-to-speech/{voice_id}/stream-input?model_id={model_id}"

        # Position tracking
        self.position_tracker = RealTimePositionTracker()

        # Session state
        self.websocket = None
        self.is_active = False
        self.text_queue = asyncio.Queue()
        self.audio_queue = asyncio.Queue()

        # Background tasks
        self.send_task = None
        self.receive_task = None

    async def start_session(self):
        """
        Start the WebSocket session.

        Opens connection and starts background tasks for sending/receiving.
        """
        print("[TTS-SESSION] Starting continuous TTS session...")

        # Connect to WebSocket
        self.websocket = await websockets.connect(
            self.ws_url,
            additional_headers={"xi-api-key": self.api_key}
        )

        print("[TTS-SESSION] WebSocket connected")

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
            "optimize_streaming_latency": 4,
            "output_format": "pcm_22050"
        }

        await self.websocket.send(json.dumps(bos_message))
        print("[TTS-SESSION] BOS message sent")

        self.is_active = True

        # Start background tasks
        self.send_task = asyncio.create_task(self._send_loop())
        self.receive_task = asyncio.create_task(self._receive_loop())

        print("[TTS-SESSION] Background tasks started")

    async def queue_text(self, text: str):
        """
        Queue text for TTS generation.

        Args:
            text: Text to convert to speech
        """
        if self.is_active:
            await self.text_queue.put(text)
            print(f"[TTS-SESSION] Queued text ({len(text)} chars): '{text[:50]}...'")

    async def stream_audio(self) -> AsyncGenerator[bytes, None]:
        """
        Stream audio from the session.

        Yields:
            Audio bytes
        """
        while self.is_active or not self.audio_queue.empty():
            try:
                audio_bytes = await asyncio.wait_for(self.audio_queue.get(), timeout=0.5)
                if audio_bytes:
                    yield audio_bytes
            except asyncio.TimeoutError:
                if not self.is_active:
                    break
                continue

    async def end_session(self):
        """End the TTS session and close connection."""
        print("[TTS-SESSION] Ending session...")

        # Signal no more text
        await self.text_queue.put(None)

        # Wait for send task to complete
        if self.send_task and not self.send_task.done():
            try:
                await asyncio.wait_for(self.send_task, timeout=2.0)
            except asyncio.TimeoutError:
                print("[TTS-SESSION] Send task timeout")

        # Wait for receive task
        if self.receive_task and not self.receive_task.done():
            try:
                await asyncio.wait_for(self.receive_task, timeout=5.0)
            except asyncio.TimeoutError:
                print("[TTS-SESSION] Receive task timeout")

        # Cancel tasks
        if self.send_task and not self.send_task.done():
            self.send_task.cancel()
        if self.receive_task and not self.receive_task.done():
            self.receive_task.cancel()

        # Close WebSocket
        if self.websocket and not self.websocket.closed:
            await self.websocket.close()

        self.is_active = False
        print("[TTS-SESSION] Session ended")

    async def _send_loop(self):
        """Background loop for sending text to WebSocket with keep-alive."""
        try:
            text_count = 0
            last_send_time = asyncio.get_event_loop().time()
            keepalive_interval = 10.0  # Send keep-alive every 10 seconds

            while True:
                try:
                    # Wait for text with timeout for keep-alive
                    text = await asyncio.wait_for(
                        self.text_queue.get(),
                        timeout=keepalive_interval
                    )

                    if text is None:
                        # End of text stream
                        print("[TTS-SESSION] Sending EOS")
                        eos_message = {"text": ""}
                        await self.websocket.send(json.dumps(eos_message))
                        break

                    text_count += 1
                    print(f"[TTS-SESSION] Sending text #{text_count}: '{text[:50]}...'")

                    message = {
                        "text": text,
                        "try_trigger_generation": True
                    }
                    await self.websocket.send(json.dumps(message))
                    last_send_time = asyncio.get_event_loop().time()

                except asyncio.TimeoutError:
                    # Keep-alive: send empty string to prevent timeout
                    current_time = asyncio.get_event_loop().time()
                    if current_time - last_send_time >= keepalive_interval:
                        print("[TTS-SESSION] Sending keep-alive ping")
                        keepalive_message = {
                            "text": " ",
                            "try_trigger_generation": False
                        }
                        await self.websocket.send(json.dumps(keepalive_message))
                        last_send_time = current_time

            print(f"[TTS-SESSION] Send loop complete. Total texts sent: {text_count}")

        except Exception as e:
            print(f"[TTS-SESSION] Send loop error: {e}")

    async def _receive_loop(self):
        """Background loop for receiving audio from WebSocket."""
        try:
            audio_count = 0
            total_bytes = 0

            async for message in self.websocket:
                data = json.loads(message)

                if data.get('audio'):
                    audio_bytes = base64.b64decode(data['audio'])
                    audio_count += 1
                    total_bytes += len(audio_bytes)

                    print(f"[TTS-SESSION] Received audio #{audio_count}: {len(audio_bytes)} bytes (total: {total_bytes})")

                    # Update position tracker
                    self.position_tracker.update_playback_position(len(audio_bytes))

                    # Get alignment if present
                    alignment = data.get('alignment')
                    if alignment:
                        chars = alignment.get('chars', [])
                        self.position_tracker.add_alignment_data(alignment, ''.join(chars))

                    # Queue audio for playback
                    await self.audio_queue.put(audio_bytes)

                elif data.get('isFinal'):
                    print(f"[TTS-SESSION] isFinal received. Total audio chunks: {audio_count}, total bytes: {total_bytes}")
                    break

            print("[TTS-SESSION] Receive loop complete")

        except Exception as e:
            print(f"[TTS-SESSION] Receive loop error: {e}")
