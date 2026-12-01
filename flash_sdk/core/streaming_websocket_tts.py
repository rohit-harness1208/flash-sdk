"""TRUE streaming WebSocket TTS with proper token-by-token input."""

import asyncio
import json
import base64
import time
from typing import AsyncGenerator, Optional, Dict, Any
from collections import deque
import websockets

from .tts_coordinator_v2 import RealTimePositionTracker


class StreamingWebSocketTTS:
    """
    WebSocket TTS that sends text token-by-token and receives audio in real-time.

    Features:
    - Sends text AS IT GENERATES (token by token)
    - Receives audio chunks in parallel
    - Keeps connection alive with smart timing
    - True zero-lag streaming
    """

    def __init__(
        self,
        api_key: str,
        voice_id: str = "21m00Tcm4TlvDq8ikWAM",
        model_id: str = "eleven_turbo_v2_5"
    ):
        """Initialize streaming WebSocket TTS."""
        self.api_key = api_key
        self.voice_id = voice_id
        self.model_id = model_id
        self.ws_url = f"wss://api.elevenlabs.io/v1/text-to-speech/{voice_id}/stream-input?model_id={model_id}"

        self.websocket = None
        self.is_active = False

        # Queues for bidirectional streaming
        self.text_input_queue = asyncio.Queue()
        self.audio_output_queue = asyncio.Queue()

        # Position tracking
        self.position_tracker = RealTimePositionTracker()
        self.playback_start_time = None
        self.total_text_sent = ""

        # ACCURATE position tracking using text-to-audio mapping
        self.total_audio_bytes_sent = 0  # Track total audio bytes sent
        self.text_to_audio_checkpoints = []  # List of (char_count, audio_bytes_sent) tuples

        # Background tasks
        self.send_task = None
        self.receive_task = None
        self.keepalive_task = None

    async def start(self):
        """Start the WebSocket session."""
        print("[WS-TTS] Connecting to WebSocket...")

        self.websocket = await websockets.connect(
            self.ws_url,
            additional_headers={"xi-api-key": self.api_key}
        )

        print("[WS-TTS] Connected!")

        # Send BOS with MAXIMUM latency optimization + ALIGNMENT for word tracking
        bos = {
            "text": " ",
            "voice_settings": {"stability": 0.5, "similarity_boost": 0.75},
            "generation_config": {"chunk_length_schedule": [50, 90, 120, 150]},  # Smaller chunks for faster first audio
            "optimize_streaming_latency": 4,  # Maximum speed
            "output_format": "pcm_22050",
            "enable_logging": True,  # Enable alignment data
        }

        await self.websocket.send(json.dumps(bos))
        print("[WS-TTS] BOS sent")

        self.is_active = True

        # Start background tasks
        self.send_task = asyncio.create_task(self._send_loop())
        self.receive_task = asyncio.create_task(self._receive_loop())
        self.keepalive_task = asyncio.create_task(self._keepalive_loop())

        print("[WS-TTS] All tasks started")

    async def send_text(self, text: str):
        """
        Send text for synthesis.

        Args:
            text: Text chunk to synthesize
        """
        if self.is_active and text:
            self.total_text_sent += text
            # Don't create checkpoints here - they'll be created when audio is received!
            await self.text_input_queue.put(text)

    async def flush_and_clear_queue(self):
        """
        Flush the TTS buffer to force generation of any buffered text,
        then clear our local queue of unsent text.

        This allows us to interrupt: buffered TTS text will generate immediately,
        but any text in our local queue that hasn't been sent yet will be discarded.
        """
        # First, send flush command to ElevenLabs to force generate buffered text
        if self.websocket and self.is_active:
            await self.websocket.send(json.dumps({"text": "", "flush": True}))
            print("[WS-TTS] Sent flush command to ElevenLabs")

        # Clear our local text queue (text that hasn't been sent to ElevenLabs yet)
        cleared_count = 0
        while not self.text_input_queue.empty():
            try:
                self.text_input_queue.get_nowait()
                cleared_count += 1
            except:
                break

        if cleared_count > 0:
            print(f"[WS-TTS] Cleared {cleared_count} unsent text chunks from local queue")

    def get_current_position(self) -> Dict[str, Any]:
        """
        Get current TTS playback position.

        Returns:
            Dict with word_index, playback_time_ms, words_remaining
        """
        word_idx, playback_time_ms = self.position_tracker.get_current_position()

        total_words = len(self.total_text_sent.split())
        words_remaining = total_words - word_idx

        return {
            'word_index': word_idx,
            'playback_time_ms': playback_time_ms,
            'words_remaining': words_remaining,
            'current_word': self.position_tracker.get_current_word()
        }

    def get_current_word_from_audio_bytes(self, bytes_played: int) -> int:
        """
        Map audio bytes played to word position using checkpoints.

        Args:
            bytes_played: Number of audio bytes actually played

        Returns:
            Current word index being spoken
        """
        if not self.text_to_audio_checkpoints:
            return 0

        # Find which text checkpoint corresponds to bytes_played
        # Checkpoints: [(char_count, audio_bytes)]
        # Find the highest checkpoint where audio_bytes <= bytes_played

        current_char_pos = 0
        for char_count, audio_bytes in self.text_to_audio_checkpoints:
            if audio_bytes <= bytes_played:
                current_char_pos = char_count
            else:
                break

        # Convert character position to word position
        text_up_to_pos = self.total_text_sent[:current_char_pos]
        word_count = len(text_up_to_pos.split())

        return word_count

    def estimate_buffer_exhaustion(self, bytes_actually_played: int = None) -> float:
        """
        Estimate time until text buffer will be exhausted.

        Args:
            bytes_actually_played: Actual bytes played (if available from audio player)

        Returns:
            Seconds until buffer runs out
        """
        if bytes_actually_played is not None:
            # Use ACCURATE position based on actual playback
            # Calculate how much audio is QUEUED but not yet played
            bytes_queued_not_played = self.total_audio_bytes_sent - bytes_actually_played

            # Convert bytes to seconds (22050 Hz, 16-bit = 2 bytes per sample)
            seconds_remaining = bytes_queued_not_played / (22050 * 2)

            return max(0.0, seconds_remaining)
        else:
            # Fallback: use old position tracker estimation
            position = self.get_current_position()
            words_remaining = position['words_remaining']
            return self.position_tracker.estimate_buffer_exhaustion_time(words_remaining)

    async def stream_audio(self) -> AsyncGenerator[bytes, None]:
        """
        Stream audio output.

        Yields:
            Audio bytes
        """
        while self.is_active or not self.audio_output_queue.empty():
            try:
                audio = await asyncio.wait_for(self.audio_output_queue.get(), timeout=0.5)
                if audio is not None:
                    yield audio
            except asyncio.TimeoutError:
                # If not active and queue empty, we're done
                if not self.is_active and self.audio_output_queue.empty():
                    break
                # If receive task is done and queue empty, we're done
                if self.receive_task and self.receive_task.done() and self.audio_output_queue.empty():
                    break

    async def stop(self):
        """Stop the WebSocket session."""
        print("[WS-TTS] Stopping...")

        # Signal end of text
        await self.text_input_queue.put(None)

        # Wait for tasks with timeout
        tasks = [self.send_task, self.receive_task, self.keepalive_task]
        done, pending = await asyncio.wait(tasks, timeout=5.0)

        # Cancel any pending
        for task in pending:
            task.cancel()

        # Close WebSocket
        if self.websocket:
            try:
                await self.websocket.close()
            except:
                pass

        self.is_active = False
        print("[WS-TTS] Stopped")

    async def _send_loop(self):
        """Send text to WebSocket as it arrives."""
        try:
            text_count = 0
            accumulated = ""

            while True:
                # Get next text chunk
                text = await self.text_input_queue.get()

                if text is None:
                    # End signal - send EOS
                    print(f"[WS-SEND] Sending EOS. Total texts: {text_count}, {len(accumulated)} chars")
                    await self.websocket.send(json.dumps({"text": ""}))
                    break

                accumulated += text
                text_count += 1

                # Send text with flush to trigger immediate generation
                msg = {"text": text, "flush": True}
                await self.websocket.send(json.dumps(msg))


                # Removed other prints to avoid blocking event loop

        except Exception as e:
            print(f"[WS-SEND] Error: {e}")

    async def _receive_loop(self):
        """Receive audio from WebSocket and process alignment data."""
        try:
            audio_count = 0
            total_bytes = 0
            import time as time_module

            if self.playback_start_time is None:
                self.playback_start_time = time.time()

            async for message in self.websocket:
                data = json.loads(message)

                if data.get('audio'):
                    audio_bytes = base64.b64decode(data['audio'])
                    audio_count += 1
                    total_bytes += len(audio_bytes)

                    # Track total audio bytes sent (for position mapping)
                    self.total_audio_bytes_sent += len(audio_bytes)

                    # Update position tracker with audio bytes
                    self.position_tracker.update_playback_position(len(audio_bytes))

                    # Process alignment data if present
                    alignment = data.get('alignment')
                    if alignment:
                        # Extract text from alignment
                        chars = alignment.get('chars', [])
                        text_from_alignment = ''.join(chars)

                        # Add alignment data to tracker
                        self.position_tracker.add_alignment_data(alignment, text_from_alignment)

                        # Create checkpoint: map text length to audio bytes at THIS point
                        # This gives us accurate mapping of text → audio bytes
                        current_text_len = len(self.total_text_sent)
                        self.text_to_audio_checkpoints.append((current_text_len, self.total_audio_bytes_sent))

                    await self.audio_output_queue.put(audio_bytes)

                elif data.get('isFinal'):
                    print(f"[WS-RECV] isFinal. Total: {audio_count} chunks, {total_bytes} bytes")
                    self.is_active = False  # Signal that we're done receiving
                    break

        except Exception as e:
            print(f"[WS-RECV] Error: {e}")

    async def _keepalive_loop(self):
        """Send periodic keep-alive to prevent timeout."""
        try:
            last_text_time = time.time()

            while self.is_active:
                await asyncio.sleep(5.0)  # Check every 5 seconds

                if self.is_active:
                    # Only send keep-alive if no text has been sent recently
                    current_time = time.time()
                    time_since_text = current_time - last_text_time

                    # If idle for more than 10 seconds, send keep-alive
                    if time_since_text > 10.0:
                        msg = {"text": " ", "try_trigger_generation": False}
                        await self.websocket.send(json.dumps(msg))
                        # Don't print - it blocks the event loop!
                        last_text_time = current_time

        except Exception as e:
            print(f"[WS-KEEPALIVE] Error: {e}")
