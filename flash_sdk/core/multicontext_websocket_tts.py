"""Multi-Context WebSocket TTS for ElevenLabs - PROPER implementation with context management."""

import asyncio
import base64
import json
import time
import websockets
from typing import AsyncGenerator, Optional, Dict, Any, Set, List
from collections import defaultdict


class MultiContextWebSocketTTS:
    """
    ElevenLabs Multi-Context WebSocket TTS.

    Each filler/text chunk gets its own context_id, allowing us to:
    1. Send fillers independently
    2. Close specific contexts to stop them from playing
    3. Track which context is currently playing
    """

    def __init__(self, api_key: str, voice_id: str, model_id: str = "eleven_turbo_v2_5"):
        """Initialize multi-context WebSocket TTS."""
        self.api_key = api_key
        self.voice_id = voice_id
        self.model_id = model_id
        # CRITICAL: output_format MUST be in query params, not BOS message!
        self.ws_url = f"wss://api.elevenlabs.io/v1/text-to-speech/{voice_id}/multi-stream-input?model_id={model_id}&output_format=pcm_22050"

        self.websocket = None
        self.is_active = False

        # Context management
        self.active_contexts: Set[str] = set()
        self.context_text: Dict[str, str] = {}  # context_id -> text sent to it
        self.context_audio_bytes: Dict[str, int] = defaultdict(int)  # context_id -> total audio bytes
        self.context_alignment: Dict[str, Dict] = {}  # context_id -> alignment data

        # Track what was ACTUALLY spoken (played through speakers)
        self.last_spoken_text: Dict[str, str] = {}  # context_id -> text from alignment data (synthesis)
        self.actually_played_text: Dict[str, str] = {}  # context_id -> text that was ACTUALLY played
        self.context_audio_queue: List[tuple] = []  # Queue of (context_id, audio_bytes, text_chunk) tuples
        self.completed_contexts: Set[str] = set()  # Track which contexts received isFinal
        self.interrupted_filler_text: str = ""  # Track the ACTUAL filler text at moment of interruption
        self.playback_sequence: List[tuple] = []  # Track (context_id, text) in CHRONOLOGICAL order

        # PRECISE BYTE-TO-TEXT MAPPING (for millisecond-accurate tracking)
        # Maps audio byte positions to exact characters using alignment data
        self.context_byte_to_char_map: Dict[str, List[tuple]] = {}  # context_id -> [(byte_start, byte_end, char_index, char)]
        self.context_cumulative_bytes: Dict[str, int] = defaultdict(int)  # context_id -> running total of bytes
        self.context_cumulative_text: Dict[str, str] = {}  # context_id -> running text from alignment

        # GLOBAL byte-to-text mapping across ALL contexts
        self.global_byte_to_text_map: List[tuple] = []  # [(byte_start, byte_end, context_id, char)]

        # Global tracking
        self.total_audio_bytes_sent = 0
        self.text_to_audio_checkpoints = []  # [(char_count, audio_bytes)]

        # Queues
        self.text_input_queue = asyncio.Queue()
        self.audio_output_queue = asyncio.Queue()

        # Background tasks
        self.send_task = None
        self.receive_task = None

        # Playback tracking
        self.playback_start_time = None

    async def start(self):
        """Start the WebSocket session."""
        print("[MULTI-WS-TTS] Connecting to WebSocket...")

        self.websocket = await websockets.connect(
            self.ws_url,
            additional_headers={"xi-api-key": self.api_key}
        )

        print("[MULTI-WS-TTS] Connected!")

        # Send BOS (Beginning of Stream) with multi-context settings
        # output_format is in URL query params, NOT here!
        bos = {
            "text": " ",
            "voice_settings": {"stability": 0.5, "similarity_boost": 0.75},
            "generation_config": {"chunk_length_schedule": [50, 90, 120, 150]},
        }

        await self.websocket.send(json.dumps(bos))
        print("[MULTI-WS-TTS] BOS sent")

        self.is_active = True

        # Start background tasks
        self.send_task = asyncio.create_task(self._send_loop())
        self.receive_task = asyncio.create_task(self._receive_loop())

        print("[MULTI-WS-TTS] All tasks started")

    async def send_text_to_context(self, context_id: str, text: str, flush: bool = False):
        """
        Send text to a specific context.

        Args:
            context_id: Unique context identifier (empty string = default context)
            text: Text to synthesize
            flush: Whether to flush (force generate) immediately
        """
        if not self.is_active:
            return

        # CRITICAL: Initialize context FIRST if it's a new named context!
        if context_id and context_id not in self.active_contexts:
            # Send initialization message with voice_settings
            init_msg = {
                "text": " ",
                "context_id": context_id,
                "voice_settings": {"stability": 0.5, "similarity_boost": 0.75},
                "generation_config": {"chunk_length_schedule": [50, 90, 120, 150]},
            }
            await self.text_input_queue.put(init_msg)
            print(f"[MULTI-WS-TTS] INITIALIZED context '{context_id}'")
            self.active_contexts.add(context_id)
            self.context_text[context_id] = ""

        # Track this context
        if context_id:
            self.active_contexts.add(context_id)

        # Store text for this context
        if context_id not in self.context_text:
            self.context_text[context_id] = ""
        self.context_text[context_id] += text

        # Queue the message
        msg = {
            "text": text,
            "flush": flush
        }
        # Only add context_id if it's not empty (default context)
        if context_id:
            msg["context_id"] = context_id

        await self.text_input_queue.put(msg)
        # print(f"[MULTI-WS-TTS] Queued text for context '{context_id}': {len(text)} chars, flush={flush}")

    async def close_context(self, context_id: str):
        """
        Close a specific context, stopping any queued audio for it.

        This is THE KEY FEATURE - we can stop a filler that's queued but not yet playing!
        """
        if context_id not in self.active_contexts:
            return

        close_msg = {
            "context_id": context_id,
            "close_context": True
        }

        # Send directly to websocket (bypass queue for immediate effect)
        if self.websocket and self.is_active:
            await self.websocket.send(json.dumps(close_msg))
            print(f"[MULTI-WS-TTS] CLOSED context '{context_id}' - audio stopped!")

        self.active_contexts.discard(context_id)

    async def finalize_default_context(self):
        """
        Finalize the DEFAULT context - tells ElevenLabs no more text will be sent.
        This triggers the isFinal message.
        """
        # Send empty text with flush to DEFAULT context (context_id = None)
        finalize_msg = {
            "text": " ",  # Small space to ensure processing
            "flush": True
        }
        await self.text_input_queue.put(finalize_msg)
        print(f"[MULTI-WS-TTS] FINALIZED DEFAULT context - waiting for isFinal...")

    async def flush_context(self, context_id: str):
        """Flush a specific context to force generation."""
        if context_id not in self.active_contexts:
            return

        flush_msg = {
            "context_id": context_id,
            "flush": True
        }
        await self.text_input_queue.put(flush_msg)

    def get_context_audio_bytes(self, context_id: str) -> int:
        """Get total audio bytes generated for a context."""
        return self.context_audio_bytes.get(context_id, 0)

    def get_last_spoken_text_for_context(self, context_id: str) -> str:
        """
        Get the ACTUAL text that was spoken for a context based on alignment data.
        This is the REAL text that was heard, not just what was sent!
        """
        return self.last_spoken_text.get(context_id, "")

    def get_accurate_playback_sequence(self, total_bytes_played: int) -> List[tuple]:
        """
        Get the ACCURATE playback sequence based on actual bytes played.
        Uses precise GLOBAL byte-to-char mapping from alignment data.

        Args:
            total_bytes_played: Total audio bytes played across ALL contexts

        Returns:
            List of (context_id, text) tuples in chronological order showing ONLY what was actually heard
        """
        if not self.global_byte_to_text_map:
            # No mapping available - return full playback sequence
            return self.playback_sequence

        # Get all characters whose audio was played
        # The global map has entries sorted by global byte position
        current_context = None
        current_text = ""
        accurate_sequence = []

        for byte_start_global, byte_end_global, context_id, char in self.global_byte_to_text_map:
            # Only include characters whose audio has been played
            if byte_start_global < total_bytes_played:
                # Check if we switched contexts
                if context_id != current_context:
                    # Save previous context's text
                    if current_context is not None and current_text:
                        accurate_sequence.append((current_context, current_text))
                    # Start new context
                    current_context = context_id
                    current_text = char
                else:
                    # Same context, append character
                    current_text += char
            else:
                # This character's audio hasn't been played yet - stop
                break

        # Add the last context
        if current_context is not None and current_text:
            accurate_sequence.append((current_context, current_text))

        return accurate_sequence

    def get_text_from_bytes_played(self, context_id: str, bytes_played: int) -> str:
        """
        Get the EXACT text that was played based on audio bytes.
        Uses precise byte-to-character mapping from alignment data.

        Args:
            context_id: Context identifier
            bytes_played: Number of audio bytes that have been played

        Returns:
            Exact text corresponding to the bytes played
        """
        if context_id not in self.context_byte_to_char_map:
            # No mapping available - fall back to alignment-based text
            return self.last_spoken_text.get(context_id, "")

        # Find all characters whose byte ranges are BEFORE bytes_played
        played_chars = []
        for byte_start, byte_end, char_index, char in self.context_byte_to_char_map[context_id]:
            # Include character if its audio has been played
            # Use byte_start to be conservative (char starts playing when byte_start is reached)
            if byte_start < bytes_played:
                played_chars.append((char_index, char))
            else:
                break  # Stop once we hit unplayed audio

        # Sort by character index and join
        played_chars.sort(key=lambda x: x[0])
        return ''.join([char for _, char in played_chars])

    def is_context_complete(self, context_id: str) -> bool:
        """Check if a context has received its isFinal message."""
        return context_id in self.completed_contexts

    def get_current_word_from_audio_bytes(self, bytes_played: int) -> int:
        """
        Map audio bytes played to word position.

        Args:
            bytes_played: Number of audio bytes actually played

        Returns:
            Current word index being spoken
        """
        # Simple approximation: ~300ms per word, 22050Hz * 2 bytes = 44100 bytes/sec
        # So ~13230 bytes per word
        bytes_per_word = 13230
        return int(bytes_played / bytes_per_word)

    def estimate_buffer_exhaustion(self, bytes_actually_played: int = None) -> float:
        """
        Estimate time until audio buffer runs out.

        Args:
            bytes_actually_played: Actual bytes played by audio player

        Returns:
            Seconds until buffer exhausted
        """
        if bytes_actually_played is not None:
            bytes_queued = self.total_audio_bytes_sent - bytes_actually_played
            seconds_remaining = bytes_queued / (22050 * 2)  # 22050 Hz, 16-bit
            return max(0.0, seconds_remaining)
        else:
            return 0.0

    async def stop(self):
        """Stop the WebSocket session."""
        print("[MULTI-WS-TTS] Stopping...")
        self.is_active = False

        # Cancel tasks
        if self.send_task:
            self.send_task.cancel()
        if self.receive_task:
            self.receive_task.cancel()

        # Close all contexts
        for context_id in list(self.active_contexts):
            try:
                await self.close_context(context_id)
            except:
                pass

        # Close WebSocket
        if self.websocket:
            try:
                await self.websocket.close()
            except:
                pass

        self.is_active = False
        print("[MULTI-WS-TTS] Stopped")

    async def _send_loop(self):
        """Send messages to WebSocket as they arrive."""
        try:
            while self.is_active:
                msg = await self.text_input_queue.get()

                if msg is None:
                    # Send close_socket to properly terminate
                    print("[MULTI-WS-SEND] Sending close_socket (EOS)")
                    await self.websocket.send(json.dumps({"close_socket": True}))
                    break

                # Handle both dict (context messages) and string (legacy text)
                if isinstance(msg, str):
                    # Legacy mode: plain text without context_id
                    # Send to default context with flush
                    msg = {"text": msg, "flush": True}

                # Log what we're sending (truncate text for readability)
                if isinstance(msg, dict):
                    if msg.get('text'):
                        text_preview = msg['text'][:50] + '...' if len(msg.get('text', '')) > 50 else msg.get('text', '')
                        context = msg.get('context_id', 'DEFAULT')
                        flush = msg.get('flush', False)
                        print(f"[MULTI-WS-SEND] Sending to '{context}': \"{text_preview}\" (flush={flush})")
                    elif msg.get('close_context'):
                        print(f"[MULTI-WS-SEND] Closing context '{msg.get('context_id')}'")

                await self.websocket.send(json.dumps(msg))

        except asyncio.CancelledError:
            pass
        except Exception as e:
            print(f"[MULTI-WS-SEND] Error: {e}")

    async def _receive_loop(self):
        """Receive audio chunks from WebSocket."""
        try:
            audio_count = 0
            total_bytes = 0

            if self.playback_start_time is None:
                self.playback_start_time = time.time()

            async for message in self.websocket:
                data = json.loads(message)

                # DEBUG: Print what we receive
                if data.get('audio'):
                    print(f"[MULTI-WS-RECV] Received audio chunk for context '{data.get('contextId', 'unknown')}'")
                elif data.get('error'):
                    print(f"[MULTI-WS-ERROR] {data.get('error')}")
                else:
                    print(f"[MULTI-WS-RECV] Received: {list(data.keys())}")

                if data.get('audio'):
                    # Decode audio
                    audio_bytes = base64.b64decode(data['audio'])
                    audio_count += 1
                    total_bytes += len(audio_bytes)

                    # Track which context this audio belongs to
                    # Normalize context_id - 'None' string becomes 'DEFAULT'
                    raw_context_id = data.get('contextId')
                    if raw_context_id is None or raw_context_id == 'None' or raw_context_id == '':
                        context_id = 'DEFAULT'
                    else:
                        context_id = raw_context_id

                    self.context_audio_bytes[context_id] += len(audio_bytes)
                    self.total_audio_bytes_sent += len(audio_bytes)

                    # Process alignment data if present - THIS TELLS US WHAT TEXT IS BEING SPOKEN!
                    alignment = data.get('alignment') or data.get('normalizedAlignment')
                    text_chunk = ""
                    if alignment:
                        self.context_alignment[context_id] = alignment

                        # Extract and log the text being synthesized RIGHT NOW
                        chars = alignment.get('chars', [])
                        char_start_times_ms = alignment.get('charStartTimesMs', [])
                        char_durations_ms = alignment.get('charDurationsMs', [])

                        if chars:
                            text_chunk = ''.join(chars)

                            # Track text that was SYNTHESIZED (not necessarily played yet!)
                            if context_id not in self.last_spoken_text:
                                self.last_spoken_text[context_id] = ""
                            self.last_spoken_text[context_id] += text_chunk

                            # BUILD PRECISE BYTE-TO-CHAR MAPPING
                            # This allows us to map audio bytes played back to exact characters
                            if context_id not in self.context_byte_to_char_map:
                                self.context_byte_to_char_map[context_id] = []
                            if context_id not in self.context_cumulative_text:
                                self.context_cumulative_text[context_id] = ""

                            # Get byte position for this audio chunk
                            byte_start = self.context_cumulative_bytes[context_id]
                            byte_end = byte_start + len(audio_bytes)

                            # Map each character to its byte range
                            # ElevenLabs outputs PCM 16-bit mono at 22050 Hz
                            # bytes_per_second = 22050 * 2 = 44100
                            bytes_per_ms = 44.1

                            char_index_offset = len(self.context_cumulative_text[context_id])

                            for i, char in enumerate(chars):
                                if i < len(char_start_times_ms) and i < len(char_durations_ms):
                                    char_start_ms = char_start_times_ms[i]
                                    char_duration_ms = char_durations_ms[i]

                                    # Calculate byte positions for this character WITHIN this context
                                    char_byte_start_local = byte_start + int(char_start_ms * bytes_per_ms)
                                    char_byte_end_local = char_byte_start_local + int(char_duration_ms * bytes_per_ms)

                                    # Calculate GLOBAL byte positions (across all contexts)
                                    # Use total_audio_bytes_sent as the global offset
                                    global_byte_offset = self.total_audio_bytes_sent - len(audio_bytes)
                                    char_byte_start_global = global_byte_offset + int(char_start_ms * bytes_per_ms)
                                    char_byte_end_global = char_byte_start_global + int(char_duration_ms * bytes_per_ms)

                                    char_global_index = char_index_offset + i

                                    # Store in context-specific map (for context-level queries)
                                    self.context_byte_to_char_map[context_id].append((
                                        char_byte_start_local,
                                        char_byte_end_local,
                                        char_global_index,
                                        char
                                    ))

                                    # Store in GLOBAL map (for total bytes played queries)
                                    self.global_byte_to_text_map.append((
                                        char_byte_start_global,
                                        char_byte_end_global,
                                        context_id,
                                        char
                                    ))

                            # Update cumulative tracking
                            self.context_cumulative_text[context_id] += text_chunk
                            self.context_cumulative_bytes[context_id] = byte_end

                            # Only log meaningful text (not just spaces)
                            if text_chunk.strip():
                                print(f"🔊 [NOW PLAYING] Context '{context_id}': \"{text_chunk.strip()}\"")

                    # Send to audio output WITH text chunk metadata
                    # This allows us to track what text was ACTUALLY played!
                    await self.audio_output_queue.put({
                        'audio': audio_bytes,
                        'context_id': context_id,
                        'text': text_chunk
                    })

                elif data.get('isFinal'):
                    raw_context_id = data.get('contextId')
                    if raw_context_id is None or raw_context_id == 'None' or raw_context_id == '':
                        context_id = 'DEFAULT'
                    else:
                        context_id = raw_context_id
                    print(f"[MULTI-WS-RECV] Context '{context_id}' complete")
                    self.active_contexts.discard(context_id)
                    self.completed_contexts.add(context_id)

        except Exception as e:
            print(f"[MULTI-WS-RECV] Error: {e}")

        # WebSocket closed - mark as inactive so stream_audio can exit
        self.is_active = False
        print("[MULTI-WS-RECV] WebSocket closed, stopping...")

    async def stream_audio(self) -> AsyncGenerator[bytes, None]:
        """Stream audio output."""
        while self.is_active or not self.audio_output_queue.empty():
            try:
                item = await asyncio.wait_for(self.audio_output_queue.get(), timeout=0.5)
                if item is not None:
                    # Extract audio and metadata
                    if isinstance(item, dict):
                        audio = item['audio']
                        context_id = item.get('context_id', 'DEFAULT')
                        text = item.get('text', '')

                        # Track what was ACTUALLY played to speakers
                        if text:
                            if context_id not in self.actually_played_text:
                                self.actually_played_text[context_id] = ""
                            self.actually_played_text[context_id] += text

                            # Track chronological playback sequence
                            self.playback_sequence.append((context_id, text))
                    else:
                        # Legacy: just audio bytes
                        audio = item

                    yield audio
            except asyncio.TimeoutError:
                if not self.is_active:
                    break
