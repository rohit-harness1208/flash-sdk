"""Simple test to verify filler interruption works correctly."""

import asyncio
import os
import sys
import pyaudio
from dotenv import load_dotenv

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from flash_sdk import FlashSDK

load_dotenv()


class AudioPlayer:
    """Real-time audio player."""

    def __init__(self):
        self.p = pyaudio.PyAudio()
        default_device = self.p.get_default_output_device_info()
        print(f"[AUDIO] Device: {default_device['name']}\n")

        import queue
        import threading
        self.audio_buffer = queue.Queue(maxsize=100)
        self.bytes_played = 0
        self.bytes_actually_played_realtime = 0
        self.is_playing = True
        self.playback_buffer = b''
        self.buffer_lock = threading.Lock()

        def audio_callback(in_data, frame_count, time_info, status):
            bytes_needed = frame_count * 2
            with self.buffer_lock:
                data = self.playback_buffer
                while len(data) < bytes_needed:
                    try:
                        chunk = self.audio_buffer.get_nowait()
                        data += chunk
                    except queue.Empty:
                        break
                output = data[:bytes_needed]
                self.playback_buffer = data[bytes_needed:]
                self.bytes_actually_played_realtime += len(output)
                if len(output) < bytes_needed:
                    output += b'\x00' * (bytes_needed - len(output))
                return (output, pyaudio.paContinue)

        self.stream = self.p.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=22050,
            output=True,
            frames_per_buffer=4096,
            stream_callback=audio_callback,
            output_device_index=default_device['index']
        )
        self.stream.start_stream()

    def play(self, audio_bytes: bytes):
        if audio_bytes and len(audio_bytes) > 0:
            try:
                self.audio_buffer.put(audio_bytes, block=False)
                self.bytes_played += len(audio_bytes)
            except Exception as e:
                print(f"[AUDIO-ERROR] {e}")

    def get_realtime_bytes_played(self) -> int:
        with self.buffer_lock:
            return self.bytes_actually_played_realtime

    async def play_async(self, audio_bytes: bytes):
        if audio_bytes and len(audio_bytes) > 0:
            await asyncio.to_thread(self.play, audio_bytes)

    def close(self):
        import time
        while not self.audio_buffer.empty():
            time.sleep(0.1)
        self.is_playing = False
        self.stream.stop_stream()
        self.stream.close()
        self.p.terminate()


def mock_tool_executor(params):
    """Mock tool with configurable delay."""
    import time
    delay = params.get("delay_seconds", 10)

    print(f"\n⏰ [TOOL] Starting execution (will take {delay}s)...")
    time.sleep(delay)
    print(f"✅ [TOOL] Execution complete!\n")

    return {
        "success": True,
        "result": {"data": "Mock tool result", "value": 42},
        "error": None
    }


async def main():
    # Initialize audio
    audio_player = AudioPlayer()

    # Initialize SDK
    sdk = FlashSDK(
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        elevenlabs_api_key=os.getenv("ELEVENLABS_API_KEY"),
        audio_player_callback=audio_player.get_realtime_bytes_played
    )

    # Add single test tool
    sdk.add_tool(
        name="test_tool",
        execute_fn=mock_tool_executor,
        summary="Test tool with configurable delay",
        description="""
        Mock tool for testing filler interruption.

        PARAMETER FORMAT: {"delay_seconds": 10}

        This tool simulates a database query or API call with controllable latency.
        """,
        instructions={
            "parser": "Generate parameters with delay_seconds",
            "context": "Mention analyzing data",
            "merger": "Present the results clearly"
        }
    )

    print("="*80)
    print("FILLER INTERRUPTION TEST - MID-LENGTH DELAY")
    print("="*80)
    print("\nWe'll ask a question that triggers the tool with a 7-second delay.")
    print("This tests interruption when FILLER-1 is actively playing!")
    print("\nExpected behavior:")
    print("  1. Intro plays immediately (~2s)")
    print("  2. FILLER-1 gets sent and starts playing (~2-6s)")
    print("  3. FILLER-2 gets generated and buffered (NOT sent yet)")
    print("  4. Tool completes at t=7s WHILE filler 1 is still playing")
    print("  5. Filler context closes → FILLER-1 stops mid-sentence")
    print("  6. Real data plays immediately, continuing from where filler stopped")
    print("="*80)

    # Test query with 7s delay - perfect for catching during FILLER-1 playback
    query = "What is the analysis result? (Use delay_seconds: 7)"

    print(f"\n📝 Query: {query}\n")
    print("🎙️  Audio transcript:\n")

    # Background audio playback
    audio_playback_queue = asyncio.Queue()

    async def audio_playback_worker():
        while True:
            try:
                audio_bytes = await audio_playback_queue.get()
                if audio_bytes is None:
                    break
                await audio_player.play_async(audio_bytes)
            except Exception as e:
                print(f"[AUDIO-ERROR] {e}")

    playback_task = asyncio.create_task(audio_playback_worker())

    try:
        async for chunk in sdk.stream_query_with_voice(query):
            if chunk.get('text'):
                print(chunk['text'], end='', flush=False)
            if chunk.get('audio'):
                await audio_playback_queue.put(chunk['audio'])

        print("\n\n" + "="*80)
        print("✅ Test complete!")
        print("="*80)

    except KeyboardInterrupt:
        print("\n\n⚠️  Test interrupted")

    finally:
        # Cleanup - ALWAYS runs even if stream hangs
        print("\n[CLEANUP] Stopping audio playback...")
        await audio_playback_queue.put(None)
        await playback_task
        audio_player.close()
        print("[CLEANUP] Done")

        # Print final summary of what was ACTUALLY spoken
        print("\n" + "="*80)
        print("📊 FINAL AUDIO SUMMARY - What you actually heard (in order):")
        print("="*80)

        # Access the ws_tts from the SDK's orchestrator
        ws_tts = sdk.voice_orchestrator.ws_tts if hasattr(sdk, 'voice_orchestrator') else None
        if ws_tts and hasattr(ws_tts, 'playback_sequence') and ws_tts.playback_sequence:
            # Use chronological playback sequence - shows EXACT order audio was played
            print("")
            current_context = None
            for context_id, text in ws_tts.playback_sequence:
                # Add context label when switching contexts
                if context_id != current_context:
                    current_context = context_id
                    if context_id != 'DEFAULT' and context_id:
                        print(f"\n[{context_id}]")
                print(text, end='')
            print()  # Final newline
        elif ws_tts and hasattr(ws_tts, 'actually_played_text') and ws_tts.actually_played_text:
            # Fallback to old grouped method
            default_text = ws_tts.actually_played_text.get('DEFAULT', '')
            parts = default_text.split('...')
            intro = parts[0] + '...' if len(parts) > 1 else default_text
            merger = '...'.join(parts[1:]).strip() if len(parts) > 1 else ''

            filler_text = ws_tts.interrupted_filler_text if hasattr(ws_tts, 'interrupted_filler_text') else ""
            if not filler_text:
                for context_id, text in ws_tts.actually_played_text.items():
                    if context_id != 'DEFAULT' and text.strip():
                        filler_text = text.strip()
                        break

            print(f"\n{intro}")
            if filler_text:
                print(f"{filler_text}")
            if merger:
                print(f"{merger}")

        elif ws_tts and hasattr(ws_tts, 'last_spoken_text'):
            # Fallback to synthesized text
            print("\n⚠️  Using synthesized text (playback tracking unavailable)")

            default_text = ws_tts.last_spoken_text.get('DEFAULT', '')
            parts = default_text.split('...')
            intro = parts[0] + '...' if len(parts) > 1 else default_text
            merger = '...'.join(parts[1:]).strip() if len(parts) > 1 else ''

            filler_text = ""
            for context_id, text in ws_tts.last_spoken_text.items():
                if context_id != 'DEFAULT' and text.strip():
                    filler_text = text.strip()
                    break

            print(f"\n{intro}")
            if filler_text:
                print(f"{filler_text}")
            if merger:
                print(f"{merger}")

        print("\n" + "="*80)


if __name__ == "__main__":
    asyncio.run(main())
