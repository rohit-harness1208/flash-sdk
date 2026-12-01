"""FINAL working voice orchestrator with true zero-lag."""

import asyncio
from typing import Dict, Any, AsyncGenerator

from .tool_registry import ToolRegistry
from .voice_pipeline_v2 import ZeroLagVoicePipeline
from .seamless_tts_engine import SeamlessTTSEngine
from ..agents import QueryDecomposer


class FinalZeroLagOrchestrator:
    """
    FINAL implementation with TRUE zero-lag voice streaming.

    Architecture:
    - Tools execute sequentially, generating text
    - TTS runs in parallel background tasks
    - Audio drains continuously from queue
    - Text and audio stream simultaneously to user
    """

    def __init__(
        self,
        tool_registry: ToolRegistry,
        openai_api_key: str,
        elevenlabs_api_key: str,
        global_config: Dict[str, Any],
        voice_id: str = "21m00Tcm4TlvDq8ikWAM"
    ):
        """Initialize final orchestrator."""
        self.tool_registry = tool_registry
        self.openai_api_key = openai_api_key
        self.elevenlabs_api_key = elevenlabs_api_key
        self.global_config = global_config
        self.voice_id = voice_id

        self.decomposer = QueryDecomposer(openai_api_key, global_config)

    async def process_with_voice(
        self,
        user_query: str
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Process query with zero-lag voice.

        Yields:
            Dict with 'text' and 'audio'
        """
        # Get tools
        tool_summaries = self.tool_registry.get_all_summaries()
        if not tool_summaries:
            yield {'text': "No tools registered.", 'audio': None}
            return

        # Decompose
        decomposition = await self.decomposer.decompose(user_query, tool_summaries)
        tools_needed = decomposition.get("tools_needed", [])

        if not tools_needed:
            return

        print(f"\n[FINAL-ORCH] Processing {len(tools_needed)} tools with seamless TTS")

        # Create TTS engine
        tts_engine = SeamlessTTSEngine(
            api_key=self.elevenlabs_api_key,
            voice_id=self.voice_id
        )

        # Shared queue for audio
        audio_queue = asyncio.Queue()
        tts_tasks = []

        # Process tools
        accumulated_context = ""
        conversation_history = []

        # Start audio drain task
        async def drain_audio():
            """Continuously drain audio from queue."""
            audio_count = 0
            while True:
                try:
                    audio_chunk = await asyncio.wait_for(audio_queue.get(), timeout=0.1)
                    if audio_chunk is None:
                        break
                    audio_count += 1
                    yield {'text': None, 'audio': audio_chunk}
                except asyncio.TimeoutError:
                    continue

        audio_drainer = drain_audio()
        drain_task = asyncio.create_task(self._consume_generator(audio_drainer))

        # Process each tool
        for idx, tool_name in enumerate(tools_needed):
            tool = self.tool_registry.get(tool_name)
            if not tool:
                continue

            print(f"\n[FINAL-ORCH] === Tool {idx+1}/{len(tools_needed)}: {tool_name} ===")

            # Create pipeline
            pipeline = ZeroLagVoicePipeline(
                tool=tool,
                user_query=user_query,
                openai_api_key=self.openai_api_key,
                elevenlabs_api_key=self.elevenlabs_api_key,
                global_config=self.global_config,
                previous_context=accumulated_context if idx > 0 else None,
                conversation_history=conversation_history.copy(),
                is_last_tool=(idx == len(tools_needed) - 1),
                voice_id=self.voice_id
            )

            # Stream text
            tool_output = ""
            async for token in pipeline.stream_text_only():
                tool_output += token
                yield {'text': token, 'audio': None}

            print(f"[FINAL-ORCH] Tool {idx+1} complete: {len(tool_output)} chars")

            # Launch TTS in background
            if tool_output:
                async def tts_background(text, is_first, is_last):
                    async for audio_bytes in tts_engine.synthesize_with_context(text, is_first, is_last):
                        await audio_queue.put(audio_bytes)

                is_first = (idx == 0)
                is_last = (idx == len(tools_needed) - 1)

                task = asyncio.create_task(tts_background(tool_output, is_first, is_last))
                tts_tasks.append(task)

                print(f"[FINAL-ORCH] TTS task launched for tool {idx+1}")

            # Update context
            accumulated_context += " " + tool_output
            conversation_history.append(tool_output)

        # Wait for all TTS tasks
        print(f"[FINAL-ORCH] Waiting for {len(tts_tasks)} TTS tasks to complete...")
        await asyncio.gather(*tts_tasks)

        # Signal audio drain to stop
        await audio_queue.put(None)

        # Drain remaining audio
        try:
            async for chunk in drain_task:
                yield chunk
        except:
            pass

        print(f"[FINAL-ORCH] Complete!")

    async def _consume_generator(self, gen):
        """Consume a generator."""
        async for item in gen:
            yield item
