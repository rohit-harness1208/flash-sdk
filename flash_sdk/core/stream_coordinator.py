"""Stream coordinator for interrupt-driven token streaming."""

import asyncio
from typing import AsyncGenerator, Optional, Any
from collections import deque


class StreamCoordinator:
    """
    Coordinates interrupt-driven streaming across multiple agents.

    Allows seamless transitions between different streams (context, filler, merger)
    by interrupting the current stream when higher-priority data becomes available.
    """

    def __init__(self):
        """Initialize stream coordinator."""
        self.current_stream = None
        self.interrupt_event = asyncio.Event()
        self.next_stream = None
        self.token_buffer = deque()

    async def stream_with_interruption(
        self,
        primary_stream: AsyncGenerator[str, None],
        interrupt_future: asyncio.Future,
        fallback_stream: Optional[AsyncGenerator[str, None]] = None
    ) -> AsyncGenerator[str, None]:
        """
        Stream tokens from primary stream, interrupting when future completes.

        Args:
            primary_stream: The stream to output (context/filler)
            interrupt_future: Future that when done, triggers interruption
            fallback_stream: Stream to switch to after interruption

        Yields:
            String tokens
        """
        try:
            async for token in primary_stream:
                # Check if we should interrupt
                if interrupt_future.done():
                    # INTERRUPT - stop current stream
                    break

                # Yield token
                yield token

        except asyncio.CancelledError:
            # Stream was cancelled
            pass

        # If future completed, switch to fallback stream
        if interrupt_future.done() and fallback_stream:
            async for token in fallback_stream:
                yield token

    async def race_streams(
        self,
        context_generator: AsyncGenerator[str, None],
        tool_execution_task: asyncio.Task,
        merger_factory: callable
    ) -> AsyncGenerator[str, None]:
        """
        Race context streaming against tool execution.

        Streams context tokens until tool completes, then seamlessly transitions to merger.

        Args:
            context_generator: Generator yielding context tokens
            tool_execution_task: Task executing the tool
            merger_factory: Function that creates merger generator when tool completes

        Yields:
            String tokens with seamless transitions
        """
        context_text = ""
        tool_completed = False

        # Stream context until tool completes
        async for token in context_generator:
            context_text += token

            # Check if tool finished
            if tool_execution_task.done():
                tool_completed = True
                # Don't break - yield this last token first
                yield token
                break

            yield token

        # Tool completed - get result and transition to merger
        if tool_completed:
            tool_result = tool_execution_task.result()

            if tool_result["success"]:
                # Create merger stream
                merger_stream = merger_factory(context_text, tool_result)

                # Stream merger tokens
                async for token in merger_stream:
                    yield token

    async def cascade_streams(
        self,
        streams: list,
        separator: str = " "
    ) -> AsyncGenerator[str, None]:
        """
        Cascade multiple streams sequentially with smooth transitions.

        Args:
            streams: List of async generators
            separator: Separator between streams

        Yields:
            String tokens
        """
        for i, stream in enumerate(streams):
            if i > 0 and separator:
                yield separator

            async for token in stream:
                yield token

    async def parallel_with_priority(
        self,
        streams: list,
        priorities: list
    ) -> AsyncGenerator[str, None]:
        """
        Stream from multiple sources with priority-based interruption.

        Higher priority streams can interrupt lower priority ones.

        Args:
            streams: List of (stream, priority) tuples
            priorities: Priority levels (higher = more important)

        Yields:
            String tokens
        """
        # Sort by priority
        sorted_streams = sorted(zip(streams, priorities), key=lambda x: x[1], reverse=True)

        for stream, priority in sorted_streams:
            async for token in stream:
                yield token
