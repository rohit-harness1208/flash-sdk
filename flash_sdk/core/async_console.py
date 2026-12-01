"""Non-blocking async console output to prevent event loop blocking."""

import asyncio
import sys
from collections import deque


class AsyncConsole:
    """
    Non-blocking console output system.

    Prevents print() from blocking the async event loop during audio playback.
    """

    def __init__(self, buffer_size: int = 100):
        """
        Initialize async console.

        Args:
            buffer_size: Maximum buffer size before forcing flush
        """
        self.output_queue = asyncio.Queue()
        self.print_task = None
        self.is_active = False

    async def start(self):
        """Start the background print task."""
        self.is_active = True
        self.print_task = asyncio.create_task(self._print_loop())

    async def stop(self):
        """Stop the background print task."""
        self.is_active = False
        await self.output_queue.put(None)

        if self.print_task and not self.print_task.done():
            try:
                await asyncio.wait_for(self.print_task, timeout=1.0)
            except asyncio.TimeoutError:
                self.print_task.cancel()

    async def print(self, text: str, end: str = '', flush: bool = False):
        """
        Non-blocking print.

        Args:
            text: Text to print
            end: End character
            flush: Whether to flush
        """
        if self.is_active:
            await self.output_queue.put((text, end, flush))

    async def _print_loop(self):
        """Background loop for printing."""
        try:
            while True:
                item = await self.output_queue.get()

                if item is None:
                    break

                text, end, flush = item

                # Use asyncio.to_thread to make print non-blocking
                await asyncio.to_thread(self._do_print, text, end, flush)

        except Exception as e:
            print(f"[ASYNC-CONSOLE] Error: {e}")

    @staticmethod
    def _do_print(text: str, end: str, flush: bool):
        """Actually do the print in a thread."""
        print(text, end=end, flush=flush)


# Global instance
_console = None


async def get_console() -> AsyncConsole:
    """Get or create global async console."""
    global _console
    if _console is None:
        _console = AsyncConsole()
        await _console.start()
    return _console


async def aprint(text: str, end: str = '\n', flush: bool = False):
    """
    Async print that doesn't block event loop.

    Args:
        text: Text to print
        end: End character
        flush: Whether to flush
    """
    console = await get_console()
    await console.print(text, end, flush)
