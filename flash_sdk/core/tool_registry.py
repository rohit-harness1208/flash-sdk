"""Tool registry for managing registered tools."""

from typing import Dict, List, Optional
from .base_tool import BaseTool


class ToolRegistry:
    """
    Central registry for all registered tools.

    Manages tool registration, retrieval, and metadata.
    """

    def __init__(self):
        """Initialize empty tool registry."""
        self._tools: Dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        """
        Register a tool in the registry.

        Args:
            tool: BaseTool instance to register

        Raises:
            ValueError: If tool name already exists
        """
        if tool.name in self._tools:
            raise ValueError(f"Tool '{tool.name}' already registered")

        self._tools[tool.name] = tool

    def get(self, name: str) -> Optional[BaseTool]:
        """
        Get a tool by name.

        Args:
            name: Tool name

        Returns:
            BaseTool instance or None if not found
        """
        return self._tools.get(name)

    def get_all_tools(self) -> List[BaseTool]:
        """
        Get all registered tools.

        Returns:
            List of all BaseTool instances
        """
        return list(self._tools.values())

    def get_all_summaries(self) -> Dict[str, str]:
        """
        Get summaries for all registered tools.

        Returns:
            Dictionary mapping tool name to summary string
        """
        return {name: tool.get_summary() for name, tool in self._tools.items()}

    def get_tool_count(self) -> int:
        """
        Get number of registered tools.

        Returns:
            Count of registered tools
        """
        return len(self._tools)

    def tool_exists(self, name: str) -> bool:
        """
        Check if a tool exists.

        Args:
            name: Tool name

        Returns:
            True if tool exists, False otherwise
        """
        return name in self._tools

    def clear(self) -> None:
        """Clear all registered tools."""
        self._tools.clear()
