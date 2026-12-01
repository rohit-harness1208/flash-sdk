"""Prompt builder for merging base prompts with user customizations."""

from typing import Dict, Any, List


class PromptBuilder:
    """
    Builds final prompts by merging base prompts with global and tool-specific instructions.

    Priority:
    1. Base finetuned prompt (SDK defaults)
    2. Global agent configuration
    3. Tool-specific instructions
    """

    @staticmethod
    def build_prompt(
        base_prompt: str,
        global_config: Dict[str, Any],
        tool_instructions: str = None,
        **kwargs
    ) -> str:
        """
        Build a complete prompt from components.

        Args:
            base_prompt: Base finetuned prompt template
            global_config: Global agent configuration (personality, guardrails, tone)
            tool_instructions: Optional tool-specific instructions
            **kwargs: Additional variables to format into the prompt

        Returns:
            Complete formatted prompt
        """
        sections = []

        # Start with base prompt (with variables filled in)
        formatted_base = base_prompt.format(**kwargs)
        sections.append(formatted_base)

        # Add global agent personality if provided
        personality = global_config.get("personality")
        if personality:
            sections.append(f"\nAGENT PERSONALITY:\n{personality}")

        # Add global guardrails if provided
        guardrails = global_config.get("guardrails", [])
        if guardrails:
            guardrails_text = "\n".join(f"- {g}" for g in guardrails)
            sections.append(f"\nGUARDRAILS:\n{guardrails_text}")

        # Add global tone if provided
        tone = global_config.get("tone")
        if tone:
            sections.append(f"\nTONE: {tone}")

        # Add tool-specific instructions if provided
        if tool_instructions:
            sections.append(f"\nTOOL-SPECIFIC INSTRUCTIONS:\n{tool_instructions}")

        return "\n".join(sections)

    @staticmethod
    def format_tool_summaries(tool_summaries: Dict[str, str]) -> str:
        """
        Format tool summaries for display in prompts.

        Args:
            tool_summaries: Dictionary mapping tool name to summary

        Returns:
            Formatted string with all tool summaries
        """
        if not tool_summaries:
            return "No tools available."

        formatted = []
        for tool_name, summary in tool_summaries.items():
            formatted.append(f"Tool: {tool_name}\n{summary}")

        return "\n\n".join(formatted)

    @staticmethod
    def build_decomposer_prompt(
        base_prompt: str,
        global_config: Dict[str, Any],
        tool_summaries: Dict[str, str]
    ) -> str:
        """
        Build query decomposer prompt.

        Args:
            base_prompt: Base decomposer prompt
            global_config: Global agent configuration
            tool_summaries: All available tool summaries

        Returns:
            Complete decomposer prompt
        """
        formatted_summaries = PromptBuilder.format_tool_summaries(tool_summaries)

        return PromptBuilder.build_prompt(
            base_prompt=base_prompt,
            global_config=global_config,
            tool_summaries=formatted_summaries
        )

    @staticmethod
    def build_context_prompt(
        base_prompt: str,
        global_config: Dict[str, Any],
        data_summary: str,
        tool_instructions: str = None
    ) -> str:
        """
        Build context generator prompt.

        Args:
            base_prompt: Base context prompt
            global_config: Global agent configuration
            data_summary: Tool data summary
            tool_instructions: Tool-specific context instructions

        Returns:
            Complete context generator prompt
        """
        return PromptBuilder.build_prompt(
            base_prompt=base_prompt,
            global_config=global_config,
            tool_instructions=tool_instructions,
            data_summary=data_summary
        )

    @staticmethod
    def build_parser_prompt(
        base_prompt: str,
        global_config: Dict[str, Any],
        data_summary: str,
        tool_description: str,
        tool_instructions: str = None
    ) -> str:
        """
        Build query parser prompt.

        Args:
            base_prompt: Base parser prompt
            global_config: Global agent configuration
            data_summary: Tool data summary
            tool_description: Tool description and capabilities
            tool_instructions: Tool-specific parser instructions

        Returns:
            Complete parser prompt
        """
        return PromptBuilder.build_prompt(
            base_prompt=base_prompt,
            global_config=global_config,
            tool_instructions=tool_instructions,
            data_summary=data_summary,
            tool_description=tool_description
        )

    @staticmethod
    def build_merger_prompt(
        base_prompt: str,
        global_config: Dict[str, Any],
        incomplete_text: str,
        data: str,
        tool_instructions: str = None
    ) -> str:
        """
        Build response merger prompt.

        Args:
            base_prompt: Base merger prompt
            global_config: Global agent configuration
            incomplete_text: Previous incomplete text
            data: Tool result data
            tool_instructions: Tool-specific merger instructions

        Returns:
            Complete merger prompt
        """
        return PromptBuilder.build_prompt(
            base_prompt=base_prompt,
            global_config=global_config,
            tool_instructions=tool_instructions,
            incomplete_text=incomplete_text,
            data=data
        )
