"""Response merger agent - seamlessly merges context with tool results."""

from typing import Dict, Any
from openai import AsyncOpenAI
import json

from ..core.prompt_builder import PromptBuilder
from ..prompts import RESPONSE_MERGER_PROMPT


class ResponseMerger:
    """
    Agent that seamlessly continues incomplete text with tool results.

    Creates natural continuations that complete the sentence with data-driven insights.
    """

    def __init__(self, openai_api_key: str, global_config: Dict[str, Any]):
        """
        Initialize response merger.

        Args:
            openai_api_key: OpenAI API key
            global_config: Global agent configuration
        """
        self.client = AsyncOpenAI(api_key=openai_api_key)
        self.global_config = global_config

    async def merge(
        self,
        incomplete_text: str,
        tool_result: Dict[str, Any],
        tool_instructions: str = None,
        conversation_history: list = None,
        is_last_tool: bool = False
    ):
        """
        Continue incomplete text with tool results (streaming).

        Args:
            incomplete_text: Previous incomplete text to continue from
            tool_result: Result from tool execution
            tool_instructions: Optional tool-specific merger instructions
            conversation_history: List of all previous responses to avoid repetition
            is_last_tool: Whether this is the final tool

        Yields:
            String tokens as they're generated
        """
        # Format tool result for prompt
        result = tool_result.get("result")

        # Check if result is actually empty
        if result is None or result == [] or result == {}:
            result_data = "[]"
        else:
            result_data = json.dumps(result, indent=2)

        # Don't pass conversation history - causes repetition
        history_section = ""

        # Modify prompt for last tool
        if is_last_tool:
            # For last tool, replace punctuation rule to end with period
            last_tool_prompt = RESPONSE_MERGER_PROMPT.replace(
                "8. PUNCTUATION INTELLIGENCE:\n   - Use COMMA (,) if your data directly supports/expands what was just said\n   - Use PERIOD (.) if your data introduces a NEW topic/aspect\n   - Choose based on semantic relationship, not just syntax\n9. If DATA is empty, output brief natural transition with appropriate punctuation",
                "8. FINAL TOOL - End with PERIOD (.) to conclude the response properly\n9. If DATA is empty, create brief natural conclusion with period"
            )
            base_prompt_with_history = last_tool_prompt + history_section
        else:
            base_prompt_with_history = RESPONSE_MERGER_PROMPT + history_section

        # Build prompt
        system_prompt = PromptBuilder.build_merger_prompt(
            base_prompt=base_prompt_with_history,
            global_config=self.global_config,
            incomplete_text=incomplete_text,
            data=result_data,
            tool_instructions=tool_instructions
        )

        # For tool 2+, only pass last 100 chars to avoid echoing
        if len(incomplete_text) > 100:
            context_snippet = "..." + incomplete_text[-100:]
        else:
            context_snippet = incomplete_text

        user_prompt = f"Continue from: {context_snippet}"

        response = await self.client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.1,
            stream=True
        )

        async for chunk in response:
            if chunk.choices[0].delta.content:
                token = chunk.choices[0].delta.content
                yield token
