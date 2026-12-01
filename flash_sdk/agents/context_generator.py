"""Context generator agent - creates incomplete opening responses."""

from typing import Dict, Any
from openai import AsyncOpenAI

from ..core.prompt_builder import PromptBuilder
from ..prompts import CONTEXT_GENERATOR_PROMPT


class ContextGenerator:
    """
    Agent that generates rich contextual opening responses.

    Creates incomplete sentences that set up the response and end right
    before the specific value, allowing seamless merge with tool results.
    """

    def __init__(self, openai_api_key: str, global_config: Dict[str, Any]):
        """
        Initialize context generator.

        Args:
            openai_api_key: OpenAI API key
            global_config: Global agent configuration
        """
        self.client = AsyncOpenAI(api_key=openai_api_key)
        self.global_config = global_config

    async def generate(
        self,
        user_query: str,
        data_summary: str,
        tool_instructions: str = None
    ):
        """
        Generate incomplete contextual opening with streaming.

        Args:
            user_query: User's natural language query
            data_summary: Summary of the data source
            tool_instructions: Optional tool-specific context instructions

        Yields:
            String tokens as they're generated
        """
        # Build prompt
        system_prompt = PromptBuilder.build_context_prompt(
            base_prompt=CONTEXT_GENERATOR_PROMPT,
            global_config=self.global_config,
            data_summary=data_summary,
            tool_instructions=tool_instructions
        )

        response = await self.client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_query}
            ],
            temperature=0.1,
            stream=True
        )

        async for chunk in response:
            if chunk.choices[0].delta.content:
                token = chunk.choices[0].delta.content
                yield token
