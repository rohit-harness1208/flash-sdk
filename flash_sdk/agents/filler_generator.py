"""Filler context generator - creates natural conversation during delays."""

from typing import Dict, Any
from openai import OpenAI

from ..core.prompt_builder import PromptBuilder


class FillerGenerator:
    """
    Agent that generates natural filler content during retry delays.

    Keeps the conversation flowing smoothly when tools need to retry,
    preventing awkward silence and maintaining zero-lag perception.
    """

    def __init__(self, openai_api_key: str, global_config: Dict[str, Any]):
        """
        Initialize filler generator.

        Args:
            openai_api_key: OpenAI API key
            global_config: Global agent configuration
        """
        self.client = OpenAI(api_key=openai_api_key)
        self.global_config = global_config

    async def generate(
        self,
        previous_text: str,
        data_summary: str,
        tool_instructions: str = None
    ):
        """
        Generate natural filler content with streaming.

        Args:
            previous_text: The text said so far
            data_summary: Tool data summary for context
            tool_instructions: Optional tool-specific instructions

        Yields:
            String tokens as they're generated
        """
        base_prompt = """Extend the sentence naturally while we retrieve precise data.

PREVIOUS TEXT:
"{previous_text}"

DATA SUMMARY:
{data_summary}

CRITICAL RULES:
1. Continue directly from the previous text
2. Use ONLY general descriptive context from data summary
3. NEVER include specific numbers, counts, rankings, or metrics
4. NEVER hallucinate or make up data
5. Add descriptive qualifiers, background details, or general attributes
6. Keep it natural and relevant to the query
7. End incomplete for seamless continuation with upcoming data
8. 10-20 words maximum

Use general categories, roles, locations, or temporal context from the summary.
Do NOT include any specific measurements or statistics."""

        # Build prompt with global config
        system_prompt = PromptBuilder.build_prompt(
            base_prompt=base_prompt,
            global_config=self.global_config,
            tool_instructions=tool_instructions,
            previous_text=previous_text,
            data_summary=data_summary
        )

        response = self.client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "Generate filler continuation"}
            ],
            temperature=0.3,
            stream=True
        )

        for chunk in response:
            if chunk.choices[0].delta.content:
                token = chunk.choices[0].delta.content
                yield token
