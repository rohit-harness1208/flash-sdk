"""Query decomposer agent - determines which tools are needed."""

from typing import Dict, Any, List
from openai import AsyncOpenAI
import json

from ..core.prompt_builder import PromptBuilder
from ..prompts import QUERY_DECOMPOSER_PROMPT


class QueryDecomposer:
    """
    Agent that analyzes user queries and determines which tools to use.

    Decides:
    - Which tools contain relevant data
    - Whether to execute tools in parallel or sequentially
    - Entities and intent extraction
    """

    def __init__(self, openai_api_key: str, global_config: Dict[str, Any]):
        """
        Initialize query decomposer.

        Args:
            openai_api_key: OpenAI API key
            global_config: Global agent configuration
        """
        self.client = AsyncOpenAI(api_key=openai_api_key)
        self.global_config = global_config

    async def decompose(
        self,
        user_query: str,
        tool_summaries: Dict[str, str]
    ) -> Dict[str, Any]:
        """
        Decompose user query to determine tool execution strategy.

        Args:
            user_query: User's natural language query
            tool_summaries: Dictionary mapping tool names to their summaries

        Returns:
            Dictionary with:
            {
                "tools_needed": List[str],  # Tool names
                "execution_strategy": str,  # "parallel" or "sequential"
                "entities": List[str],      # Entities mentioned
                "intent": str               # Query intent
            }
        """
        # Build prompt
        system_prompt = PromptBuilder.build_decomposer_prompt(
            base_prompt=QUERY_DECOMPOSER_PROMPT,
            global_config=self.global_config,
            tool_summaries=tool_summaries
        )

        user_prompt = f"""Analyze this query: "{user_query}"

Return JSON with:
{{
    "tools_needed": ["tool1", "tool2"],
    "execution_strategy": "parallel",
    "entities": ["entity1", "entity2"],
    "intent": "comparison"
}}"""

        response = await self.client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            response_format={"type": "json_object"},
            temperature=0
        )

        result = json.loads(response.choices[0].message.content)

        # Validate structure
        if "tools_needed" not in result:
            result["tools_needed"] = []
        if "execution_strategy" not in result:
            result["execution_strategy"] = "parallel"
        if "entities" not in result:
            result["entities"] = []
        if "intent" not in result:
            result["intent"] = "lookup"

        return result
