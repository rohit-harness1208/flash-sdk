"""Query parser agent - converts queries to tool-specific parameters."""

from typing import Dict, Any
from openai import OpenAI
import json

from ..core.prompt_builder import PromptBuilder
from ..core.validators import SyntaxValidator
from ..prompts import QUERY_PARSER_PROMPT


class QueryParser:
    """
    Agent that parses user queries into tool-specific executable parameters.

    Generates the appropriate format for each tool (pandas code, SQL, API params, etc.)
    """

    def __init__(self, openai_api_key: str, global_config: Dict[str, Any]):
        """
        Initialize query parser.

        Args:
            openai_api_key: OpenAI API key
            global_config: Global agent configuration
        """
        self.client = OpenAI(api_key=openai_api_key)
        self.global_config = global_config

    async def parse(
        self,
        user_query: str,
        data_summary: str,
        tool_description: str,
        tool_instructions: str = None
    ) -> Dict[str, Any]:
        """
        Parse query into tool-specific parameters.

        Args:
            user_query: User's natural language query
            data_summary: Summary of the tool's data
            tool_description: Description of tool capabilities and expected format
            tool_instructions: Optional tool-specific parser instructions

        Returns:
            Dictionary with tool-specific parameters
        """
        # Build prompt
        system_prompt = PromptBuilder.build_parser_prompt(
            base_prompt=QUERY_PARSER_PROMPT,
            global_config=self.global_config,
            data_summary=data_summary,
            tool_description=tool_description,
            tool_instructions=tool_instructions
        )

        user_prompt = f"""Parse this query into tool parameters: "{user_query}"

Return JSON with the parameters this tool expects."""

        response = self.client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            response_format={"type": "json_object"},
            temperature=0
        )

        params = json.loads(response.choices[0].message.content)

        # Validate syntax before returning
        is_valid, error = SyntaxValidator.validate_params(params)

        if not is_valid:
            # Auto-retry with validation error
            return await self.parse_with_retry(
                user_query=user_query,
                data_summary=data_summary,
                tool_description=tool_description,
                tool_instructions=tool_instructions,
                previous_error=error
            )

        return params

    async def parse_with_retry(
        self,
        user_query: str,
        data_summary: str,
        tool_description: str,
        tool_instructions: str = None,
        previous_error: str = None
    ) -> Dict[str, Any]:
        """
        Parse query with error feedback for retry.

        Args:
            user_query: User's natural language query
            data_summary: Summary of the tool's data
            tool_description: Description of tool capabilities
            tool_instructions: Optional tool-specific parser instructions
            previous_error: Error from previous attempt

        Returns:
            Dictionary with tool-specific parameters
        """
        if previous_error:
            # Append error context to query
            enhanced_query = f"""{user_query}

PREVIOUS ATTEMPT FAILED WITH ERROR:
{previous_error}

Generate corrected parameters that avoid this error."""

            return await self.parse(
                user_query=enhanced_query,
                data_summary=data_summary,
                tool_description=tool_description,
                tool_instructions=tool_instructions
            )
        else:
            return await self.parse(
                user_query=user_query,
                data_summary=data_summary,
                tool_description=tool_description,
                tool_instructions=tool_instructions
            )
