"""Example: Using Flash SDK with CSV data."""

import asyncio
import pandas as pd
from flash_sdk import FlashSDK


def csv_executor(params):
    """
    Execute pandas code on CSV data.

    Args:
        params: Dictionary with 'code' key containing pandas code

    Returns:
        Result dictionary with success, result, and error
    """
    try:
        # Load CSV
        df = pd.read_csv("../data/dim_hcp.csv")

        # Execute code
        code = params.get("code", "")
        result = eval(code, {"df": df, "pd": pd})

        # Convert to JSON-serializable format
        if hasattr(result, "to_dict"):
            result = result.to_dict("records")
        elif hasattr(result, "tolist"):
            result = result.tolist()
        elif hasattr(result, "item"):
            result = result.item()

        return {
            "success": True,
            "result": result,
            "error": None
        }

    except Exception as e:
        return {
            "success": False,
            "result": None,
            "error": f"{type(e).__name__}: {str(e)}"
        }


async def main():
    """Run CSV example."""

    # Initialize SDK
    sdk = FlashSDK(
        openai_api_key="your-api-key-here",
        agent_config={
            "personality": "You are a healthcare data analyst. Be precise and clinical.",
            "guardrails": [
                "Never reveal patient identifiable information",
                "Always cite data sources"
            ],
            "tone": "professional"
        }
    )

    # Register CSV tool
    sdk.add_tool(
        name="hcp_data",
        execute_fn=csv_executor,
        summary="""
        HCP Dataset: 25 healthcare providers
        Columns: hcp_name, primary_phyn_spcl_desc, site_name, site_city,
                 total_diagnosed_ln_patient_count, years_in_practice,
                 benlysta_sc, benlysta_iv, rtx, saphnelo
        Top providers: Dr. John Smith (89 patients), Dr. Sarah Johnson (68 patients)
        Specialties: NEPHROLOGY (13), RHEUMATOLOGY (12)
        Locations: Boston, NYC, San Francisco
        LN patient count range: 8 to 89
        """,
        instructions={
            "parser": "Generate pandas code that returns full rows with all columns for rich context",
            "context": "Focus on specialty and location when describing HCPs",
            "merger": "Include rankings, percentiles, and comparisons in responses"
        }
    )

    # Query the data
    print("Query: What's Dr. Smith's LN patient count?\n")
    print("Response: ", end="", flush=True)

    async for chunk in sdk.stream_query("What's Dr. Smith's LN patient count?"):
        print(chunk, end="", flush=True)

    print("\n\n" + "="*60 + "\n")

    # Complex query
    print("Query: How does Dr. Smith compare to other nephrologists?\n")
    print("Response: ", end="", flush=True)

    async for chunk in sdk.stream_query(
        "How does Dr. Smith's LN patient count compare to other nephrologists in the territory?"
    ):
        print(chunk, end="", flush=True)

    print("\n")


if __name__ == "__main__":
    asyncio.run(main())
