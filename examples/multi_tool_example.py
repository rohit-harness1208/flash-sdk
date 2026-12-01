"""Example: Using Flash SDK with multiple tools."""

import asyncio
import os
import sys
import pandas as pd
import sqlite3
from dotenv import load_dotenv

# Add parent directory to path to import flash_sdk
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from flash_sdk import FlashSDK

# Load environment variables
load_dotenv()


def csv_executor(params):
    """Execute pandas code on CSV data."""
    try:
        data_path = os.path.join(os.path.dirname(__file__), "../data/dim_hcp.csv")
        df = pd.read_csv(data_path)
        code = params.get("code", "")
        result = eval(code, {"df": df, "pd": pd})

        if hasattr(result, "to_dict"):
            result = result.to_dict("records")
        elif hasattr(result, "tolist"):
            result = result.tolist()
        elif hasattr(result, "item"):
            result = result.item()

        return {"success": True, "result": result, "error": None}
    except Exception as e:
        return {"success": False, "result": None, "error": str(e)}


def sql_executor(params):
    """Execute SQL queries on database."""
    try:
        db_path = os.path.join(os.path.dirname(__file__), "../data/sales.db")
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()

        sql = params.get("sql", "")
        cursor.execute(sql)
        rows = cursor.fetchall()

        # Convert to list of dicts
        columns = [desc[0] for desc in cursor.description]
        result = [dict(zip(columns, row)) for row in rows]

        conn.close()

        return {"success": True, "result": result, "error": None}
    except Exception as e:
        return {"success": False, "result": None, "error": str(e)}


async def main():
    """Run multi-tool example."""

    # Get API key from environment
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Error: OPENAI_API_KEY not found in .env file")
        return

    # Initialize SDK
    sdk = FlashSDK(
        openai_api_key=api_key,
        agent_config={
            "personality": "You are a business intelligence analyst.",
            "guardrails": ["Always provide data-driven insights"],
            "tone": "analytical"
        }
    )

    # Register CSV tool
    sdk.add_tool(
        name="hcp_data",
        execute_fn=csv_executor,
        summary="""
        HCP Dataset: 25 healthcare providers
        Columns: hcp_name, primary_phyn_spcl_desc, site_name, site_city, total_diagnosed_ln_patient_count, years_in_practice
        Top providers: Dr. John Smith (89 patients), Dr. Sarah Johnson (68 patients)
        Specialties: NEPHROLOGY (13 providers), RHEUMATOLOGY (12 providers)
        Locations: Boston, New York, San Francisco
        """,
        description="""
        CSV Tool - Executes pandas code on HCP dataset.

        Expected parameter format: {"code": "pandas_expression"}

        Examples:
        - Filter rows: {"code": "df[df['hcp_name'] == 'Dr. John Smith']"}
        - Get top providers: {"code": "df.nlargest(5, 'total_diagnosed_ln_patient_count')"}
        - Filter by specialty: {"code": "df[df['primary_phyn_spcl_desc'] == 'NEPHROLOGY']"}

        The 'df' variable is a pandas DataFrame with the HCP data loaded.
        Always return full rows with all columns for rich context.
        """,
        instructions={
            "parser": "Generate pandas code returning full rows with all columns",
            "context": "Mention provider specialty and location",
            "merger": "Include rankings, comparisons, and statistics"
        }
    )

    # Register SQL tool
    sdk.add_tool(
        name="sales_db",
        execute_fn=sql_executor,
        summary="""
        Sales Database: Q4 2024 data (October - December)
        Table: orders (id, order_date, amount, region, product)
        100 orders total
        Regions: Northeast, West, South
        Products: Product A, Product B, Product C
        """,
        description="""
        SQL Tool - Executes SQL queries on sales database.

        Expected parameter format: {"sql": "SELECT_statement"}

        IMPORTANT: The ONLY table available is "orders" with columns (id, order_date, amount, region, product).
        Do NOT reference any other table names.

        Examples:
        - Total sales: {"sql": "SELECT SUM(amount) as total FROM orders"}
        - By region: {"sql": "SELECT region, SUM(amount) as total FROM orders GROUP BY region"}
        - Count orders: {"sql": "SELECT COUNT(*) as count FROM orders"}
        - Average: {"sql": "SELECT AVG(amount) as avg_amount FROM orders"}

        ALWAYS use the table name "orders" - no other tables exist.
        """,
        instructions={
            "parser": "Generate efficient SQL queries with aggregations",
            "context": "Always mention time period and region",
            "merger": "Format currency as USD with totals and averages"
        }
    )

    # Multi-tool query
    print("="*80)
    print("FLASH SDK - Multi-Tool Example")
    print("="*80)
    print("\nQuery: What's Dr. Smith's patient count and how does Q4 sales look?\n")
    print("Response:\n")

    async for chunk in sdk.stream_query(
        "What's Dr. Smith's patient count and how does Q4 sales performance look?"
    ):
        print(chunk, end="", flush=True)

    print("\n")
    print("="*80)


if __name__ == "__main__":
    asyncio.run(main())
