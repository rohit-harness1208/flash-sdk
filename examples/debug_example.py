"""Debug example to see what's happening with tools 2-5."""

import asyncio
import os
import sys
import pandas as pd
import sqlite3
import json
from dotenv import load_dotenv

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from flash_sdk import FlashSDK

load_dotenv()


def sql_executor(params):
    """Execute SQL queries on sales database."""
    print(f"\n[SQL EXECUTOR] Received params: {params}")
    try:
        db_path = os.path.join(os.path.dirname(__file__), "../data/sales.db")
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()

        sql = params.get("sql", "")
        print(f"[SQL EXECUTOR] Executing: {sql}")
        cursor.execute(sql)
        rows = cursor.fetchall()

        columns = [desc[0] for desc in cursor.description]
        result = [dict(zip(columns, row)) for row in rows]

        conn.close()

        print(f"[SQL EXECUTOR] Result: {result}")
        return {"success": True, "result": result, "error": None}
    except Exception as e:
        print(f"[SQL EXECUTOR] Error: {str(e)}")
        return {"success": False, "result": None, "error": str(e)}


async def main():
    """Test SQL tool specifically."""

    api_key = os.getenv("OPENAI_API_KEY")

    sdk = FlashSDK(
        openai_api_key=api_key,
        agent_config={
            "personality": "Business analyst",
            "guardrails": []
        }
    )

    sdk.add_tool(
        name="sales_db",
        execute_fn=sql_executor,
        summary="""
        Sales Database: Q4 2024 (Oct-Dec)
        Table: orders (id, order_date, amount, region, product)
        100 orders total
        Total revenue: approximately $2.7M
        """,
        description="""
        SQL Tool - Executes SQL on sales database.
        Expected format: {"sql": "SELECT_statement"}
        ONLY table: orders (id, order_date, amount, region, product)
        Use SUM, AVG, COUNT aggregations.
        """,
        instructions={
            "parser": "Generate SQL with aggregations",
            "context": "Mention Q4 time period",
            "merger": "Format currency as USD"
        }
    )

    print("Query: What's the Q4 sales total?\n")
    print("Response: ", end="", flush=True)

    async for chunk in sdk.stream_query("What's the Q4 sales total?"):
        print(chunk, end="", flush=True)

    print("\n")


if __name__ == "__main__":
    asyncio.run(main())
