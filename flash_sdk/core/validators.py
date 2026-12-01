"""Syntax validators for different parameter types."""

import ast
import json
from typing import Tuple


class SyntaxValidator:
    """
    Validates syntax for different code types without executing.

    Prevents runtime errors by catching syntax issues before execution.
    """

    @staticmethod
    def validate_python(code: str) -> Tuple[bool, str]:
        """
        Validate Python code syntax.

        Args:
            code: Python code string

        Returns:
            Tuple of (is_valid, error_message)
        """
        if not code or not code.strip():
            return (False, "Empty code provided")

        try:
            ast.parse(code)
            return (True, None)
        except SyntaxError as e:
            error_msg = f"SyntaxError at line {e.lineno}: {e.msg}"
            if e.text:
                error_msg += f"\nProblematic code: {e.text.strip()}"
            return (False, error_msg)
        except Exception as e:
            return (False, f"Validation error: {str(e)}")

    @staticmethod
    def validate_sql(sql: str) -> Tuple[bool, str]:
        """
        Validate SQL syntax.

        Args:
            sql: SQL query string

        Returns:
            Tuple of (is_valid, error_message)
        """
        if not sql or not sql.strip():
            return (False, "Empty SQL query provided")

        try:
            # Basic SQL validation
            sql_upper = sql.strip().upper()

            # Check for valid SQL keywords
            valid_starts = ['SELECT', 'INSERT', 'UPDATE', 'DELETE', 'WITH']
            if not any(sql_upper.startswith(keyword) for keyword in valid_starts):
                return (False, "SQL must start with SELECT, INSERT, UPDATE, DELETE, or WITH")

            # Check for balanced parentheses
            if sql.count('(') != sql.count(')'):
                return (False, "Unbalanced parentheses in SQL query")

            # Check for basic SQL structure
            if 'SELECT' in sql_upper and 'FROM' not in sql_upper:
                return (False, "SELECT query missing FROM clause")

            return (True, None)

        except Exception as e:
            return (False, f"SQL validation error: {str(e)}")

    @staticmethod
    def validate_json(json_str: str) -> Tuple[bool, str]:
        """
        Validate JSON syntax.

        Args:
            json_str: JSON string

        Returns:
            Tuple of (is_valid, error_message)
        """
        if not json_str or not json_str.strip():
            return (False, "Empty JSON provided")

        try:
            json.loads(json_str)
            return (True, None)
        except json.JSONDecodeError as e:
            return (False, f"JSON error at position {e.pos}: {e.msg}")
        except Exception as e:
            return (False, f"JSON validation error: {str(e)}")

    @staticmethod
    def validate_params(params: dict) -> Tuple[bool, str]:
        """
        Validate parameters based on their type.

        Args:
            params: Parameter dictionary

        Returns:
            Tuple of (is_valid, error_message)
        """
        # Check for code parameter
        if 'code' in params:
            return SyntaxValidator.validate_python(params['code'])

        # Check for SQL parameter
        if 'sql' in params:
            return SyntaxValidator.validate_sql(params['sql'])

        # Check for JSON string parameter
        if 'json' in params:
            return SyntaxValidator.validate_json(params['json'])

        # No validation needed for other parameter types
        return (True, None)
