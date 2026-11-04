"""Utility functions for LLM JSON parsing and string cleaning."""

import json
import re
from typing import Any, Dict


def extract_json(raw_text: str) -> Dict[str, Any]:
    """Safely extracts and parses a JSON object from raw LLM output text."""
    cleaned = raw_text.strip()

    # 1. Remove markdown code fences if present
    if "```" in cleaned:
        match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned, re.IGNORECASE)
        if match:
            cleaned = match.group(1).strip()

    # 2. Extract outermost JSON object { ... }
    brace_match = re.search(r"\{[\s\S]*\}", cleaned)
    if brace_match:
        cleaned = brace_match.group(0)

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as err:
        # Fallback heuristic: fix common trailing commas
        fixed = re.sub(r",\s*([\]\}])", r"\1", cleaned)
        try:
            return json.loads(fixed)
        except Exception:
            raise ValueError(f"Không thể giải mã JSON từ phản hồi LLM: {raw_text[:200]}") from err

