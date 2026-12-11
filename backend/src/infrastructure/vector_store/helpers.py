import json
from typing import Any


def serialize_json_metadata(metadata: dict[str, Any]) -> str:
    """Serialize metadata dict into a JSON string for JSONB storage."""
    return json.dumps(metadata)


def parse_json_metadata(raw: Any) -> dict[str, Any]:
    """Normalize JSONB metadata returned by asyncpg into a Python dict."""
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        return json.loads(raw) if raw else {}
    return {}
