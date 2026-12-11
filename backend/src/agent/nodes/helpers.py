from typing import Any, Sequence
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage


def extract_message_text(content: Any) -> str:
    """Extract plain text from string or multipart LangChain message content."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("text"):
                parts.append(str(item["text"]))
        return "".join(parts)
    return str(content) if content is not None else ""


def find_latest_human_message(messages: list[BaseMessage]) -> tuple[int, str]:
    """Return index and plain text of the latest HumanMessage (or last message)."""
    target_index = -1
    for idx in range(len(messages) - 1, -1, -1):
        if isinstance(messages[idx], HumanMessage):
            target_index = idx
            break
    if target_index == -1 and messages:
        target_index = len(messages) - 1
    if target_index < 0:
        return -1, ""
    return target_index, extract_message_text(messages[target_index].content).strip()


def message_role_label(message: BaseMessage) -> str:
    if isinstance(message, AIMessage):
        return "Assistant"
    if isinstance(message, SystemMessage):
        return "System"
    if isinstance(message, ToolMessage):
        return "Tool"
    return "User"


def count_tool_rounds_in_turn(messages: Sequence[BaseMessage]) -> int:
    """Count assistant tool-call turns since the latest HumanMessage."""
    last_human_idx = -1
    for idx in range(len(messages) - 1, -1, -1):
        if isinstance(messages[idx], HumanMessage):
            last_human_idx = idx
            break
    slice_start = last_human_idx + 1 if last_human_idx >= 0 else 0
    return sum(
        1
        for msg in messages[slice_start:]
        if isinstance(msg, AIMessage) and bool(getattr(msg, "tool_calls", None))
    )


def collect_tools_used_in_turn(messages: Sequence[BaseMessage]) -> list[str]:
    """Return ordered unique tool names called since the latest HumanMessage."""
    last_human_idx = -1
    for idx in range(len(messages) - 1, -1, -1):
        if isinstance(messages[idx], HumanMessage):
            last_human_idx = idx
            break
    slice_start = last_human_idx + 1 if last_human_idx >= 0 else 0
    seen: list[str] = []
    for msg in messages[slice_start:]:
        if not isinstance(msg, AIMessage):
            continue
        for call in getattr(msg, "tool_calls", None) or []:
            name = call.get("name") if isinstance(call, dict) else getattr(call, "name", None)
            if name and name not in seen:
                seen.append(str(name))
    return seen
