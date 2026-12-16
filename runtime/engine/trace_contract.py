from typing import Any

def pack_replay_value(value: Any) -> Any:
    """Keep tuple and set values intact once the record is stored as JSON."""
    if isinstance(value, tuple):
        return {"__replay_type__": "tuple", "items": [pack_replay_value(item) for item in value]}
    if isinstance(value, frozenset):
        return {"__replay_type__": "frozenset", "items": [pack_replay_value(item) for item in value]}
    if isinstance(value, set):
        return {"__replay_type__": "set", "items": [pack_replay_value(item) for item in value]}
    if isinstance(value, list):
        return [pack_replay_value(item) for item in value]
    if isinstance(value, dict):
        return {key: pack_replay_value(item) for key, item in value.items()}
    return value
