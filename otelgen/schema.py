"""Load the Claude Code OTEL schema spec and validate rendered events against it."""

from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

import yaml

SCHEMA_PATH = Path(__file__).with_name("schema.yaml")

_PY_TYPES = {
    "string": str,
    "int": int,
    "float": (int, float),
    "bool": bool,
    "string_array": list,
}


@lru_cache(maxsize=1)
def load_schema() -> dict:
    with open(SCHEMA_PATH) as f:
        return yaml.safe_load(f)


def profile_flags(profile: str) -> frozenset:
    return frozenset(load_schema()["profiles"][profile])


def event_attr_specs(event_name: str) -> Dict[str, dict]:
    """All attribute specs that may appear on an event: standard, common, and event-specific."""
    schema = load_schema()
    specs = {}
    specs.update(schema["standard"])
    specs.update(schema["event_common"])
    specs.update(schema["events"][event_name])
    return specs


def _type_ok(value, type_name: str) -> bool:
    expected = _PY_TYPES[type_name]
    # bool is a subclass of int in Python, so don't let True pass as an int or float.
    if type_name in ("int", "float") and isinstance(value, bool):
        return False
    return isinstance(value, expected)


def validate_event(attrs: dict, profile: str, extra_flags: frozenset = frozenset()) -> List[str]:
    """Return a list of problems with one rendered event's attributes under a profile.
    `extra_flags` are flags enabled locally on the emitting install beyond the profile."""
    schema = load_schema()
    errors = []
    event_name = attrs.get("event.name")
    if event_name not in schema["events"]:
        return [f"unknown event.name {event_name!r}"]

    flags = profile_flags(profile) | extra_flags
    gate = schema.get("event_gates", {}).get(event_name)
    if gate and gate not in flags:
        errors.append(f"{event_name}: whole event requires flag {gate} absent from {profile}")

    specs = event_attr_specs(event_name)
    redacted = schema["meta"]["redacted_value"]

    for key, value in attrs.items():
        spec = specs.get(key)
        if spec is None:
            errors.append(f"{event_name}: unexpected attribute {key!r}")
            continue
        if spec.get("gate") and spec["gate"] not in flags:
            errors.append(f"{event_name}: {key!r} is gated by {spec['gate']} but present under {profile}")
        if not _type_ok(value, spec["type"]):
            errors.append(f"{event_name}: {key!r} should be {spec['type']}, got {type(value).__name__}")
            continue
        if spec.get("redact"):
            if spec["redact"] not in flags and value != redacted:
                errors.append(f"{event_name}: {key!r} must be {redacted} without {spec['redact']}")
        if "enum" in spec and value not in spec["enum"]:
            errors.append(f"{event_name}: {key!r}={value!r} not in {spec['enum']}")

    for key, spec in specs.items():
        if spec.get("presence") != "always":
            continue
        if spec.get("gate") and spec["gate"] not in flags:
            continue
        if key not in attrs:
            errors.append(f"{event_name}: required attribute {key!r} missing")

    return errors


def coerce(value, type_name: str):
    """Convert a simulator value to the wire type the emitter uses."""
    if value is None:
        return None
    if type_name == "string":
        if isinstance(value, bool):
            return "true" if value else "false"
        if isinstance(value, float) and value.is_integer():
            return str(int(value))
        return str(value)
    if type_name == "int":
        return int(round(value))
    if type_name == "float":
        return float(value)
    if type_name == "bool":
        return bool(value)
    return value


def spec_for(event_name: str, key: str) -> Optional[dict]:
    return event_attr_specs(event_name).get(key)
