"""Per-episode directory, OpenAI aliases and the bank's JSON Schema subset."""

import json
import re
from copy import deepcopy
from fractions import Fraction
from typing import Any

Obj = dict[str, Any]
_TYPES = {
    dict: "object",
    list: "array",
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    type(None): "null",
}
_DIRECTORY = {
    "list_systems": (),
    "search_systems": ("query",),
    "list_tools": ("system_id",),
    "search_tools": ("query",),
    "open_tool": ("system_id", "tool_name"),
    "open_tools": ("system_id", "tool_names"),
}


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def _reference(root: Obj, ref: str) -> Obj:
    # Directory schemas may only reference their own definitions.
    _require(isinstance(ref, str), "Invalid schema reference")
    name = ref.removeprefix("#/$defs/")
    definitions = root.get("$defs", {})
    _require(name != ref and name in definitions, "Unavailable local schema definition")
    return definitions[name]


def validate_schema(schema: Obj, value: Any) -> None:
    """Raise ValueError without echoing submitted values. Only local $defs are resolved."""

    def check(s: Obj, v: Any, path: str, depth: int) -> None:
        _require(depth < 40, "Schema nesting too deep")
        if "$ref" in s:
            check(_reference(schema, s["$ref"]), v, path, depth + 1)
        for mode in ("anyOf", "oneOf"):
            if mode not in s:
                continue
            matches = 0
            for choice in s[mode]:
                try:
                    check(choice, v, path, depth + 1)
                except ValueError:
                    continue
                matches += 1
                if mode == "anyOf":
                    break
            if matches == 0 and isinstance(v, dict):
                # Report the actual fields of the selected tagged variant, never input values.
                discriminator = s.get("discriminator") or {}
                tag = v.get(discriminator.get("propertyName"))
                if isinstance(tag, str):
                    ref = discriminator.get("mapping", {}).get(tag)
                    if ref and {"$ref": ref} in s[mode]:
                        variant = _reference(schema, ref)
                        missing = [k for k in variant.get("required", []) if k not in v]
                        _require(not missing, f"{path}: missing {', '.join(missing)}")
                        check(variant, v, path, depth + 1)
            _require(matches == 1, f"{path}: invalid {mode} alternative")
        kind = _TYPES.get(type(v))
        if "type" in s:
            allowed = s["type"] if isinstance(s["type"], list) else [s["type"]]
            _require(
                kind in allowed or (kind == "integer" and "number" in allowed),
                f"{path}: unexpected type",
            )
        for key in ("enum", "const"):
            if key in s:
                choices = [s[key]] if key == "const" else s[key]
                _require(
                    any(v == x and isinstance(x, bool) == isinstance(v, bool) for x in choices),
                    f"{path}: invalid {key}",
                )
        if isinstance(v, dict):
            props = s.get("properties", {})
            for key in s.get("required", []):
                _require(key in v, f"{path}: missing {key}")
            for key, item in v.items():
                rule = props.get(key, s.get("additionalProperties", True))
                _require(rule is not False, f"{path}: unexpected property")
                if isinstance(rule, dict):
                    child = key if key in props else "*"
                    check(rule, item, f"{path}.{child}", depth + 1)
        elif isinstance(v, list):
            _require(
                s.get("minItems", 0) <= len(v) <= s.get("maxItems", len(v)), f"{path}: array size"
            )
            if s.get("uniqueItems"):
                _require(
                    len({json.dumps(x, sort_keys=True) for x in v}) == len(v), f"{path}: duplicates"
                )
            if isinstance(s.get("items"), dict):
                for item in v:
                    check(s["items"], item, f"{path}[]", depth + 1)
        elif isinstance(v, str):
            _require(
                s.get("minLength", 0) <= len(v) <= s.get("maxLength", len(v)), f"{path}: length"
            )
            if "pattern" in s:
                _require(re.search(s["pattern"], v) is not None, f"{path}: invalid pattern")
        elif kind in {"integer", "number"}:
            _require(
                s.get("minimum", v) <= v <= s.get("maximum", v)
                and s.get("exclusiveMinimum", -float("inf"))
                < v
                < s.get("exclusiveMaximum", float("inf")),
                f"{path}: number out of range",
            )
            if "multipleOf" in s:
                _require(
                    Fraction(str(v)) % Fraction(str(s["multipleOf"])) == 0,
                    f"{path}: wrong multiple",
                )

    json.dumps(value, allow_nan=False)
    check(schema, value, "arguments", 0)


def _parameters(schema: Obj) -> Obj:
    """The model sees a compact view. The original schema is used for validation."""

    def check_refs(node):
        if isinstance(node, dict):
            if "$ref" in node:
                _reference(schema, node["$ref"])
            for value in node.values():
                check_refs(value)
        elif isinstance(node, list):
            for child in node:
                check_refs(child)

    check_refs(schema)
    result = deepcopy(schema)
    props = result.get("properties", {})
    props.pop("customer_id", None)
    if "required" in result:
        result["required"] = [key for key in result["required"] if key != "customer_id"]
    request = props.get("request", {})
    mapping = request.get("discriminator", {}).get("mapping", {})
    if mapping and len(json.dumps(result, ensure_ascii=False)) > 4000:
        # The discriminated request can have dozens of variants. Keep required fields by tag.
        variants = []
        arguments: Obj = {}
        for tag, ref in mapping.items():
            variant = _reference(schema, ref)
            fields = [k for k in variant.get("required", []) if k != "type"]
            variants.append(f"{tag}({','.join(fields)})")
            for field in fields:
                rule = variant.get("properties", {}).get(field, {})
                kind = rule.get("type")
                if kind not in ("number", "string", "boolean", "integer", "object", "array"):
                    continue
                projection = {"type": kind}
                if kind == "array":
                    projection["items"] = {}
                if field in arguments and arguments[field] != projection:
                    # Overloaded fields stay unrestricted in the projection.
                    arguments[field] = {}
                else:
                    arguments[field] = projection
        props["request"] = {
            "type": "object",
            "description": "type(required fields): " + ", ".join(variants),
            "properties": {"type": {"type": "string", "enum": list(mapping)}, **arguments},
            "required": ["type"],
        }
        if '"$ref"' not in json.dumps(props):
            result.pop("$defs", None)
    return result


def history_schema(result: object) -> Obj | None:
    """Show a planner the call signature. Keep the original for validation and recall."""
    if not isinstance(result, dict) or not isinstance(result.get("input_schema"), dict):
        return None
    schema = result["input_schema"]
    try:
        projected = _parameters(schema)
    except ValueError:
        return None
    if len(json.dumps(projected, ensure_ascii=False)) >= len(
        json.dumps(schema, ensure_ascii=False)
    ):
        return None
    return {**result, "input_schema": projected}


class Catalog:
    def __init__(self) -> None:
        self.listings: dict[tuple[str, str], str] = {}
        self._schemas: dict[tuple[str, str], Obj] = {}
        self._aliases: dict[str, tuple[str, str]] = {}
        self._cursors: dict[str, Obj] = {}

    @staticmethod
    def _query(arguments: Obj) -> Obj:
        return {k: v for k, v in arguments.items() if k != "cursor"}

    def observe(self, arguments: Obj, result: object) -> None:
        if not isinstance(result, dict):
            return
        action = arguments.get("operation")
        cursor = result.get("next_cursor")
        if isinstance(cursor, str) and cursor:
            self._cursors[cursor] = self._query(arguments)
        records = (
            [result] if action == "open_tool" else result.get("tools", result.get("items", []))
        )
        for record in records or []:
            if not isinstance(record, dict):
                continue
            system = record.get("system_id", arguments.get("system_id"))
            tool = record.get("tool_name")
            if not all(isinstance(v, str) and v for v in (system, tool)):
                continue
            key = (system, tool)
            self.listings[key] = record.get("description") or ""
            if action not in ("open_tool", "open_tools") or not isinstance(
                record.get("input_schema"), dict
            ):
                continue
            self._schemas.pop(key, None)
            self._schemas[key] = record
            alias = f"{system}__{tool}"
            if tool not in ("find_customer", "verify_identity") and re.fullmatch(
                r"[a-zA-Z0-9_-]{1,64}", alias
            ):
                self._aliases.setdefault(alias, key)

    def get(self, system_id: str, tool_name: str) -> Obj | None:
        return self._schemas.get((system_id, tool_name))

    def discovered(self, visible: list[Obj]) -> dict[str, list[str]]:
        """Retain names from directory searches even when their result pages fall out."""
        listed = {tool["function"]["name"] for tool in visible}
        names: dict[str, list[str]] = {}
        remaining = 900
        for system, tool in reversed(self.listings):
            alias = f"{system}__{tool}"
            if tool in ("find_customer", "verify_identity") or alias in listed:
                continue
            if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", alias):
                continue
            cost = len(tool) + 4 + (0 if system in names else len(system) + 6)
            if cost <= remaining:
                names.setdefault(system, []).append(tool)
                remaining -= cost
        return names

    def virtual_tools(self) -> list[Obj]:
        out = []
        for key in reversed(self._schemas):
            name = "__".join(key)
            if self._aliases.get(name) != key:
                continue
            try:
                parameters = _parameters(self._schemas[key]["input_schema"])
            except ValueError:
                continue  # Never advertise a schema referencing an unavailable definition.
            fn = {
                "name": name,
                "description": self.listings[key][:300],
                "parameters": parameters,
            }
            tool = {"type": "function", "function": fn}
            if len(json.dumps([*out, tool], ensure_ascii=False)) <= 10000:
                out.append(tool)
            if len(out) == 12:
                break
        return out

    def resolve(self, name: str, arguments: Obj) -> tuple[str, Obj]:
        _require(isinstance(arguments, dict), "Arguments must be an object")
        _require(isinstance(name, str), "Expected tool name")
        if name in ("bank_call", "bank_directory"):
            return name, deepcopy(arguments)
        _require(name in self._aliases, "Unknown operation. Open its schema first.")
        system, tool = self._aliases[name]
        return "bank_call", {
            "system_id": system,
            "tool_name": tool,
            "arguments": deepcopy(arguments),
        }

    def validate(self, name: str, arguments: Obj) -> None:
        _require(isinstance(arguments, dict), "Arguments must be an object")
        if name == "bank_directory":
            op = arguments.get("operation")
            _require(isinstance(op, str) and op in _DIRECTORY, "Invalid directory operation")
            for key in _DIRECTORY[op]:
                _require(key in arguments, f"Missing {key}")
            fields = {"operation", *_DIRECTORY[op]}
            if op.startswith(("list_", "search_")):
                fields.add("cursor")
            if op == "search_tools":
                fields.add("system_id")
            _require(arguments.keys() <= fields, "Unexpected directory parameter")
            if op == "open_tools":
                validate_schema(
                    {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 20,
                        "uniqueItems": True,
                        "items": {"type": "string", "minLength": 1},
                    },
                    arguments["tool_names"],
                )
            for key, value in arguments.items():
                if key != "tool_names":
                    _require(isinstance(value, str) and bool(value.strip()), f"Invalid {key}")
            if "cursor" in arguments:
                _require(
                    self._cursors.get(arguments["cursor"]) == self._query(arguments),
                    "Use next_cursor from the same query in this episode or omit cursor",
                )
            return
        _require(name == "bank_call", "Unknown outer tool")
        _require(
            arguments.keys() == {"system_id", "tool_name", "arguments"}, "Invalid bank_call fields"
        )
        system, tool, params = (
            arguments["system_id"],
            arguments["tool_name"],
            arguments["arguments"],
        )
        _require(
            all(isinstance(k, str) and k.strip() for k in (system, tool)), "Invalid operation name"
        )
        _require(isinstance(params, dict), "Inner arguments must be an object")
        if record := self.get(system, tool):
            validate_schema(record["input_schema"], params)
        if (system, tool) == ("knowledge", "file_read"):
            start = params.get("start_line")
            start = 1 if start is None else start
            end = params.get("end_line")
            _require(type(start) is int and start >= 1, "start_line must be positive")
            _require(
                end is None or (type(end) is int and start <= end < start + 100),
                "file_read accepts 1..100 lines inclusive",
            )
