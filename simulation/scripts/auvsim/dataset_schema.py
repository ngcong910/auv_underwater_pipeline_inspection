"""Small validator for the part of JSON Schema that ``metadata.schema.json`` uses.

The target machine does not need the ``jsonschema`` package.  A keyword this module does not know
is an error, so the schema file cannot contain a rule that is silently ignored.
"""

import json
import math
import re

ANNOTATIONS = {"$schema", "$id", "title", "description", "examples", "default", "$comment",
               "definitions"}
KEYWORDS = {"type", "enum", "const", "properties", "required", "additionalProperties", "items",
            "minItems", "maxItems", "uniqueItems", "minimum", "maximum", "exclusiveMinimum",
            "exclusiveMaximum", "minLength", "pattern", "$ref", "anyOf", "allOf"}
TYPES = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
    "integer": lambda v: (isinstance(v, int) and not isinstance(v, bool))
    or (isinstance(v, float) and v.is_integer()),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v),
}


class SchemaError(ValueError):
    """The schema itself uses something this validator does not support."""


def load(path):
    """Read a schema file and check that every keyword is supported."""
    with open(path, encoding="utf-8") as stream:
        schema = json.load(stream)
    check_schema(schema)
    return schema


def check_schema(schema, where="#"):
    """Raise SchemaError when a (sub)schema contains an unknown keyword or type."""
    if not isinstance(schema, dict):
        raise SchemaError(f"{where}: a schema must be an object")
    unknown = set(schema) - ANNOTATIONS - KEYWORDS
    if unknown:
        raise SchemaError(f"{where}: unsupported keyword(s) {', '.join(sorted(unknown))}")
    types = schema.get("type", [])
    for name in [types] if isinstance(types, str) else types:
        if name not in TYPES:
            raise SchemaError(f"{where}: unknown type {name}")
    for key in ("properties", "definitions"):
        for name, child in schema.get(key, {}).items():
            check_schema(child, f"{where}/{key}/{name}")
    for key in ("anyOf", "allOf"):
        for i, child in enumerate(schema.get(key, [])):
            check_schema(child, f"{where}/{key}/{i}")
    if "items" in schema:
        check_schema(schema["items"], f"{where}/items")
    if isinstance(schema.get("additionalProperties"), dict):
        check_schema(schema["additionalProperties"], f"{where}/additionalProperties")


def _resolve(root, reference):
    if not reference.startswith("#/"):
        raise SchemaError(f"only local references are supported, got {reference}")
    node = root
    for part in reference[2:].split("/"):
        if part not in node:
            raise SchemaError(f"{reference} does not exist")
        node = node[part]
    return node


def _same(a, b):
    """JSON equality: 1 equals 1.0, but true does not equal 1."""
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    return a == b


def errors(value, schema, root=None, where="$"):
    """List of messages, empty when the value satisfies the schema."""
    root = schema if root is None else root
    if "$ref" in schema:
        return errors(value, _resolve(root, schema["$ref"]), root, where)
    out = []
    types = schema.get("type")
    if types is not None:
        names = [types] if isinstance(types, str) else types
        if not any(TYPES[name](value) for name in names):
            return [f"{where}: {_short(value)} is not of type {' or '.join(names)}"]
    if "enum" in schema and not any(_same(value, option) for option in schema["enum"]):
        out.append(f"{where}: {_short(value)} is not one of {schema['enum']}")
    if "const" in schema and not _same(value, schema["const"]):
        out.append(f"{where}: {_short(value)} must be {schema['const']!r}")
    if "anyOf" in schema:
        tries = [errors(value, option, root, where) for option in schema["anyOf"]]
        if all(tries):
            out.append(f"{where}: no allowed variant fits ({min(tries, key=len)[0]})")
    for option in schema.get("allOf", []):
        out += errors(value, option, root, where)
    if isinstance(value, dict):
        out += _object_errors(value, schema, root, where)
    elif isinstance(value, list):
        out += _array_errors(value, schema, root, where)
    elif isinstance(value, str):
        if len(value) < schema.get("minLength", 0):
            out.append(f"{where}: text is too short")
        if "pattern" in schema and not re.search(schema["pattern"], value):
            out.append(f"{where}: {_short(value)} does not match {schema['pattern']}")
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        for key, failed in (("minimum", lambda limit: value < limit),
                            ("maximum", lambda limit: value > limit),
                            ("exclusiveMinimum", lambda limit: value <= limit),
                            ("exclusiveMaximum", lambda limit: value >= limit)):
            if key in schema and failed(schema[key]):
                out.append(f"{where}: {value} violates {key} {schema[key]}")
    return out


def _object_errors(value, schema, root, where):
    out = [f"{where}: '{name}' is missing" for name in schema.get("required", []) if name not in value]
    known = schema.get("properties", {})
    extra = schema.get("additionalProperties", True)
    for name, item in value.items():
        if name in known:
            out += errors(item, known[name], root, f"{where}.{name}")
        elif extra is False:
            out.append(f"{where}: '{name}' is not allowed")
        elif isinstance(extra, dict):
            out += errors(item, extra, root, f"{where}.{name}")
    return out


def _array_errors(value, schema, root, where):
    out = []
    if len(value) < schema.get("minItems", 0):
        out.append(f"{where}: at least {schema['minItems']} items are needed")
    if "maxItems" in schema and len(value) > schema["maxItems"]:
        out.append(f"{where}: at most {schema['maxItems']} items are allowed")
    if schema.get("uniqueItems"):
        texts = [json.dumps(item, sort_keys=True) for item in value]
        if len(set(texts)) != len(texts):
            out.append(f"{where}: items are not unique")
    if "items" in schema:
        for i, item in enumerate(value):
            out += errors(item, schema["items"], root, f"{where}[{i}]")
    return out


def _short(value):
    text = json.dumps(value, default=str)
    return text if len(text) <= 60 else text[:57] + "..."
