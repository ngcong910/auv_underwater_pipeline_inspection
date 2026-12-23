"""The built-in JSON schema validator and the metadata schema."""

import copy
import json
import sys
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from auvsim import dataset_schema as schema  # noqa: E402

SCHEMA_FILE = SCRIPTS.parent / "dataset" / "metadata.schema.json"


class ValidatorTest(unittest.TestCase):
    """Keywords behave as defined by JSON Schema draft 7."""

    CASES = (
        ({"type": "integer"}, [1, 2.0, -3], [1.5, "1", True, None]),
        ({"type": "number"}, [1, 1.5], [True, "x", float("nan"), None]),
        ({"type": ["string", "null"]}, ["a", None], [1, False]),
        ({"type": "boolean"}, [True], [0, 1]),
        ({"enum": ["a", 1, None]}, ["a", 1, None], ["b", True, 2]),
        ({"const": "1.0"}, ["1.0"], [1.0]),
        ({"minimum": 0, "exclusiveMaximum": 2}, [0, 1.9, "text"], [-1, 2]),
        ({"type": "string", "pattern": "^a+$", "minLength": 2}, ["aa"], ["a", "ab"]),
        ({"type": "array", "items": {"type": "integer"}, "minItems": 1, "maxItems": 2, "uniqueItems": True},
         [[1], [1, 2]], [[], [1, 2, 3], ["a"], [1, 1]]),
        ({"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"],
          "additionalProperties": False}, [{"a": 1}], [{}, {"a": "x"}, {"a": 1, "b": 2}]),
        ({"type": "object", "additionalProperties": {"type": "integer"}}, [{"x": 1}], [{"x": "1"}]),
        ({"anyOf": [{"type": "string"}, {"minimum": 5}]}, ["a", 7], [3]),
        ({"allOf": [{"minimum": 1}, {"maximum": 3}]}, [2], [0, 4]),
        ({"$ref": "#/definitions/n", "definitions": {"n": {"type": "null"}}}, [None], [1]),
    )

    def test_keywords(self):
        for rule, good, bad in self.CASES:
            schema.check_schema(rule)
            for value in good:
                self.assertEqual(schema.errors(value, rule), [], f"{rule} {value}")
            for value in bad:
                self.assertTrue(schema.errors(value, rule), f"{rule} {value}")

    def test_same_result_as_the_reference_implementation(self):
        try:
            import jsonschema
        except ImportError:
            self.skipTest("jsonschema is not installed")
        for rule, good, bad in self.CASES:
            for value in good + bad:
                if isinstance(value, float) and value != value:
                    continue
                valid = jsonschema.Draft7Validator(rule).is_valid(value)
                self.assertEqual(not schema.errors(value, rule), valid, f"{rule} {value}")

    def test_unknown_keywords_are_refused(self):
        for rule in ({"minimun": 1}, {"properties": {"a": {"format": "date"}}}, {"type": "float"}):
            with self.assertRaises(schema.SchemaError):
                schema.check_schema(rule)
        with self.assertRaises(schema.SchemaError):
            schema.errors(1, {"$ref": "#/definitions/none", "definitions": {}})


class MetadataSchemaTest(unittest.TestCase):
    """The committed schema file itself."""

    def test_file_is_supported_and_closed(self):
        document = schema.load(SCHEMA_FILE)
        self.assertEqual(set(document["required"]), set(document["properties"]))
        self.assertTrue(schema.errors({}, document))

    def test_file_is_a_valid_draft_7_schema(self):
        try:
            import jsonschema
        except ImportError:
            self.skipTest("jsonschema is not installed")
        document = json.loads(SCHEMA_FILE.read_text(encoding="utf-8"))
        jsonschema.Draft7Validator.check_schema(copy.deepcopy(document))


if __name__ == "__main__":
    unittest.main()
