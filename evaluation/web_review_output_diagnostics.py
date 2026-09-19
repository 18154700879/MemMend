"""Body-free B1 output diagnostics; leaves the frozen parser/validator unchanged."""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from memory_modules.web_evidence_review import parse_review, validate_assessment


_PARSER_CODES = {"invalid_review_json", "duplicate_review_field", "invalid_json_constant"}
_JSON_MESSAGES = {
    "Expecting value", "Extra data", "Expecting property name enclosed in double quotes",
    "Expecting ':' delimiter", "Expecting ',' delimiter", "Invalid control character at",
    "Unterminated string starting at", "Invalid \\escape", "Invalid \\uXXXX escape",
    "Unexpected UTF-8 BOM (decode using utf-8-sig)",
}
_POSITION_BASIS = (
    "Positions refer to JSONDecodeError.doc: parse_review first strips surrounding "
    "whitespace and unwraps one complete multiline JSON/code fence when matched. "
    "pos is zero-based; lineno and colno are one-based. These are not raw response offsets."
)


def _profile(text: Any) -> dict[str, Any]:
    if not isinstance(text, str):
        return {"content_chars": None, "content_sha256": None,
                "prefix_kind": "non_string", "starts_fence": False}
    stripped = text.strip()
    if not stripped:
        prefix = "empty"
    elif stripped.startswith("```"):
        prefix = "fence"
    elif stripped[0] in '{["':
        prefix = {"{": "object", "[": "array", '"': "string"}[stripped[0]]
    elif stripped[0] == "\ufeff":
        prefix = "bom"
    elif stripped[0].isdigit() or stripped[0] == "-":
        prefix = "number"
    elif re.match(r"(?:true|false|null)\b", stripped):
        prefix = "literal"
    else:
        prefix = "other"
    return {"content_chars": len(text),
            "content_sha256": hashlib.sha256(text.encode("utf-8", errors="surrogatepass")).hexdigest(),
            "content_sha256_encoding": "utf-8 (surrogatepass)",
            "prefix_kind": prefix, "starts_fence": stripped.startswith("```")}


def diagnose_review_output(text, job) -> dict[str, Any]:
    """Return phase-specific safe metadata without content, reasoning or exception text.

    This function diagnoses the existing protocol; it never extracts a JSON
    substring, repairs text, changes validation rules, or changes an answer.
    """
    result = {**_profile(text), "valid": False, "errors": [], "stage": "parse",
              "exception_type": None, "parsed_json_object": False}
    try:
        value = parse_review(text)
    except json.JSONDecodeError as exc:
        result.update(errors=["invalid_review_json"], exception_type="JSONDecodeError",
                      json_error={"lineno": exc.lineno, "colno": exc.colno, "pos": exc.pos,
                                  "msg": exc.msg if exc.msg in _JSON_MESSAGES else "JSON decoding failed",
                                  "position_basis": _POSITION_BASIS,
                                  "parser_input_chars": len(exc.doc)})
        return result
    except Exception as exc:
        # Only fixed codes deliberately raised by the frozen parser are copied.
        # Arbitrary exception messages may contain source or model text.
        code = exc.args[0] if len(exc.args) == 1 and isinstance(exc.args[0], str) else None
        result.update(errors=[code if code in _PARSER_CODES else "invalid_review_json"],
                      exception_type=type(exc).__name__)
        return result

    result["parsed_json_object"] = True
    try:
        assessment = validate_assessment(value, job["catalog"], job["question"], job.get("reference_index"))
        result.update(valid=assessment["valid"], errors=assessment["errors"], stage="validation")
        result["issue_paths"] = [{key: issue[key] for key in ("code", "path", "check_id") if key in issue}
                                 for issue in assessment.get("issues", [])]
    except Exception as exc:
        result.update(valid=False, errors=["review_validation_exception"],
                      stage="validation_exception", exception_type=type(exc).__name__)
    return result
