"""Build the answer-blind, source-only input for the separate Web B1 review.

Only saved renderer-owned sources and the question enter the packet. Images are
copied from the original model messages, never reopened from filesystem paths.
Positional checks establish their saved source association, not visual meaning.
This module does not alter the frozen A2 message builder or reference protocol.
"""
from __future__ import annotations

import base64
import binascii
from collections import Counter
import hashlib
import re
from typing import Any
from urllib.parse import urlsplit

from .answer_verification import CITABLE_FIELDS, SPAN_RE, build_source_catalog
from .condition_evidence import build_index, render_refs


VERSION = 1
ANALYSIS_HEADERS = (
    "## Support Analysis",
    "## Unverified Retrieval-Agent Analysis",
    "## Retrieval analysis to check against the source observations",
)
_BRAND = re.compile(r"\b(?:magento|reddit|postmill)\b", re.I)
_SOURCE_ANNOTATION = re.compile(r"^\[SOURCE ([^\s]+): canonical position ")
_DATA_IMAGE = re.compile(r"^data:image/[A-Za-z0-9.+-]+;base64,([A-Za-z0-9+/]*={0,2})$")


def is_web_prompt(prompt: dict[str, Any], catalog: dict[str, Any]) -> bool:
    """Recognize the existing Web environments using only question/source URLs."""
    question = prompt.get("question_text")
    if isinstance(question, str) and _BRAND.search(question):
        return True
    sources = catalog.get("sources", {})
    if not isinstance(sources, dict):
        return False
    for source in sources.values():
        if not isinstance(source, dict) or source.get("kind") != "state":
            continue
        value = source.get("url")
        if not isinstance(value, str):
            continue
        try:
            parsed = urlsplit(value)
            if (parsed.scheme in {"http", "https"}
                    and parsed.hostname in {"localhost", "127.0.0.1", "::1"}
                    and parsed.port in {9080, 9082, 9083}):
                return True
        except ValueError:
            continue
    return False


def _raw_catalog(prompt: dict[str, Any], catalog: dict[str, Any],
                 index: dict[str, Any]) -> dict[str, Any]:
    memory = prompt.get("memory_context")
    if not isinstance(memory, list):
        raise ValueError("missing_saved_memory_context")
    for item in memory:
        if (not isinstance(item, dict) or item.get("type") not in {"text", "image"}
                or not isinstance(item.get("value"), str)):
            raise ValueError("invalid_saved_memory_item")
        if item["type"] == "image" and not item["value"]:
            raise ValueError("empty_saved_image_identity")
    # Derive allowed trajectories from renderer boundaries, never question IDs,
    # evaluation metadata, summaries, or caller-added catalog entries.
    trajectories = list(dict.fromkeys(
        match.group(1) for item in memory if item["type"] == "text"
        if (match := SPAN_RE.match(item["value"])) is not None))
    original = build_source_catalog(memory, haystack_ids=trajectories,
        context_truncated=bool(prompt.get("memory_context_was_truncated", False)))
    if original["warnings"]:
        raise ValueError("ambiguous_original_source_boundaries")
    if not original["sources"]:
        raise ValueError("no_raw_saved_sources")
    supplied = catalog.get("sources")
    if not isinstance(supplied, dict) or set(supplied) != set(original["sources"]):
        raise ValueError("catalog_does_not_match_saved_sources")
    for sid, source in original["sources"].items():
        fields = ("id", "kind", "trajectory_id", "position") + CITABLE_FIELDS[source["kind"]]
        if not isinstance(supplied[sid], dict) or any(
                supplied[sid].get(field) != source.get(field) for field in fields):
            raise ValueError("catalog_does_not_match_saved_sources")
    # Rebuild to check offsets, hashes, every reference, and complete coverage.
    # A caller may use an alternate prefix, but must use the existing index form.
    try:
        first_sid = next(iter(original["sources"]))
        first_alias = index["sources"][first_sid]["alias"]
        if not isinstance(first_alias, str) or not first_alias.endswith("1"):
            raise ValueError("invalid_reference_index")
        expected = build_index(original, prefix=first_alias[:-1])
        if any(index.get(key) != expected[key] for key in ("sources", "aliases", "units")):
            raise ValueError("reference_index_does_not_match_sources")
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("invalid_reference_index") from exc
    return original


def _parts(messages: Any) -> list[dict[str, Any]]:
    if not isinstance(messages, list) or not messages:
        raise ValueError("missing_original_model_messages")
    result = []
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("invalid_original_model_messages")
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, str):
            # Extra conversation/answer text is never copied into the packet.
            result.append({"type": "text", "text": content})
        elif isinstance(content, list) and all(isinstance(part, dict) for part in content):
            result.extend(content)
        else:
            raise ValueError("invalid_original_user_content")
    if not result:
        raise ValueError("missing_original_user_content")
    return result


def _image_part(part: dict[str, Any]) -> dict[str, Any]:
    value = part.get("image_url")
    if part.get("type") != "image_url" or not isinstance(value, dict):
        raise ValueError("saved_image_requires_original_data_url")
    encoded = value.get("url")
    match = _DATA_IMAGE.fullmatch(encoded) if isinstance(encoded, str) else None
    if not match or not match.group(1):
        raise ValueError("invalid_or_missing_saved_image_data")
    try:
        if not base64.b64decode(match.group(1), validate=True):
            raise ValueError("empty_saved_image_data")
    except (binascii.Error, ValueError) as exc:
        raise ValueError("invalid_or_missing_saved_image_data") from exc
    image_url = {"url": encoded}
    if "detail" in value:
        if value["detail"] not in {"auto", "low", "high", "original"}:
            raise ValueError("invalid_saved_image_detail")
        image_url["detail"] = value["detail"]
    return {"type": "image_url", "image_url": image_url}


def _match_saved_parts(prompt: dict[str, Any], messages: Any, *,
                       log: bool = False) -> tuple[dict[int, dict[str, Any]], dict[str, Any] | None]:
    """Match the complete memory sequence and question, including every image."""
    memory = prompt["memory_context"]
    question = prompt["question_text"]
    question_block = "### Question to answer:\n" + question
    memory_text = {item["value"] for item in memory if item["type"] == "text"}
    position, saw_question = 0, False
    images: dict[int, dict[str, Any]] = {}
    question_image = None
    for part in _parts(messages):
        kind = part.get("type")
        if kind == "text":
            value = part.get("text")
            if not isinstance(value, str):
                raise ValueError("invalid_saved_text_part")
            if (position < len(memory) and memory[position]["type"] == "text"
                    and value == memory[position]["value"]):
                if saw_question:
                    raise ValueError("memory_after_saved_question")
                position += 1
            elif value.lstrip("\n") == question_block:
                if position != len(memory) or saw_question:
                    raise ValueError("saved_question_or_memory_order_mismatch")
                saw_question = True
            elif value in memory_text or value.lstrip("\n").startswith("### Question to answer:\n"):
                raise ValueError("saved_text_does_not_match_memory_or_question")
            elif position == 0 and not saw_question and value in {"### Memory context:\n", "### Memory context:\n(empty)"}:
                continue
            elif position < len(memory) and memory[position]["type"] == "image":
                raise ValueError("saved_source_image_context_interrupted")
            # Other user text, including old answers and instructions, is ignored.
        elif kind in {"image_url", "image_path"}:
            if position < len(memory):
                if memory[position]["type"] != "image" or saw_question:
                    raise ValueError("saved_image_order_mismatch")
                identity = memory[position]["value"]
                target = position
                position += 1
            else:
                if not saw_question or prompt.get("question_image") is None or question_image is not None:
                    raise ValueError("unexpected_saved_question_image")
                identity = prompt["question_image"]
                target = None
            if kind == "image_path" and log:
                if part.get("image_path") != identity:
                    raise ValueError("logged_image_identity_mismatch")
                image = {"type": "image_path", "image_path": identity}
            else:
                image = _image_part(part)
                if identity.startswith("data:") and identity != image["image_url"]["url"]:
                    raise ValueError("saved_image_data_mismatch")
            if target is None:
                question_image = image
            else:
                images[target] = image
        else:
            raise ValueError("unsupported_saved_user_part")
    if position != len(memory) or not saw_question:
        raise ValueError("saved_messages_do_not_match_memory_and_question")
    if (prompt.get("question_image") is not None) != (question_image is not None):
        raise ValueError("missing_saved_question_image")
    return images, question_image


def _source_text(sid: str, original: dict[str, Any], index: dict[str, Any]) -> str:
    source = original["sources"][sid]
    lines = [f"SOURCE {index['sources'][sid]['alias']} | source_id={sid} | kind={source['kind']}"]
    if source["kind"] == "task":
        lines.append("TASK SPECIFICATION: intended work only; not observed execution or success.")
    else:
        lines.append(f"Canonical state position: {source['position']}; displayed state label: "
                     f"{source['displayed_state_index']}.")
        lines.append("Completeness describes only this saved snapshot, not hidden UI or other states.")
        lines.append(f"Original saved text complete: {str(source['complete_saved_text']).lower()}.")
    for field in CITABLE_FIELDS[source["kind"]]:
        heading = field.upper()
        if field == "action":
            heading += " (STORED ACTION; ALIGNMENT UNKNOWN; not proof of success or a causal edge)"
        lines.append(heading)
        refs = index["sources"][sid]["fields"][field]["refs"]
        lines.append(render_refs(refs, index) if refs else "(no nonblank text recorded in this field)")
    return "\n".join(lines)


def _check_image_path_owner(identity: str, source: dict[str, Any]) -> None:
    # Standard exports encode the trajectory and state in screenshot paths.
    # Check that extra evidence when available without opening the path. Older
    # exports may use displayed state labels rather than canonical positions.
    match = re.search(r"(?:^|/)screenshots/([^/]+)/(\d+)\.[A-Za-z0-9]+$", identity)
    if match and (match.group(1) != source["trajectory_id"] or int(match.group(2)) not in {
            source["position"], source["displayed_state_index"]}):
        raise ValueError("saved_image_path_source_mismatch")


def build_packet(prompt: dict[str, Any], catalog: dict[str, Any], index: dict[str, Any]) -> dict[str, Any]:
    """Return OpenAI user content parts and diagnostics; never mutate inputs.

    Requires the original ``messages`` field, not a diagnostic export stripped
    of data URLs. ``prompt_messages`` is checked against it when present, using
    saved image paths or bytes; it is never sent to the model.
    """
    question = prompt.get("question_text")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("missing_original_question_text")
    question_identity = prompt.get("question_image")
    if question_identity is not None and (not isinstance(question_identity, str) or not question_identity):
        raise ValueError("invalid_saved_question_image_identity")
    original = _raw_catalog(prompt, catalog, index)
    images, question_image = _match_saved_parts(prompt, prompt.get("messages"))
    checked_image_log = False
    if "prompt_messages" in prompt:
        logged, logged_question = _match_saved_parts(prompt, prompt["prompt_messages"], log=True)
        for position, image in images.items():
            if logged[position]["type"] == "image_url" and logged[position] != image:
                raise ValueError("logged_image_bytes_or_detail_mismatch")
        if (question_image is not None and logged_question["type"] == "image_url"
                and logged_question != question_image):
            raise ValueError("logged_question_image_bytes_or_detail_mismatch")
        checked_image_log = True
    content = [{"type": "text", "text": "QUESTION\n" + question}]
    emitted: set[str] = set()
    image_bindings = []
    removed_headers: Counter[str] = Counter()
    removed_chars = 0
    current_state = None
    for position, item in enumerate(prompt["memory_context"]):
        if item["type"] == "image":
            if current_state is None:
                raise ValueError("saved_image_has_no_original_source_owner")
            _check_image_path_owner(item["value"], original["sources"][current_state])
            image = images[position]
            content.append({"type": "text", "text": f"SOURCE IMAGE | source_id={current_state} | "
                            "recorded screenshot of the immediately preceding source state"})
            content.append(image)
            image_bindings.append({"kind": "source", "source_id": current_state,
                "memory_index": position, "data_url_sha256": hashlib.sha256(
                    image["image_url"]["url"].encode()).hexdigest()})
            continue
        value = item["value"]
        annotation = original["annotations"].get(position, "")
        source_match = _SOURCE_ANNOTATION.match(annotation)
        current_state = source_match.group(1) if source_match else None
        if current_state:
            content.append({"type": "text", "text": _source_text(current_state, original, index)})
            emitted.add(current_state)
            continue
        span = SPAN_RE.match(value)
        if span:
            sid = span.group(1) + ":task"
            if sid in original["sources"] and sid not in emitted:
                content.append({"type": "text", "text": _source_text(sid, original, index)})
                emitted.add(sid)
            continue
        # Only renderer-owned, standalone analysis items are counted as removed.
        # The same words occurring inside a raw observation or task stay intact.
        first_line = value.split("\n", 1)[0].rstrip("\r")
        if first_line in ANALYSIS_HEADERS:
            removed_headers[first_line] += 1
            removed_chars += len(value)
    if emitted != set(original["sources"]):
        raise ValueError("saved_source_omitted_from_packet")
    if question_image is not None:
        content.append({"type": "text", "text": "QUESTION IMAGE | user's current question context; "
                        "not a screenshot of a historical source state"})
        content.append(question_image)
        image_bindings.append({"kind": "question", "source_id": None, "memory_index": None,
            "data_url_sha256": hashlib.sha256(question_image["image_url"]["url"].encode()).hexdigest()})
    return {"content": content, "diagnostics": {
        "version": VERSION, "source_count": len(emitted),
        "state_source_count": sum(source["kind"] == "state" for source in original["sources"].values()),
        "task_source_count": sum(source["kind"] == "task" for source in original["sources"].values()),
        "removed_analysis_headers": dict(removed_headers),
        "removed_analysis_count": sum(removed_headers.values()), "removed_analysis_chars": removed_chars,
        "removed_analysis_items": sum(removed_headers.values()),
        "removed_analysis_by_header": dict(removed_headers),
        "memory_image_count": len(images), "question_image_count": int(question_image is not None),
        "source_images": len(images), "question_images": int(question_image is not None),
        "image_count": len(image_bindings), "image_bindings": image_bindings,
        "saved_image_log_checked": checked_image_log,
        "image_verification_scope": "saved order and source/question association; no filesystem reload or visual verification",
        "source_only": True, "original_prompt_unchanged": True,
    }}
