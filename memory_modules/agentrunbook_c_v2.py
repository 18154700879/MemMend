from __future__ import annotations

import ast
import json
import math
import re
from difflib import SequenceMatcher
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
import numpy as np
from openai import OpenAI

from .agentrunbook_c import AgentRunbookC
from .codex import (
    read_memory_output_status,
    relative_symlink,
    save_json,
    utc_now_iso,
)
from .memory import MemoryConfig, MemoryContextItem, register_memory, require
from .credential_pool import make_sync_http_client, redact_credentials
from .complete_evidence import build_packet, replay_candidates, question_hash
from .evidence_first import (
    AGENT_INSTRUCTIONS as EVIDENCE_FIRST_INSTRUCTIONS,
    AGENT_SYSTEM_INSTRUCTIONS as EVIDENCE_FIRST_SYSTEM_INSTRUCTIONS,
    prepare_candidates as prepare_evidence_candidates,
    render_selected_spans,
)
from .memory_output import recover_final_response
from .focused_search import WORKFLOW_INSTRUCTIONS as FOCUSED_WORKFLOW, SAVE_INSTRUCTIONS, VERSION as FOCUSED_VERSION
from .oai_agents_sdk import (
    CODEX_SYSTEM_INSTRUCTIONS,
    OaiAgentsSDKRunner,
    OaiAgentsSDKRunnerConfig,
    ensure_non_negative_int,
    normalize_openai_base_url,
    ensure_positive_float,
    ensure_positive_int,
    ensure_string,
)


DEFAULT_HYBRID_PREFILTER_TOP_K = 18
DEFAULT_HYBRID_PREFILTER_MAX_TRAJECTORY_CHARS = 16000
NAVIGATION_MODES = {"agent_only", "semantic_top10", "label_aware_top10"}
DEFAULT_HYBRID_PREFILTER_BATCH_SIZE = 8
DEFAULT_EVIDENCE_SLICE_RADIUS = 1
DEFAULT_EVIDENCE_SLICE_TOP_K = 12
DEFAULT_EVIDENCE_SLICES_PER_TRAJECTORY = 3
DEFAULT_EVIDENCE_SLICE_MAX_CHARS = 6000
READER_EVIDENCE_PACKET_SCHEMA_VERSION = 2
DEFAULT_READER_EVIDENCE_PACKET_MAX_ITEMS = 12
DEFAULT_READER_EVIDENCE_PACKET_MAX_ITEM_CHARS = 6000
DEFAULT_READER_EVIDENCE_PACKET_MAX_TOTAL_CHARS = 72000
READER_EVIDENCE_PACKET_PROTOCOL = """# Reader evidence packet protocol

The following items contain query-focused excerpts of recorded observations and directly linked actions. Retrieval similarity is ranking metadata, not evidentiary confidence. Task goals are not evidence.

Assess the evidence internally as SUPPORTED, CONTRADICTED, or INSUFFICIENT.
- SUPPORTED: answer from the observed evidence in the required boxed form.
- CONTRADICTED: identify the exact entity, action, transition, or procedural step contradicted by the observations, and explain that contradiction inside \\boxed{...}.
- A complete bounded list, an explicit item count, or a complete local action/observation chain may establish that an alleged extra item or step is absent within that scope.
- An expanded queried control whose visible option rows exactly match its reported suggestion count is a complete bounded list. Evaluate that observation on its own; unrelated controls or later interaction states do not invalidate it.
- A field is mandatory only when its own control is marked `required` or carries `Mandatory - must be populated before Submit`; being blank does not make it mandatory.
- Mere nonappearance in a partial excerpt does not establish absence.
- INSUFFICIENT: output exactly \\boxed{UNKNOWN}; never output INSUFFICIENT as the boxed answer.
- Do not combine labels or values from different pages, forms, dialogs, fields, or widgets.
- Do not infer unrecorded outcomes or treat retrieval rank as proof."""
DEFAULT_HYBRID_QUERY_INSTRUCTION = (
    "Given a question about past agent trajectories, retrieve relevant memory entries that help answer it."
)
PREFILTER_INSTRUCTION_SUFFIX = (
    "\n\nWhen retrieval_hints.json is present, read it first. Its ranked candidates are "
    "recall-oriented hints, not supporting evidence. Verify exact states with "
    "scripts/inspect_trajectory.py, and expand beyond the shortlist when the candidates are "
    "weak, incomplete, or contradictory. For static absence or form comparisons, inspect every "
    "named side and verify every requested property independently. A blank field is not necessarily "
    "mandatory: require a `required` attribute or a `Mandatory - must be populated before Submit` "
    "marker attached to that field. Task goals and mere nonappearance are not evidence of a field, "
    "option, or difference. If the observations contradict the premise, state the correction; if "
    "they do not establish a complete bounded scope, report insufficient evidence."
)
EVIDENCE_SLICING_INSTRUCTION_SUFFIX = (
    " Ranked evidence_slices are question-derived navigation targets, not proof or final "
    "citations. Inspect their original states with scripts/inspect_trajectory.py --state or "
    "--span, choose trajectory_spans independently, and search outside all hints when needed."
)
EVIDENCE_SLICING_WARNING = (
    "Navigation hints only; inspect the original trajectory states before selecting evidence."
)
LABEL_AWARE_METADATA_VERSION = 1
LABEL_AWARE_WARNING = (
    "Labels and recommended spans are deterministic retrieval hints, not evidence or asserted facts."
)
TOKEN_RE = re.compile(r"[a-z0-9_-]{3,}|[㐀-鿿]{2,}", re.IGNORECASE)
A11Y_OBJECT_RE = re.compile(r"^\s*\[([A-Za-z0-9_-]+)\]\s*(.+)$", re.MULTILINE)
ACTION_NAME_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)")
STOP_TERMS = {
    "about",
    "after",
    "before",
    "could",
    "does",
    "from",
    "have",
    "into",
    "should",
    "that",
    "their",
    "then",
    "there",
    "these",
    "this",
    "using",
    "what",
    "when",
    "where",
    "which",
    "with",
    "would",
}
OPERATION_ALIASES = {
    "add": ("add", "create", "new"),
    "click": ("click", "press", "select", "choose"),
    "delete": ("delete", "remove"),
    "edit": ("edit", "change", "update", "modify"),
    "navigate": ("navigate", "open", "visit", "go"),
    "save": ("save", "submit", "apply", "confirm"),
    "search": ("search", "find", "lookup", "filter"),
    "type": ("type", "enter", "fill", "input"),
}
NEGATIVE_PATTERNS = (
    "not found",
    "no result",
    "no matching",
    "does not exist",
    "doesn't exist",
    "doesn’t exist",
    "not available",
    "unavailable",
    "cannot",
    "can't",
    "can’t",
    "disabled",
    "nothing happened",
    "no change",
)
FAILURE_PATTERNS = (
    "error",
    "failed",
    "failure",
    "blocked",
    "denied",
    "invalid",
    "unable",
    "unsuccessful",
    "timed out",
)
PRECONDITION_PATTERNS = ("required", "must first", "before you can", "prerequisite")
SIDE_EFFECT_PATTERNS = (
    "also change",
    "also update",
    "automatically",
    "as a result",
    "causes",
    "triggered",
)
PREMISE_PATTERNS = (
    "why didn't",
    "why didn’t",
    "why did not",
    "why couldn't",
    "why couldn’t",
    "why can't",
    "why can’t",
    "why cannot",
    "does not exist",
    "doesn't exist",
    "doesn’t exist",
    "not available",
    "not shown",
    "not happen",
    "incorrect premise",
    "wrong premise",
    "is it true",
)
COMPARISON_PATTERNS = (
    "compare",
    "compared to",
    "difference",
    "differ",
    "versus",
    " vs ",
    " but not ",
    "both",
    "respectively",
)
PROCEDURE_PATTERNS = ("how do", "how to", "steps", "procedure", "sequence", "workflow")
EXISTENCE_PATTERNS = ("is there", "does .* exist", "available", "shown", "present")
PACKET_QUERY_STOP_TERMS = STOP_TERMS | {
    "and",
    "are",
    "but",
    "few",
    "for",
    "more",
    "not",
    "one",
    "only",
    "our",
    "the",
    "working",
} | {
    alias
    for aliases in OPERATION_ALIASES.values()
    for alias in aliases
} | {
    "additional",
    "another",
    "answer",
    "automatically",
    "company",
    "english",
    "extra",
    "field",
    "fields",
    "final",
    "first",
    "form",
    "fourth",
    "happens",
    "many",
    "mark",
    "name",
    "other",
    "portal",
    "second",
    "service",
    "servicenow",
    "short",
    "step",
    "steps",
    "third",
    "phrase",
    "phrases",
}
PACKET_COMPLETENESS_RE = re.compile(
    r"(?:\b\d+\s+(?:suggestions?|results?|items?|options?|records?)\b|"
    r"\bno (?:matches|records|results)(?: found| to display)?\b|"
    r"\bshowing rows\s+1\s+to\s+(\d+)\s+of\s+(\d+)\b)",
    re.IGNORECASE,
)
PACKET_ABSENCE_RE = re.compile(
    r"\b(?:besides|additional|another|other|extra|fifth|sixth|seventh|eighth|ninth|"
    r"tenth|second|third|fourth)\b|\bhow many\b",
    re.IGNORECASE,
)
PACKET_TRANSITION_RE = re.compile(
    r"(?:\b(?:after|before|becomes?|became|changes|changed|updates|updated|updating|"
    r"automatically)\b|\b(?:result|effect)\s+of\b|\bwhat happened\b)",
    re.IGNORECASE,
)
PACKET_TERMINAL_RE = re.compile(
    r"\b(?:completed|deleted|removed|saved|successfully|closed|finished)\b",
    re.IGNORECASE,
)
PACKET_OPERATION_PATTERNS = {
    "add": re.compile(
        r"\b(?:add|adds|added|adding|create|creates|created|creating)\b",
        re.IGNORECASE,
    ),
    "click": re.compile(
        r"\b(?:click|clicks|clicked|clicking|press|presses|pressed|pressing)\b",
        re.IGNORECASE,
    ),
    "delete": re.compile(
        r"\b(?:delete|deletes|deleted|deleting|remove|removes|removed|removing)\b",
        re.IGNORECASE,
    ),
    "edit": re.compile(
        r"\b(?:edit|edits|edited|editing|modify|modifies|modified|modifying|"
        r"change|changes|changed|changing|update|updates|updated|updating)\b",
        re.IGNORECASE,
    ),
    "navigate": re.compile(
        r"\b(?:navigate|navigates|navigated|navigating|visit|visits|visited|"
        r"visiting|go(?:es|ing)?\s+to|open|opens|opened|opening)\b",
        re.IGNORECASE,
    ),
    "save": re.compile(
        r"\b(?:save|saves|saved|saving|submit|submits|submitted|submitting|"
        r"apply|applies|applied|applying|confirm|confirms|confirmed|confirming)\b",
        re.IGNORECASE,
    ),
    "search": re.compile(
        r"\b(?:search|searches|searched|searching|find|finds|found|finding|"
        r"lookup|lookups|filter|filters|filtered|filtering)\b",
        re.IGNORECASE,
    ),
    "type": re.compile(
        r"\b(?:type|types|typed|typing|enter|enters|entered|entering|"
        r"fill|fills|filled|filling)\b",
        re.IGNORECASE,
    ),
}
PACKET_OPERATION_NOUN_PHRASES = (
    re.compile(r"\b(?:change requests?|change management|update sets?)\b", re.IGNORECASE),
)


class InsufficientReaderEvidenceCoverage(RuntimeError):
    pass


@register_memory
class AgentRunbookCV2(AgentRunbookC):
    memory_type = "agentrunbook_c_v2"

    def __init__(self, memory_params: dict[str, object]) -> None:
        sdk_params_obj = memory_params.get(
            "query_openai_sdk_params",
            memory_params.get("query_codex_params", memory_params.get("codex_params", {})),
        )
        require(
            isinstance(sdk_params_obj, dict),
            "agentrunbook_c_v2 query_openai_sdk_params must be an object",
        )
        sdk_params = dict(sdk_params_obj)

        model = ensure_string(sdk_params.get("model"), field_name="query_openai_sdk_params.model")
        reasoning_effort = ensure_string(
            sdk_params.get("reasoning_effort"),
            field_name="query_openai_sdk_params.reasoning_effort",
        )
        timeout_seconds = ensure_positive_float(
            sdk_params.get("timeout_seconds"),
            field_name="query_openai_sdk_params.timeout_seconds",
        )
        max_attempts = ensure_positive_int(
            sdk_params.get("max_attempts", sdk_params.get("max_retries")),
            field_name="query_openai_sdk_params.max_attempts/max_retries",
        )

        base_params = dict(memory_params)
        base_params["query_codex_params"] = {
            # Satisfies the inherited CodexMemory initializer; v2 executes the SDK runner instead.
            "binary": sys.executable,
            "model": model,
            "reasoning_effort": reasoning_effort,
            "timeout_seconds": timeout_seconds,
            "max_retries": max_attempts,
            "prompt": sdk_params.get("prompt", memory_params.get("prompt", "")) or None,
            "extra_config": [],
            "extra_args": [],
        }
        if base_params["query_codex_params"]["prompt"] is None:
            base_params["query_codex_params"].pop("prompt")

        super().__init__(base_params)

        embedding_params_obj = memory_params.get("embedding_params", {})
        prefilter_params_obj = memory_params.get("hybrid_prefilter_params", {})
        packet_params_obj = memory_params.get("reader_evidence_packet_params", {})
        require(isinstance(embedding_params_obj, dict), "embedding_params must be an object")
        require(
            isinstance(prefilter_params_obj, dict),
            "hybrid_prefilter_params must be an object",
        )
        require(
            isinstance(packet_params_obj, dict),
            "reader_evidence_packet_params must be an object",
        )
        embedding_params = dict(embedding_params_obj)
        prefilter_params = dict(prefilter_params_obj)
        packet_params = dict(packet_params_obj)
        prefilter_enabled = prefilter_params.get("enabled", False)
        require(
            isinstance(prefilter_enabled, bool),
            "hybrid_prefilter_params.enabled must be a boolean",
        )
        self.hybrid_prefilter_enabled = prefilter_enabled
        label_aware_enabled = prefilter_params.get("label_aware", False)
        require(
            isinstance(label_aware_enabled, bool),
            "hybrid_prefilter_params.label_aware must be a boolean",
        )
        require(
            not label_aware_enabled or prefilter_enabled,
            "Label-aware prefilter requires hybrid_prefilter_params.enabled",
        )
        self.label_aware_prefilter_enabled = label_aware_enabled
        inferred_navigation_mode = (
            "label_aware_top10"
            if label_aware_enabled
            else "semantic_top10"
            if prefilter_enabled
            else "agent_only"
        )
        navigation_mode = memory_params.get("navigation_mode", inferred_navigation_mode)
        require(
            navigation_mode in NAVIGATION_MODES,
            "navigation_mode must be agent_only, semantic_top10, or label_aware_top10",
        )
        require(
            navigation_mode == inferred_navigation_mode,
            "navigation_mode does not match hybrid_prefilter_params",
        )
        self.navigation_mode = str(navigation_mode)
        evidence_slicing_enabled = prefilter_params.get("evidence_slicing", False)
        require(
            isinstance(evidence_slicing_enabled, bool),
            "hybrid_prefilter_params.evidence_slicing must be a boolean",
        )
        require(
            not evidence_slicing_enabled or prefilter_enabled,
            "Evidence slicing requires hybrid_prefilter_params.enabled",
        )
        self.evidence_slicing_enabled = evidence_slicing_enabled
        self.evidence_slice_radius = ensure_non_negative_int(
            prefilter_params.get("slice_radius", DEFAULT_EVIDENCE_SLICE_RADIUS),
            field_name="hybrid_prefilter_params.slice_radius",
        )
        self.evidence_slice_top_k = ensure_positive_int(
            prefilter_params.get("slice_top_k", DEFAULT_EVIDENCE_SLICE_TOP_K),
            field_name="hybrid_prefilter_params.slice_top_k",
        )
        self.evidence_slices_per_trajectory = ensure_positive_int(
            prefilter_params.get(
                "slices_per_trajectory",
                DEFAULT_EVIDENCE_SLICES_PER_TRAJECTORY,
            ),
            field_name="hybrid_prefilter_params.slices_per_trajectory",
        )
        self.evidence_slice_max_chars = ensure_positive_int(
            prefilter_params.get("slice_max_chars", DEFAULT_EVIDENCE_SLICE_MAX_CHARS),
            field_name="hybrid_prefilter_params.slice_max_chars",
        )
        packet_enabled = packet_params.get("enabled", False)
        require(
            isinstance(packet_enabled, bool),
            "reader_evidence_packet_params.enabled must be a boolean",
        )
        require(
            not packet_enabled or prefilter_enabled,
            "Reader evidence packet requires hybrid_prefilter_params.enabled",
        )
        require(
            not packet_enabled or evidence_slicing_enabled,
            "Reader evidence packet requires hybrid_prefilter_params.evidence_slicing",
        )
        packet_schema_version = packet_params.get(
            "schema_version",
            READER_EVIDENCE_PACKET_SCHEMA_VERSION,
        )
        if packet_enabled:
            require(
                isinstance(packet_schema_version, int)
                and not isinstance(packet_schema_version, bool)
                and packet_schema_version == READER_EVIDENCE_PACKET_SCHEMA_VERSION,
                (
                    "reader_evidence_packet_params.schema_version must be "
                    f"{READER_EVIDENCE_PACKET_SCHEMA_VERSION}"
                ),
            )
        self.reader_evidence_packet_enabled = packet_enabled
        self.reader_evidence_packet_schema_version = READER_EVIDENCE_PACKET_SCHEMA_VERSION
        self.reader_evidence_packet_max_items = ensure_positive_int(
            (
                packet_params.get("max_items", DEFAULT_READER_EVIDENCE_PACKET_MAX_ITEMS)
                if packet_enabled
                else DEFAULT_READER_EVIDENCE_PACKET_MAX_ITEMS
            ),
            field_name="reader_evidence_packet_params.max_items",
        )
        self.reader_evidence_packet_max_item_chars = ensure_positive_int(
            (
                packet_params.get(
                    "max_item_chars",
                    DEFAULT_READER_EVIDENCE_PACKET_MAX_ITEM_CHARS,
                )
                if packet_enabled
                else DEFAULT_READER_EVIDENCE_PACKET_MAX_ITEM_CHARS
            ),
            field_name="reader_evidence_packet_params.max_item_chars",
        )
        self.reader_evidence_packet_max_total_chars = ensure_positive_int(
            (
                packet_params.get(
                    "max_total_chars",
                    DEFAULT_READER_EVIDENCE_PACKET_MAX_TOTAL_CHARS,
                )
                if packet_enabled
                else DEFAULT_READER_EVIDENCE_PACKET_MAX_TOTAL_CHARS
            ),
            field_name="reader_evidence_packet_params.max_total_chars",
        )
        self.hybrid_prefilter_top_k = ensure_positive_int(
            prefilter_params.get("top_k", DEFAULT_HYBRID_PREFILTER_TOP_K),
            field_name="hybrid_prefilter_params.top_k",
        )
        self.hybrid_prefilter_max_trajectory_chars = ensure_positive_int(
            prefilter_params.get(
                "max_trajectory_chars",
                DEFAULT_HYBRID_PREFILTER_MAX_TRAJECTORY_CHARS,
            ),
            field_name="hybrid_prefilter_params.max_trajectory_chars",
        )
        self.hybrid_prefilter_batch_size = ensure_positive_int(
            prefilter_params.get("batch_size", DEFAULT_HYBRID_PREFILTER_BATCH_SIZE),
            field_name="hybrid_prefilter_params.batch_size",
        )
        if self.hybrid_prefilter_enabled:
            self.hybrid_embedding_model = ensure_string(
                embedding_params.get("model"), field_name="embedding_params.model"
            )
            self.hybrid_embedding_base_url = ensure_string(
                embedding_params.get("base_url"), field_name="embedding_params.base_url"
            )
            self.hybrid_embedding_api_keys_env = ensure_string(
                embedding_params.get("api_keys_env", "EMBEDDING_API_KEYS"),
                field_name="embedding_params.api_keys_env",
            )
            self.hybrid_embedding_api_key_env = ensure_string(
                embedding_params.get("api_key_env", "EMBEDDING_API_KEY"),
                field_name="embedding_params.api_key_env",
            )
            self.hybrid_query_instruction = ensure_string(
                embedding_params.get("query_instruction", DEFAULT_HYBRID_QUERY_INSTRUCTION),
                field_name="embedding_params.query_instruction",
            )
            self.prefilter_query_prompt = self.codex_prompt + PREFILTER_INSTRUCTION_SUFFIX
            if self.evidence_slicing_enabled:
                self.prefilter_query_prompt += EVIDENCE_SLICING_INSTRUCTION_SUFFIX
        else:
            self.hybrid_embedding_model = ""
            self.hybrid_embedding_base_url = ""
            self.hybrid_embedding_api_keys_env = "EMBEDDING_API_KEYS"
            self.hybrid_embedding_api_key_env = "EMBEDDING_API_KEY"
            self.hybrid_query_instruction = DEFAULT_HYBRID_QUERY_INSTRUCTION
        self._hybrid_prefilter_lock = threading.Lock()
        self._hybrid_embedding_client: OpenAI | None = None
        self._hybrid_prefilter_entries: list[dict[str, Any]] = []
        self._hybrid_prefilter_embeddings = np.zeros((0, 0), dtype=np.float32)
        self._hybrid_prefilter_index_signature: tuple[str, ...] | None = None
        self._reader_evidence_packet_local = threading.local()

        complete_params = memory_params.get("complete_evidence_params", {})
        require(isinstance(complete_params, dict), "complete_evidence_params must be an object")
        self.complete_evidence_enabled = complete_params.get("enabled", False)
        require(isinstance(self.complete_evidence_enabled, bool), "complete_evidence_params.enabled must be boolean")
        self.complete_evidence_params = dict(complete_params)
        if self.complete_evidence_enabled:
            require(self.navigation_mode == "semantic_top10" and self.hybrid_prefilter_top_k == 10,
                    "B complete evidence requires semantic_top10 with top_k=10")
            require(not self.evidence_slicing_enabled and not self.reader_evidence_packet_enabled,
                    "B complete evidence cannot be combined with legacy slicing/packet modes")
            require(complete_params.get("schema_version", 1) == 1, "Unsupported complete evidence version")
            for name, default in {"max_items": 24, "max_unit_chars": 60000, "max_total_chars": 200000,
                                  "max_states": 20, "max_event_steps": 6}.items():
                self.complete_evidence_params[name] = ensure_positive_int(
                    complete_params.get(name, default), field_name=f"complete_evidence_params.{name}")
            require(self.complete_evidence_params["max_states"] <= 20, "B retains the 20-state source budget")
            replay_dir = complete_params.get("baseline_run_dir")
            require(replay_dir is None or isinstance(replay_dir, str) and Path(replay_dir).is_dir(),
                    "B baseline_run_dir must be an existing A run directory")

        first_params = memory_params.get("evidence_first_params", {})
        require(isinstance(first_params, dict), "evidence_first_params must be an object")
        self.evidence_first_enabled = first_params.get("enabled", False)
        require(isinstance(self.evidence_first_enabled, bool), "evidence_first_params.enabled must be boolean")
        self.evidence_first_params = dict(first_params)
        self._evidence_first_local = threading.local()
        if self.evidence_first_enabled:
            require(self.navigation_mode == "semantic_top10" and self.hybrid_prefilter_top_k == 10,
                    "Evidence-first requires semantic_top10 with top_k=10")
            require(not self.complete_evidence_enabled and not self.evidence_slicing_enabled
                    and not self.reader_evidence_packet_enabled,
                    "Evidence-first cannot be combined with B or legacy slicing/packet modes")
            require(first_params.get("schema_version", 1) == 1, "Unsupported evidence-first version")
            for name, default in {"max_items": 16, "max_unit_chars": 40000,
                                  "max_total_chars": 160000, "max_event_steps": 6}.items():
                self.evidence_first_params[name] = ensure_positive_int(
                    first_params.get(name, default), field_name=f"evidence_first_params.{name}")
            self.evidence_first_params.setdefault("action_alignment", "auto")
            require(self.evidence_first_params["action_alignment"] in {"auto", "incoming", "outgoing"},
                    "Evidence-first action_alignment must be auto, incoming, or outgoing")
            self.evidence_first_params.setdefault("expand_transitions", True)
            require(isinstance(self.evidence_first_params["expand_transitions"], bool),
                    "evidence_first_params.expand_transitions must be boolean")
            self.query_instruction_text = EVIDENCE_FIRST_INSTRUCTIONS
            self.prefilter_query_prompt = (
                "Read INSTRUCTION.md, question.json, retrieval_hints.json, and, if present, "
                "evidence_candidates.json. Inspect the most relevant source units and resolve "
                "the question's assumptions. Search the full haystack when evidence is missing. "
                "Call save_memory as soon as useful evidence is found to save a valid checkpoint."
            )

        self.focused_search_enabled = memory_params.get("focused_search", False)
        self.memory_output_tool_requested = memory_params.get("memory_output_tool", False)
        self.query_image_input_enabled = memory_params.get("query_image_input", False)
        require(isinstance(self.query_image_input_enabled, bool), "query_image_input must be boolean")
        if self.query_image_input_enabled:
            require(not self.complete_evidence_enabled, "Question image input requires an Agent retrieval mode")
        require(isinstance(self.focused_search_enabled, bool) and isinstance(self.memory_output_tool_requested, bool),
                "focused_search and memory_output_tool must be booleans")
        if self.focused_search_enabled:
            require(self.navigation_mode == "semantic_top10" and self.hybrid_prefilter_top_k == 10,
                    "Focused search requires the unchanged semantic Top-10")
            require(not any((self.complete_evidence_enabled, self.evidence_first_enabled,
                             self.evidence_slicing_enabled, self.reader_evidence_packet_enabled)),
                    "Focused search uses original Agent spans and cannot be combined with evidence-packet variants")
            self.query_instruction_text += FOCUSED_WORKFLOW
            self.prefilter_query_prompt += (
                " After reading the Top-10 hints, run python scripts/search_evidence.py for local state navigation. "
                "Use its --label, --timeline, --task and paged --state modes to verify exact sources as needed."
            )
        if self.memory_output_tool_requested:
            require(not self.complete_evidence_enabled, "The memory-output tool requires an Agent retrieval mode")
            self.query_instruction_text += SAVE_INSTRUCTIONS
            if self.hybrid_prefilter_enabled:
                self.prefilter_query_prompt += SAVE_INSTRUCTIONS
        self.memory_output_tool_enabled = self.evidence_first_enabled or self.memory_output_tool_requested

        self.sdk_model = model
        self.sdk_reasoning_effort = reasoning_effort
        self.sdk_timeout_seconds = timeout_seconds
        self.sdk_max_attempts = max_attempts
        self.codex_max_attempts = max_attempts
        max_turns = sdk_params.get("max_turns")
        self.sdk_max_turns = (
            None
            if max_turns is None
            else ensure_positive_int(
                max_turns,
                field_name="query_openai_sdk_params.max_turns",
            )
        )
        self.sdk_base_url = ensure_string(
            sdk_params.get("base_url"),
            field_name="query_openai_sdk_params.base_url",
        )
        self.sdk_api_keys_env = ensure_string(
            sdk_params.get("api_keys_env"),
            field_name="query_openai_sdk_params.api_keys_env",
        )
        self.sdk_api_key_env = ensure_string(
            sdk_params.get("api_key_env"),
            field_name="query_openai_sdk_params.api_key_env",
        )
        self.tool_timeout_seconds = ensure_positive_float(
            sdk_params.get("tool_timeout_seconds"),
            field_name="query_openai_sdk_params.tool_timeout_seconds",
        )
        self.max_tool_output_chars = ensure_positive_int(
            sdk_params.get("max_tool_output_chars"),
            field_name="query_openai_sdk_params.max_tool_output_chars",
        )
        self.transport = ensure_string(
            sdk_params.get("transport", "chat_completions"),
            field_name="query_openai_sdk_params.transport",
        )
        require(
            self.transport == "chat_completions",
            "agentrunbook_c_v2 only supports transport='chat_completions'",
        )
        self.api_connect_timeout_seconds = ensure_positive_float(
            sdk_params.get("api_connect_timeout_seconds", 15.0),
            field_name="query_openai_sdk_params.api_connect_timeout_seconds",
        )
        self.api_read_timeout_seconds = ensure_positive_float(
            sdk_params.get("api_read_timeout_seconds", 300.0),
            field_name="query_openai_sdk_params.api_read_timeout_seconds",
        )
        self.api_write_timeout_seconds = ensure_positive_float(
            sdk_params.get("api_write_timeout_seconds", 300.0),
            field_name="query_openai_sdk_params.api_write_timeout_seconds",
        )
        self.api_pool_timeout_seconds = ensure_positive_float(
            sdk_params.get("api_pool_timeout_seconds", 300.0),
            field_name="query_openai_sdk_params.api_pool_timeout_seconds",
        )
        self.api_max_retries = ensure_non_negative_int(
            sdk_params.get("api_max_retries", 0),
            field_name="query_openai_sdk_params.api_max_retries",
        )
        self.context_compaction_enabled = bool(
            sdk_params.get("context_compaction_enabled", True)
        )
        self.context_soft_limit_chars = ensure_positive_int(
            sdk_params.get("context_soft_limit_chars", 500000),
            field_name="query_openai_sdk_params.context_soft_limit_chars",
        )
        self.context_hard_limit_chars = ensure_positive_int(
            sdk_params.get("context_hard_limit_chars", 750000),
            field_name="query_openai_sdk_params.context_hard_limit_chars",
        )
        require(
            self.context_soft_limit_chars < self.context_hard_limit_chars,
            "context soft limit must be smaller than hard limit",
        )
        self.context_recent_tool_outputs = ensure_non_negative_int(
            sdk_params.get("context_recent_tool_outputs", 4),
            field_name="query_openai_sdk_params.context_recent_tool_outputs",
        )
        self.context_receipt_chars = ensure_positive_int(
            sdk_params.get("context_receipt_chars", 1200),
            field_name="query_openai_sdk_params.context_receipt_chars",
        )
        self.require_model_input_filter = bool(
            sdk_params.get("require_model_input_filter", True)
        )
        self.sdk_runner = OaiAgentsSDKRunner(
            OaiAgentsSDKRunnerConfig(
                model=self.sdk_model,
                reasoning_effort=self.sdk_reasoning_effort,
                timeout_seconds=self.sdk_timeout_seconds,
                max_turns=self.sdk_max_turns,
                api_keys_env=self.sdk_api_keys_env,
                api_key_env=self.sdk_api_key_env,
                base_url=self.sdk_base_url,
                tool_timeout_seconds=self.tool_timeout_seconds,
                max_tool_output_chars=self.max_tool_output_chars,
                agent_name="AgentRunbookCOpenAISDK",
                transport=self.transport,
                api_connect_timeout_seconds=self.api_connect_timeout_seconds,
                api_read_timeout_seconds=self.api_read_timeout_seconds,
                api_write_timeout_seconds=self.api_write_timeout_seconds,
                api_pool_timeout_seconds=self.api_pool_timeout_seconds,
                api_max_retries=self.api_max_retries,
                context_compaction_enabled=self.context_compaction_enabled,
                context_soft_limit_chars=self.context_soft_limit_chars,
                context_hard_limit_chars=self.context_hard_limit_chars,
                context_recent_tool_outputs=self.context_recent_tool_outputs,
                context_receipt_chars=self.context_receipt_chars,
                require_model_input_filter=self.require_model_input_filter,
                system_instructions=(EVIDENCE_FIRST_SYSTEM_INSTRUCTIONS if self.evidence_first_enabled else
                                     CODEX_SYSTEM_INSTRUCTIONS + SAVE_INSTRUCTIONS if self.memory_output_tool_requested else None),
                enable_memory_output_tool=self.memory_output_tool_enabled,
                include_question_image=self.query_image_input_enabled,
            )
        )

    @staticmethod
    def _normalize_embedding_rows(vectors: list[list[float]]) -> np.ndarray:
        if not vectors:
            return np.zeros((0, 0), dtype=np.float32)
        array = np.asarray(vectors, dtype=np.float32)
        require(array.ndim == 2, "Hybrid prefilter embeddings must form a 2D matrix")
        norms = np.linalg.norm(array, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return array / norms

    @staticmethod
    def _label_tokens(value: Any, *, limit: int = 64) -> list[str]:
        text = value if isinstance(value, str) else ""
        tokens = {
            token.lower()
            for token in TOKEN_RE.findall(text)
            if token.lower() not in STOP_TERMS
        }
        return sorted(tokens)[:limit]

    @staticmethod
    def _url_scope(value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            return ""
        parsed = urlparse(value.strip())
        host = parsed.netloc.lower()
        parts = [part.lower() for part in parsed.path.split("/") if part][:2]
        return "/".join([host, *parts]) if host else "/".join(parts)

    @staticmethod
    def _action_details(value: Any) -> tuple[str, list[str]]:
        if not isinstance(value, str) or not value.strip():
            return "", []
        action = value.strip()
        fallback = ACTION_NAME_RE.match(action)
        operation = fallback.group(1).lower() if fallback else ""
        object_ids: list[str] = []
        try:
            parsed = ast.parse(action, mode="eval")
            if isinstance(parsed.body, ast.Call):
                call = parsed.body
                if isinstance(call.func, ast.Name):
                    operation = call.func.id.lower()
                elif isinstance(call.func, ast.Attribute):
                    operation = call.func.attr.lower()
                indexes = (0, 1) if operation == "drag_and_drop" else (0,)
                for index in indexes:
                    if index >= len(call.args):
                        continue
                    arg = call.args[index]
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                        object_id = arg.value.strip()
                        if re.fullmatch(r"[A-Za-z]*\d+[A-Za-z0-9_-]*", object_id):
                            object_ids.append(object_id)
        except (SyntaxError, ValueError):
            pass
        return operation, list(dict.fromkeys(object_ids))

    @staticmethod
    def _canonical_operation(operation: str) -> str:
        lowered = operation.lower()
        for canonical, aliases in OPERATION_ALIASES.items():
            if lowered == canonical or lowered in aliases:
                return canonical
        return lowered

    @staticmethod
    def _signal(
        label: str,
        *,
        rule: str,
        source: str,
        state_indices: list[int],
        confidence: float,
    ) -> dict[str, Any]:
        return {
            "label": label,
            "kind": "heuristic",
            "confidence": confidence,
            "rule": rule,
            "source": source,
            "state_indices": state_indices,
        }

    @classmethod
    def _trajectory_label_metadata(cls, trajectory: dict[str, Any]) -> dict[str, Any]:
        """Derive bounded retrieval metadata from one canonical trajectory only."""
        states_value = trajectory.get("states", [])
        states = states_value if isinstance(states_value, list) else []
        start_scope = cls._url_scope(trajectory.get("start_url"))
        scopes = {start_scope} if start_scope else set()
        operations: set[str] = set()
        object_ids: set[str] = set()
        entity_terms: set[str] = set()
        state_locations: list[dict[str, Any]] = []
        action_object_links: list[dict[str, Any]] = []
        signals: list[dict[str, Any]] = []
        integrity: list[dict[str, Any]] = []
        transitions: list[dict[str, Any]] = []
        normalized_states: list[dict[str, Any]] = []
        has_screenshot = False

        entity_terms.update(cls._label_tokens(trajectory.get("goal"), limit=32))
        entity_terms.update(cls._label_tokens(trajectory.get("outcome"), limit=16))
        trajectory_text = " ".join(
            value
            for value in (trajectory.get("goal"), trajectory.get("outcome"))
            if isinstance(value, str)
        ).lower()
        operations.update(
            canonical
            for canonical, aliases in OPERATION_ALIASES.items()
            if any(re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", trajectory_text) for alias in aliases)
        )
        top_actions = trajectory.get("actions", [])
        if isinstance(top_actions, list):
            for action in top_actions:
                operation, ids = cls._action_details(action)
                if operation:
                    operations.add(cls._canonical_operation(operation))
                action_text = action if isinstance(action, str) else ""
                lowered_action = action_text.lower()
                operations.update(
                    canonical
                    for canonical, aliases in OPERATION_ALIASES.items()
                    if any(
                        re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", lowered_action)
                        for alias in aliases
                    )
                )
                object_ids.update(ids)
                entity_terms.update(cls._label_tokens(action, limit=12))

        for position, state_value in enumerate(states):
            if not isinstance(state_value, dict):
                integrity.append(
                    {"label": "integrity.invalid_state", "state_indices": [position]}
                )
                continue
            state = state_value
            state_index = state.get("state_index")
            if state_index != position:
                integrity.append(
                    {
                        "label": "integrity.index_mismatch",
                        "state_indices": [position],
                        "observed_state_index": state_index,
                    }
                )
            screenshot = state.get("screenshot")
            if isinstance(screenshot, str) and screenshot:
                has_screenshot = True
            else:
                integrity.append(
                    {"label": "integrity.missing_screenshot", "state_indices": [position]}
                )
            state_url = state.get("url") if isinstance(state.get("url"), str) else ""
            state_url = state_url.strip()
            scope = cls._url_scope(state_url)
            if scope:
                scopes.add(scope)
            if scope:
                state_locations.append({"state_index": position, "scope": scope})
            action = state.get("action")
            operation, ids = cls._action_details(action)
            if operation:
                operations.add(cls._canonical_operation(operation))
            object_ids.update(ids)
            text = state.get("text") if isinstance(state.get("text"), str) else ""
            thoughts = (
                state.get("thoughts") if isinstance(state.get("thoughts"), str) else ""
            )
            action_text = action if isinstance(action, str) else ""
            lowered_action = action_text.lower()
            operations.update(
                canonical
                for canonical, aliases in OPERATION_ALIASES.items()
                if any(
                    re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", lowered_action)
                    for alias in aliases
                )
            )
            combined = "\n".join((action_text, thoughts, text)).lower()
            entity_terms.update(cls._label_tokens(action_text, limit=12))
            object_matches = A11Y_OBJECT_RE.findall(text[:12000])
            state_object_ids = sorted({match[0] for match in object_matches})
            object_ids.update(state_object_ids)
            for _object_id, label_text in object_matches:
                entity_terms.update(cls._label_tokens(label_text, limit=8))
            transition_operation = cls._canonical_operation(operation) if operation else ""
            if ids:
                target_text = " ".join(
                    label_text
                    for object_id, label_text in object_matches
                    if object_id in ids
                ).lower()
                target_operations = [
                    canonical
                    for canonical, aliases in OPERATION_ALIASES.items()
                    if any(
                        re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", target_text)
                        for alias in aliases
                    )
                ]
                if target_operations:
                    transition_operation = target_operations[0]
                    operations.update(target_operations)
            if ids:
                action_object_links.append(
                    {
                        "state_index": position,
                        "operation": transition_operation,
                        "object_ids": ids,
                    }
                )
            if not text:
                integrity.append(
                    {"label": "integrity.missing_text", "state_indices": [position]}
                )
            if any(pattern in combined for pattern in NEGATIVE_PATTERNS):
                signals.append(
                    cls._signal(
                        "negative_evidence",
                        rule="negative_language",
                        source="state.action_thoughts_text",
                        state_indices=[position],
                        confidence=0.8,
                    )
                )
            if any(pattern in combined for pattern in FAILURE_PATTERNS):
                signals.append(
                    cls._signal(
                        "failure_gotcha",
                        rule="failure_language",
                        source="state.action_thoughts_text",
                        state_indices=[position],
                        confidence=0.8,
                    )
                )
            if any(pattern in combined for pattern in PRECONDITION_PATTERNS):
                signals.append(
                    cls._signal(
                        "precondition",
                        rule="precondition_language",
                        source="state.thoughts_text",
                        state_indices=[position],
                        confidence=0.65,
                    )
                )
            if any(pattern in combined for pattern in SIDE_EFFECT_PATTERNS):
                signals.append(
                    cls._signal(
                        "side_effect",
                        rule="side_effect_language",
                        source="state.thoughts_text",
                        state_indices=[position],
                        confidence=0.55,
                    )
                )
            normalized_text = " ".join(text.lower().split())[:12000]
            normalized_states.append(
                {
                    "position": position,
                    "url": state_url,
                    "text": normalized_text,
                    "objects": state_object_ids,
                    "has_action": bool(action_text.strip()),
                    "operation": transition_operation,
                }
            )

        for previous, current in zip(normalized_states, normalized_states[1:]):
            previous_index = int(previous["position"])
            current_index = int(current["position"])
            if current_index != previous_index + 1:
                continue
            url_changed = previous["url"] != current["url"]
            text_changed = previous["text"] != current["text"]
            previous_objects = set(previous["objects"])
            current_objects = set(current["objects"])
            added_objects = sorted(current_objects - previous_objects)[:12]
            removed_objects = sorted(previous_objects - current_objects)[:12]
            transitions.append(
                {
                    "start_state_index": previous_index,
                    "end_state_index": current_index,
                    "action_operation": previous["operation"],
                    "url_changed": url_changed,
                    "observation_changed": text_changed,
                    "added_object_ids": added_objects,
                    "removed_object_ids": removed_objects,
                }
            )
            if previous["has_action"] and not url_changed:
                similarity = SequenceMatcher(
                    None,
                    previous["text"][:4000],
                    current["text"][:4000],
                    autojunk=False,
                ).ratio()
                if previous["text"] and similarity >= 0.98:
                    signals.append(
                        cls._signal(
                            "no_effect",
                            rule="action_then_near_identical_state",
                            source="adjacent_states",
                            state_indices=[previous_index, current_index],
                            confidence=0.7,
                        )
                    )
                    if previous["operation"] == "save":
                        signals.append(
                            cls._signal(
                                "failure_gotcha",
                                rule="save_then_near_identical_state",
                                source="adjacent_states",
                                state_indices=[previous_index, current_index],
                                confidence=0.65,
                            )
                        )

        outcome_text = (
            trajectory.get("outcome")
            if isinstance(trajectory.get("outcome"), str)
            else ""
        ).lower()
        if any(pattern in outcome_text for pattern in FAILURE_PATTERNS):
            signals.append(
                cls._signal(
                    "failure_gotcha",
                    rule="failure_outcome_language",
                    source="trajectory.outcome",
                    state_indices=[],
                    confidence=0.9,
                )
            )
        labels = {"static_fact"}
        if normalized_states:
            labels.add("existence_check")
        if len(normalized_states) > 1:
            labels.add("dynamic_transition")
        if any(state["has_action"] for state in normalized_states):
            labels.add("procedure_sequence")
        labels.update(str(signal["label"]) for signal in signals)
        integrity_labels = sorted({str(item["label"]) for item in integrity})
        deduplicated_signals: list[dict[str, Any]] = []
        seen_signals: set[tuple[Any, ...]] = set()
        for signal in signals:
            key = (signal["label"], tuple(signal["state_indices"]), signal["rule"])
            if key not in seen_signals:
                seen_signals.add(key)
                deduplicated_signals.append(signal)

        return {
            "version": LABEL_AWARE_METADATA_VERSION,
            "scopes": sorted(scopes)[:16],
            "operations": sorted(operations)[:24],
            "object_ids": sorted(object_ids)[:32],
            "has_screenshot": has_screenshot,
            "entity_terms": sorted(entity_terms)[:64],
            "state_locations": state_locations[:32],
            "action_object_links": action_object_links[:32],
            "evidence_kinds": sorted(labels),
            "integrity_labels": integrity_labels,
            "signals": deduplicated_signals[:32],
            "transitions": transitions[:32],
            "integrity": integrity[:16],
        }

    @classmethod
    def _infer_label_query_intent(
        cls,
        *,
        query_text: str,
        has_image: bool,
    ) -> dict[str, Any]:
        normalized = " ".join(query_text.lower().split())
        operations = sorted(
            operation
            for operation, aliases in OPERATION_ALIASES.items()
            if any(re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", normalized) for alias in aliases)
        )
        premise_sensitive = any(pattern in normalized for pattern in PREMISE_PATTERNS)
        negative = premise_sensitive or any(pattern in normalized for pattern in NEGATIVE_PATTERNS)
        failure = any(pattern in normalized for pattern in FAILURE_PATTERNS) or any(
            term in normalized for term in ("gotcha", "unexpected", "went wrong", "problem")
        )
        procedure = any(pattern in normalized for pattern in PROCEDURE_PATTERNS)
        existence = any(re.search(pattern, normalized) for pattern in EXISTENCE_PATTERNS)
        comparison = any(pattern in normalized for pattern in COMPARISON_PATTERNS)
        precondition = any(pattern in normalized for pattern in PRECONDITION_PATTERNS)
        side_effect = any(pattern in normalized for pattern in SIDE_EFFECT_PATTERNS)
        explicit_effect_check = any(
            pattern in normalized
            for pattern in ("what happened", "result of", "effect", "persist", "changed")
        )
        static_comparison = comparison and not explicit_effect_check
        effect_check = premise_sensitive or explicit_effect_check
        evidence_kinds: list[str] = []
        if negative or premise_sensitive:
            evidence_kinds.append("negative_evidence")
        if failure or premise_sensitive:
            evidence_kinds.append("failure_gotcha")
        if effect_check:
            evidence_kinds.extend(("dynamic_transition", "no_effect"))
        if procedure:
            evidence_kinds.append("procedure_sequence")
        if existence:
            evidence_kinds.append("existence_check")
        if precondition:
            evidence_kinds.append("precondition")
        if side_effect:
            evidence_kinds.append("side_effect")
        if not evidence_kinds:
            evidence_kinds.append("static_fact")
        return {
            "source": "query_text_and_image_only",
            "terms": cls._label_tokens(query_text, limit=32),
            "operations": operations,
            "evidence_kinds": list(dict.fromkeys(evidence_kinds)),
            "premise_sensitive": premise_sensitive,
            "comparison": comparison,
            "static_comparison": static_comparison,
            "has_image": has_image,
        }

    @staticmethod
    def _bounded_overlap(left: set[str], right: set[str]) -> float:
        if not left or not right:
            return 0.0
        return min(len(left & right) / max(min(len(left), 8), 1), 1.0)

    @classmethod
    def _label_match_scores(
        cls,
        *,
        intent: dict[str, Any],
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        query_terms = set(intent.get("terms", []))
        entity_terms = set(metadata.get("entity_terms", []))
        scope_terms: set[str] = set()
        for scope in metadata.get("scopes", []):
            scope_terms.update(cls._label_tokens(scope, limit=16))
        entity_score = max(
            cls._bounded_overlap(query_terms, entity_terms),
            cls._bounded_overlap(query_terms, scope_terms),
        )
        operation_score = cls._bounded_overlap(
            set(intent.get("operations", [])), set(metadata.get("operations", []))
        )
        if intent.get("has_image") and metadata.get("has_screenshot"):
            entity_score = min(entity_score + 0.1, 1.0)
        requested_evidence = set(intent.get("evidence_kinds", []))
        available_evidence = set(metadata.get("evidence_kinds", []))
        evidence_score = cls._bounded_overlap(requested_evidence, available_evidence)
        negative_evidence = {"negative_evidence", "failure_gotcha", "no_effect"}
        negative_score = cls._bounded_overlap(
            requested_evidence & negative_evidence,
            available_evidence & negative_evidence,
        )
        matched_labels = sorted(
            set(intent.get("evidence_kinds", [])) & set(metadata.get("evidence_kinds", []))
        )
        matched_terms = sorted(query_terms & (entity_terms | scope_terms))[:12]
        matched_operations = sorted(
            set(intent.get("operations", [])) & set(metadata.get("operations", []))
        )
        return {
            "entity_score": min(max(entity_score, 0.0), 1.0),
            "operation_score": min(max(operation_score, 0.0), 1.0),
            "evidence_score": min(max(evidence_score, 0.0), 1.0),
            "negative_score": min(max(negative_score, 0.0), 1.0),
            "matched_labels": matched_labels,
            "matched_terms": matched_terms,
            "matched_operations": matched_operations,
        }

    @staticmethod
    def _recommended_label_spans(
        *,
        intent: dict[str, Any],
        metadata: dict[str, Any],
    ) -> list[dict[str, Any]]:
        requested = set(intent.get("evidence_kinds", []))
        spans: list[dict[str, Any]] = []
        seen: set[tuple[int, int, str]] = set()
        for signal in metadata.get("signals", []):
            if not isinstance(signal, dict):
                continue
            indices = signal.get("state_indices")
            label = signal.get("label")
            if (
                not isinstance(indices, list)
                or not indices
                or not all(isinstance(index, int) and not isinstance(index, bool) for index in indices)
                or not isinstance(label, str)
                or (requested and label not in requested)
            ):
                continue
            start = min(indices)
            end = max(indices)
            key = (start, end, label)
            if key in seen:
                continue
            seen.add(key)
            spans.append(
                {
                    "start_state_index": start,
                    "end_state_index": end,
                    "signal": label,
                    "kind": signal.get("kind", "heuristic"),
                    "confidence": signal.get("confidence", 0.0),
                    "source": signal.get("source", "unknown"),
                }
            )
            if len(spans) == 3:
                break
        if not spans and "dynamic_transition" in requested:
            for transition in metadata.get("transitions", [])[:2]:
                if not isinstance(transition, dict):
                    continue
                start = transition.get("start_state_index")
                end = transition.get("end_state_index")
                if (
                    not isinstance(start, int)
                    or isinstance(start, bool)
                    or not isinstance(end, int)
                    or isinstance(end, bool)
                ):
                    continue
                spans.append(
                    {
                        "start_state_index": start,
                        "end_state_index": end,
                        "signal": "dynamic_transition",
                        "kind": "direct",
                        "source": "adjacent_states",
                    }
                )
        return spans

    @staticmethod
    def _stable_rank(indexes: list[int], values: list[float]) -> list[int]:
        return sorted(indexes, key=lambda index: (-values[index], index))

    @classmethod
    def _diversified_label_indexes(
        cls,
        *,
        scored: list[dict[str, Any]],
        top_k: int,
        premise_sensitive: bool,
    ) -> tuple[list[int], dict[int, list[str]]]:
        all_indexes = list(range(len(scored)))
        semantic = cls._stable_rank(all_indexes, [item["semantic_score"] for item in scored])
        final = cls._stable_rank(all_indexes, [item["final_score"] for item in scored])
        affinity = cls._stable_rank(
            all_indexes,
            [max(item["entity_score"], item["operation_score"]) for item in scored],
        )
        selected: list[int] = []
        reasons: dict[int, list[str]] = {}

        def take(ranking: list[int], count: int, reason: str, predicate=lambda _item: True) -> None:
            added = 0
            for index in ranking:
                if len(selected) >= top_k or added >= count:
                    break
                item = scored[index]
                if not predicate(item) or index in reasons:
                    continue
                selected.append(index)
                reasons[index] = [reason]
                added += 1

        if premise_sensitive:
            take(semantic, 4, "semantic")
            take(
                final,
                2,
                "negative_evidence",
                lambda item: bool(
                    {"negative_evidence", "no_effect"} & set(item["evidence_kinds"])
                ),
            )
            take(
                final,
                2,
                "failure_gotcha",
                lambda item: "failure_gotcha" in item["evidence_kinds"],
            )
            take(
                final,
                1,
                "observed_transition_comparison",
                lambda item: "dynamic_transition" in item["evidence_kinds"]
                and not (
                    {"negative_evidence", "failure_gotcha", "no_effect"}
                    & set(item["evidence_kinds"])
                ),
            )
        else:
            take(semantic, 6, "semantic")
            take(
                affinity,
                2,
                "entity_or_operation",
                lambda item: max(item["entity_score"], item["operation_score"]) > 0.0,
            )
            take(
                final,
                1,
                "failure_or_partial",
                lambda item: bool(
                    {"negative_evidence", "failure_gotcha", "no_effect"}
                    & set(item["evidence_kinds"])
                ),
            )

        covered = {
            label for index in selected for label in scored[index]["evidence_kinds"]
        }
        diverse = sorted(
            (
                index
                for index in all_indexes
                if index not in reasons
                and set(scored[index]["evidence_kinds"]) - covered
            ),
            key=lambda index: (
                -len(set(scored[index]["evidence_kinds"]) - covered),
                -scored[index]["final_score"],
                index,
            ),
        )
        take(diverse, 1, "evidence_diversity")
        for index in final:
            if len(selected) >= top_k:
                break
            if index not in reasons:
                selected.append(index)
                reasons[index] = ["score_fill"]
        selected = sorted(
            selected[:top_k],
            key=lambda index: (-scored[index]["final_score"], index),
        )
        return selected, reasons

    def _get_hybrid_embedding_client(self) -> OpenAI:
        if self._hybrid_embedding_client is None:
            timeout = httpx.Timeout(1200.0, connect=15.0)
            http_client = make_sync_http_client(
                keys_env=self.hybrid_embedding_api_keys_env,
                single_env=self.hybrid_embedding_api_key_env,
                timeout=timeout,
            )
            try:
                self._hybrid_embedding_client = OpenAI(
                    base_url=normalize_openai_base_url(self.hybrid_embedding_base_url),
                    api_key="credential-pool-managed",
                    http_client=http_client,
                    max_retries=3,
                    timeout=timeout,
                )
            except Exception:
                http_client.close()
                raise
        return self._hybrid_embedding_client

    def _embed_hybrid_texts(self, texts: list[str], *, is_query: bool) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        prepared = [
            (
                f"Instruct: {self.hybrid_query_instruction}\nQuery: {text.strip()}"
                if is_query
                else text.strip()
            )
            for text in texts
        ]
        vectors: list[list[float]] = []
        client = self._get_hybrid_embedding_client()
        for start in range(0, len(prepared), self.hybrid_prefilter_batch_size):
            response = client.embeddings.create(
                model=self.hybrid_embedding_model,
                input=prepared[start : start + self.hybrid_prefilter_batch_size],
            )
            vectors.extend(item.embedding for item in sorted(response.data, key=lambda item: item.index))
        require(
            len(vectors) == len(texts),
            f"Hybrid prefilter embedding count mismatch: expected {len(texts)}, got {len(vectors)}",
        )
        return self._normalize_embedding_rows(vectors)

    def _trajectory_prefilter_document(self, trajectory: dict[str, Any]) -> str:
        states = trajectory.get("states", [])
        require(isinstance(states, list), "Hybrid prefilter trajectory states must be a list")
        actions = trajectory.get("actions", [])
        action_lines = actions if isinstance(actions, list) else []
        header = "\n".join(
            [
                f"Trajectory ID: {trajectory.get('id', '')}",
                f"Goal: {trajectory.get('goal', '')}",
                f"Start URL: {trajectory.get('start_url', '')}",
                f"Outcome: {trajectory.get('outcome', '')}",
                "Full action sequence:",
                *[f"{index + 1}. {action}" for index, action in enumerate(action_lines)],
            ]
        ).strip()
        remaining_chars = max(self.hybrid_prefilter_max_trajectory_chars - len(header), 0)
        per_state_chars = max(200, remaining_chars // max(len(states), 1))
        state_parts: list[str] = []
        for state in states:
            if not isinstance(state, dict):
                continue
            text = state.get("text")
            text_value = text.strip() if isinstance(text, str) else ""
            if len(text_value) > per_state_chars:
                head_chars = per_state_chars // 2
                tail_chars = per_state_chars - head_chars
                text_value = f"{text_value[:head_chars]}\n...[truncated]...\n{text_value[-tail_chars:]}"
            state_parts.append(
                "\n".join(
                    [
                        f"State {state.get('state_index', '')}",
                        f"URL: {state.get('url', '')}",
                        f"Action: {state.get('action') or '<none>'}",
                        f"Thoughts: {state.get('thoughts') or '<none>'}",
                        "AXTree excerpt:",
                        text_value,
                    ]
                )
            )
        return (f"{header}\n\n" + "\n\n".join(state_parts))[
            : self.hybrid_prefilter_max_trajectory_chars
        ]

    @staticmethod
    def _truncate_middle(value: str, max_chars: int) -> str:
        if len(value) <= max_chars:
            return value
        marker = "\n...[truncated]...\n"
        if max_chars <= len(marker):
            return value[:max_chars]
        remaining = max_chars - len(marker)
        head_chars = (remaining + 1) // 2
        tail_chars = remaining - head_chars
        tail = value[-tail_chars:] if tail_chars else ""
        return f"{value[:head_chars]}{marker}{tail}"

    def _evidence_slice_document(
        self,
        *,
        trajectory: dict[str, Any],
        center_state_index: int,
        start_state_index: int,
        end_state_index: int,
    ) -> str:
        states = trajectory.get("states")
        require(isinstance(states, list), "Evidence slicing trajectory states must be a list")
        selected_states = states[start_state_index : end_state_index + 1]
        require(selected_states, "Evidence slicing window must contain at least one state")
        require(
            all(isinstance(state, dict) for state in selected_states),
            "Evidence slicing states must be objects",
        )
        goal = trajectory.get("goal")
        goal_text = goal.strip() if isinstance(goal, str) else ""
        header_lines = [f"Center state position: {center_state_index}"]
        if not self.reader_evidence_packet_enabled:
            header_lines.insert(0, f"Goal: {self._truncate_middle(goal_text, 1000)}")
        header = "\n".join(header_lines)
        state_headers: list[str] = []
        state_texts: list[str] = []
        for state_index, state in zip(
            range(start_state_index, end_state_index + 1),
            selected_states,
        ):
            url = state.get("url")
            action = state.get("action")
            text = state.get("text")
            state_headers.append(
                "\n".join(
                    [
                        f"State position: {state_index}",
                        f"URL: {url.strip() if isinstance(url, str) else ''}",
                        f"Destination-state action: {action.strip() if isinstance(action, str) and action.strip() else '<none>'}",
                        "AXTree:",
                    ]
                )
            )
            state_texts.append(text.strip() if isinstance(text, str) else "")

        separator_chars = 3 * len(state_headers)
        fixed_chars = len(header) + sum(len(item) for item in state_headers) + separator_chars
        require(
            fixed_chars <= self.evidence_slice_max_chars,
            "Evidence slicing structural headers exceed slice_max_chars",
        )
        text_budget = self.evidence_slice_max_chars - fixed_chars
        per_state_chars = text_budget // len(state_headers)
        remainder = text_budget % len(state_headers)
        parts = [header]
        for index, (state_header, state_text) in enumerate(zip(state_headers, state_texts)):
            budget = per_state_chars + (1 if index < remainder else 0)
            parts.append(f"{state_header}\n{self._truncate_middle(state_text, budget)}")
        document = "\n\n".join(parts)
        require(
            len(document) <= self.evidence_slice_max_chars,
            "Evidence slicing window exceeds slice_max_chars",
        )
        return document

    def _build_evidence_slice_windows(
        self,
        *,
        trajectory: dict[str, Any],
        trajectory_rank: int,
    ) -> list[dict[str, Any]]:
        states = trajectory.get("states")
        require(isinstance(states, list), "Evidence slicing trajectory states must be a list")
        trajectory_id = trajectory.get("id")
        require(
            isinstance(trajectory_id, str) and trajectory_id,
            "Evidence slicing trajectory id must be a non-empty string",
        )
        windows: list[dict[str, Any]] = []
        for center_state_index in range(len(states)):
            start_state_index = max(0, center_state_index - self.evidence_slice_radius)
            end_state_index = min(
                len(states) - 1,
                center_state_index + self.evidence_slice_radius,
            )
            windows.append(
                {
                    "trajectory_id": trajectory_id,
                    "trajectory_rank": trajectory_rank,
                    "center_state_index": center_state_index,
                    "start_state_index": start_state_index,
                    "end_state_index": end_state_index,
                    "document": self._evidence_slice_document(
                        trajectory=trajectory,
                        center_state_index=center_state_index,
                        start_state_index=start_state_index,
                        end_state_index=end_state_index,
                    ),
                }
            )
        return windows

    def _rank_evidence_slices(
        self,
        *,
        query_text: str,
        candidates: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        windows: list[dict[str, Any]] = []
        for trajectory_rank, candidate in enumerate(candidates, start=1):
            trajectory_id = candidate.get("trajectory_id")
            require(
                isinstance(trajectory_id, str) and trajectory_id,
                "Evidence slicing candidate trajectory id must be a non-empty string",
            )
            trajectory = self._load_stored_trajectory(trajectory_id)
            require(trajectory is not None, f"Could not load trajectory {trajectory_id}")
            require(
                trajectory.get("id") == trajectory_id,
                f"Evidence slicing trajectory id mismatch for {trajectory_id}",
            )
            windows.extend(
                self._build_evidence_slice_windows(
                    trajectory=trajectory,
                    trajectory_rank=trajectory_rank,
                )
            )
        if not windows:
            raise RuntimeError("Evidence slicing candidates contain no state windows")

        window_embeddings = self._embed_hybrid_texts(
            [window["document"] for window in windows],
            is_query=False,
        )
        query_embedding = self._embed_hybrid_texts([query_text.strip()], is_query=True)
        require(
            query_embedding.shape[1] == window_embeddings.shape[1],
            "Evidence slicing query/window embedding dimensions do not match",
        )
        scores = window_embeddings @ query_embedding[0]
        ranked_indexes = sorted(
            range(len(windows)),
            key=lambda index: (
                -float(scores[index]),
                windows[index]["trajectory_rank"],
                windows[index]["center_state_index"],
            ),
        )
        accepted: list[dict[str, Any]] = []
        accepted_ranges: dict[str, list[tuple[int, int]]] = {}
        trajectory_counts: dict[str, int] = {}
        for index in ranked_indexes:
            window = windows[index]
            trajectory_id = window["trajectory_id"]
            if trajectory_counts.get(trajectory_id, 0) >= self.evidence_slices_per_trajectory:
                continue
            start = window["start_state_index"]
            end = window["end_state_index"]
            if any(
                start <= accepted_end and accepted_start <= end
                for accepted_start, accepted_end in accepted_ranges.get(trajectory_id, [])
            ):
                continue
            accepted_ranges.setdefault(trajectory_id, []).append((start, end))
            trajectory_counts[trajectory_id] = trajectory_counts.get(trajectory_id, 0) + 1
            accepted.append(
                {
                    "rank": len(accepted) + 1,
                    "trajectory_id": trajectory_id,
                    "center_state_index": window["center_state_index"],
                    "start_state_index": start,
                    "end_state_index": end,
                    "score": float(scores[index]),
                }
            )
            if len(accepted) >= self.evidence_slice_top_k:
                break
        return accepted

    def _with_evidence_slices(
        self,
        *,
        result: dict[str, Any],
        query_text: str,
    ) -> dict[str, Any]:
        if not self.evidence_slicing_enabled:
            return result
        diagnostics: dict[str, Any] = {
            "enabled": True,
            "status": "ok",
            "query_source": "question_text_only",
            "radius": self.evidence_slice_radius,
            "top_k": self.evidence_slice_top_k,
            "per_trajectory_cap": self.evidence_slices_per_trajectory,
            "max_window_chars": self.evidence_slice_max_chars,
            "warning": EVIDENCE_SLICING_WARNING,
        }
        try:
            candidates = result.get("candidate_trajectories")
            require(isinstance(candidates, list), "Evidence slicing candidates must be a list")
            slices = self._rank_evidence_slices(
                query_text=query_text,
                candidates=candidates,
            )
        except Exception as exc:
            detail = redact_credentials(
                str(exc),
                keys_env=self.hybrid_embedding_api_keys_env,
                single_env=self.hybrid_embedding_api_key_env,
            )
            print(
                f"[evidence-slicing] fallback_to_trajectory_candidates: {type(exc).__name__}: {detail}",
                file=sys.stderr,
                flush=True,
            )
            diagnostics.update(
                {
                    "status": "fallback_to_trajectory_candidates",
                    "error_type": type(exc).__name__,
                    "error": detail,
                }
            )
            slices = []
        return {
            **result,
            "evidence_slicing": diagnostics,
            "evidence_slices": slices,
        }

    @staticmethod
    def _packet_coordinate(value: Any, *, field_name: str) -> int:
        require(
            isinstance(value, int) and not isinstance(value, bool) and value >= 0,
            f"Reader evidence packet {field_name} must be a non-negative integer",
        )
        return value

    @classmethod
    def _packet_query_terms(cls, query_text: str) -> list[str]:
        return [
            token
            for token in cls._label_tokens(query_text, limit=48)
            if token not in PACKET_QUERY_STOP_TERMS
        ]

    @staticmethod
    def _packet_matching_terms(query_terms: set[str], evidence_terms: set[str]) -> set[str]:
        return {
            query_term
            for query_term in query_terms
            if any(
                query_term == evidence_term
                or (
                    min(len(query_term), len(evidence_term)) >= 5
                    and (
                        query_term.startswith(evidence_term)
                        or evidence_term.startswith(query_term)
                    )
                )
                for evidence_term in evidence_terms
            )
        }

    @staticmethod
    def _packet_requested_operations(query_text: str) -> set[str]:
        normalized = query_text
        for noun_phrase in PACKET_OPERATION_NOUN_PHRASES:
            normalized = noun_phrase.sub(" ", normalized)
        return {
            operation
            for operation, pattern in PACKET_OPERATION_PATTERNS.items()
            if pattern.search(normalized)
        }

    @classmethod
    def _packet_observation_excerpt(
        cls,
        *,
        text: str,
        query_terms: set[str],
        action_object_ids: set[str],
        max_chars: int,
    ) -> tuple[str, dict[str, Any]]:
        lines = text.splitlines()
        if not lines or max_chars <= 0:
            return "", {
                "matched_line_count": 0,
                "selected_source_line_count": 0,
                "omitted_line_count": len(lines),
                "matched_terms": [],
                "matched_action_object_ids": [],
                "completeness_signals": [],
            }

        matched: set[int] = set()
        matched_terms: set[str] = set()
        matched_action_object_ids: set[str] = set()
        for index, line in enumerate(lines):
            line_terms = set(cls._label_tokens(line, limit=64))
            object_match = A11Y_OBJECT_RE.match(line)
            object_id = object_match.group(1) if object_match else ""
            term_matches = cls._packet_matching_terms(query_terms, line_terms)
            if term_matches or object_id in action_object_ids:
                matched.add(index)
                matched_terms.update(term_matches)
                if object_id in action_object_ids:
                    matched_action_object_ids.add(object_id)

        if not matched:
            return "", {
                "matched_line_count": 0,
                "selected_source_line_count": 0,
                "omitted_line_count": len(lines),
                "matched_terms": [],
                "matched_action_object_ids": [],
                "completeness_signals": [],
            }

        selected = set(matched)
        for index in tuple(matched):
            selected.update(range(max(0, index - 2), min(len(lines), index + 3)))
            indent = len(lines[index]) - len(lines[index].lstrip())
            for ancestor in range(index - 1, -1, -1):
                ancestor_indent = len(lines[ancestor]) - len(lines[ancestor].lstrip())
                if ancestor_indent < indent:
                    selected.add(ancestor)
                    indent = ancestor_indent
                    if indent == 0:
                        break
            for nearby in range(max(0, index - 8), min(len(lines), index + 9)):
                if PACKET_COMPLETENESS_RE.search(lines[nearby]):
                    selected.add(nearby)

        rendered_lines: list[str] = []
        rendered_source_indexes: list[int] = []
        used_chars = 0
        previous: int | None = None
        for index in sorted(selected):
            if previous is not None and index > previous + 1:
                marker = f"... {index - previous - 1} unrelated AXTree lines omitted ..."
                marker_separator = 1 if rendered_lines else 0
                if used_chars + marker_separator + len(marker) < max_chars:
                    rendered_lines.append(marker)
                    used_chars = len("\n".join(rendered_lines))
            line_separator = 1 if rendered_lines else 0
            remaining = max_chars - used_chars - line_separator
            if remaining <= 0:
                break
            bounded_line = cls._truncate_middle(lines[index], remaining)
            if not bounded_line:
                break
            rendered_lines.append(bounded_line)
            used_chars = len("\n".join(rendered_lines))
            rendered_source_indexes.append(index)
            previous = index
            if bounded_line != lines[index]:
                break

        excerpt = "\n".join(rendered_lines)
        completeness_signals = sorted(
            {
                match.group(0).strip()
                for index in rendered_source_indexes
                for match in PACKET_COMPLETENESS_RE.finditer(lines[index])
            }
        )
        return excerpt, {
            "matched_line_count": len(matched),
            "selected_source_line_count": len(rendered_source_indexes),
            "omitted_line_count": len(lines) - len(rendered_source_indexes),
            "matched_terms": sorted(matched_terms),
            "matched_action_object_ids": sorted(matched_action_object_ids),
            "completeness_signals": completeness_signals,
        }

    @classmethod
    def _packet_coverage_diagnostics(
        cls,
        *,
        query_text: str,
        source_spans: list[dict[str, Any]],
    ) -> dict[str, Any]:
        query_terms = set(cls._packet_query_terms(query_text))
        intent = cls._infer_label_query_intent(query_text=query_text, has_image=False)
        requested_operations = cls._packet_requested_operations(query_text)
        matched_terms: set[str] = set()
        anchored_operations: set[str] = set()
        observed_operations: set[str] = set()
        completeness_signals: set[str] = set()
        negative_signals: set[str] = set()
        scopes: set[str] = set()
        coherent_scope_groups: set[tuple[str, str]] = set()
        transition_count = 0
        relevant_transition_count = 0
        contiguous_action_count = 0
        terminal_signal = False
        covering_item_count = 0
        max_coherent_term_count = 0
        coherent_operation_coverage: set[str] = set()
        transition_coverage = False
        bounded_absence_coverage = False
        procedure_coverage = False
        coherent_item_count = 0
        ambiguous_scope_items: list[int] = []

        for span in source_spans:
            span_matched_terms = set(span.get("matched_terms", []))
            states_value = span.get("states", [])
            span_states = states_value if isinstance(states_value, list) else []
            span_relevant_scope_groups = {
                (
                    str(state.get("scope", "")),
                    str(state.get("root", "")),
                )
                for state in span_states
                if isinstance(state, dict)
                and state.get("matched_terms")
                and (state.get("scope") or state.get("root"))
            }
            if span_matched_terms:
                covering_item_count += 1
            matched_terms.update(span_matched_terms)
            anchored_operations.update(span.get("anchored_operations", []))
            observed_operations.update(span.get("observed_operations", []))
            completeness_signals.update(span.get("completeness_signals", []))
            negative_signals.update(span.get("negative_signals", []))
            scopes.update(scope for scope in span.get("scopes", []) if scope)
            scope_groups_value = span.get("coherent_scope_groups", [])
            span_scope_groups = {
                tuple(group)
                for group in (
                    scope_groups_value
                    if isinstance(scope_groups_value, list)
                    else []
                )
                if isinstance(group, list) and len(group) == 2
            }
            coherent_scope_groups.update(span_scope_groups)
            scope_groups_for_gate = span_relevant_scope_groups or span_scope_groups
            span_roots_by_scope: dict[str, set[str]] = {}
            for scope, root in scope_groups_for_gate:
                if root:
                    span_roots_by_scope.setdefault(scope, set()).add(root)
            relevant_scopes = {scope for scope, _root in scope_groups_for_gate if scope}
            has_scope_evidence = bool(scope_groups_for_gate)
            span_is_scope_coherent = has_scope_evidence and len(relevant_scopes) <= 1 and all(
                len(roots) <= 1 for roots in span_roots_by_scope.values()
            )
            if span_matched_terms and not span_is_scope_coherent:
                span_rank = span.get("rank")
                ambiguous_scope_items.append(
                    span_rank
                    if isinstance(span_rank, int) and not isinstance(span_rank, bool)
                    else len(ambiguous_scope_items) + 1
                )
            transition_count += int(span.get("transition_count", 0))
            relevant_transition_count += int(span.get("relevant_transition_count", 0))
            contiguous_action_count = max(
                contiguous_action_count,
                int(span.get("contiguous_action_count", 0)),
            )
            span_terminal_signal = bool(span.get("terminal_signal"))
            terminal_signal = terminal_signal or span_terminal_signal
            if span_matched_terms and span_is_scope_coherent:
                coherent_item_count += 1
                max_coherent_term_count = max(
                    max_coherent_term_count,
                    len(span_matched_terms),
                )
            span_operations = set(span.get("observed_operations", [])) | set(
                span.get("anchored_operations", [])
            )
            if span_matched_terms and span_is_scope_coherent:
                coherent_operation_coverage.update(requested_operations & span_operations)
            bounded_absence_coverage = bounded_absence_coverage or bool(
                span_is_scope_coherent
                and span.get("bounded_absence_with_term")
            )
            transition_coverage = transition_coverage or bool(
                span_is_scope_coherent
                and span_matched_terms
                and int(span.get("relevant_transition_count", 0)) > 0
            )
            procedure_coverage = procedure_coverage or bool(
                span_is_scope_coherent
                and span_matched_terms
                and int(span.get("contiguous_action_count", 0)) >= 2
            )

        operation_missing = sorted(requested_operations - coherent_operation_coverage)
        normalized_query = " ".join(query_text.lower().split())
        requires_transition = bool(PACKET_TRANSITION_RE.search(normalized_query))
        requires_procedure = any(pattern in normalized_query for pattern in PROCEDURE_PATTERNS)
        requires_bounded_absence = (
            bool(PACKET_ABSENCE_RE.search(normalized_query))
            or bool(intent.get("premise_sensitive"))
            or bool(intent.get("static_comparison"))
            or "negative_evidence" in set(intent.get("evidence_kinds", []))
        )
        coverage_ratio = len(matched_terms) / len(query_terms) if query_terms else 0.0
        minimum_matches = 1 if len(query_terms) <= 2 else 2
        reasons: list[str] = []
        if max_coherent_term_count < minimum_matches:
            reasons.append("insufficient_observed_term_coverage")
        if ambiguous_scope_items and not coherent_item_count:
            reasons.append("ambiguous_page_or_widget_scope")
        if operation_missing:
            reasons.append("requested_operation_not_observed")
        if requires_transition and not transition_coverage:
            reasons.append("missing_relevant_before_action_after_transition")
        if requires_procedure and not procedure_coverage:
            reasons.append("missing_contiguous_procedure_evidence")
        if requires_bounded_absence and not bounded_absence_coverage:
            reasons.append("missing_bounded_absence_evidence")
        if intent.get("static_comparison"):
            reasons.append("missing_complete_static_comparison_evidence")

        return {
            "query_source": "question_text_only",
            "query_terms": sorted(query_terms),
            "matched_terms": sorted(matched_terms),
            "term_coverage_ratio": coverage_ratio,
            "max_coherent_term_count": max_coherent_term_count,
            "requested_operations": sorted(requested_operations),
            "anchored_operations": sorted(anchored_operations),
            "observed_operations": sorted(observed_operations),
            "missing_operations": operation_missing,
            "coherent_operation_coverage": sorted(coherent_operation_coverage),
            "requires_transition": requires_transition,
            "transition_coverage": transition_coverage,
            "requires_procedure": requires_procedure,
            "requires_bounded_absence": requires_bounded_absence,
            "bounded_absence_coverage": bounded_absence_coverage,
            "procedure_coverage": procedure_coverage,
            "transition_count": transition_count,
            "relevant_transition_count": relevant_transition_count,
            "max_contiguous_action_count": contiguous_action_count,
            "terminal_signal": terminal_signal,
            "completeness_signals": sorted(completeness_signals),
            "negative_signals": sorted(negative_signals),
            "scopes": sorted(scopes),
            "coherent_scope_groups": [list(group) for group in sorted(coherent_scope_groups)],
            "ambiguous_scope_items": sorted(ambiguous_scope_items),
            "coherent_covering_item_count": coherent_item_count,
            "covering_item_count": covering_item_count,
            "passed": not reasons,
            "reasons": reasons,
        }

    def _reader_evidence_item_parts(
        self,
        *,
        query_text: str,
        evidence_slice: dict[str, Any],
        trajectory: dict[str, Any],
    ) -> tuple[str, dict[str, Any]]:
        rank = self._packet_coordinate(evidence_slice.get("rank"), field_name="rank")
        require(rank > 0, "Reader evidence packet rank must be positive")
        trajectory_id = evidence_slice.get("trajectory_id")
        require(
            isinstance(trajectory_id, str) and trajectory_id.strip(),
            "Reader evidence packet trajectory id must be a non-empty string",
        )
        require(
            trajectory.get("id") == trajectory_id,
            f"Reader evidence packet trajectory id mismatch for {trajectory_id}",
        )
        start = self._packet_coordinate(
            evidence_slice.get("start_state_index"),
            field_name="start_state_index",
        )
        center = self._packet_coordinate(
            evidence_slice.get("center_state_index"),
            field_name="center_state_index",
        )
        end = self._packet_coordinate(
            evidence_slice.get("end_state_index"),
            field_name="end_state_index",
        )
        require(
            start <= center <= end,
            "Reader evidence packet coordinates must satisfy start <= center <= end",
        )
        score = evidence_slice.get("score")
        require(
            isinstance(score, (int, float))
            and not isinstance(score, bool)
            and math.isfinite(float(score)),
            "Reader evidence packet score must be finite",
        )
        states = trajectory.get("states")
        require(
            isinstance(states, list) and states,
            "Reader evidence packet trajectory states must be a non-empty list",
        )
        require(end < len(states), "Reader evidence packet coordinates exceed trajectory bounds")
        require(
            all(isinstance(state, dict) for state in states),
            "Reader evidence packet states must be objects",
        )
        selected_states = states[start : end + 1]

        header = "\n".join(
            [
                f"## Evidence item {rank}",
                f"Trajectory ID: {trajectory_id}",
                f"Canonical state positions: {start}-{end}",
                f"Center state position: {center}",
                (
                    f"Retrieval similarity: {float(score):.6f} "
                    "(ranking metadata only; not confidence)"
                ),
            ]
        )
        query_terms = set(self._packet_query_terms(query_text))
        fixed_parts: list[str] = []
        state_values: list[str] = []
        state_diagnostics: list[dict[str, Any]] = []
        state_scopes: dict[int, str] = {}
        observed_operations: set[str] = set()
        scopes: set[str] = set()
        coherent_scope_groups: set[tuple[str, str]] = set()

        for offset, state in enumerate(selected_states):
            state_index = start + offset
            url = state.get("url")
            raw_url = url.strip() if isinstance(url, str) else ""
            url_text = self._truncate_middle(raw_url, 1000)
            scope = self._url_scope(raw_url)
            state_scopes[state_index] = scope
            if scope:
                scopes.add(scope)
            state_text = state.get("text")
            raw_text = state_text.strip() if isinstance(state_text, str) else ""
            state_action_ids: set[str] = set()
            adjacent_start = max(offset - 1, 0)
            adjacent_end = min(offset + 1, len(selected_states))
            for adjacent_state in selected_states[adjacent_start:adjacent_end]:
                _operation, object_ids = self._action_details(adjacent_state.get("action"))
                state_action_ids.update(object_ids)
            excerpt, excerpt_diagnostics = self._packet_observation_excerpt(
                text=raw_text,
                query_terms=query_terms,
                action_object_ids=state_action_ids,
                max_chars=self.reader_evidence_packet_max_item_chars,
            )
            root_line = next(
                (
                    line.strip()
                    for line in raw_text.splitlines()
                    if "rootwebarea" in line.lower()
                ),
                "",
            )
            if scope or root_line:
                coherent_scope_groups.add((scope, root_line))
            state_diagnostics.append(
                {
                    "state_index": state_index,
                    "scope": scope,
                    "root": root_line,
                    **excerpt_diagnostics,
                }
            )
            if not excerpt:
                excerpt = "<no query-matching observation lines>"
            state_header = "\n".join(
                [
                    f"Observation at state position {state_index}",
                    f"URL: {url_text}",
                    "Query-focused AXTree excerpt:",
                ]
            )
            fixed_parts.append(state_header)
            state_values.append(excerpt)
            if state_index < end:
                action_header = (
                    f"Action taken after observing state {state_index}, toward state {state_index + 1}:"
                )
                action = state.get("action")
                action_text = (
                    action.strip()
                    if isinstance(action, str) and action.strip()
                    else "<none recorded>"
                )
                fixed_parts.append(action_header)
                state_values.append(action_text)

        fixed_chars = len(
            "\n\n".join([header, *(f"{fixed_part}\n" for fixed_part in fixed_parts)])
        )
        require(
            fixed_chars < self.reader_evidence_packet_max_item_chars,
            "Reader evidence packet structural content exceeds max_item_chars or leaves no room for evidence text",
        )
        remaining_budget = self.reader_evidence_packet_max_item_chars - fixed_chars
        allocations = [0] * len(state_values)
        remaining_indexes = list(range(len(state_values)))
        while remaining_indexes:
            per_value_chars, remainder = divmod(remaining_budget, len(remaining_indexes))
            fitting_indexes = [
                index
                for index in remaining_indexes
                if len(state_values[index]) <= per_value_chars
            ]
            if not fitting_indexes:
                for position, index in enumerate(remaining_indexes):
                    allocations[index] = per_value_chars + (1 if position < remainder else 0)
                break
            for index in fitting_indexes:
                allocations[index] = len(state_values[index])
                remaining_budget -= allocations[index]
                remaining_indexes.remove(index)
        bounded_values = [
            self._truncate_middle(value, allocation)
            for value, allocation in zip(state_values, allocations)
        ]
        observation_value_indexes = [
            index
            for index, fixed_part in enumerate(fixed_parts)
            if fixed_part.startswith("Observation at state position ")
        ]
        action_value_indexes = [
            index
            for index, fixed_part in enumerate(fixed_parts)
            if fixed_part.startswith("Action taken after observing state ")
        ]
        delivered_observation_text = "\n".join(
            bounded_values[index] for index in observation_value_indexes
        )
        delivered_terms = set(self._label_tokens(delivered_observation_text, limit=512))
        matched_terms = self._packet_matching_terms(query_terms, delivered_terms)
        state_matched_terms: dict[int, set[str]] = {}
        state_query_object_ids: dict[int, set[str]] = {}
        state_observations: dict[int, str] = {}
        state_bounded_absence: dict[int, bool] = {}
        for index in observation_value_indexes:
            bounded_observation = bounded_values[index]
            state_terms = set(self._label_tokens(bounded_observation, limit=256))
            state_matches = self._packet_matching_terms(query_terms, state_terms)
            match = re.match(r"Observation at state position (\d+)", fixed_parts[index])
            if match:
                state_index = int(match.group(1))
                state_observations[state_index] = bounded_observation
                state_matched_terms[state_index] = state_matches
                state_query_object_ids[state_index] = {
                    object_match.group(1)
                    for line in bounded_observation.splitlines()
                    for object_match in [A11Y_OBJECT_RE.match(line)]
                    if object_match
                    and self._packet_matching_terms(
                        query_terms,
                        set(self._label_tokens(object_match.group(2), limit=64)),
                    )
                }
                state_bounded_absence[state_index] = bool(
                    state_matches
                    and PACKET_COMPLETENESS_RE.search(bounded_observation)
                )
        relevant_anchored_operations: set[str] = set()
        transition_action_positions: list[int] = []
        for index in action_value_indexes:
            operation, object_ids = self._action_details(bounded_values[index])
            if not operation:
                continue
            canonical_operation = self._canonical_operation(operation)
            match = re.match(
                r"Action taken after observing state (\d+)",
                fixed_parts[index],
            )
            if not match:
                continue
            state_index = int(match.group(1))
            adjacent_query_object_ids = (
                state_query_object_ids.get(state_index, set())
                | state_query_object_ids.get(state_index + 1, set())
            )
            action_target_is_relevant = bool(
                set(object_ids) & adjacent_query_object_ids
            )
            adjacent_matches = (
                state_matched_terms.get(state_index, set())
                | state_matched_terms.get(state_index + 1, set())
            )
            action_is_relevant = bool(
                adjacent_matches and action_target_is_relevant
            )
            if action_is_relevant:
                transition_action_positions.append(state_index)
                relevant_anchored_operations.add(canonical_operation)
        for state_index, state_matches in state_matched_terms.items():
            if not state_matches:
                continue
            observation = state_observations.get(state_index, "")
            observed_operations.update(
                self._packet_requested_operations(observation)
            )
        observed_operations.update(relevant_anchored_operations)
        delivered_completeness_signals = sorted(
            {
                match.group(0).strip()
                for match in PACKET_COMPLETENESS_RE.finditer(delivered_observation_text)
            }
        )
        delivered_negative_signals = sorted(
            pattern
            for pattern in NEGATIVE_PATTERNS
            if pattern in delivered_observation_text.lower()
        )
        terminal_signal = bool(
            any(
                PACKET_TERMINAL_RE.search(observation)
                and state_matched_terms.get(state_index)
                for state_index, observation in state_observations.items()
            )
        )
        parts = [header]
        for fixed_part, bounded_value in zip(fixed_parts, bounded_values):
            parts.append(f"{fixed_part}\n{bounded_value}")
        rendered = "\n\n".join(parts)
        require(
            len(rendered) <= self.reader_evidence_packet_max_item_chars,
            "Reader evidence packet item exceeds max_item_chars",
        )
        transition_count = len(selected_states) - 1
        relevant_transition_count = sum(
            1
            for state_index in transition_action_positions
            if state_matched_terms.get(state_index)
            and state_matched_terms.get(state_index + 1)
            and (
                not state_scopes.get(state_index)
                or not state_scopes.get(state_index + 1)
                or state_scopes[state_index] == state_scopes[state_index + 1]
            )
            and (
                state_matched_terms[state_index] != state_matched_terms[state_index + 1]
                or state_observations.get(state_index)
                != state_observations.get(state_index + 1)
                or selected_states[state_index - start].get("url")
                != selected_states[state_index + 1 - start].get("url")
            )
        )
        contiguous_action_count = 0
        current_action_count = 0
        previous_action_position: int | None = None
        for state_index in sorted(set(transition_action_positions)):
            if previous_action_position is not None and state_index == previous_action_position + 1:
                current_action_count += 1
            else:
                current_action_count = 1
            contiguous_action_count = max(contiguous_action_count, current_action_count)
            previous_action_position = state_index
        diagnostics = {
            "matched_terms": sorted(matched_terms),
            "anchored_operations": sorted(relevant_anchored_operations),
            "observed_operations": sorted(observed_operations),
            "completeness_signals": delivered_completeness_signals,
            "negative_signals": delivered_negative_signals,
            "bounded_absence_with_term": any(state_bounded_absence.values()),
            "scopes": sorted(scopes),
            "coherent_scope_groups": [list(group) for group in sorted(coherent_scope_groups)],
            "transition_count": transition_count,
            "relevant_transition_count": relevant_transition_count,
            "contiguous_action_count": contiguous_action_count,
            "terminal_signal": terminal_signal,
            "states": state_diagnostics,
        }
        return rendered, diagnostics

    def _build_agent_memory_context(
        self,
        normalized_output: dict[str, Any],
    ) -> list[MemoryContextItem]:
        memory_context = super()._build_memory_context_from_output(normalized_output)
        if not memory_context:
            return memory_context
        memory_markdown = normalized_output.get("memory_markdown")
        if not isinstance(memory_markdown, str) or not memory_markdown.strip():
            return memory_context
        narrative = memory_context.pop(0)
        memory_context.append(
            {
                "type": "text",
                "value": (
                    "## Unverified Retrieval-Agent Analysis\n"
                    "Use this only as a navigation aid. The linked observations above are the "
                    "evidence and override any unsupported claim below.\n\n"
                    f"{str(narrative.get('value', '')).strip()}\n"
                ),
            }
        )
        return memory_context

    def _render_reader_evidence_item(
        self,
        *,
        query_text: str,
        evidence_slice: dict[str, Any],
        trajectory: dict[str, Any],
    ) -> str:
        rendered, _diagnostics = self._reader_evidence_item_parts(
            query_text=query_text,
            evidence_slice=evidence_slice,
            trajectory=trajectory,
        )
        return rendered

    def _build_reader_evidence_packet(
        self,
        *,
        query_text: str,
        evidence_slices: list[dict[str, Any]],
    ) -> tuple[list[MemoryContextItem], list[dict[str, Any]], dict[str, Any]]:
        require(evidence_slices, "Reader evidence packet requires non-empty evidence_slices")
        require(
            len(READER_EVIDENCE_PACKET_PROTOCOL)
            < self.reader_evidence_packet_max_total_chars,
            "Reader evidence packet total budget cannot fit the packet protocol and evidence",
        )
        memory_context: list[MemoryContextItem] = [
            {"type": "text", "value": READER_EVIDENCE_PACKET_PROTOCOL}
        ]
        total_chars = len(READER_EVIDENCE_PACKET_PROTOCOL)
        source_spans: list[dict[str, Any]] = []
        for expected_rank, evidence_slice in enumerate(evidence_slices, start=1):
            if expected_rank > self.reader_evidence_packet_max_items:
                break
            require(
                isinstance(evidence_slice, dict),
                "Reader evidence packet slices must be objects",
            )
            require(
                evidence_slice.get("rank") == expected_rank,
                "Reader evidence packet slice ranks must be consecutive and ordered",
            )
            trajectory_id = evidence_slice.get("trajectory_id")
            require(
                isinstance(trajectory_id, str) and trajectory_id.strip(),
                "Reader evidence packet trajectory id must be a non-empty string",
            )
            trajectory = self._load_stored_trajectory(trajectory_id)
            require(trajectory is not None, f"Could not load trajectory {trajectory_id}")
            rendered, item_diagnostics = self._reader_evidence_item_parts(
                query_text=query_text,
                evidence_slice=evidence_slice,
                trajectory=trajectory,
            )
            if total_chars + len(rendered) > self.reader_evidence_packet_max_total_chars:
                break
            memory_context.append({"type": "text", "value": rendered})
            total_chars += len(rendered)
            source_spans.append(
                {
                    "rank": evidence_slice["rank"],
                    "trajectory_id": trajectory_id,
                    "center_state_index": evidence_slice["center_state_index"],
                    "start_state_index": evidence_slice["start_state_index"],
                    "end_state_index": evidence_slice["end_state_index"],
                    "retrieval_score": float(evidence_slice["score"]),
                    **item_diagnostics,
                }
            )
            prefix_coverage = self._packet_coverage_diagnostics(
                query_text=query_text,
                source_spans=source_spans,
            )
            if (
                prefix_coverage["passed"]
                and prefix_coverage["requires_bounded_absence"]
            ):
                break
        require(
            source_spans,
            "Reader evidence packet total budget cannot fit one complete evidence item",
        )
        coverage = self._packet_coverage_diagnostics(
            query_text=query_text,
            source_spans=source_spans,
        )
        diagnostics = {
            "enabled": True,
            "schema_version": self.reader_evidence_packet_schema_version,
            "status": "used" if coverage["passed"] else "insufficient_evidence_coverage",
            "max_items": self.reader_evidence_packet_max_items,
            "max_item_chars": self.reader_evidence_packet_max_item_chars,
            "max_total_chars": self.reader_evidence_packet_max_total_chars,
            "evidence_item_count": len(source_spans),
            "memory_context_item_count": len(memory_context),
            "total_chars": total_chars,
            "coverage": coverage,
            "source_spans": source_spans,
        }
        return memory_context, source_spans, diagnostics

    def _set_reader_evidence_packet_metadata(self, value: dict[str, Any]) -> None:
        self._reader_evidence_packet_local.metadata = value

    def _clear_reader_evidence_packet_metadata(self) -> None:
        if hasattr(self._reader_evidence_packet_local, "metadata"):
            delattr(self._reader_evidence_packet_local, "metadata")

    def post_query_hook(
        self,
        *,
        query: str,
        query_image: str | None,
        memory_context: list[MemoryContextItem],
    ) -> dict[str, object] | None:
        metadata = getattr(self._reader_evidence_packet_local, "metadata", None)
        self._clear_reader_evidence_packet_metadata()
        return dict(metadata) if isinstance(metadata, dict) else None

    def _ensure_hybrid_prefilter_index(self) -> None:
        if not self.hybrid_prefilter_enabled:
            return
        signature = tuple(self.inserted_trajectory_ids)
        if (
            signature == self._hybrid_prefilter_index_signature
            and self._hybrid_prefilter_embeddings.shape[0] == len(signature)
        ):
            return
        with self._hybrid_prefilter_lock:
            signature = tuple(self.inserted_trajectory_ids)
            if (
                signature == self._hybrid_prefilter_index_signature
                and self._hybrid_prefilter_embeddings.shape[0] == len(signature)
            ):
                return
            entries: list[dict[str, Any]] = []
            documents: list[str] = []
            for trajectory_id in signature:
                trajectory = self._load_stored_trajectory(trajectory_id)
                require(trajectory is not None, f"Could not load trajectory {trajectory_id}")
                documents.append(self._trajectory_prefilter_document(trajectory))
                entry = {
                    "trajectory_id": trajectory_id,
                    "goal": trajectory.get("goal", ""),
                    "start_url": trajectory.get("start_url", ""),
                    "outcome": trajectory.get("outcome", ""),
                    "state_count": len(trajectory.get("states", [])),
                }
                if self.label_aware_prefilter_enabled:
                    entry["label_metadata"] = self._trajectory_label_metadata(trajectory)
                entries.append(entry)
            embeddings = self._embed_hybrid_texts(documents, is_query=False)
            self._hybrid_prefilter_entries = entries
            self._hybrid_prefilter_embeddings = embeddings
            self._hybrid_prefilter_index_signature = signature

    def _hybrid_prefilter_query(
        self,
        *,
        query_text: str,
        question_type: str | None,
        has_image: bool,
    ) -> dict[str, Any]:
        require(self.hybrid_prefilter_enabled, "Hybrid prefilter is not enabled")
        self._ensure_hybrid_prefilter_index()
        intent = (
            self._infer_label_query_intent(query_text=query_text, has_image=has_image)
            if self.label_aware_prefilter_enabled
            else None
        )
        if not self._hybrid_prefilter_entries:
            result = {
                "enabled": True,
                "status": "ok",
                "mode": self.navigation_mode,
                "query_input_policy": "raw_question_text",
                "embedding_model": self.hybrid_embedding_model,
                "top_k": 0,
                "max_trajectory_chars": self.hybrid_prefilter_max_trajectory_chars,
                "batch_size": self.hybrid_prefilter_batch_size,
                "candidate_trajectories": [],
                "instructions": [
                    "No candidates were available; search the full trajectory haystack."
                ],
            }
            if intent is not None:
                result.update(
                    {
                        "metadata_version": LABEL_AWARE_METADATA_VERSION,
                        "query_intent": intent,
                        "label_warning": LABEL_AWARE_WARNING,
                    }
                )
            return self._with_evidence_slices(result=result, query_text=query_text)
        query_embedding = self._embed_hybrid_texts([query_text.strip()], is_query=True)
        require(
            query_embedding.shape[1] == self._hybrid_prefilter_embeddings.shape[1],
            "Hybrid prefilter query/index embedding dimensions do not match",
        )
        scores = self._hybrid_prefilter_embeddings @ query_embedding[0]
        top_k = min(self.hybrid_prefilter_top_k, len(self._hybrid_prefilter_entries))
        if intent is None:
            top_indexes = np.argsort(-scores, kind="stable")[:top_k]
            candidates = [
                {
                    "rank": rank,
                    "score": float(scores[int(index)]),
                    **self._hybrid_prefilter_entries[int(index)],
                }
                for rank, index in enumerate(top_indexes, start=1)
            ]
            result = {
                "enabled": True,
                "status": "ok",
                "mode": "semantic_top10",
                "query_input_policy": "raw_question_text",
                "embedding_model": self.hybrid_embedding_model,
                "max_trajectory_chars": self.hybrid_prefilter_max_trajectory_chars,
                "batch_size": self.hybrid_prefilter_batch_size,
                "top_k": top_k,
                "candidate_trajectories": candidates,
                "instructions": [
                    "Use these candidates as a recall-oriented shortlist, not as supporting evidence.",
                    "Verify exact states with scripts/inspect_trajectory.py before selecting spans.",
                    "Search outside the shortlist when candidates are weak, incomplete, or contradictory.",
                ],
            }
            return self._with_evidence_slices(result=result, query_text=query_text)

        scored: list[dict[str, Any]] = []
        premise_profile = bool(
            intent["premise_sensitive"]
            or {"negative_evidence", "failure_gotcha", "no_effect"}
            & set(intent["evidence_kinds"])
        )
        for index, entry in enumerate(self._hybrid_prefilter_entries):
            metadata = entry.get("label_metadata")
            require(isinstance(metadata, dict), "Label metadata is missing from prefilter index")
            match = self._label_match_scores(intent=intent, metadata=metadata)
            semantic_score = float(scores[index])
            if premise_profile:
                label_score = (
                    0.15 * match["entity_score"]
                    + 0.20 * match["negative_score"]
                    + 0.10 * match["operation_score"]
                )
                final_score = 0.55 * semantic_score + label_score
            else:
                label_score = (
                    0.15 * match["entity_score"]
                    + 0.10 * match["evidence_score"]
                    + 0.05 * match["operation_score"]
                )
                final_score = 0.70 * semantic_score + label_score
            scored.append(
                {
                    "semantic_score": semantic_score,
                    "label_score": label_score,
                    "final_score": final_score,
                    "evidence_kinds": metadata["evidence_kinds"],
                    **match,
                }
            )
        selected_indexes, selection_reasons = self._diversified_label_indexes(
            scored=scored,
            top_k=top_k,
            premise_sensitive=premise_profile,
        )
        candidates: list[dict[str, Any]] = []
        for rank, index in enumerate(selected_indexes, start=1):
            entry = self._hybrid_prefilter_entries[index]
            metadata = entry["label_metadata"]
            require(isinstance(metadata, dict), "Label metadata is missing from prefilter index")
            score = scored[index]
            candidates.append(
                {
                    "rank": rank,
                    "score": score["final_score"],
                    "semantic_score": score["semantic_score"],
                    "label_score": score["label_score"],
                    "final_score": score["final_score"],
                    "trajectory_id": entry["trajectory_id"],
                    "goal": entry["goal"],
                    "start_url": entry["start_url"],
                    "outcome": entry["outcome"],
                    "state_count": entry["state_count"],
                    "selection_reasons": selection_reasons[index],
                    "matched_labels": score["matched_labels"],
                    "matched_terms": score["matched_terms"],
                    "matched_operations": score["matched_operations"],
                    "scopes": metadata["scopes"],
                    "evidence_kinds": metadata["evidence_kinds"],
                    "recommended_spans": self._recommended_label_spans(
                        intent=intent,
                        metadata=metadata,
                    ),
                }
            )
        result = {
            "enabled": True,
            "status": "ok",
            "mode": "label_aware_top10",
            "query_input_policy": "raw_question_text",
            "metadata_version": LABEL_AWARE_METADATA_VERSION,
            "embedding_model": self.hybrid_embedding_model,
            "max_trajectory_chars": self.hybrid_prefilter_max_trajectory_chars,
            "batch_size": self.hybrid_prefilter_batch_size,
            "top_k": top_k,
            "query_intent": intent,
            "candidate_trajectories": candidates,
            "label_warning": LABEL_AWARE_WARNING,
            "instructions": [
                "Use these candidates as a recall-oriented shortlist, not as supporting evidence.",
                "Treat labels and recommended spans as hypotheses; verify exact states with scripts/inspect_trajectory.py.",
                "Search outside the shortlist when candidates are weak, incomplete, or contradictory.",
            ],
        }
        return self._with_evidence_slices(result=result, query_text=query_text)

    def _populate_sandbox_scripts(self, sandbox_dir: Path) -> list[str]:
        names = super()._populate_sandbox_scripts(sandbox_dir)
        if self.focused_search_enabled:
            for source, target in (("focused_search.py", "search_evidence.py"), ("action_timing.py", "action_timing.py")):
                content = Path(__file__).with_name(source).read_text(encoding="utf-8")
                (sandbox_dir / "scripts" / target).write_text(content, encoding="utf-8")
                names.append(target)
        return names

    @property
    def memory_config(self) -> MemoryConfig:
        memory_params: dict[str, object] = {
            "questions_path": str(self.questions_path),
            "evidence_mode": self.evidence_mode,
            "trajectory_pool_root": (
                str(self.trajectory_pool_root)
                if self.trajectory_pool_root is not None
                else None
            ),
            "navigation_mode": self.navigation_mode,
            "query_openai_sdk_params": {
                "model": self.sdk_model,
                "reasoning_effort": self.sdk_reasoning_effort,
                "timeout_seconds": self.sdk_timeout_seconds,
                "max_retries": self.sdk_max_attempts,
                "max_turns": self.sdk_max_turns,
                "base_url": self.sdk_base_url,
                "api_keys_env": self.sdk_api_keys_env,
                "api_key_env": self.sdk_api_key_env,
                "tool_timeout_seconds": self.tool_timeout_seconds,
                "max_tool_output_chars": self.max_tool_output_chars,
                "transport": self.transport,
                "api_connect_timeout_seconds": self.api_connect_timeout_seconds,
                "api_read_timeout_seconds": self.api_read_timeout_seconds,
                "api_write_timeout_seconds": self.api_write_timeout_seconds,
                "api_pool_timeout_seconds": self.api_pool_timeout_seconds,
                "api_max_retries": self.api_max_retries,
                "context_compaction_enabled": self.context_compaction_enabled,
                "context_soft_limit_chars": self.context_soft_limit_chars,
                "context_hard_limit_chars": self.context_hard_limit_chars,
                "context_recent_tool_outputs": self.context_recent_tool_outputs,
                "context_receipt_chars": self.context_receipt_chars,
                "require_model_input_filter": self.require_model_input_filter,
                "prompt": self.codex_prompt,
            },
        }
        if self.hybrid_prefilter_enabled:
            memory_params["embedding_params"] = {
                "model": self.hybrid_embedding_model,
                "base_url": self.hybrid_embedding_base_url,
                "api_keys_env": self.hybrid_embedding_api_keys_env,
                "api_key_env": self.hybrid_embedding_api_key_env,
                "api_key_file": None,
                "max_input_tokens": 4096,
                "query_instruction": self.hybrid_query_instruction,
            }
            memory_params["hybrid_prefilter_params"] = {
                "enabled": True,
                "top_k": self.hybrid_prefilter_top_k,
                "max_trajectory_chars": self.hybrid_prefilter_max_trajectory_chars,
                "batch_size": self.hybrid_prefilter_batch_size,
            }
            if self.label_aware_prefilter_enabled:
                memory_params["hybrid_prefilter_params"]["label_aware"] = True
            if self.evidence_slicing_enabled:
                memory_params["hybrid_prefilter_params"].update(
                    {
                        "evidence_slicing": True,
                        "slice_radius": self.evidence_slice_radius,
                        "slice_top_k": self.evidence_slice_top_k,
                        "slices_per_trajectory": self.evidence_slices_per_trajectory,
                        "slice_max_chars": self.evidence_slice_max_chars,
                    }
                )
        if self.reader_evidence_packet_enabled:
            memory_params["reader_evidence_packet_params"] = {
                "enabled": True,
                "schema_version": self.reader_evidence_packet_schema_version,
                "max_items": self.reader_evidence_packet_max_items,
                "max_item_chars": self.reader_evidence_packet_max_item_chars,
                "max_total_chars": self.reader_evidence_packet_max_total_chars,
            }
        if self.complete_evidence_enabled:
            memory_params["complete_evidence_params"] = dict(self.complete_evidence_params)
        if self.evidence_first_enabled:
            memory_params["evidence_first_params"] = dict(self.evidence_first_params)
        if self.focused_search_enabled:
            memory_params["focused_search"] = True
        if self.memory_output_tool_requested:
            memory_params["memory_output_tool"] = True
        if self.query_image_input_enabled:
            memory_params["query_image_input"] = True
        return {
            "memory_type": self.memory_type,
            "memory_params": memory_params,
        }

    def _runner_summary_fields(self) -> dict[str, Any]:
        return {
            "runner": "openai_agents_sdk",
            "memory_output_tool_enabled": self.memory_output_tool_enabled,
            **({"focused_search_version": FOCUSED_VERSION} if self.focused_search_enabled else {}),
            **({"query_image_input_enabled": True} if self.query_image_input_enabled else {}),
            **({"evidence_first_runtime_revision": 2} if self.evidence_first_enabled else {}),
            "navigation_mode": self.navigation_mode,
            "semantic_prefilter_enabled": self.hybrid_prefilter_enabled,
            "label_reranking_enabled": self.label_aware_prefilter_enabled,
            "model": self.sdk_model,
            "reasoning_effort": self.sdk_reasoning_effort,
            "max_turns": self.sdk_max_turns,
            "tool_timeout_seconds": self.tool_timeout_seconds,
            "max_tool_output_chars": self.max_tool_output_chars,
            "transport": self.transport,
            "api_connect_timeout_seconds": self.api_connect_timeout_seconds,
            "api_read_timeout_seconds": self.api_read_timeout_seconds,
            "api_write_timeout_seconds": self.api_write_timeout_seconds,
            "api_pool_timeout_seconds": self.api_pool_timeout_seconds,
            "api_max_retries": self.api_max_retries,
            "context_compaction_enabled": self.context_compaction_enabled,
            "context_soft_limit_chars": self.context_soft_limit_chars,
            "context_hard_limit_chars": self.context_hard_limit_chars,
            "context_recent_tool_outputs": self.context_recent_tool_outputs,
            "context_receipt_chars": self.context_receipt_chars,
            "require_model_input_filter": self.require_model_input_filter,
        }

    def _estimate_sdk_token_throughput(
        self,
        *,
        duration_seconds: float,
        tool_calls: list[dict[str, Any]],
        usage: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        if not usage:
            return None

        output_tokens = int(usage.get("output_tokens", 0) or 0)
        total_tokens = int(usage.get("total_tokens", 0) or 0)
        reasoning_output_tokens = int(usage.get("reasoning_output_tokens", 0) or 0)
        tool_duration_seconds = sum(
            float(call.get("duration_seconds", 0.0) or 0.0) for call in tool_calls
        )
        estimated_model_wait_seconds = max(duration_seconds - tool_duration_seconds, 0.0)

        def rate(tokens: int, seconds: float) -> float | None:
            if tokens <= 0 or seconds <= 0.0:
                return None
            return tokens / seconds

        return {
            "model": self.sdk_model,
            "basis": "Agents SDK aggregate usage tokens divided by attempt elapsed seconds",
            "note": "Estimate only: the SDK exposes token usage but not per-response latency here.",
            "output_tokens": output_tokens,
            "reasoning_output_tokens": reasoning_output_tokens,
            "total_tokens": total_tokens,
            "elapsed_seconds": duration_seconds,
            "tool_duration_seconds": tool_duration_seconds,
            "estimated_model_wait_seconds": estimated_model_wait_seconds,
            "output_tokens_per_elapsed_second": rate(output_tokens, duration_seconds),
            "total_tokens_per_elapsed_second": rate(total_tokens, duration_seconds),
            "reasoning_output_tokens_per_elapsed_second": rate(
                reasoning_output_tokens,
                duration_seconds,
            ),
            "output_tokens_per_estimated_model_wait_second": rate(
                output_tokens,
                estimated_model_wait_seconds,
            ),
            "total_tokens_per_estimated_model_wait_second": rate(
                total_tokens,
                estimated_model_wait_seconds,
            ),
        }

    def _execute_prepared_attempt(
        self,
        *,
        sandbox_dir: Path,
        attempt_dir: Path,
        stdout_path: Path,
        stderr_path: Path,
        last_message_path: Path,
        events_path: Path,
    ) -> dict[str, Any]:
        started_at_ts = time.time()
        run_result = self.sdk_runner.run(
            sandbox_dir=sandbox_dir,
            user_prompt=(
                self.prefilter_query_prompt
                if self.hybrid_prefilter_enabled
                else self.codex_prompt
            ),
            cancel_event=self.cancel_event,
        )
        last_message_path.write_text(run_result.final_output, encoding="utf-8")
        recovered_output = (
            recover_final_response(run_result.final_output, sandbox_dir)
            if self.memory_output_tool_enabled else None
        )

        duration_seconds = time.time() - started_at_ts
        stdout_payload = {
            "runner": "openai_agents_sdk",
            "model": self.sdk_model,
            "reasoning_effort": self.sdk_reasoning_effort,
            "final_output": run_result.final_output,
            "tool_calls": run_result.tool_calls,
            "usage": run_result.usage,
            "error_kind": run_result.error_kind,
            **({"sdk_input": run_result.input_metadata} if run_result.input_metadata else {}),
        }
        stdout_path.write_text(
            json.dumps(stdout_payload, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )
        save_json(events_path, stdout_payload)
        stderr_path.write_text(run_result.error_traceback, encoding="utf-8")

        if run_result.error_detail is not None:
            status_after = run_result.error_kind or (
                "attempt_timeout" if run_result.timed_out else "openai_sdk_error"
            )
            status_detail = run_result.error_detail
        else:
            status_after = None
            status_detail = None

        return {
            "started_at_ts": started_at_ts,
            "duration_seconds": duration_seconds,
            "fatal_error": run_result.error_detail is not None,
            "status_after": status_after,
            "status_after_detail": status_detail,
            "summary_fields": {
                **({"sdk_input": run_result.input_metadata} if run_result.input_metadata else {}),
                **({"memory_output_recovery": {"source": "final_response", **recovered_output}}
                   if recovered_output is not None else {}),
                "timed_out": run_result.timed_out,
                "runner_error_kind": run_result.error_kind,
                "runner_error_detail": run_result.error_detail,
                "tool_call_count": len(run_result.tool_calls),
                "usage": run_result.usage,
                "estimated_token_throughput": self._estimate_sdk_token_throughput(
                    duration_seconds=duration_seconds,
                    tool_calls=run_result.tool_calls,
                    usage=run_result.usage,
                ),
            },
        }

    def query(
        self,
        query: str,
        query_image: str | None = None,
    ) -> list[MemoryContextItem]:
        self._clear_reader_evidence_packet_metadata()
        if self.evidence_first_enabled:
            self._evidence_first_local.fallback = None
            self._evidence_first_local.summary_path = None
            self._evidence_first_local.candidate_status = "not_prepared"
        context = super().query(query, query_image=query_image)
        if not self.evidence_first_enabled:
            return context
        self._raise_if_cancelled()
        packet = None
        if context:
            metadata = dict(self._reader_evidence_packet_local.metadata)
        else:
            # Reached after all attempts, or a completed attempt without sources.
            # Keep retries and cancellation ahead of any candidate fallback.
            fallback = self._evidence_first_local.fallback
            if fallback is not None and fallback[0]:
                context, packet = fallback
                metadata = {"retrieval_route": "evidence_first_fallback", "retrieval_agent_invoked": True,
                            "evidence_first": {"schema_version": 1, "status": "candidate_fallback",
                                               "candidate_packet": packet}}
            else:
                metadata = {"retrieval_route": "evidence_first_empty", "retrieval_agent_invoked": True,
                            "evidence_first": {"schema_version": 1, "status": "no_usable_evidence",
                                               "candidate_status": self._evidence_first_local.candidate_status}}
        summary_path = self._evidence_first_local.summary_path
        if summary_path is not None and summary_path.is_file():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            metadata["evidence_first"]["agent_status_after"] = summary.get("status_after")
            summary.update(metadata)
            if packet is not None:
                summary["selected_source_spans"] = [
                    {"trajectory_id": unit["trajectory_id"], "start_state_index": pos, "end_state_index": pos}
                    for unit in packet["selected_units"] for pos in unit["state_positions"]
                ]
            elif not context:
                summary["selected_source_spans"] = []
            summary["memory_context_item_count"] = len(context)
            # Preserve status_after and timing: fallback evidence does not turn
            # an Agent timeout into a successful Agent run.
            save_json(summary_path, summary)
        self._set_reader_evidence_packet_metadata(metadata)
        question_id = self.get_query_context().get("question_id") or self.question_id_by_text.get(query, "unknown")
        evidence = packet if packet is not None else metadata["evidence_first"]
        print(f"[evidence-first] final question_id={question_id} route={metadata['retrieval_route']} "
              f"memory_items={len(context)} source_states={evidence.get('selected_state_count', 0)} "
              f"agent_status={metadata['evidence_first'].get('agent_status_after', 'unknown')} "
              f"candidate_status={self._evidence_first_local.candidate_status}", file=sys.stderr, flush=True)
        return context

    def _prepare_evidence_first(self, *, query_text: str, prefilter: dict[str, Any] | None,
                                sandbox_dir: Path) -> dict[str, Any]:
        if not isinstance(prefilter, dict) or prefilter.get("status") != "ok":
            return {"status": "prefilter_unavailable"}
        trajectories = []
        for candidate in prefilter["candidate_trajectories"]:
            self._raise_if_cancelled()
            tid = candidate["trajectory_id"]
            require(tid in self.inserted_trajectory_id_set, "Evidence candidate outside current haystack")
            trajectory = self._load_stored_trajectory(tid)
            require(trajectory is not None, "Missing evidence candidate trajectory")
            trajectories.append(trajectory)
        params = self.evidence_first_params
        context, packet = prepare_evidence_candidates(
            query=query_text, trajectories=trajectories, sandbox_dir=sandbox_dir,
            **{key: params[key] for key in ("action_alignment", "max_items", "max_unit_chars",
                                            "max_total_chars", "max_event_steps")},
        )
        # Persist before invoking the Agent; this context remains available even
        # if the runner exhausts its attempts without producing valid JSON.
        packet["source_attempt"] = sandbox_dir.parent.name
        packed = [context[0]] if context else []
        attached: set[tuple[str, int]] = set()
        by_id = {t["id"]: t for t in trajectories}
        missing_images = 0
        for item, unit in zip(context[1:], packet["selected_units"]):
            packed.append(item)
            for pos in unit["state_positions"]:
                tid = unit["trajectory_id"]
                if self.evidence_mode not in {"image", "both"} or (tid, pos) in attached:
                    continue
                attached.add((tid, pos))
                screenshot = by_id[tid]["states"][pos].get("screenshot")
                path = self.workspace_dir / "trajectories" / tid / screenshot if screenshot else None
                if path is not None and path.is_file():
                    packed.extend([{"type": "text", "value": f"Screenshot: trajectory {tid}, canonical state {pos}"},
                                   {"type": "image", "value": str(path.resolve())}])
                else:
                    missing_images += 1
        packet["missing_images"] = missing_images
        packet["image_count"] = sum(item["type"] == "image" for item in packed)
        self._evidence_first_local.fallback = (packed, packet)
        save_json(sandbox_dir / "evidence_first_candidates.json", packet)
        return packet

    def _run_complete_evidence_attempt(self, *, question_id: str, query_text: str,
                                       query_image: str | None) -> dict[str, Any]:
        started = time.time()
        attempt_index, attempt_dir = self._next_attempt_dir(question_id)
        sandbox_dir = attempt_dir / "sandbox"
        sandbox_dir.mkdir()
        summary: dict[str, Any] = {
            "question_id": question_id, "attempt_index": attempt_index,
            "runner": "complete_evidence", "navigation_mode": "semantic_top10",
            "retrieval_route": "complete_evidence", "retrieval_agent_invoked": False,
            "question_payload": {"question": query_text}, "question_has_image": query_image is not None,
        }
        try:
            replay_dir = self.complete_evidence_params.get("baseline_run_dir")
            prefilter = (replay_candidates(replay_dir, question_id, query_text, set(self.inserted_trajectory_ids))
                         if replay_dir else self._hybrid_prefilter_query(
                             query_text=query_text, question_type=None, has_image=query_image is not None))
            summary["hybrid_prefilter"] = prefilter
            save_json(sandbox_dir / "retrieval_hints.json", prefilter)
            candidates = prefilter["candidate_trajectories"]
            trajectories = []
            for candidate in candidates:
                self._raise_if_cancelled()
                trajectory = self._load_stored_trajectory(candidate["trajectory_id"])
                require(trajectory is not None, "B candidate trajectory is missing")
                require(trajectory["id"] in self.inserted_trajectory_id_set, "B candidate is outside current haystack")
                if "state_count" in candidate:
                    require(len(trajectory["states"]) == candidate["state_count"], "B candidate state count changed")
                trajectories.append(trajectory)
            budgets = {name: self.complete_evidence_params[name] for name in
                       ("max_items", "max_unit_chars", "max_total_chars", "max_states", "max_event_steps")}
            context, packet = build_packet(query=query_text, trajectories=trajectories, **budgets)
            packet["candidate_source"] = "baseline_replay" if replay_dir else "unchanged_semantic_top10"
            packet["candidate_ids_sha256"] = question_hash(json.dumps(packet["candidate_trajectory_ids"]))
            packet["candidate_replay"] = prefilter.get("candidate_replay")
            seen_images: set[tuple[str, int]] = set()
            images: dict[tuple[str, int], str] = {}
            missing_images = 0
            for unit in packet["selected_units"]:
                tid = unit["trajectory_id"]
                trajectory = next(t for t in trajectories if t["id"] == tid)
                for position in unit["state_positions"]:
                    key = (tid, position)
                    if key in seen_images:
                        continue
                    seen_images.add(key)
                    screenshot = trajectory["states"][position].get("screenshot")
                    if screenshot and self.evidence_mode in {"both", "image"}:
                        path = self.workspace_dir / "trajectories" / tid / screenshot
                        if path.is_file():
                            images[key] = str(path.resolve())
                        else:
                            missing_images += 1
            # Keep each unit and its screenshots adjacent; do not attach an image
            # without the source unit that explains its page/state scope.
            if context:
                packed = [context[0]]
                attached: set[tuple[str, int]] = set()
                for item, unit in zip(context[1:], packet["selected_units"]):
                    packed.append(item)
                    for position in unit["state_positions"]:
                        key = (unit["trajectory_id"], position)
                        if key in images and key not in attached:
                            packed.extend([{"type": "text", "value": f"Screenshot: trajectory {key[0]}, canonical state {position}"},
                                           {"type": "image", "value": images[key]}])
                            attached.add(key)
                context = packed
            packet["image_count"] = len(images)
            packet["missing_images"] = missing_images
            metadata = {"retrieval_route": "complete_evidence", "retrieval_agent_invoked": False,
                        "complete_evidence": packet}
            self._set_reader_evidence_packet_metadata(metadata)
            summary.update(metadata)
            summary.update(status_after="finished", status_after_detail=None,
                           memory_context_item_count=len(context))
            save_json(sandbox_dir / "complete_evidence.json", packet)
        except Exception as exc:
            # Candidate replay errors must be visible, never quietly recompute a
            # different shortlist or let an unrestricted Agent escape Top-10.
            summary.update(status_after="complete_evidence_error", status_after_detail=redact_credentials(str(exc),
                           keys_env=self.hybrid_embedding_api_keys_env, single_env=self.hybrid_embedding_api_key_env))
            summary.update(duration_seconds=time.time() - started, completed_at_utc=utc_now_iso())
            save_json(attempt_dir / "summary.json", summary)
            raise
        summary.update(duration_seconds=time.time() - started, completed_at_utc=utc_now_iso())
        save_json(attempt_dir / "summary.json", summary)
        return {"success": True, "status": "finished", "detail": None, "memory_context": context}

    def _run_query_attempt(
        self,
        *,
        question_id: str,
        question_item: dict[str, Any],
        query_text: str,
        query_image: str | None,
    ) -> dict[str, Any]:
        self._clear_reader_evidence_packet_metadata()
        if self.complete_evidence_enabled:
            return self._run_complete_evidence_attempt(question_id=question_id, query_text=query_text,
                                                       query_image=query_image)
        attempt_started_at_ts = time.time()
        require(
            self.workspace_dir is not None,
            "agentrunbook_c_v2 workspace_dir is not configured",
        )
        attempt_index, attempt_dir = self._next_attempt_dir(question_id)
        sandbox_dir = attempt_dir / "sandbox"
        sandbox_dir.mkdir(parents=True, exist_ok=True)
        if self.evidence_first_enabled:
            self._evidence_first_local.summary_path = attempt_dir / "summary.json"

        question_payload = self._build_question_payload(
            question_id=question_id,
            question_item=question_item,
            query_text=query_text,
            query_image=query_image,
            sandbox_dir=sandbox_dir,
        )
        save_json(sandbox_dir / "question.json", question_payload)
        (sandbox_dir / "INSTRUCTION.md").write_text(self.query_instruction_text, encoding="utf-8")
        summary_result = self._ensure_trajectory_summary(attempt_dir=attempt_dir)
        if not summary_result["success"]:
            summary: dict[str, Any] = {
                "question_id": question_id,
                "attempt_index": attempt_index,
                "completed_at_utc": utc_now_iso(),
                **self._runner_summary_fields(),
                "question_has_image": query_image is not None,
                "question_payload": question_payload,
                "sandbox_dir": str(sandbox_dir),
                "scripts_dir": str(sandbox_dir / "scripts"),
                "scripts_dir_mode": "focused_helpers" if self.focused_search_enabled else "single_helper",
                "sandbox_helper_scripts": [],
                "trajectory_summary_concise_path": summary_result["trajectory_summary_concise_path"],
                "trajectory_summary_full_path": summary_result["trajectory_summary_full_path"],
                "summary_renderer_path": summary_result["summary_renderer_path"],
                "summary_stdout_path": summary_result["summary_stdout_path"],
                "summary_stderr_path": summary_result["summary_stderr_path"],
                "summary_rendered": summary_result["summary_rendered"],
                "status_after": summary_result["status"],
                "status_after_detail": summary_result["detail"],
            }
            save_json(attempt_dir / "summary.json", summary)
            return {
                "success": False,
                "status": summary_result["status"],
                "detail": summary_result["detail"],
                "memory_context": [],
            }

        relative_symlink(self.workspace_dir / "trajectories", sandbox_dir / "trajectories")
        sandbox_helper_scripts = self._populate_sandbox_scripts(sandbox_dir)
        hybrid_prefilter_result: dict[str, Any] | None = None
        if self.hybrid_prefilter_enabled:
            try:
                hybrid_prefilter_result = self._hybrid_prefilter_query(
                    query_text=query_text,
                    question_type=None,
                    has_image=(
                        query_image is not None
                        and not self.reader_evidence_packet_enabled
                    ),
                )
            except Exception as exc:
                detail = redact_credentials(
                    str(exc),
                    keys_env=self.hybrid_embedding_api_keys_env,
                    single_env=self.hybrid_embedding_api_key_env,
                )
                print(
                    f"[trajectory-prefilter] fallback_to_agent_only: {type(exc).__name__}: {detail}",
                    file=sys.stderr,
                    flush=True,
                )
                hybrid_prefilter_result = {
                    "enabled": True,
                    "status": "fallback_to_agent_only",
                    "mode": self.navigation_mode,
                    "query_input_policy": "raw_question_text",
                    "error_type": type(exc).__name__,
                    "error": detail,
                    "candidate_trajectories": [],
                    "instructions": [
                        "The semantic prefilter failed; continue with the full trajectory haystack."
                    ],
                }
            save_json(sandbox_dir / "retrieval_hints.json", hybrid_prefilter_result)

        evidence_first_candidates: dict[str, Any] | None = None
        if self.evidence_first_enabled:
            try:
                evidence_first_candidates = self._prepare_evidence_first(
                    query_text=query_text, prefilter=hybrid_prefilter_result, sandbox_dir=sandbox_dir)
            except Exception as exc:
                # Extra navigation must not prevent the original Agent search.
                evidence_first_candidates = {
                    "status": "candidate_preparation_failed", "error_type": type(exc).__name__,
                    "error": redact_credentials(str(exc), keys_env=self.hybrid_embedding_api_keys_env,
                                                 single_env=self.hybrid_embedding_api_key_env),
                }
            self._evidence_first_local.candidate_status = evidence_first_candidates.get("status", "unknown")

        packet_diagnostics: dict[str, Any] | None = None
        if self.reader_evidence_packet_enabled:
            fallback_reason: str | None = None
            try:
                require(
                    isinstance(hybrid_prefilter_result, dict)
                    and hybrid_prefilter_result.get("status") == "ok",
                    "Reader evidence packet requires a successful trajectory prefilter",
                )
                slicing_diagnostics = hybrid_prefilter_result.get("evidence_slicing")
                require(
                    isinstance(slicing_diagnostics, dict)
                    and slicing_diagnostics.get("status") == "ok",
                    "Reader evidence packet requires successful evidence slicing",
                )
                evidence_slices = hybrid_prefilter_result.get("evidence_slices")
                require(
                    isinstance(evidence_slices, list) and evidence_slices,
                    "Reader evidence packet requires non-empty evidence_slices",
                )
                memory_context, source_spans, packet_diagnostics = (
                    self._build_reader_evidence_packet(
                        query_text=query_text,
                        evidence_slices=evidence_slices,
                    )
                )
                if not packet_diagnostics["coverage"]["passed"]:
                    raise InsufficientReaderEvidenceCoverage(
                        ", ".join(packet_diagnostics["coverage"]["reasons"])
                    )
            except Exception as exc:
                if not isinstance(hybrid_prefilter_result, dict) or hybrid_prefilter_result.get(
                    "status"
                ) != "ok":
                    fallback_reason = "prefilter_failed"
                elif not isinstance(hybrid_prefilter_result.get("evidence_slicing"), dict) or (
                    hybrid_prefilter_result["evidence_slicing"].get("status") != "ok"
                ):
                    fallback_reason = "slicing_failed"
                elif not hybrid_prefilter_result.get("evidence_slices"):
                    fallback_reason = "empty_evidence_slices"
                elif isinstance(exc, InsufficientReaderEvidenceCoverage):
                    fallback_reason = "insufficient_evidence_coverage"
                else:
                    fallback_reason = "packet_validation_error"
                coverage = (
                    packet_diagnostics.get("coverage")
                    if isinstance(packet_diagnostics, dict)
                    else None
                )
                detail = redact_credentials(
                    str(exc),
                    keys_env=self.hybrid_embedding_api_keys_env,
                    single_env=self.hybrid_embedding_api_key_env,
                )
                packet_diagnostics = {
                    "enabled": True,
                    "schema_version": self.reader_evidence_packet_schema_version,
                    "status": "fallback_to_agent",
                    "reason": fallback_reason,
                    "error_type": type(exc).__name__,
                    "error": detail,
                    "max_items": self.reader_evidence_packet_max_items,
                    "max_item_chars": self.reader_evidence_packet_max_item_chars,
                    "max_total_chars": self.reader_evidence_packet_max_total_chars,
                    **({"coverage": coverage} if isinstance(coverage, dict) else {}),
                }
                print(
                    f"[reader-evidence-packet] fallback_to_agent: {type(exc).__name__}: {detail}",
                    file=sys.stderr,
                    flush=True,
                )
                self._set_reader_evidence_packet_metadata(
                    {
                        "retrieval_route": "agent",
                        "retrieval_agent_invoked": True,
                        "reader_evidence_packet": packet_diagnostics,
                    }
                )
            else:
                completed_at = utc_now_iso()
                summary = {
                    "question_id": question_id,
                    "attempt_index": attempt_index,
                    "started_at_utc": datetime.fromtimestamp(
                        attempt_started_at_ts,
                        timezone.utc,
                    ).isoformat(),
                    "completed_at_utc": completed_at,
                    "duration_seconds": time.time() - attempt_started_at_ts,
                    **self._runner_summary_fields(),
                    "runner": "direct_reader_evidence_packet",
                    "retrieval_route": "direct_evidence_packet",
                    "retrieval_agent_invoked": False,
                    "question_has_image": query_image is not None,
                    "question_payload": question_payload,
                    "sandbox_dir": str(sandbox_dir),
                    "scripts_dir": str(sandbox_dir / "scripts"),
                    "scripts_dir_mode": "single_helper",
                    "sandbox_helper_scripts": sandbox_helper_scripts,
                    "trajectory_summary_concise_path": summary_result[
                        "trajectory_summary_concise_path"
                    ],
                    "trajectory_summary_full_path": summary_result[
                        "trajectory_summary_full_path"
                    ],
                    "summary_renderer_path": summary_result["summary_renderer_path"],
                    "summary_stdout_path": summary_result["summary_stdout_path"],
                    "summary_stderr_path": summary_result["summary_stderr_path"],
                    "summary_rendered": summary_result["summary_rendered"],
                    "hybrid_prefilter": hybrid_prefilter_result,
                    "reader_evidence_packet": packet_diagnostics,
                    "selected_source_spans": source_spans,
                    "status_after": "finished",
                    "status_after_detail": None,
                    "memory_context_item_count": len(memory_context),
                }
                save_json(attempt_dir / "summary.json", summary)
                self._set_reader_evidence_packet_metadata(
                    {
                        "retrieval_route": "direct_evidence_packet",
                        "retrieval_agent_invoked": False,
                        "reader_evidence_packet": packet_diagnostics,
                        "selected_source_spans": source_spans,
                    }
                )
                return {
                    "success": True,
                    "status": "finished",
                    "detail": None,
                    "memory_context": memory_context,
                }

        output_path = sandbox_dir / "memory_module_output.json"
        last_message_path = attempt_dir / "last_message.txt"
        stdout_path = attempt_dir / "stdout.log"
        stderr_path = attempt_dir / "stderr.log"
        events_path = attempt_dir / "events.json"
        summary_path = attempt_dir / "summary.json"
        execution_result = self._execute_prepared_attempt(
            sandbox_dir=sandbox_dir,
            attempt_dir=attempt_dir,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
            last_message_path=last_message_path,
            events_path=events_path,
        )
        status = read_memory_output_status(output_path)
        raw_output_text = output_path.read_text(encoding="utf-8") if output_path.exists() else None
        status_after = execution_result["status_after"] or status.state
        status_detail = execution_result["status_after_detail"]
        if status_detail is None:
            status_detail = status.detail
        summary: dict[str, Any] = {
            "question_id": question_id,
            "attempt_index": attempt_index,
            "started_at_utc": datetime.fromtimestamp(
                execution_result["started_at_ts"],
                timezone.utc,
            ).isoformat(),
            "completed_at_utc": utc_now_iso(),
            "duration_seconds": execution_result["duration_seconds"],
            **self._runner_summary_fields(),
            "question_has_image": query_image is not None,
            "question_payload": question_payload,
            "sandbox_dir": str(sandbox_dir),
            "scripts_dir": str(sandbox_dir / "scripts"),
            "scripts_dir_mode": "focused_helpers" if self.focused_search_enabled else "single_helper",
            "sandbox_helper_scripts": sandbox_helper_scripts,
            "trajectory_summary_concise_path": summary_result["trajectory_summary_concise_path"],
            "trajectory_summary_full_path": summary_result["trajectory_summary_full_path"],
            "summary_renderer_path": summary_result["summary_renderer_path"],
            "summary_stdout_path": summary_result["summary_stdout_path"],
            "summary_stderr_path": summary_result["summary_stderr_path"],
            "summary_rendered": summary_result["summary_rendered"],
            "hybrid_prefilter": hybrid_prefilter_result,
            **({"evidence_first_candidates": evidence_first_candidates}
               if evidence_first_candidates is not None else {}),
            "retrieval_route": "agent",
            "retrieval_agent_invoked": True,
            **(
                {"reader_evidence_packet": packet_diagnostics}
                if packet_diagnostics is not None
                else {}
            ),
            **execution_result["summary_fields"],
            "status_after": status_after,
            "status_after_detail": status_detail,
            "stdout_path": str(stdout_path),
            "stderr_path": str(stderr_path),
            "events_path": str(events_path),
            "last_message_path": str(last_message_path),
            "output_path": str(output_path),
            "agent_output_raw_text": raw_output_text,
        }

        if execution_result["fatal_error"] and not status.is_finished:
            save_json(summary_path, summary)
            return {
                "success": False,
                "status": status_after,
                "detail": status_detail,
                "memory_context": [],
            }
        if not status.is_finished:
            save_json(summary_path, summary)
            return {
                "success": False,
                "status": status.state,
                "detail": status.detail,
                "memory_context": [],
            }

        try:
            normalized_output = self._normalize_output_for_query(output_path)
            if self.evidence_first_enabled:
                for span in normalized_output["trajectory_spans_valid"]:
                    require(span["trajectory_id"] in self.inserted_trajectory_id_set,
                            "Selected evidence outside current haystack")
                memory_context, evidence_metadata = render_selected_spans(
                    query=query_text, normalized_output=normalized_output,
                    load_trajectory=self._load_stored_trajectory, workspace_dir=self.workspace_dir,
                    evidence_mode=self.evidence_mode,
                    action_alignment=self.evidence_first_params["action_alignment"],
                    expand_transitions=self.evidence_first_params["expand_transitions"],
                )
                metadata = {"retrieval_route": "evidence_first_agent", "retrieval_agent_invoked": True,
                            "evidence_first": evidence_metadata}
                summary.update(metadata)
                summary["selected_source_spans"] = [
                    {"trajectory_id": s["trajectory_id"], "start_state_index": s["state_position"],
                     "end_state_index": s["state_position"]} for s in evidence_metadata["source_states"]
                ]
                self._set_reader_evidence_packet_metadata(metadata)
            else:
                memory_context = self._build_agent_memory_context(normalized_output)
        except Exception as exc:
            summary["status_after"] = "internal_postprocess_error"
            summary["status_after_detail"] = str(exc)
            save_json(summary_path, summary)
            return {
                "success": False,
                "status": "internal_postprocess_error",
                "detail": str(exc),
                "memory_context": [],
            }

        summary.update(
            {
                "memory_markdown": normalized_output["memory_markdown"],
                "trajectory_spans_raw": normalized_output["trajectory_spans_raw"],
                "trajectory_spans_valid": normalized_output["trajectory_spans_valid"],
                "trajectory_spans_invalid": normalized_output["trajectory_spans_invalid"],
                "memory_context_item_count": len(memory_context),
            }
        )
        save_json(summary_path, summary)
        return {
            "success": True,
            "status": status.state,
            "detail": status.detail,
            "memory_context": memory_context,
        }
