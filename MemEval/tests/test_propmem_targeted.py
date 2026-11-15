from types import SimpleNamespace

import pytest

from agents_memory.propmem import PropMemSystem, RawSession, RawTurn
from agents_memory.propmem_targeted import (
    A9_NAME, A10_NAME, A11_NAME, question_route, route_for_variant, effective_route,
    routed_reader_client, supplement_list_sessions,
    normalize_answer_value,
)


@pytest.mark.parametrize("question,route", [
    ("When did Alice adopt a dog?", None),
    ("What year would Alice prefer?", None),
    ("Which books has Alice recommended to Bob?", "list"),
    ("What is a shared frustration for Alice and Bob?", "list"),
    ("What pets wouldn't cause Alice any discomfort?", "inference"),
    ("Would Alice prefer the beach or mountains?", "inference"),
    ("How many trips has Alice taken?", "list"),
    ("What is Alice's dog's name?", None),
])
def test_question_only_router(question, route):
    assert question_route(question) == route
    assert route_for_variant(question, A9_NAME) == (route if route == "inference" else None)
    assert route_for_variant(question, A10_NAME) == (route if route == "list" else None)
    assert route_for_variant(question, A11_NAME) == route


def test_recall_preserves_every_seed_and_uses_whole_raw_sessions():
    system = PropMemSystem()
    system.entity_names = ["Alice", "Bob"]
    def session(i, text):
        return RawSession(f"session_{i}", i, "1 May", (
            RawTurn(0, "Alice", text, f"D{i}:1"),
            RawTurn(1, "Bob", "Additional exact context", f"D{i}:2"),
        ))
    seed = session(1, "An unrelated but protected source.")
    relevant = session(2, "I recommend this book about astronomy.")
    other = session(3, "I went swimming.")
    system.raw_sessions = {s.session_id: s for s in [seed, relevant, other]}
    output, info = supplement_list_sessions(system, "Which books has Alice recommended?", [seed])
    assert output == [seed, relevant]
    assert info["added_session_ids"] == ["session_2"]
    assert output[1].turns == relevant.turns
    assert "alice" not in info["recall_query_tokens"]


def test_routed_prompt_retains_source_output_contract_and_call_budget():
    calls = []
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: calls.append(kw))))
    question = "What is a shared frustration for Alice and Bob?"
    source = "Answer the question using ONLY the exact source conversation sessions below.\n\n[Source] Alice: exact facts. Bob: other exact facts."
    prompt = source + f"\nQuestion: {question}\n\nRules:\n1. Reason step by step.\n2. ONLY use evidence about Alice.\n3. Otherwise None.\n4. Give only the direct answer.\n\nReturn JSON: " + '{"reasoning": "brief", "answer": "direct"}'
    request = {"messages": [{"role": "user", "content": prompt}], "model": "m", "max_tokens": 500, "temperature": 0.1}
    routed_reader_client(client, "list", question, ["Alice", "Bob"]).chat.completions.create(**request)
    output = calls[0]["messages"][0]["content"]
    assert output.split("\nQuestion:")[0] == source
    assert "Alice, Bob" in output
    assert "their intersection" in output
    assert output.split("Return JSON:")[-1] == prompt.split("Return JSON:")[-1]
    assert {k:v for k,v in calls[0].items() if k != "messages"} == {k:v for k,v in request.items() if k != "messages"}
    assert request["messages"][0]["content"] == prompt


def test_invalid_prompt_does_not_silently_change_another_reader():
    with pytest.raises(ValueError, match="instruction boundary"):
        routed_reader_client(object(), "inference", "Would Alice enjoy it?", []).chat.completions.create(
            messages=[{"role": "user", "content": "a different prompt"}])


def test_list_guard_keeps_a3_abstention_but_inference_can_resolve_one():
    assert effective_route("Which books has Alice written?", A11_NAME, "None") is None
    assert effective_route("Which books has Alice written?", A11_NAME, "Not mentioned.") is None
    assert effective_route("Which books has Alice written?", A11_NAME, "A novel") == "list"
    assert effective_route("Would Alice enjoy a biography?", A11_NAME, "None") == "inference"


def test_answer_decoder_preserves_claims_and_rejects_ambiguous_shapes():
    assert normalize_answer_value(["California", "Florida"]) == "California, Florida"
    assert normalize_answer_value("California or Florida") == "California or Florida"
    assert normalize_answer_value(True) == "Yes"
    assert normalize_answer_value(2) == "2"
    assert normalize_answer_value([]) == []
    assert normalize_answer_value({"unsupported": "shape"}) == {"unsupported": "shape"}
    assert normalize_answer_value(None) is None


def test_raw_array_response_is_copied_before_normalization():
    import json
    raw = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({
        "reasoning": "The sources give both states.", "answer": ["California", "Florida"],
    })))])
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: raw)))
    question = "Which states might Alice visit?"
    prompt = f"Source records\nQuestion: {question}\n\nRules:\n3. Use sources.\n\nReturn JSON: " + '{"reasoning":"brief", "answer":"direct"}'
    response = routed_reader_client(client, "inference", question, []).chat.completions.create(
        model="m", messages=[{"role": "user", "content": prompt}])
    assert json.loads(response.choices[0].message.content)["answer"] == "California, Florida"
    assert json.loads(raw.choices[0].message.content)["answer"] == ["California", "Florida"]
    assert response is not raw


@pytest.mark.parametrize("decision,citations,expected", [
    ("add", ["D2:1"], "apples, pears"),
    ("add", ["D1:1"], "apples"),
    ("correct", ["missing"], "apples"),
    ("keep", ["D2:1"], "apples"),
])
def test_anchored_change_requires_new_source_and_explicit_decision(monkeypatch, decision, citations, expected):
    from agents_memory.propmem_targeted import anchored_list_answer
    system = PropMemSystem()
    sessions = [RawSession(f"session_{i}", i, "date", (RawTurn(0, "Alice", text, f"D{i}:1"),))
                for i, text in [(1, "apples"), (2, "pears")]]
    monkeypatch.setattr("agents_memory.propmem_targeted._complete_answer_payload", lambda *_: {
        "decision": decision, "new_evidence_ids": citations, "answer": "apples, pears",
    })
    answer, diagnostics = anchored_list_answer(system, "Which fruits has Alice bought?", "apples", ["session_1"], sessions, object(), "m", None)
    assert answer == expected
    assert (diagnostics["anchored_status"] == "accepted") == (expected != "apples")


def test_a12_only_routes_explicit_plural_objects():
    from agents_memory.propmem_targeted import A12_NAME
    assert effective_route("Which books has Alice read?", A12_NAME, "A novel") == "list"
    assert effective_route("How many months has Alice lived here?", A12_NAME, "3") is None
    assert effective_route("Which country were Alice and Bob visiting?", A12_NAME, "France") is None
    assert effective_route("What are Alice's goals?", A12_NAME, "success") is None
    assert effective_route("Would Alice enjoy a mystery?", A12_NAME, "Yes") is None


@pytest.mark.parametrize("question,answer,route", [
    ("Would Alice enjoy a mystery?", "None", "inference"),
    ("Would Alice enjoy a mystery?", "Yes", None),
    ("Would Alice prefer the beach or mountains?", "Alice would prefer the beach over the mountains.", "inference"),
    ("Would Alice prefer the beach or mountains?", "the beach", None),
    ("What pets wouldn't cause discomfort to Alice?", "Not specified", "inference"),
    ("Which company likely sponsored Alice?", "None", None),
    ("When would Alice prefer to travel?", "None", None),
    ("Would Alice enjoy a mystery?", None, None),
])
def test_guarded_inference_preserves_concise_answers_and_factual_abstentions(question, answer, route):
    from agents_memory.propmem_targeted import A14_NAME
    assert effective_route(question, A14_NAME, answer) == route


def test_combined_route_and_cost_use_only_question_and_existing_answer():
    from agents_memory.propmem_targeted import A13_NAME, A14_NAME, A15_NAME, requires_baseline_pass
    for question, answer in [("Would Alice enjoy a mystery?", "None"),
                             ("Which fruits has Alice bought?", "apples"),
                             ("When did Alice move?", "2023")]:
        branches = [effective_route(question, name, answer) for name in [A13_NAME, A14_NAME]]
        assert len([r for r in branches if r is not None]) <= 1
        assert effective_route(question, A15_NAME, answer) == next((r for r in branches if r), None)
    assert requires_baseline_pass(A14_NAME, "inference")
    assert requires_baseline_pass(A15_NAME, "inference")
    assert not requires_baseline_pass(A9_NAME, "inference")


@pytest.mark.parametrize("references,accepted", [
    (["D1:1", "D2:1"], True),
    (["session_2:turn=0"], True),
    (["session_2 turn=0"], True),
    (["D1:1"], False),
    (["session_2:turn=999"], False),
    (["session_2 dia_id=D1:1"], False),
    (["D2:1", "invented"], False),
])
def test_compact_patch_accepts_mixed_real_sources_but_requires_new_evidence_per_change(monkeypatch, references, accepted):
    from agents_memory.propmem_targeted import compact_anchored_answer
    system = PropMemSystem()
    sessions = [RawSession(f"session_{i}", i, "date", (RawTurn(0, "Alice", text, f"D{i}:1"),))
                for i, text in [(1, "apples"), (2, "pears")]]
    monkeypatch.setattr("agents_memory.propmem_targeted._complete_answer_payload", lambda *_: {
        "decision": "update", "answer": "apples, pears",
        "changes": [{"item": "pears", "source_ids": references}],
    })
    answer, diag = compact_anchored_answer(system, "Which fruits has Alice bought?", "apples",
        ["session_1"], sessions, object(), "m", None, "list")
    assert answer == ("apples, pears" if accepted else "apples")
    assert (diag["anchored_status"] == "accepted") == accepted


def test_compact_inference_uses_original_premises_and_returns_answer_field(monkeypatch):
    import json
    from agents_memory.propmem_targeted import compact_anchored_answer
    sessions = [RawSession("session_1", 1, "date", (RawTurn(0, "Alice", "I love mysteries", "D1:1"),))]
    prompts = []
    def complete(_client, _model, prompt, _behavior):
        prompts.append(prompt)
        contract = json.loads(prompt[prompt.rfind('\n{"answer"') + 1:])
        assert list(contract)[0] == "answer"
        return {"decision": "update", "answer": "Yes", "changes": [
            {"item": "A long evidence statement must never be used as the final answer.", "source_ids": ["D1:1"]}]}
    monkeypatch.setattr("agents_memory.propmem_targeted._complete_answer_payload", complete)
    answer, diag = compact_anchored_answer(PropMemSystem(), "Would Alice enjoy a mystery?", "None",
        ["session_1"], sessions, object(), "m", None, "inference")
    assert answer == "Yes"
    assert diag["anchored_status"] == "accepted"
    assert "general knowledge" in prompts[0]


def test_compact_failure_is_visible_and_keeps_a3(monkeypatch):
    from agents_memory.propmem_targeted import compact_anchored_answer
    def fail(*_):
        raise ValueError("truncated JSON")
    monkeypatch.setattr("agents_memory.propmem_targeted._complete_answer_payload", fail)
    answer, diag = compact_anchored_answer(PropMemSystem(), "Would Alice enjoy music?", "None",
        [], [], object(), "m", None, "inference")
    assert answer == "None"
    assert diag["anchored_status"] == "reader_error_fallback"


def test_source_review_can_fix_an_omission_using_existing_evidence(monkeypatch):
    from agents_memory.propmem_targeted import compact_anchored_answer
    sessions = [RawSession("session_1", 1, "date", (RawTurn(0, "Alice", "apples and pears", "D1:1"),))]
    monkeypatch.setattr("agents_memory.propmem_targeted._complete_answer_payload", lambda *_: {
        "decision": "update", "answer": "apples, pears", "changes": [{"item": "pears", "source_ids": ["D1:1"]}]})
    answer, diag = compact_anchored_answer(PropMemSystem(), "Which fruits has Alice bought?", "apples",
        ["session_1"], sessions, object(), "m", None, "list", require_new_evidence=False)
    assert answer == "apples, pears"
    assert diag["anchored_status"] == "accepted"


@pytest.mark.parametrize("references,accepted", [
    (["D1:1"], True),
    (["session_1:turn=0"], True),
    (["session_1:turn=999"], False),
    (["D1:1", "invented"], False),
    ([], False),
])
def test_scope_review_uses_a16_draft_same_model_and_exact_source_ids(monkeypatch, references, accepted):
    from agents_memory.propmem_profiles import resolve_propmem_profile
    from agents_memory.propmem_targeted import scope_review_answer
    behavior = resolve_propmem_profile("published_concurrent").answer
    sessions = [RawSession("session_1", 1, "date", (RawTurn(0, "Alice", "I bought apples and pears in a basket", "D1:1"),))]
    def complete(_client, model, prompt, review_behavior):
        assert model == "gpt-4.1-mini"
        assert review_behavior.max_output_tokens == 1200
        assert review_behavior.temperature == behavior.temperature
        assert 'Current answer: "apples, pears, basket"' in prompt
        assert 'Earlier draft: "apples"' in prompt
        return {"answer": "apples, pears", "decision": "update", "support": [
            {"item": "a supporting sentence is not the final answer", "source_ids": references}]}
    monkeypatch.setattr("agents_memory.propmem_targeted._complete_answer_payload", complete)
    answer, diag = scope_review_answer(PropMemSystem(), "Which fruits has Alice bought?", "apples",
        "apples, pears, basket", sessions, object(), "gpt-4.1-mini", behavior)
    assert answer == ("apples, pears" if accepted else "apples, pears, basket")
    assert (diag["anchored_status"] == "accepted") == accepted
    assert behavior.max_output_tokens == 500


def test_scope_review_failure_preserves_a16_instead_of_earlier_a3(monkeypatch):
    from agents_memory.propmem_profiles import resolve_propmem_profile
    from agents_memory.propmem_targeted import scope_review_answer
    def fail(*_):
        raise ValueError("truncated JSON")
    monkeypatch.setattr("agents_memory.propmem_targeted._complete_answer_payload", fail)
    answer, diag = scope_review_answer(PropMemSystem(), "Which fruits has Alice bought?", "apples",
        "apples, pears", [], object(), "gpt-4.1-mini", resolve_propmem_profile("published_concurrent").answer)
    assert answer == "apples, pears"
    assert diag["anchored_status"] == "reader_error_fallback"


@pytest.mark.parametrize("payload,expected", [
    ({"decision": "keep", "answer": "rewritten answer", "support": []}, "apples, pears"),
    ({"decision": "abstain", "answer": "None", "support": []}, "None"),
    ({"decision": "update", "answer": "None", "support": []}, "apples, pears"),
    ({"decision": "abstain", "answer": "a new answer", "support": []}, "apples, pears"),
])
def test_scope_review_preserves_keeps_and_requires_explicit_abstention(monkeypatch, payload, expected):
    from agents_memory.propmem_profiles import resolve_propmem_profile
    from agents_memory.propmem_targeted import scope_review_answer
    monkeypatch.setattr("agents_memory.propmem_targeted._complete_answer_payload", lambda *_: payload)
    answer, _ = scope_review_answer(PropMemSystem(), "Which fruits has Alice bought?", "apples",
        "apples, pears", [], object(), "gpt-4.1-mini", resolve_propmem_profile("published_concurrent").answer)
    assert answer == expected


@pytest.mark.parametrize("question,answer", [
    ("Which fruits has Alice bought?", "apples"),
    ("Which fruits has Alice bought?", "None"),
    ("Which fruits has Alice bought?", None),
    ("When did Alice move?", "2023"),
    ("Would Alice enjoy a mystery?", "None"),
])
def test_scope_review_keeps_a16_routing_and_declares_its_required_stage(question, answer):
    from agents_memory.propmem_targeted import A16_NAME, A18_NAME, prerequisite_reader_variants
    route = effective_route(question, A18_NAME, answer)
    assert route == effective_route(question, A16_NAME, answer)
    assert prerequisite_reader_variants(A18_NAME, route) == ((A16_NAME,) if route == "list" else ())
