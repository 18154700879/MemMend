#!/usr/bin/env python3
"""Rebuild every focus-mechanism decision and audit traces and exact grade reuse."""
from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import audit_propmem_scope_ablation as scope_audit
import run_propmem_focus_mechanisms as runner

from agents_memory.checkpoint import atomic_write_json, content_hash
from agents_memory.propmem_focus_mechanisms import mechanism_manifest, review_mechanism
from agents_memory.propmem_premise_paths import P1, POLICIES

A20 = runner.a20
require = scope_audit.require
call_key = scope_audit.call_key


def read_traces(directory, variant, anchors, profile):
    actual, models, stages = Counter(), Counter(), Counter()
    inventory = []
    for path in sorted(directory.glob('*.json.gz')):
        with gzip.open(path, 'rt') as handle:
            trace = json.load(handle)
        request, response = trace['request'], trace['response']
        qid = trace['metadata']['question_id']
        require(trace['metadata']['variant'] == variant, 'Reader trace arm differs')
        require(qid in anchors, 'Unselected Reader question')
        require(len(request['messages']) == 1, 'Unexpected Reader messages')
        prompt = request['messages'][0]['content']
        wanted = A20.chat_completion_kwargs(
            model=profile.reader_model, messages=request['messages'],
            max_output_tokens=POLICIES[P1].review_policy.max_output_tokens,
            json_mode=True, temperature=profile.answer.temperature,
        )
        require(request == wanted, 'Reader request settings differ')
        marker = '\n\nINPUT\n' if '\n\nINPUT\n' in prompt else '\n\nCHANGE TO VERIFY\n'
        value = json.loads(prompt.rsplit(marker, 1)[1])
        require(value['question'] == anchors[qid]['question'], 'Reader question changed')
        require(not set(value) & {'ground_truth', 'reference', 'category', 'judge', 'f1'},
                'Evaluation metadata leaked to Reader')
        choice = response['choices'][0]
        call = {
            'prompt_sha256': content_hash(prompt),
            'response_text': choice['message']['content'] or '',
            'finish_reason': choice['finish_reason'], 'model': response['model'],
            'usage': response.get('usage'),
        }
        actual[call_key(variant, qid, call)] += 1
        models[response['model']] += 1
        stages['proposal' if marker == '\n\nINPUT\n' else 'verification'] += 1
        inventory.append({'path': str(path), 'sha256': A20.a19.sha(path)})
    return actual, {
        'calls': sum(actual.values()), 'response_models': dict(models), 'stages': dict(stages),
        'trace_inventory_sha256': content_hash(inventory),
    }


def audit(output):
    output = Path(output).resolve()
    manifest = A20.a19.read(output / 'manifest.json')
    require(manifest['status'] == 'complete', 'Experiment not complete')
    identity = manifest['identity']
    require(identity['experiment'] == 'p1_focus_mechanisms_extension', 'Wrong experiment')
    for relative, digest in identity['code_sha256'].items():
        require(A20.a19.sha(output / 'runtime_code' / relative) == digest,
                f'Frozen runtime modified: {relative}')
        require(A20.a19.sha(runner.ROOT / relative) == digest,
                f'Current implementation differs: {relative}')
    args = runner.parse_args([
        '--source-dir', identity['source']['source_dir'], '--output-dir', str(output),
        '--nofocus-dir', identity['controls']['nofocus_dir'],
    ])
    anchors, previous, expected, systems, profile, provenance = A20.prepare(args)
    selected = set(identity['selection'])
    require(len(selected) == len(identity['selection']), 'Duplicate selected questions')
    anchors = [r for r in anchors if r['question_id'] in selected]
    previous = [r for r in previous if r['question_id'] in selected]
    require(len(anchors) == len(selected), 'Unknown question selection')
    require(provenance == identity['source'], 'Source provenance differs')
    require(json.loads(json.dumps(profile.public_dict())) == identity['profile'],
            'Frozen Reader/Judge profile differs')
    controls, nofocus, replays, control_provenance = runner.load_controls(
        args, anchors, previous, systems, profile, provenance,
    )
    require(control_provenance == identity['controls'], 'Frozen controls differ')
    parents = {r['question_id']: r for r in previous}
    by_anchor = {r['question_id']: r for r in anchors}
    exact = {}
    for group in [anchors, previous, list(controls.values()), list(nofocus.values()),
                  list(replays["no_verifier_rows"].values()),
                  list(replays["retrieved_rows"].values())]:
        for r in group:
            key = content_hash([r['question_id'], r['question'], r['ground_truth'], r['predicted']])
            exact.setdefault(key, r)
    variants, trace_reports, rows_by_answer, origins = {}, {}, {}, Counter()
    total_reused = 0
    top_summary = A20.a19.read(output / 'ablation_summary.json')['variants']
    for name, policy in identity['variants'].items():
        require(policy == mechanism_manifest(name), f'Policy changed: {name}')
        payload = A20.a19.read(output / name / f'{name}_results.json')
        require(payload['gateway_configuration'] == identity, 'Result identity differs')
        rows = payload['results']
        require(len(rows) == len(selected) and {r['question_id'] for r in rows} == selected,
                'Missing/duplicate result questions')
        report = A20.summarize(anchors, rows, expected)
        require(report == top_summary[name], 'Summary changed')
        require(report == A20.a19.read(output / name / 'comparison_summary.json'),
                'Variant summary changed')
        require(payload['summary'] == report['candidate'], 'Metric summary changed')
        require(A20.changes(anchors, rows) == A20.a19.read(output / name / 'changed_cases.json'),
                'Changed cases differ')
        calls = Counter()
        for row in rows:
            qid = row['question_id']
            anchor, parent = by_anchor[qid], parents[qid]
            require(not A20.needs_retry(row), f'Unfinished output: {name}/{qid}')
            for field in ['question', 'sample_id', 'ground_truth', 'category']:
                require(row[field] == anchor[field], f'Input changed: {field}')
            require(abs(A20.evaluation.compute_f1(row['predicted'], row['ground_truth'])
                        - row['f1']) < 1e-12, 'F1 differs')
            require(all(type(row[k]) is int and row[k] in (0, 1)
                        for k in A20.a19.paired.JUDGE_KEYS), 'Invalid Judge dimension')
            diag = row['answer_diagnostics']['quality_review']
            answer, rebuilt = review_mechanism(
                systems[row['sample_id']], row['question'], anchor['predicted'],
                parent['predicted'], runner.forbidden_client(), profile.reader_model,
                profile.answer, name,
                frozen_diagnostic=runner.frozen_diagnostic(name, qid, replays),
                prior_calls=diag['calls'],
            )
            require(rebuilt['status'] != 'request_error', 'Replay needed a new API call')
            require(answer == row['predicted'] and rebuilt == diag,
                    f'Prompt/decision replay mismatch: {name}/{qid}')
            if row['predicted'] != anchor['predicted']:
                require(row['predicted'] == 'None', 'P1 changed a factual answer')
            for call in diag['calls']:
                calls[call_key(name, qid, call)] += 1
            total_reused += len(diag.get('reused_calls', []))
            rows_by_answer[(qid, content_hash(row['predicted']))] = row
            origins[row['judge_reuse_source']] += 1
        actual, trace_report = read_traces(output / name / 'reader_traces', name,
                                           by_anchor, profile)
        require(actual == calls, f'New traces differ from replayed calls: {name}')
        if name == 'no_focus_no_verifier':
            require(not actual, 'Counterfactual made Reader calls')
        trace_reports[name] = trace_report
        variants[name] = rows
    successful, judge_report = scope_audit.read_judge_traces(
        output, rows_by_answer, by_anchor, profile,
    )
    identity_sha = content_hash(identity)
    for rows in variants.values():
        for row in rows:
            qid = row['question_id']
            key = content_hash([qid, row['question'], row['ground_truth'], row['predicted']])
            origin = row['judge_reuse_source']
            if origin in ('a19', 'a18', 'exact_frozen_control'):
                old = by_anchor[qid] if origin == 'a19' else (
                    parents[qid] if origin == 'a18' else exact.get(key)
                )
                require(old is not None and old['predicted'] == row['predicted'],
                        'No exact historical answer for grade reuse')
                require(all(row[k] == old[k] for k in A20.SCORE_FIELDS),
                        'Historical grade changed')
            else:
                cached = A20.a19.checked_checkpoint(
                    output / 'judge_cache' / f'{key}.json', identity_sha, key,
                )
                require(cached is not None and all(row[k] == v for k, v in cached.items()),
                        'New grade lacks successful cache')
                if not str(row['ground_truth']).strip() and A20.evaluation._is_refusal(
                    row['predicted']
                ):
                    wanted = A20.fixed_judge(row['question'], row['ground_truth'],
                                              row['predicted'], runner.forbidden_client(),
                                              profile.judge_model)
                    require(cached == wanted, 'Automatic refusal score changed')
                else:
                    require(cached == successful.get(key), 'New grade lacks exact Judge trace')
    result = {
        'status': 'verified', 'n_questions': len(selected), 'n_variants': len(variants),
        'verified_output_rows': sum(len(r) for r in variants.values()),
        'new_reader_calls': sum(r['calls'] for r in trace_reports.values()),
        'reused_proposal_calls': total_reused, 'reader_traces_by_variant': trace_reports,
        'new_judge_calls': judge_report['calls'], 'judge_traces': judge_report,
        'grade_origins': dict(origins), 'all_decisions_and_requests_replayed': True,
        'manifest_sha256': A20.a19.sha(output / 'manifest.json'),
    }
    atomic_write_json(output / 'audit.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.output), indent=2))


if __name__ == '__main__':
    main()
