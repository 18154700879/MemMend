from pathlib import Path
import collections
import gzip
import hashlib
import json
import re
import sys
from datetime import datetime, timezone

ROOT = Path('/Users/ss/projects_0915/MemEval')
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
import run_external_baselines_20261114 as runner
import analyze_external_baselines_20261114 as analysis
from agents_memory import propmem_quality as quality
from agents_memory.checkpoint import content_hash, atomic_write_json
from agents_memory.external_baseline_transport import _read
from agents_memory.external_baseline_score_reuse import (
    AUDITED_RUN, AUDITED_RUN_ID, AUDITED_DATA, PINNED_RUN_FILES, PINNED_DATA_FILES,
    PINNED_SCORING_FILES, judge_protocol, verify_score_entry, _OfflineClient, _score_offline,
)

RUN = ROOT / 'data/external_baselines_runs/sol_20261114_locomo1986'
OUT = ROOT / 'artifacts/external_baselines_propmem100_audit_20261114'
protocol = runner.load_protocol(RUN)
selection = protocol['case_manifest'][:100]
selected = {row['case_id']: row for row in selection}
case_paths = {cid: RUN / 'cases/propmem' / f'{cid}.json' for cid in selected}
cases = {cid: _read(path) for cid, path in case_paths.items()}
assert all(case['status'] == 'complete' and set(case['answers']) == set(runner.ARMS)
           for case in cases.values())
score_bytes = (RUN / 'scores.jsonl').read_bytes()
rows = [row for line in score_bytes.splitlines() if line.strip()
        for row in [json.loads(line)]
        if row['system'] == 'propmem' and row['case_id'] in selected]
assert len(rows) == 400
assert len({(row['case_id'], row['arm']) for row in rows}) == 400

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def gzip_record(path):
    with gzip.open(path, 'rt') as handle:
        row = json.load(handle)
    digest = row.pop('record_sha256')
    assert digest == content_hash(row)
    assert row['response_sha256'] == content_hash(row['response'])
    return row

# Snapshot the immutable completed records referenced by this fixed prefix.
logical = [_read(p) for p in (RUN / 'transport/logical_traces').glob('*.json')]
physical = [_read(p) for p in (RUN / 'transport/physical_traces').glob('*.json')]
physical_by_id = {row['attempt_id']:row for row in physical}
assert len(physical_by_id) == len(physical)
transport_manifest = _read(RUN/'transport/transport_manifest.json')
transport_identity = transport_manifest['identity_sha256']
assert transport_identity == content_hash(transport_manifest['protocol'])
assert transport_manifest['protocol'] == protocol['transport']
logical_by_id = collections.defaultdict(list)
for row in logical:
    meta = row['metadata']
    logical_by_id[(meta['system'], meta['conversation_id'], meta['request_id'])].append(row)

def cached_response(system, conversation, request_id):
    records = [r for r in logical_by_id[(system, conversation, request_id)]
               if r['status'] == 'complete']
    assert records
    record = max(records, key=lambda r: r['generation'])
    scope = {'system': system, 'conversation_id': conversation}
    slot = RUN / 'transport/requests' / content_hash(scope) / content_hash(request_id)
    cache = gzip_record(slot / f"generation_{record['generation']:04d}" /
                        f"{record['logical_key']}.json.gz")
    assert cache['metadata'] == record['metadata']
    settings = protocol['transport']
    role = 'reader' if system == 'propmem' else 'judge'
    assert cache['request']['model'] == settings[f'{role}_model']
    assert cache['response']['model'] == settings[f'{role}_response_model']
    assert cache['response']['choices'][0]['finish_reason'] == 'stop'
    assert cache['request']['reasoning_effort'] == settings[
        'reasoning_effort' if role == 'reader' else 'judge_reasoning_effort']
    assert cache['request']['max_completion_tokens'] == settings[
        'max_output_tokens' if role == 'reader' else 'judge_max_output_tokens']
    assert cache['identity_sha256'] == transport_identity
    assert cache['logical_key'] == record['logical_key'] == content_hash([
        transport_identity, record['kind'], cache['request'], record['metadata'],
        record['generation']])
    assert record['request_sha256'] == content_hash(cache['request'])
    assert record['usage'] == cache['usage']
    assert record['source_physical_attempt_id'] == cache['source_physical_attempt_id']
    physical_source = physical_by_id[cache['source_physical_attempt_id']]
    assert physical_source['status'] == 'complete'
    assert physical_source['metadata'] == record['metadata']
    assert physical_source['logical_key'] == record['logical_key']
    assert physical_source['request_sha256'] == record['request_sha256']
    assert physical_source['response_sha256'] == cache['response_sha256']
    assert physical_source['usage'] == cache['usage']
    assert record['cache_hit'] or physical_source['attempt_id'] in record['physical_attempt_ids']
    for attempt_id in record['physical_attempt_ids']:
        attempt = physical_by_id[attempt_id]
        assert all(attempt[k] == record[k] for k in ('metadata','logical_key','request_sha256','generation','kind'))
    return cache

inputs, systems = {}, {}
for conv in sorted({row['conversation_id'] for row in selection}):
    original = _read(RUN / 'inputs' / f'{conv}.json')['conversation']
    assert content_hash(original) == protocol['conversation_sha256'][conv]
    inputs[conv] = runner.records_from_conversation(original)
    assert all(set(r) <= {'source_id','session_id','turn_id','speaker','text','timestamp'}
               for r in inputs[conv])
    systems[conv] = runner.build_system(original, runner.BEHAVIOR)

changes, stage_statuses, unique_stages = [], collections.Counter(), {}
full_editor_prompt_replay_count = 0
generation_ids, arm_reference_count = set(), 0
for cid, case in cases.items():
    conv = case['conversation_id']
    assert all(case[k] == selected[cid][k] for k in selected[cid])
    original_ids = set(case['original_source_ids'])
    assert original_ids == set(case['retrieval_packet']['raw_origin_catalog_audit_only'])
    originals = {row['source_id']: row for row in inputs[conv]}
    assert original_ids <= originals.keys()
    view = runner.restrict_sources(systems[conv], inputs[conv], original_ids)
    sessions = sorted(view.raw_sessions.values(), key=lambda s: s.session_index)
    evidence = view._serialize_raw_sessions(sessions)
    catalog = quality.source_catalog(sessions)
    assert {source['source_id'] for source in catalog.values()} == original_ids
    assert content_hash(evidence) == case['expanded_evidence']['sha256']
    candidate = case['answers']['source_reader']['answer']
    for arm, answer in case['answers'].items():
        for request_id in answer['request_ids']:
            key = ('propmem', conv, request_id)
            assert key in logical_by_id
            generation_ids.add(key)
            arm_reference_count += 1
    native = case['answers']['native']
    native_calls = [cached_response('propmem', conv, rid) for rid in native['request_ids']]
    completions = [r for r in native_calls if r['request'].get('messages')]
    assert len(completions) == 1
    assert completions[0]['request']['messages'] == case['retrieval_packet']['native_reader_messages']
    native_response = json.loads(completions[0]['response']['choices'][0]['message']['content'])
    assert isinstance(native_response,dict) and isinstance(native_response.get('answer'),str)
    native_answer = native_response['answer'].strip()
    for prefix in ('Answer:','A:','answer:'):
        if native_answer.startswith(prefix):
            native_answer = native_answer[len(prefix):].strip()
    assert native_answer and native_answer == native['answer']
    reader = case['answers']['source_reader']
    assert len(reader['request_ids']) == 1
    reader_cache = cached_response('propmem', conv, reader['request_ids'][0])
    request = reader_cache['request']
    assert request['messages'] == [
        {'role':'system','content':runner.SOURCE_INSTRUCTIONS},
        {'role':'user','content':f"Records:\n{evidence}\n\nQuestion: {case['question']}"},
    ]
    reader_response = json.loads(reader_cache['response']['choices'][0]['message']['content'])
    assert isinstance(reader_response,dict) and set(reader_response) == {'answer'}
    assert isinstance(reader_response['answer'],str) and reader_response['answer'].strip()
    assert reader_response['answer'].strip() == candidate
    for arm in ('source_evimem','source_ungated'):
        value = case['answers'][arm]
        diag = value['generation']['diagnostics']
        assert value['answer'] == value['generation']['answer']
        assert diag['logical_calls'] <= 2
        assert diag['stage_diagnostics'].get('DIRECT/AR',{}).get('logical_calls',0) == 0
        assert diag['input_identity']['evidence_sha256'] == content_hash(evidence)
        assert diag['input_identity']['SC_sha256'] == content_hash(candidate)
        assert diag['input_identity']['PG_sha256'] == content_hash(candidate)
        for stage, sd in diag['stage_diagnostics'].items():
            if sd['component'] != 'EDIT':
                continue
            stage_statuses[(arm,sd['status'])] += 1
            unique_stages[(cid,stage)] = sd
            assert all(c['stage'].startswith('proposal_') for c in sd.get('calls',[]))
            assert len(sd['request_records']) <= 2
            assert len(sd['request_records']) == len(sd.get('calls',[]))
            if sd['request_records']:
                replay_answer, replay_diag = quality.review_quality(
                    view, case['question'], candidate, candidate, object(),
                    protocol['transport']['reader_model'], runner.BEHAVIOR,
                    quality.POLICIES[quality.COMPLETENESS], prior_calls=sd['calls'],
                    verify_edit=False, enforce_edit_addition_limits=True,
                )
                assert replay_answer == value['answer']
                assert all(sd[k] == v for k,v in replay_diag.items() if k != 'variant')
                assert sd['source_policy'] == replay_diag['variant'] == quality.COMPLETENESS
            for index, call in enumerate(sd['request_records']):
                rid = f"bound/{cid}/{call['stage']}/call_0001"
                cache = cached_response('propmem', conv, rid)
                prompt = cache['request']['messages'][0]['content']
                assert cache['request']['messages'] == [{'role':'user','content':prompt}]
                assert content_hash(prompt) == sd['calls'][index]['prompt_sha256']
                assert '\n\nORIGINAL RECORDS\n' + evidence + '\n\nFOCUSED ORIGINAL TURNS' in prompt
                assert cache['response']['choices'][0]['message']['content'] == call['response_text']
                full_editor_prompt_replay_count += 1
            if value['answer'] == candidate:
                continue
            assert sd['status'] == 'accepted_direct'
            proposal = sd['proposal']
            assert proposal['decision'] == 'EDIT'
            assert json.loads(sd['request_records'][-1]['response_text']) == proposal
            checked = quality.validate_proposal(proposal, candidate, candidate,
                                               sd['allowed_operations'], catalog,
                                               enforce_edit_addition_limits=True)
            assert checked == sd['proposal_validation']
            assert checked['valid'] and not checked['errors'] and checked['answer'] == value['answer']
            applied, edit_errors = quality.apply_edits(candidate, proposal['edits'])
            assert not edit_errors and applied == value['answer']
            assert set(proposal['evidence_ids']) <= original_ids
            added = set(re.findall(r'\w+',applied.lower())) - set(re.findall(r'\w+',candidate.lower()))
            limit = quality.EDIT_ADDITION_LIMITS.get(proposal['issue'])
            assert limit is None or len(added) <= limit
            changes.append({'case_id':cid,'conversation_id':conv,'arm':arm,
                            'issue':proposal['issue'],'evidence_ids':proposal['evidence_ids'],
                            'source_pool_sha256':content_hash(sorted(original_ids)),
                            'candidate_sha256':content_hash(candidate),
                            'answer_sha256':content_hash(applied),'new_distinct_word_count':len(added),
                            'applicable_new_word_limit':limit,'exact_edit_replay':True,
                            'proposal_sha256':content_hash(proposal)})
assert collections.Counter(row['arm'] for row in changes) == {'source_evimem':3,'source_ungated':8}

# Verify pinned historical/data files before using the low-level offline scorer.
for base, inventory in ((AUDITED_RUN,PINNED_RUN_FILES),(AUDITED_DATA,PINNED_DATA_FILES),
                        (ROOT,PINNED_SCORING_FILES)):
    for name, digest in inventory.items():
        assert sha(base/name) == digest
targets = {r['case_id']:r for r in map(json.loads,(AUDITED_DATA/'targets.jsonl').open())
           if r['case_id'] in selected}
old_inputs = {r['case_id']:r for r in map(json.loads,(AUDITED_DATA/'inputs.jsonl').open())
              if r['case_id'] in selected}
old_results, old_scores, source_arms = {}, {}, collections.defaultdict(list)
historical_final_counts = collections.Counter()
for result, score in zip(map(json.loads,(AUDITED_RUN/'results.jsonl').open()),
                         map(json.loads,(AUDITED_RUN/'scores.jsonl').open())):
    cid = result['case_id']
    if cid not in selected:
        continue
    assert all(result[k] == score[k] for k in ('case_id','arm','budget_calls','answer_sha256'))
    assert result['answer_sha256'] == content_hash(result['answer'])
    assert result['group_id'] == selected[cid]['group_id']
    assert old_inputs[cid]['question'] == selected[cid]['question']
    source_arms[(cid,result['answer'])].append({'arm':result['arm'],'budget_calls':result['budget_calls']})
    if result['arm'] == 'NO_VAR_DIRECT':
        assert result['budget_calls'] == 3
        historical_final_counts[cid] += 1
        old_results[cid], old_scores[cid] = result, score
assert len(old_results) == len(old_scores) == 100
assert historical_final_counts == collections.Counter({cid:1 for cid in selected})
jprotocol = judge_protocol()
unique, reuse_verifications, new_ids = {}, {}, set()
for row in rows:
    cid, arm = row['case_id'], row['arm']
    case = cases[cid]
    assert row['answer'] == case['answers'][arm]['answer']
    assert row['answer_sha256'] == content_hash(row['answer'])
    assert row['conversation_id'] == case['conversation_id']
    key = content_hash([cid,row['answer']])
    saved = _read(RUN/'score_cache'/f'{key}.json')
    assert saved['identity'] == {'case_id':cid,'question':case['question'],'target':targets[cid],
                                 'answer':row['answer'],'protocol':jprotocol}
    assert saved['score'] == row['score'] and saved['provenance'] == row['provenance']
    if key in unique:
        assert unique[key] == saved
        continue
    unique[key] = saved
    p = row['provenance']
    if p['kind'] == 'exact_previous_judgment':
        hit = verify_score_entry(run_dir=AUDITED_RUN,run_identity_sha256=AUDITED_RUN_ID,
                                 case_id=cid,question=case['question'],target=targets[cid],
                                 answer=row['answer'],protocol=jprotocol)
        assert hit['value'] == row['score']
        assert all(p[k] == value for k,value in hit['provenance'].items())
        assert p['source_arms'] == source_arms[(cid,row['answer'])]
        assert p['source_group_id'] == case['group_id']
        assert not any(r['metadata']['system']=='judge' and r['metadata']['stage']==f'judge/{key}'
                       for r in physical)
        reuse_verifications[key] = hit
    else:
        assert p['kind'] == 'new_judge'
        if not row['score']['protocol']['judge_called']:
            assert not p['request_ids']
            assert _score_offline(cid,case['question'],targets[cid],row['answer'],
                                  _OfflineClient(),jprotocol) == row['score']
            continue
        assert p['request_ids']
        caches=[]
        for rid in p['request_ids']:
            caches.append(cached_response('judge',case['conversation_id'],rid))
            new_ids.add(('judge',case['conversation_id'],rid))
        cached=caches[-1]
        assert cached['response']['model']=='gpt-5.2-2025-12-11'
        assert cached['request']['reasoning_effort']=='none'
        assert cached['request']['max_completion_tokens']==512
        replay=_OfflineClient(cached['response'],cached['request'])
        assert _score_offline(cid,case['question'],targets[cid],row['answer'],replay,jprotocol)==row['score']

metrics={arm:{row['case_id']:{'conversation_id':row['conversation_id'],
                           'metrics':analysis.score_metrics(row['score'],protocol)}
              for row in rows if row['arm']==arm} for arm in runner.ARMS}
old={}
for cid,result in old_results.items():
    hit=verify_score_entry(run_dir=AUDITED_RUN,run_identity_sha256=AUDITED_RUN_ID,case_id=cid,
                           question=selected[cid]['question'],target=targets[cid],
                           answer=result['answer'],protocol=jprotocol)
    assert all(old_scores[cid].get(k)==v for k,v in hit['value'].items())
    old[cid]={'conversation_id':selected[cid]['conversation_id'],
              'metrics':analysis.score_metrics(hit['value'],protocol)}
summaries={arm:{k:v['value_percent'] for k,v in analysis.summarize_metrics(values).items()}
           for arm,values in metrics.items()}
summaries['historical_NO_VAR_DIRECT']={k:v['value_percent'] for k,v in analysis.summarize_metrics(old).items()}
historical_delta=analysis.paired_metrics(metrics['native'],old,draws=50000,seed=20261114)
historical_delta.update(baseline='new_frozen_memory_PropMem_native',candidate='historical_NO_VAR_DIRECT',
    comparison_type='descriptive same-question comparison across different pipelines',
    matched_sources=False,new_independent_generation_replication=False,
    interpretation='Differences include memory/extraction, retrieval, source access, upstream SC/PG, '
                   'and revision policy. The paired CI is not an isolated EviMem editing effect '
                   'and excludes model-run uncertainty. Reused judgments are not independent judges.')

def selected_rows(items, ids):
    return [r for r in items if (r['metadata']['system'],r['metadata']['conversation_id'],
                                  r['metadata']['request_id']) in ids]

# Close answer-stage costs against every trace for the selected prefix, rather
# than assuming that successful checkpoint references include earlier failures.
native_stages = {f"propmem/{content_hash(row['conversation_id'])[:24]}/answer/{content_hash(row['case_id'])[:24]}"
                 for row in selection}
judge_stages = {f'judge/{key}' for key in unique}
def prefix_generation(row):
    meta = row['metadata']
    return meta['system'] == 'propmem' and (
        meta.get('case_id') in selected or meta['stage'] in native_stages)
def prefix_judgment(row):
    meta = row['metadata']
    return meta['system'] == 'judge' and meta.get('case_id') in selected and meta['stage'] in judge_stages
def trace_key(row):
    meta = row['metadata']
    return (meta['system'],meta['conversation_id'],meta['request_id'])
for traces in (logical,physical):
    assert {trace_key(row) for row in traces if prefix_generation(row)} == generation_ids
    assert {trace_key(row) for row in traces if prefix_judgment(row)} == new_ids

reuse_cost={key:sum(hit['provenance']['historical_logical_usage'].get(key,0) or 0
                   for hit in reuse_verifications.values())
            for key in ('calls','input_tokens','output_tokens','reasoning_tokens')}
audit={
 'schema_version':1,'status':'PASS','created_at':datetime.now(timezone.utc).isoformat(),
 'scope':'First frozen 100-case PropMem prefix, 10 conversations, 400 scored arm outputs. '
         'Read-only replay/audit; no new API calls, tuning or frozen-code changes.',
 'selection':{'questions':100,'conversations':10,'questions_per_conversation':dict(collections.Counter(r['conversation_id'] for r in selection)),
              'case_ids_sha256':content_hash([r['case_id'] for r in selection])},
 'source_fingerprints':{'protocol_sha256':sha(RUN/'protocol.json'),
                        'score_export_snapshot_sha256':hashlib.sha256(score_bytes).hexdigest(),
                        'selected_score_bindings_sha256':content_hash(sorted(rows,key=lambda r:(r['case_id'],r['arm']))),
                        'selected_case_file_index_sha256':content_hash({cid:sha(p) for cid,p in case_paths.items()}),
                        'historical_pinned_files_verified':PINNED_RUN_FILES,
                        'auditor_sha256':sha(Path(__file__))},
 'edits':{'changed_arm_outputs':11,'distinct_changed_cases':8,
          'changed_by_arm':dict(collections.Counter(r['arm'] for r in changes)),
          'stage_statuses':{f'{a}:{s}':n for (a,s),n in sorted(stage_statuses.items())},
          'exact_edit_replay_passed':11,'citations_in_exact_visible_pool_passed':11,
          'word_bound_check':'Distinct lowercase regex word types added to candidate; '
                             'only issues in frozen EDIT_ADDITION_LIMITS have numeric caps.',
          'new_word_limits':quality.EDIT_ADDITION_LIMITS,'changes':changes,
          'all_ar_calls_zero':True,'all_post_edit_verifier_calls_zero':True,
          'both_editor_source_hashes_match_source_reader':200,
          'source_reader_exact_request_reconstruction':100,
          'editor_full_prompt_replays_including_shared_arm_references':full_editor_prompt_replay_count,
          'label_boundary':'All source Reader requests and executed EDIT prompts reconstructed '
                           'exactly from allowlisted source records, question, source Reader '
                           'candidate and frozen rules. Native requests match frozen retrieval '
                           'packets. Reference targets enter only offline scoring.',
          'native_request_matches_packet':100,
          'native_and_source_reader_answers_replayed_from_cached_responses':200,
          'inference_source_fields_allowlisted':True,
          'semantic_scope':'These checks prove coordinates, lineage, exact mechanical edits and '
                           'declared bounds. They do not prove cited text entails the edited claim.'},
 'scoring':{'arm_score_rows':400,'unique_case_answer_scores':len(unique),
            'row_provenance':dict(collections.Counter(r['provenance']['kind'] for r in rows)),
            'unique_provenance':dict(collections.Counter(r['provenance']['kind'] for r in unique.values())),
            'unique_imported_score_origins':dict(collections.Counter(h['provenance']['score_origin'] for h in reuse_verifications.values())),
            'exact_old_judgments_reverified':len(reuse_verifications),
            'all_score_cache_identities_and_output_bindings_verified':400,
            'new_judge_success_values_replayed':len(new_ids),
            'unreferenced_selected_score_stage_requests':0,
            'cache_request_response_usage_physical_trace_links_verified':True,
            'new_judge_physical':analysis._totals(selected_rows(physical,new_ids)),
            'new_judge_logical_invocations':analysis._totals(selected_rows(logical,new_ids)),
            'imported_unique_historical_logical_cost_separate':reuse_cost,
            'imported_new_physical_calls':0,
            'accounting_scope':'Repeated arm bindings share a unique case/answer judgment. '
                               'Imported historical costs are retained separately and are not new calls.'},
 'generation_cost':{'arm_request_references':arm_reference_count,'unique_referenced_request_ids':len(generation_ids),
                    'unreferenced_selected_prefix_answer_stage_requests':0,
                    'scope':'All traces for selected-prefix native answer stages and case-bound '
                            'source Reader/EDIT stages, including any failed or superseded attempts. '
                            'Excludes historical frozen memory ingestion and cached query embeddings.',
                    'physical':analysis._totals(selected_rows(physical,generation_ids)),
                    'logical_invocations':analysis._totals(selected_rows(logical,generation_ids))},
 'metrics_percent':summaries,'historical_same100_comparison':historical_delta,
}
OUT.mkdir(parents=True,exist_ok=True)
audit['record_sha256']=content_hash(audit)
atomic_write_json(OUT/'audit.json',audit)
paired=[{'case_id':cid,'conversation_id':selected[cid]['conversation_id'],
         'historical_NO_VAR_DIRECT':old[cid]['metrics'],
         **{arm:metrics[arm][cid]['metrics'] for arm in runner.ARMS}} for cid in selected]
with (OUT/'paired_metrics.jsonl').open('w') as h:
    for row in paired:h.write(json.dumps(row,sort_keys=True)+'\n')
print(json.dumps({'status':'PASS','out':str(OUT),'metrics':summaries,
                  'score_accounting':audit['scoring'],'generation':audit['generation_cost'],
                  'historical_native_delta':{k:historical_delta['metrics'][k] for k in ('f1','judge_mean')}},indent=2))
