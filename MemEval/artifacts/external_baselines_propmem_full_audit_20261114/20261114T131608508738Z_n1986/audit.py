from pathlib import Path
import collections
import gzip
import hashlib
import json
import re
import sys
import numpy as np
from statistics import mean
from datetime import datetime, timezone

ROOT = Path('/Users/ss/projects_0915/MemEval')
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
import run_external_baselines_20261114 as runner
import analyze_external_baselines_20261114 as analysis
from agents_memory import propmem_quality as quality
from agents_memory.evaluation import compute_f1
from agents_memory.checkpoint import content_hash, atomic_write_json
from agents_memory.external_baseline_transport import _read
from agents_memory.external_baseline_score_reuse import (
    AUDITED_RUN, AUDITED_RUN_ID, AUDITED_DATA, PINNED_RUN_FILES, PINNED_DATA_FILES,
    PINNED_SCORING_FILES, judge_protocol, verify_score_entry, _OfflineClient, _score_offline,
)

RUN = ROOT / 'data/external_baselines_runs/sol_20261114_locomo1986'
BASE = ROOT / 'artifacts/external_baselines_propmem_full_audit_20261114'
started_at = datetime.now(timezone.utc)
protocol = runner.load_protocol(RUN)
planned = protocol['case_manifest']
all_case_paths = {row['case_id']: RUN/'cases/propmem'/f"{row['case_id']}.json" for row in planned}
cases = {}
for row in planned:
    path = all_case_paths[row['case_id']]
    if not path.exists():
        continue
    case = _read(path)
    if case.get('status') == 'complete' and set(case['answers']) == set(runner.ARMS):
        cases[row['case_id']] = case
selection = [row for row in planned if row['case_id'] in cases]
selected = {row['case_id']:row for row in selection}
case_paths = {cid:all_case_paths[cid] for cid in selected}
assert selected
n = len(selected)
OUT = BASE / (started_at.strftime('%Y%m%dT%H%M%S%fZ') + f'_n{n}')
score_bytes = (RUN/'scores.jsonl').read_bytes()
score_lines = score_bytes.splitlines()
score_rows = []
for index,line in enumerate(score_lines):
    if not line.strip():
        continue
    try:
        score_rows.append(json.loads(line))
    except json.JSONDecodeError:
        assert index == len(score_lines)-1 and not score_bytes.endswith(b'\n')
rows = [row for row in score_rows if row['system']=='propmem' and row['case_id'] in selected]
assert len({(row['case_id'],row['arm']) for row in rows}) == len(rows)
assert all(row['arm'] in runner.ARMS for row in rows)
print(json.dumps({'phase':'snapshot','complete_cases':n,'planned_cases':len(planned),
                  'score_bindings':len(rows),'output':str(OUT)}),flush=True)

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
            assert set(proposal['evidence_ids']) <= catalog.keys()
            assert {catalog[eid]['source_id'] for eid in proposal['evidence_ids']} <= original_ids
            added = set(re.findall(r'\w+',applied.lower())) - set(re.findall(r'\w+',candidate.lower()))
            limit = quality.EDIT_ADDITION_LIMITS.get(proposal['issue'])
            assert limit is None or len(added) <= limit
            changes.append({'case_id':cid,'conversation_id':conv,'arm':arm,
                            'issue':proposal['issue'],'evidence_ids':proposal['evidence_ids'],
                            'canonical_evidence_ids':[catalog[eid]['source_id'] for eid in proposal['evidence_ids']],
                            'source_pool_sha256':content_hash(sorted(original_ids)),
                            'candidate_sha256':content_hash(candidate),
                            'answer_sha256':content_hash(applied),'new_distinct_word_count':len(added),
                            'applicable_new_word_limit':limit,'exact_edit_replay':True,
                            'proposal_sha256':content_hash(proposal)})
print(json.dumps({'phase':'generation_replay_passed','cases':n,'changed_by_arm':dict(collections.Counter(row['arm'] for row in changes))}),flush=True)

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
assert len(old_results) == len(old_scores) == n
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

# F1 needs no model/Judge call. Recompute from actual answers and pinned targets.
f1 = {arm:{cid:compute_f1(case['answers'][arm]['answer'],targets[cid]['reference'])
           for cid,case in cases.items()} for arm in runner.ARMS}
historical_f1 = {cid:compute_f1(result['answer'],targets[cid]['reference'])
                 for cid,result in old_results.items()}
assert all(abs(historical_f1[cid]-old_scores[cid]['metrics']['f1'])<1e-12 for cid in selected)
assert all(abs(f1[row['arm']][row['case_id']]-row['score']['metrics']['f1'])<1e-12 for row in rows)
def macro_f1(values):
    groups = collections.defaultdict(list)
    for cid,value in values.items():groups[selected[cid]['conversation_id']].append(value)
    return 100*mean(mean(v) for v in groups.values())
def paired_f1(left,right):
    ids = sorted(left.keys() & right.keys())
    groups = collections.defaultdict(list)
    for cid in ids:groups[selected[cid]['conversation_id']].append(right[cid]-left[cid])
    deltas = np.asarray([mean(groups[c]) for c in sorted(groups)])
    draws,seed = 50000,20261114
    samples = np.random.default_rng(seed).integers(0,len(deltas),(draws,len(deltas)))
    interval = (100*np.quantile(deltas[samples].mean(axis=1),[0.025,0.975])).tolist()
    differences = [right[cid]-left[cid] for cid in ids]
    return {'n_pairs':len(ids),'n_conversations':len(groups),'case_ids_sha256':content_hash(ids),
            'delta_pp':100*float(deltas.mean()),'ci95_pp':interval,
            'wins':sum(d>1e-12 for d in differences),'ties':sum(abs(d)<=1e-12 for d in differences),
            'losses':sum(d< -1e-12 for d in differences),
            'bootstrap':{'draws':draws,'seed':seed,'unit':'paired whole conversation',
                         'scope':'sampling of these conversations; no model rerun variance'}}
summaries = {arm:{'f1_percent':macro_f1(values),'n_questions':n,
                  'n_conversations':len({row['conversation_id'] for row in selection})}
             for arm,values in f1.items()}
summaries['historical_NO_VAR_DIRECT'] = {'f1_percent':macro_f1(historical_f1),'n_questions':n,
                         'n_conversations':len({row['conversation_id'] for row in selection})}
historical_delta = paired_f1(f1['native'],historical_f1)
historical_delta.update(baseline='new_frozen_memory_PropMem_native',candidate='historical_NO_VAR_DIRECT',
    direction='historical minus native',comparison_type='same-question, different-pipeline descriptive comparison',
    matched_sources=False,new_independent_generation_replication=False,
    coverage='full_1986' if n==len(planned) else 'partial_completed_cases',
    interpretation='Differences include memory/extraction, retrieval, source access, upstream SC/PG, '
                   'and revision policy. CI is not an isolated editing effect and excludes model-run uncertainty.')
score_metrics={arm:{row['case_id']:{'conversation_id':row['conversation_id'],
                           'metrics':analysis.score_metrics(row['score'],protocol)}
              for row in rows if row['arm']==arm} for arm in runner.ARMS}
score_summaries = {arm:analysis.summarize_metrics(values) for arm,values in score_metrics.items()}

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
generation_logical = [row for row in logical if prefix_generation(row)]
generation_physical = [row for row in physical if prefix_generation(row)]
judge_logical = [row for row in logical if prefix_judgment(row)]
judge_physical = [row for row in physical if prefix_judgment(row)]
for traces in (generation_logical,generation_physical):
    assert generation_ids <= {trace_key(row) for row in traces}
for traces in (judge_logical,judge_physical):
    assert new_ids <= {trace_key(row) for row in traces}
logical_by_key = collections.defaultdict(list)
for row in logical:logical_by_key[row['logical_key']].append(row)
for attempt in generation_physical+judge_physical:
    invocations = logical_by_key[attempt['logical_key']]
    assert any(attempt['attempt_id'] in row['physical_attempt_ids'] for row in invocations)
    assert all(attempt[k]==invocations[0][k] for k in ('metadata','request_sha256','generation','kind'))
generation_extra_ids = {trace_key(row) for row in generation_logical+generation_physical}-generation_ids
judge_extra_ids = {trace_key(row) for row in judge_logical+judge_physical}-new_ids

reuse_cost={key:sum(hit['provenance']['historical_logical_usage'].get(key,0) or 0
                   for hit in reuse_verifications.values())
            for key in ('calls','input_tokens','output_tokens','reasoning_tokens')}
audit={
 'schema_version':2,'status':'PASS','started_at':started_at.isoformat(),
 'created_at':datetime.now(timezone.utc).isoformat(),
 'generation_status':'complete' if n==len(planned) else 'partial',
 'scope':f'{n}/{len(planned)} complete PropMem four-arm cases; read-only snapshot, no new API calls or frozen-code changes.',
 'selection':{'questions':n,'planned_questions':len(planned),
              'conversations':len({r['conversation_id'] for r in selection}),
              'questions_per_conversation':dict(collections.Counter(r['conversation_id'] for r in selection)),
              'case_ids_sha256':content_hash([r['case_id'] for r in selection]),
              'case_ids':[r['case_id'] for r in selection],
              'missing_case_ids':[r['case_id'] for r in planned if r['case_id'] not in selected]},
 'source_fingerprints':{'protocol_sha256':sha(RUN/'protocol.json'),
                        'score_export_snapshot_sha256':hashlib.sha256(score_bytes).hexdigest(),
                        'selected_score_bindings_sha256':content_hash(sorted(rows,key=lambda r:(r['case_id'],r['arm']))),
                        'selected_case_file_index_sha256':content_hash({cid:sha(p) for cid,p in case_paths.items()}),
                        'selected_generation_physical_traces_sha256':content_hash(sorted(generation_physical,key=lambda r:r['attempt_id'])),
                        'selected_generation_logical_traces_sha256':content_hash(sorted(generation_logical,key=lambda r:r['event_id'])),
                        'selected_score_physical_traces_sha256':content_hash(sorted(judge_physical,key=lambda r:r['attempt_id'])),
                        'selected_score_logical_traces_sha256':content_hash(sorted(judge_logical,key=lambda r:r['event_id'])),
                        'historical_pinned_files_verified':PINNED_RUN_FILES,
                        'auditor_sha256':sha(Path(__file__))},
 'edits':{'changed_arm_outputs':len(changes),'distinct_changed_cases':len({r['case_id'] for r in changes}),
          'changed_by_arm':dict(collections.Counter(r['arm'] for r in changes)),
          'stage_statuses':{f'{a}:{s}':v for (a,s),v in sorted(stage_statuses.items())},
          'exact_edit_replay_passed':len(changes),'citations_in_exact_visible_pool_passed':len(changes),
          'word_bound_check':'Distinct lowercase regex word types added; only issues in EDIT_ADDITION_LIMITS have numeric caps.',
          'new_word_limits':quality.EDIT_ADDITION_LIMITS,'changes':changes,
          'all_ar_calls_zero':True,'all_post_edit_verifier_calls_zero':True,
          'max_observed_edit_logical_calls':max(sd['logical_calls'] for sd in unique_stages.values()),
          'both_editor_source_hashes_match_source_reader':2*n,
          'source_reader_exact_request_reconstruction':n,
          'editor_full_prompt_replays_including_shared_arm_references':full_editor_prompt_replay_count,
          'label_boundary':'All source Reader requests and executed EDIT prompts reconstructed exactly from allowlisted '
                           'source records, question, candidate and frozen rules. Native requests match retrieval packets. '
                           'Reference targets enter only offline F1/scoring verification.',
          'native_request_matches_packet':n,'native_and_source_reader_answers_replayed_from_cached_responses':2*n,
          'inference_source_fields_allowlisted':True,
          'semantic_scope':'Coordinates, lineage, mechanical edits and declared bounds; no claim of semantic entailment.'},
 'scoring':{'status':'complete' if len(rows)==4*len(planned) else 'partial',
            'arm_score_rows':len(rows),'planned_arm_score_rows':4*len(planned),
            'per_arm_scored_cases':dict(collections.Counter(r['arm'] for r in rows)),
            'unique_case_answer_scores':len(unique),
            'row_provenance':dict(collections.Counter(r['provenance']['kind'] for r in rows)),
            'unique_provenance':dict(collections.Counter(r['provenance']['kind'] for r in unique.values())),
            'unique_imported_score_origins':dict(collections.Counter(h['provenance']['score_origin'] for h in reuse_verifications.values())),
            'exact_old_judgments_reverified':len(reuse_verifications),
            'all_score_cache_identities_and_output_bindings_verified':len(rows),
            'new_judge_success_values_replayed':len(new_ids),
            'unreferenced_selected_score_stage_requests':[list(k) for k in sorted(judge_extra_ids)],
            'cache_request_response_usage_physical_trace_links_verified':True,
            'new_judge_physical':analysis._totals(judge_physical),
            'new_judge_logical_invocations':analysis._totals(judge_logical),
            'imported_unique_historical_logical_cost_separate':reuse_cost,
            'imported_new_physical_calls':0,
            'accounting_scope':'Scoring records available at snapshot only; repeated arm bindings share scores. '
                               'Imported historical costs are separate from new physical calls.'},
 'generation_cost':{'arm_request_references':arm_reference_count,'unique_referenced_request_ids':len(generation_ids),
                    'unreferenced_selected_answer_stage_requests':[list(k) for k in sorted(generation_extra_ids)],
                    'scope':'All traces for selected complete cases native/source Reader/EDIT stages, including failures '
                            'and superseded requests. Excludes historical frozen ingestion and cached query embeddings.',
                    'physical':analysis._totals(generation_physical),
                    'physical_error_types':dict(collections.Counter(row.get('error',{}).get('type','unknown') for row in generation_physical if row['status']=='error')),
                    'logical_invocations':analysis._totals(generation_logical)},
 'f1_recomputed_from_answers':summaries,'available_scored_metrics':score_summaries,
 'historical_same_questions_f1_comparison':historical_delta,
}
OUT.mkdir(parents=True,exist_ok=False)
audit['record_sha256']=content_hash(audit)
atomic_write_json(OUT/'audit.json',audit)
paired=[{'case_id':cid,'conversation_id':selected[cid]['conversation_id'],
         'historical_NO_VAR_DIRECT_f1':historical_f1[cid],
         **{arm+'_f1':f1[arm][cid] for arm in runner.ARMS}} for cid in selected]
with (OUT/'paired_f1.jsonl').open('w') as h:
    for row in paired:h.write(json.dumps(row,sort_keys=True)+'\n')
(OUT/'audit.py').write_bytes(Path(__file__).read_bytes())
summary = '\n'.join([
 f"**PASS — {n}/{len(planned)} complete PropMem cases, {audit['selection']['conversations']} conversations.**",
 f"Generation coverage: **{audit['generation_status']}**. Scoring coverage: **{audit['scoring']['status']}**, {len(rows)}/{4*len(planned)} arm bindings.",
 'Offline snapshot; no model/API calls, scorer execution, tuning, or frozen-code changes.',
 '',
 f"All {2*n} baseline answers replayed from cached responses; {n} source Reader requests and {full_editor_prompt_replay_count} EDIT prompt references reconstructed exactly. Both editors use the same source pool/candidate. AR and post-edit verifier calls were zero.",
 f"Changed outputs: {json.dumps(audit['edits']['changed_by_arm'])}, spanning {audit['edits']['distinct_changed_cases']} cases. Every change replayed exactly, every citation resolved inside the visible pool, and all applicable issue-specific distinct-new-word limits passed. These checks do not establish semantic entailment.",
 '',
 '| Same audited questions | F1 (%) | N |',
 '|---|---:|---:|',
 *[f"| {arm} | {value['f1_percent']:.4f} | {n} |" for arm,value in summaries.items()],
 '',
 f"Historical EviMem minus native PropMem: **{historical_delta['delta_pp']:+.4f} F1 points**, paired 95% CI **[{historical_delta['ci95_pp'][0]:+.4f}, {historical_delta['ci95_pp'][1]:+.4f}]**; 50,000 whole-conversation bootstrap draws, seed 20261114. F1 equally weights conversation means.",
 '**This is a same-question comparison across different pipelines and source access.** It does not isolate an editing effect, constitute an independent replication, or capture model-run uncertainty. Partial snapshots are not full-benchmark results.',
 '',
 f"Generation: {audit['generation_cost']['physical']['calls']} physical attempts / {audit['generation_cost']['logical_invocations']['calls']} logical invocations; {audit['generation_cost']['physical']['errors']} failed physical attempts. Full selected-stage ledger includes superseded/failed requests. Cache request/response/usage hashes and physical-attempt links passed. Historical ingestion and cached query embeddings are excluded.",
 f"Physical usage is unknown for {audit['generation_cost']['physical']['calls_with_unknown_usage']} attempts; recorded token totals are lower bounds whenever that count is nonzero.",
 f"Available scoring: {len(unique)} unique case/answer scores for {len(rows)} bindings; provenance {json.dumps(audit['scoring']['unique_provenance'])}. Current scoring costs include {audit['scoring']['new_judge_physical']['calls']} physical attempts. Missing Judge results are not assigned zero or mixed into full-generation F1.",
 '',
 'See [audit.json](audit.json) for fingerprints, exact coverage, changed proposals, score provenance, cost totals, and partial scored metrics; [paired_f1.jsonl](paired_f1.jsonl) for matched question F1; [audit.py](audit.py) for the offline checker.',
])+'\n'
(OUT/'AUDIT.md').write_text(summary)
print(json.dumps({'status':'PASS','out':str(OUT),'cases':n,'generation_status':audit['generation_status'],
                  'score_bindings':len(rows),'changed_by_arm':audit['edits']['changed_by_arm'],
                  'f1':summaries,'generation':audit['generation_cost'],
                  'historical_native_f1_delta':historical_delta},indent=2),flush=True)
