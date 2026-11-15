"""Offline diagnosis only. No API calls or changes to frozen run files."""
import ast
import collections
import hashlib
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / 'data/cross_model_sol_20260917/sol_low_r1'

def load_functions(path, names):
    tree = ast.parse(path.read_text())
    selected = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.Assign)) and ((isinstance(n, ast.FunctionDef) and n.name in names) or (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in n.targets)))]
    env = {'re': re}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), 'exec'), env)
    return env

evaluation = load_functions(ROOT / 'src/agents_memory/evaluation.py', {'compute_f1', '_is_refusal', 'REFUSAL_MARKERS'})
f1 = evaluation['compute_f1']
is_refusal = evaluation['_is_refusal']
question_route = load_functions(ROOT / 'src/agents_memory/propmem_targeted.py', {'question_route'})['question_route']
arms = {a: json.loads((RUN / a / f'{a}_results.json').read_text())['results'] for a in ['PG', 'Full_VAR', 'VAR_NoVerifier']}
metrics = json.loads((RUN / 'analysis/per_question_metrics.json').read_text())
rows = arms['Full_VAR']
byid = {a: {r['question_id']: r for r in rs} for a, rs in arms.items()}
dataset = {d['sample_id']: d for d in json.loads((ROOT / 'data/locomo10.json').read_text())}

def category_summary(rs):
    groups = collections.defaultdict(list)
    for r in rs:
        groups[r['category']].append(r)
    return {c: {'n':len(g), 'f1': statistics.mean(r['f1'] for r in g)*100, 'refusal_nonempty':sum(is_refusal(r['predicted']) and bool(str(r['ground_truth']).strip()) for r in g)} for c,g in groups.items()}

def macro(rs):
    conv = collections.defaultdict(list)
    for r in rs: conv[r['sample_id']].append(r['f1'])
    return statistics.mean(statistics.mean(v) for v in conv.values())*100

stages = {}
for stage in ['RSR','LR','SC','PG','Full_VAR']:
    sr=[]
    for r in rows:
        answer = r['predicted'] if stage == 'Full_VAR' else r['answer_diagnostics']['fresh_upstream_answers'][stage]
        sr.append({**r,'predicted':answer,'f1':f1(answer, r['ground_truth'])})
    stages[stage] = sr

summary = {'stages':{}, 'transitions': {}, 'arms':{}}
for s,sr in stages.items():
    summary['stages'][s] = {'macro_f1':macro(sr),'micro_f1':statistics.mean(r['f1'] for r in sr)*100,'categories':category_summary(sr), 'false_refusals':sum(is_refusal(r['predicted']) and bool(str(r['ground_truth']).strip()) for r in sr), 'correct_refusals':sum(is_refusal(r['predicted']) and not bool(str(r['ground_truth']).strip()) for r in sr)}
for before,after in zip(stages,list(stages)[1:]):
    pairs=list(zip(stages[before],stages[after]))
    summary['transitions'][f'{before}->{after}']={'answer_changed':sum(a['predicted']!=b['predicted'] for a,b in pairs), 'f1_improved':sum(a['f1']<b['f1'] for a,b in pairs),'f1_worsened':sum(a['f1']>b['f1'] for a,b in pairs)}
for a,rs in arms.items():
    summary['arms'][a]={'macro_f1':macro(rs),'judge':statistics.mean(sum(r[k] for k in ['judge_relevant','judge_complete','judge_accurate'])/3 for r in rs)*100,'changed_vs_PG':sum(r['predicted']!=byid['PG'][r['question_id']]['predicted'] for r in rs)}

false_refusals=[r for r in rows if is_refusal(r['predicted']) and bool(str(r['ground_truth']).strip())]
summary['false_refusals']={'n':len(false_refusals),'question_routes':dict(collections.Counter(question_route(r['question']) or 'other' for r in false_refusals)),'categories':dict(collections.Counter(r['category'] for r in false_refusals)),'first_refusal_stage':dict(collections.Counter(next(s for s in stages if is_refusal(next(x for x in stages[s] if x['question_id']==r['question_id'])['predicted'])) for r in false_refusals))}
summary['all_question_routes']=dict(collections.Counter(question_route(r['question']) or 'other' for r in rows))
low_good=[m for m in metrics['Full_VAR'] if not m['empty_reference'] and m['judge_all_pass']==1 and m['memeval_f1']<0.5]
low_good_verbose=[m for m in low_good if len(re.findall(r'\w+',m['predicted']))>len(re.findall(r'\w+',str(m['ground_truth'])))]
summary['judge_allpass_lowf1']={'f1_lt_0_5':len(low_good),'prediction_longer_than_reference':len(low_good_verbose),'predicted_word_mean':statistics.mean(len(re.findall(r'\w+',m['predicted'])) for m in low_good),'reference_word_mean':statistics.mean(len(re.findall(r'\w+',str(m['ground_truth']))) for m in low_good),'categories':dict(collections.Counter(m['category'] for m in low_good))}

def evidence_details(r):
    d=dataset[r['sample_id']]
    q=next(q for q in d['qa'] if q['question']==r['question'])
    turns={t['dia_id']: {'session_id':s,**t} for s,ts in d['conversation'].items() if isinstance(ts,list) for t in ts}
    evidence=[turns[e] for e in q.get('evidence',[]) if e in turns]
    raw=set(r['answer_diagnostics']['raw_session_ids'])
    return {'question_id':r['question_id'],'question':r['question'],'ground_truth':r['ground_truth'],'predicted':r['predicted'],'category':r['category'],'question_route':question_route(r['question']), 'judge_explanation':r['judge_explanation'],'evidence_ids':q.get('evidence',[]),'annotated_evidence':evidence,'all_annotated_evidence_in_raw_reader_sessions':bool(evidence) and all(e['session_id'] in raw for e in evidence),'fresh_upstream_answers':r['answer_diagnostics']['fresh_upstream_answers'],'premise_guard':r['answer_diagnostics']['premise_guard'].get('decision')}

refusal_details=[evidence_details(r) for r in false_refusals]
summary['false_refusals']['all_annotated_evidence_in_raw_reader_sessions']=sum(d['all_annotated_evidence_in_raw_reader_sessions'] for d in refusal_details)
summary['false_refusals']['has_annotation']=sum(bool(d['annotated_evidence']) for d in refusal_details)
summary['quality_review_status']=dict(collections.Counter(r['answer_diagnostics']['quality_review'].get('status') for r in rows))
for name, value in [('quantitative_summary.json',summary),('false_refusals_offline_evidence.json',refusal_details),('judge_allpass_lowf1_examples.json',low_good)]:
    (Path(__file__).parent / name).write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n')
print(json.dumps(summary,indent=2))
