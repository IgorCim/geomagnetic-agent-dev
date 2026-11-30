"""Read-only audit: old language coverage and new layer failures; never infer LLM ability."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import re
import runpy


def audit(root, live_log):
    import agent_core as ac
    from chat_session import SessionMemory
    scope = SimpleNamespace(**runpy.run_path(str(root/'tools/probe_request_scope.py')))
    runtime = runpy.run_path(str(root/'tools/probe_request_runtime.py'))
    holdout = json.loads((root/'tests/fixtures/planner_holdout_20261130.json').read_text(encoding='utf-8'))
    latest = {}; current = None
    for line in live_log.read_text(encoding='utf-8-sig').splitlines():
        if line.startswith('START '):
            current = line.split()[1]; latest[current] = {}
        if current:
            for label,key in [('RAW MODEL INTENT: ','intent'), ('OPERATIONS: ','operations'), ('GUARDED PLAN: ','guarded'), ('MODEL CHECK: ','model_check')]:
                if line.startswith(label): latest[current][key] = json.loads(line[len(label):])
    # No workspace creation, no observations and no handler calls in this audit.
    class EmptyStore:
        def get(self, name): return None
    rows=[]
    for case in runtime['cases'](root,scope,holdout):
        contract=SessionMemory().prepare(case['prompt'],EmptyStore(),None)
        rows.append(dict(id=case['id'],prompt=case['prompt'],legacy_selection=ac.explain_tool_selection(case['prompt']),
                         legacy_contract=dict(wants_stats=contract.wants_stats,wants_plot=contract.wants_plot,
                                              no_fetch=contract.no_fetch,required_operations=contract.required_operations),
                         recorded_model=latest.get(case['id'])))
    old=runpy.run_path(str(root/'tools/run_chat_acceptance.py'))['build_plan'](root)
    names=[s['function']['name'] for s in ac.TOOL_SCHEMAS]
    coverage=[]
    for phase in old:
        cards=[c for c in phase['cases'] if c.get('prompt')]
        explicit=[c['id'] for c in cards if any(re.search(r'\b'+re.escape(n)+r'\b',c['prompt']) for n in names)]
        coverage.append(dict(phase=phase['id'],prompts=len(cards),explicit_api_count=len(explicit),explicit_api_cards=explicit))
    return dict(scope='Static code audit and recorded raw-model output only; not new real-model or scientific acceptance.',
                raw_log_sha256=hashlib.sha256(live_log.read_bytes()).hexdigest(),old_test_coverage=coverage,cases=rows)
