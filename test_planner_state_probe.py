"""State measurement safeguards; never turn repeated failures into acceptance."""
import copy
import hashlib
import json
from pathlib import Path
import runpy
from types import SimpleNamespace
import zipfile

import pytest
import agent_core as ac
import request_scope as scope
import request_operations as operations
import request_planner as registry

ROOT = Path(__file__).parent
SCOPE_PROBE = SimpleNamespace(**runpy.run_path(str(ROOT/'tools/probe_request_scope.py')))
FLOW = SimpleNamespace(**runpy.run_path(str(ROOT/'tools/probe_request_flow.py')))
STATE = runpy.run_path(str(ROOT/'tools/probe_planner_state.py'))
FAILED = json.loads((ROOT/'tests/fixtures/request_flow_failure.json').read_text(encoding='utf-8'))
OP_TEST = runpy.run_path(str(ROOT/'test_request_operations.py'))


def test_original_failed_verdicts_are_unchanged_and_error_attribution_is_honest():
    first = full = 0
    for row in FAILED['cases']:
        case = next(c for c in SCOPE_PROBE.cases(ROOT) if c['id']==row['id'])
        intent_check = SCOPE_PROBE.assess(case,row['intent'])
        check = FLOW.assess(case,intent_check,row['operations'],operations)
        first += intent_check['status']=='PASS'
        full += check['status']=='PASS'
        assert check['status']==row['check']['status']
        for key in ('download','explanation','previous_inputs'):
            assert row['operations']['intent'][key]==row['intent'][key]
        assert all('boundary changed' not in message for message in check['errors'])
    assert first==6 and full==2


def test_runtime_prompts_catalogue_and_descriptions_have_not_been_extended():
    frozen=json.loads((ROOT/'tests/fixtures/planner_prompt_freeze.json').read_text(encoding='utf-8'))
    for name,value in [('main',ac.SYSTEM_PROMPT),('scope',scope.SYSTEM),('operations',operations.SYSTEM)]:
        assert hashlib.sha256(value.encode()).hexdigest()==frozen['prompt_sha256'][name]
    catalogue=json.dumps([registry.CAPABILITIES,registry.METRIC_PURPOSES],sort_keys=True,ensure_ascii=False)
    assert hashlib.sha256(catalogue.encode()).hexdigest()==frozen['catalogue_sha256']
    for filename in ('request_scope.py','request_operations.py'):
        source=(ROOT/filename).read_text(encoding='utf-8')
        assert all(key not in source for key in ('LANG-01','LANG-02','LANG-03','BAN-PAIR','ADVISOR-06'))


class StateBackend(OP_TEST['Backend']):
    def __init__(self,*values):
        super().__init__(*values)
        self.cache=object()
        self.n_tokens=13
        self.resets=0
        self.cache_changes=[]
    def reset(self):
        self.n_tokens=0
        self.resets+=1
    def set_cache(self,value):
        self.cache=value
        self.cache_changes.append(value)
    def create_chat_completion(self,**kwargs):
        result=super().create_chat_completion(**kwargs)
        self.n_tokens=100
        return result


def failed_replies():
    anchor=next(r for r in FAILED['cases'] if r['id']=='LANG-02')
    operation=next(r for r in FAILED['cases'] if r['id']=='LANG-03')
    pair=[json.loads(anchor['intent']['raw_response']),json.loads(operation['operations']['raw_response'])]
    return [copy.deepcopy(value) for _ in range(4) for value in pair]


def test_eight_fixed_calls_keep_failures_and_restore_cache_policy_without_acceptance(tmp_path,monkeypatch):
    monkeypatch.setattr(SCOPE_PROBE,'native_check',lambda *_:dict(accepted=True,returncode=0,fixture=True))
    monkeypatch.setattr(ac,'select_tools_for_query',lambda *_:pytest.fail('old keyword selector'))
    for name in ac.HANDLERS:monkeypatch.setitem(ac.HANDLERS,name,lambda *_:pytest.fail('scientific handler'))
    backend=StateBackend(*failed_replies())
    original_cache=backend.cache
    brain=ac.LlamaBrain(backend)
    result=STATE['run'](brain,scope,operations,SCOPE_PROBE,FLOW,FAILED,output_parent=tmp_path)
    report=result['report']
    assert len(backend.calls)==8 and backend.resets==5
    assert backend.cache is original_cache and backend.cache_changes==[None,original_cache]
    assert report['status']=='FINISHED' and report['acceptance']=='NOT_EVALUATED'
    assert report['model_parameters_unchanged'] and report['cache_policy_restored']
    for kind in ('scope','operations'):
        item=report['summary'][kind]
        assert item['identical_requests'] and item['semantic_variants']==1
        assert item['arms']['warm']['correct']==item['arms']['cold']['correct']==0
    with zipfile.ZipFile(result['archive']) as archive:
        recorded=json.loads(archive.read('report.json'))
    assert all(row['check']['status']=='FAIL' for row in recorded['cases'])
    assert all(len(row['backend_calls'])==1 for row in recorded['cases'])


def test_cold_arm_interruption_keeps_raw_calls_and_restores_original_cache(tmp_path,monkeypatch):
    monkeypatch.setattr(SCOPE_PROBE,'native_check',lambda *_:dict(accepted=True,returncode=0,fixture=True))
    backend=StateBackend(*failed_replies()[:5],KeyboardInterrupt())
    original_cache=backend.cache
    with pytest.raises(KeyboardInterrupt):
        STATE['run'](ac.LlamaBrain(backend),scope,operations,SCOPE_PROBE,FLOW,FAILED,output_parent=tmp_path)
    with zipfile.ZipFile(next(tmp_path.glob('*.zip'))) as archive:
        report=json.loads(archive.read('report.json'))
    assert report['status']=='INTERRUPTED' and report['acceptance']=='NOT_EVALUATED'
    assert backend.cache is original_cache and report['cache_policy_restored']
    assert report['cases'][-1]['status']=='STARTED'
    assert report['cases'][-1]['backend_calls'][0]['exception']=='KeyboardInterrupt()'


def test_input_mismatch_cannot_be_reported_as_identical_requests():
    rows=[]
    for arm in ('warm','cold'):
        for repeat in (1,2):
            for kind in ('scope','operations'):
                rows.append(dict(arm=arm,kind=kind,request_sha256=arm if kind=='scope' else 'constant',
                                 decision=dict(status='error'),check=dict(status='FAIL')))
    report=STATE['summarize'](rows)
    assert not report['scope']['identical_requests'] and report['operations']['identical_requests']
