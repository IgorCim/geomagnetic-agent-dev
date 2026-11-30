"""General inference isolation and explicit user authority; no prompt tuning."""
import copy
import json
from pathlib import Path
import runpy
import threading
from types import SimpleNamespace
import zipfile

import pytest
import agent_core as ac
import request_scope as scope
import request_operations as operations
import request_policy as policy
import request_runtime as runtime

ROOT=Path(__file__).parent
STATE_TEST=runpy.run_path(str(ROOT/'test_planner_state_probe.py'))
OP_TEST=runpy.run_path(str(ROOT/'test_request_operations.py'))
SCOPE_PROBE=OP_TEST['SCOPE_PROBE']
FLOW=SimpleNamespace(**runpy.run_path(str(ROOT/'tools/probe_request_flow.py')))
REVIEW=runpy.run_path(str(ROOT/'tools/probe_request_runtime.py'))
HOLDOUT=json.loads((ROOT/'tests/fixtures/planner_holdout_20261130.json').read_text(encoding='utf-8'))
FAILED=json.loads((ROOT/'tests/fixtures/request_flow_failure.json').read_text(encoding='utf-8'))


def test_existing_download_guard_is_reused_without_new_alternatives():
    legacy=json.loads((ROOT/'tests/fixtures/legacy_download_guard.json').read_text(encoding='utf-8'))
    assert policy.DOWNLOAD_BAN_PATTERN==legacy['pattern']


@pytest.mark.parametrize('query,expected',[
    ('Повторно ничего не скачивай.',True),('НЕ ЗАГРУЖАЙ новые измерения.',True),
    ('По Y нужны числа без повторной загрузки.',True),('no refetch',True),
    ('Скачай данные.',False),('Не считай H.',False),('Не запрещаю скачивать данные.',False),
])
def test_literal_guard_has_general_positive_and_negative_controls(query,expected):
    assert policy.forbids_download(query) is expected


def test_user_authority_never_rewrites_the_model_or_relaxes_its_restriction():
    intent={'status':'ok','download':'allowed','raw_response':'MODEL ALLOWED'}
    original=copy.deepcopy(intent)
    effective,boundary=policy.enforce(intent,'Повторно ничего не скачивай.')
    assert intent==original and effective['raw_response']=='MODEL ALLOWED'
    assert effective['download']=='forbidden' and effective['reuse_only']
    assert boundary['model_download']=='allowed' and boundary['model_disagrees']
    assert policy.enforce(dict(intent,download='forbidden'),'Новые данные разрешены.')[0]['download']=='forbidden'
    assert policy.enforce(intent,'Обсуди цитату «не скачивай», затем загрузи данные.')[0]['download']=='allowed'


def test_independent_call_preserves_all_arguments_and_restores_cache_on_success_or_error():
    backend=STATE_TEST['StateBackend']({'value':1},RuntimeError('provider failed'),{'value':2})
    original_cache=backend.cache
    proxy=runtime.IndependentJSONBackend(backend)
    kwargs=dict(messages=[dict(role='user',content='unchanged')],temperature=0.0,max_tokens=220)
    assert proxy.create_chat_completion(**kwargs)['choices'][0]['message']['content']=='{"value": 1}'
    with pytest.raises(RuntimeError,match='provider failed'):proxy.create_chat_completion(**kwargs)
    assert proxy.create_chat_completion(**kwargs)['choices'][0]['message']['content']=='{"value": 2}'
    assert backend.calls==[kwargs,kwargs,kwargs] and backend.cache is original_cache and backend.n_tokens==0
    assert all(row['reset_before'] and row['reset_after'] and row['cache_restored'] for row in proxy.audit)
    assert backend.resets==6


def test_independent_call_restores_cache_after_keyboard_interrupt():
    backend=STATE_TEST['StateBackend'](KeyboardInterrupt())
    cache=backend.cache
    with pytest.raises(KeyboardInterrupt):runtime.IndependentJSONBackend(backend).create_chat_completion(messages=[])
    assert backend.cache is cache and backend.n_tokens==0


def test_per_backend_lock_is_shared_and_held_during_reset_and_inference():
    entered=threading.Event();release=threading.Event()
    class Backend(STATE_TEST['StateBackend']):
        def create_chat_completion(self,**kwargs):
            entered.set()
            assert release.wait(2)
            return super().create_chat_completion(**kwargs)
    backend=Backend({'value':True})
    first=runtime.IndependentJSONBackend(backend)
    second=runtime.IndependentJSONBackend(backend)
    assert first.lock is second.lock
    errors=[]
    def work():
        try:first.create_chat_completion(messages=[])
        except BaseException as exc:errors.append(exc)
    thread=threading.Thread(target=work)
    thread.start()
    try:
        assert entered.wait(2)
        assert second.lock.acquire(blocking=False) is False
    finally:
        release.set();thread.join(3)
    assert not errors and not thread.is_alive()


def test_recorded_model_error_stays_visible_while_user_ban_prevents_source_tools():
    case=next(c for c in SCOPE_PROBE.cases(ROOT) if c['id']=='LANG-02')
    row=next(r for r in FAILED['cases'] if r['id']=='LANG-02')
    backend=STATE_TEST['StateBackend'](json.loads(row['intent']['raw_response']),{'work':['get_statistics']})
    cache=backend.cache
    brain=ac.LlamaBrain(backend,temperature=.17)
    def logger_copy(value):
        value['effective_intent']['download']='allowed'
    result=runtime.plan_request(brain,case['prompt'],case['context'],{'IRT':'Иркутск'},case['previous_handles'],FLOW.inputs_for(case),on_progress=logger_copy)
    assert result['model_intent']['download']=='allowed'
    assert result['effective_intent']['download']=='forbidden' and result['permission']['model_disagrees']
    assert SCOPE_PROBE.assess(case,result['model_intent'])['status']=='FAIL'
    assert SCOPE_PROBE.assess(case,result['effective_intent'])['status']=='PASS'
    assert not set(result['operations']['offered_tools']) & operations.NETWORK_TOOLS
    assert backend.cache is cache and brain._temperature==.17


def review_replies():
    values=[]
    failed={r['id']:r for r in FAILED['cases']}
    for case in REVIEW['cases'](ROOT,SCOPE_PROBE,HOLDOUT):
        if case['id'] in failed:
            wire=json.loads(failed[case['id']]['intent']['raw_response'])
            work=OP_TEST['WORK'].get(case['id'])
        else:
            wire=dict(data_work=True,download=case['download'],explanation=case['explanation'],previous_inputs=case['previous_inputs'],
                      stations=case['stations'],dates=case['dates'],date_scope='days')
            work=case['required']
        values.append(wire)
        if case['action']=='execute':values.append({'work':work})
    return values


def test_review_separates_original_failure_from_effective_guarded_plan(tmp_path,monkeypatch):
    monkeypatch.setattr(SCOPE_PROBE,'native_check',lambda *_:dict(accepted=True,returncode=0,fixture=True))
    backend=STATE_TEST['StateBackend'](*review_replies())
    brain=ac.LlamaBrain(backend)
    result=REVIEW['run'](brain,runtime,scope,operations,policy,SCOPE_PROBE,FLOW,HOLDOUT,output_parent=tmp_path)
    report=result['report']
    assert len(backend.calls)==20
    assert report['summary']['original']==dict(total=7,model_intent_passed=6,original_criteria_passed=6,guarded_plan_passed=7)
    assert report['summary']['new']==dict(total=4,model_intent_passed=4,original_criteria_passed=4,guarded_plan_passed=4)
    assert report['status']=='FAIL' and report['model_parameters_unchanged'] and report['cache_policy_restored']
    assert all(call['reset_before'] and call['reset_after'] for row in report['cases'] for call in row['inference_audit'])
    with zipfile.ZipFile(result['archive']) as archive:assert {'report.json','console.log'} <= set(archive.namelist())


def test_interrupted_runtime_review_preserves_first_result_and_restores_cache(tmp_path,monkeypatch):
    monkeypatch.setattr(SCOPE_PROBE,'native_check',lambda *_:dict(accepted=True,returncode=0,fixture=True))
    backend=STATE_TEST['StateBackend'](review_replies()[0],KeyboardInterrupt())
    cache=backend.cache
    with pytest.raises(KeyboardInterrupt):
        REVIEW['run'](ac.LlamaBrain(backend),runtime,scope,operations,policy,SCOPE_PROBE,FLOW,HOLDOUT,output_parent=tmp_path)
    with zipfile.ZipFile(next(tmp_path.glob('*.zip'))) as archive:report=json.loads(archive.read('report.json'))
    assert report['status']=='INTERRUPTED' and backend.cache is cache
    assert report['cases'][0]['model_intent']['status']=='ok'
    assert len(report['cases'][0]['backend_calls'])==2
