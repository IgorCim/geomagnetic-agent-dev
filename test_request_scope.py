"""Catalogue-free scope mechanics; fixtures do NOT certify real model understanding."""
import copy,json,runpy,zipfile
from pathlib import Path
from types import SimpleNamespace
import pytest
import agent_core as ac
import request_planner as rp
import request_scope as scope

ROOT=Path(__file__).parent
PROBE=runpy.run_path(str(ROOT/'tools/probe_request_scope.py'))


def reply(action='execute',download='allowed',explanation=False,previous_inputs=False,stations=None,dates=None,**extra):
    value=dict(data_work=action=='execute',download=download,explanation=explanation,previous_inputs=previous_inputs,
               stations=stations or [],dates=dates or [],date_scope='days')
    value.update(extra);return value


class Backend:
    metadata={'general.name':'TEST FIXTURE','general.architecture':'fixture','tokenizer.chat_template':'fixture'}
    chat_format='fixture'
    def __init__(self,*items):self.items=iter(items);self.calls=[]
    def create_chat_completion(self,**kwargs):
        self.calls.append(copy.deepcopy(kwargs));value=next(self.items)
        if isinstance(value,BaseException):raise value
        return {'choices':[{'message':{'content':json.dumps(value,ensure_ascii=False)},'finish_reason':'stop'}],
                'usage':{'prompt_tokens':1,'completion_tokens':1,'total_tokens':2}}


def test_scope_call_contains_no_tool_catalogue_and_preserves_model_settings():
    backend=Backend(reply(stations=['IRT'],dates=['2024-09-10']))
    brain=ac.LlamaBrain(backend,temperature=.17,n_ctx=16384)
    before=(brain._llm,brain._temperature,brain._max_tokens,brain._n_ctx)
    result=scope.understand(brain,'Среднее H IRT за 2024-09-10.')
    assert result['status']=='ok'
    call=backend.calls[0]
    assert 'tools' not in call and call['temperature']==0 and call['max_tokens']==scope.MAX_OUTPUT_TOKENS
    assert not any(name in call['messages'][0]['content'] for name in rp.CAPABILITIES)
    assert len(call['messages'][0]['content'])<1600
    assert (brain._llm,brain._temperature,brain._max_tokens,brain._n_ctx)==before


@pytest.mark.parametrize('use_previous',[True,False])
def test_previous_binding_only_occurs_when_the_model_identifies_a_reference_back(use_previous):
    value=reply(previous_inputs=use_previous,download='forbidden')
    result=scope.validate(value,'Нужна медиана Y по тем же данным.','',previous_handles=['raw:irt:2024-09-10'])
    assert result['stations']==(['irt'] if use_previous else [])
    assert result['dates']==(['2024-09-10'] if use_previous else [])
    assert result['context_fields']==(['dates','stations'] if use_previous else [])
    assert result['previous_bound']==(['raw:irt:2024-09-10'] if use_previous else [])
    assert result['reuse_only']


def test_previous_user_targets_are_not_a_substitute_for_an_actual_input_handle():
    result=scope.validate(reply(previous_inputs=True,download='forbidden'),'Нужна медиана Y по тем же данным.',
                          context='Earlier user wanted IRT 2024-09-10, but no download succeeded.')
    assert result['stations']==result['dates']==result['context_fields']==[]


def test_ambiguous_previous_inputs_trigger_a_user_facing_clarification():
    result=scope.validate(reply(previous_inputs=True),'Используй те же данные.',previous_handles=['raw:irt:2024-09-10','raw:bou:2024-09-10'])
    assert result['action']=='clarify' and 'handle' not in result['question']
    assert 'станцию' in result['question'] and 'дату' in result['question']


@pytest.mark.parametrize('change',[dict(stations=['BOU']),dict(dates=['2024-09-11'])])
def test_an_explicit_current_target_cannot_be_overwritten_by_previous_context(change):
    value=reply(previous_inputs=True,stations=['IRT'],dates=['2024-09-10']);value.update(change)
    with pytest.raises(ValueError):scope.validate(value,'IRT 2024-09-10: статистика.','BOU 2024-09-11',previous_handles=['raw:bou:2024-09-11'])


@pytest.mark.parametrize('change',[
 dict(action='compute'),dict(data_work=1),dict(data_work='true'),dict(explanation='true'),dict(previous_inputs='false'),
 dict(download=True),dict(download='true'),dict(reference='guess'),dict(stations=['SML']),dict(dates=['1900-01-01']),
 dict(outputs=['an attempted answer']),dict(stations=['IRT']*9),dict(tools=['fetch_observatory_data'])])
def test_bad_scope_fields_cannot_become_an_accepted_intent(change):
    value=reply();value.update(change)
    with pytest.raises(ValueError):scope.validate(value,'Получить H IRT за 2024-09-10.')


def test_scope_extraction_does_not_invoke_either_selector_or_handler(monkeypatch):
    monkeypatch.setattr(ac,'select_tools_for_query',lambda *_:pytest.fail('Old keyword selector called'))
    for name in ac.HANDLERS:monkeypatch.setitem(ac.HANDLERS,name,lambda *_:pytest.fail('Scientific handler called'))
    result=scope.understand(ac.LlamaBrain(Backend(reply(action='discuss',explanation=True,download='forbidden'))),
                           'Расскажи, как будем проверять гипотезу. Пока ничего не загружай.')
    assert result['status']=='ok' and result['mode']=='explain' and result['reuse_only']


def test_scope_input_budget_stops_before_model_call():
    backend=Backend(reply())
    assert scope.understand(ac.LlamaBrain(backend),'x'*10000)['reason']=='scope_input_budget'
    assert backend.calls==[]


def test_scope_logs_redact_environment_and_session_secrets(monkeypatch):
    monkeypatch.setenv('SUPERMAG_LOGON','env-secret')
    value=reply(action='discuss',explanation=True)
    backend=Backend(value)
    result=scope.understand(ac.LlamaBrain(backend),'Объясни env-secret и session-secret.',private_values=['session-secret'])
    assert 'env-secret' not in json.dumps(result) and 'session-secret' not in json.dumps(result)
    assert 'env-secret' not in json.dumps(backend.calls) and 'session-secret' not in json.dumps(backend.calls)


def test_new_probe_keeps_original_failed_inputs_and_does_not_call_output_checks_final_success():
    cases=PROBE['cases'](ROOT)
    old=runpy.run_path(str(ROOT/'tools/probe_request_grounding.py'))['cases'](ROOT)
    assert [c['prompt'] for c in cases]==[c['prompt'] for c in old]
    case=cases[0]
    assert PROBE['assess'](case,dict(status='ok',action='execute',download='forbidden',stations=['irt'],dates=['2024-09-10']))['status']=='FAIL'
    assert 'no tool choice or final answer' in PROBE['assess'](case,dict(status='ok',action='execute',download='allowed',stations=['irt'],dates=['2024-09-10']))['scope']


def fixture_replies():
    values=[{'value':False},{'value':True}]
    for case in PROBE['cases'](ROOT):
        previous=case['id']=='LANG-02'
        values.append(reply(action=case['action'],download=case['download'],explanation=case['explanation'],previous_inputs=case['previous_inputs'],stations=[] if previous else case.get('stations',[]),dates=[] if previous else case.get('dates',[])))
    return values


def test_full_probe_orchestration_uses_nine_fixture_calls_and_never_modifies_brain(tmp_path,monkeypatch):
    monkeypatch.setitem(PROBE['run'].__globals__,'native_check',lambda *_:dict(accepted=True,returncode=0,fixture=True))
    backend=Backend(*fixture_replies());brain=ac.LlamaBrain(backend)
    result=PROBE['run'](brain,scope,output_parent=tmp_path)
    assert len(backend.calls)==9 and result['report']['scope_passed']==7 and result['report']['transport_passed']==2
    assert result['report']['model']['name']=='TEST FIXTURE' and result['report']['original_model_unchanged']
    assert brain._llm is backend
    with zipfile.ZipFile(result['archive']) as bundle:assert {'report.json','console.log'}<=set(bundle.namelist())


def test_interruption_preserves_partial_case_raw_request_and_archive(tmp_path,monkeypatch):
    monkeypatch.setitem(PROBE['run'].__globals__,'native_check',lambda *_:dict(accepted=True,returncode=0,fixture=True))
    backend=Backend({'value':False},{'value':True},KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):PROBE['run'](ac.LlamaBrain(backend),scope,output_parent=tmp_path)
    archives=list(tmp_path.glob('*.zip'));assert len(archives)==1
    with zipfile.ZipFile(archives[0]) as bundle:report=json.loads(bundle.read('report.json'))
    assert report['status']=='INTERRUPTED' and report['original_model_unchanged']
    assert report['cases'][-1]['status']=='STARTED'
    assert 'request' in report['cases'][-1]['backend_calls'][0]


def test_native_parser_accepts_scope_schema_without_weights():
    checker=runpy.run_path(str(ROOT/'tools/check_review_grammar.py'))
    result=checker['probe'](scope.SCHEMA)
    if result.get('runtime_unavailable'):pytest.skip(result['error'])
    assert result.get('accepted') and result['returncode']==0,result


def test_only_current_and_previous_station_labels_are_sent_to_the_model():
    backend=Backend(reply(previous_inputs=True,download='forbidden'))
    result=scope.understand(ac.LlamaBrain(backend),'Медиана Y из тех же измерений.',aliases={'IRT':'Иркутск','BOU':'Боулдер','MOS':'Москва'},previous_handles=['raw:irt:2024-09-10'])
    assert result['status']=='ok'
    payload=json.loads(backend.calls[0]['messages'][1]['content'])
    assert payload['station_labels']=={'IRT':'Иркутск'}


def test_original_request_is_retained_instead_of_a_model_paraphrase():
    recorded=json.loads((ROOT/'tests/fixtures/request_scope_v2_previous.json').read_text(encoding='utf-8'))
    old=next(r['decision'] for r in recorded['cases'] if r['id']=='LANG-01')['outputs'][0]
    assert len(old)==96 and old.endswith('один ')
    assert set(scope.SCHEMA['properties'])=={'data_work','download','explanation','previous_inputs','stations','dates','date_scope'}
    complete=old+'график H.'
    result=scope.validate(reply(stations=['IRT'],dates=['2024-09-10']),complete,aliases={'IRT':'Иркутск'})
    assert result['request_text']==complete and 'outputs' not in result


def test_preservation_keeps_every_line_and_requirement_not_a_fixed_number_of_output_slots():
    prompt='IRT 2024-09-10.\n  Минимум, максимум, медиана H; график H.\nОбъясни результат и необходимые проверки.\n'
    result=scope.validate(reply(stations=['IRT'],dates=['2024-09-10'],explanation=True),prompt)
    assert result['request_text']==prompt and result['mode']=='analyze'


def test_unavailable_data_does_not_change_requested_computation_into_discussion():
    value=reply(download='forbidden',stations=['IRT'],dates=['2024-09-10'])
    result=scope.validate(value,'IRT 2024-09-10: среднее H. Не загружай.',context='No session tables exist.')
    assert result['action']=='execute' and result['reuse_only'] and result['data_work']


@pytest.mark.parametrize('data_work,expected',[(False,'discuss'),(True,'execute')])
def test_controller_preserves_the_model_work_decision_without_forcing_success(data_work,expected):
    value=reply(data_work=data_work,explanation=True)
    result=scope.validate(value,'Обсуди способ сравнения.')
    assert result['data_work'] is data_work and result['action']==expected


def test_raw_control_characters_and_token_exhaustion_are_rejected_not_repaired():
    for raw,finish in [('{"data_work":true,"outputs":["bad\nline"]}','stop'),(json.dumps(reply()),'length')]:
        class RawBackend:
            def create_chat_completion(self,**kwargs):
                return {'choices':[{'message':{'content':raw},'finish_reason':finish}]}
        result=scope.understand(ac.LlamaBrain(RawBackend()),'Получить H.')
        assert result['status']=='error'
        assert result['raw_response']==raw


@pytest.mark.parametrize('key',['LANG-01','ADVISOR-06'])
def test_stronger_checks_detect_errors_hidden_by_the_previous_five_of_seven(key):
    recorded=json.loads((ROOT/'tests/fixtures/request_scope_v3_previous.json').read_text(encoding='utf-8'))
    old=next(r['decision'] for r in recorded['cases'] if r['id']==key)
    case=next(c for c in PROBE['cases'](ROOT) if c['id']==key)
    # Project the old raw labels for this regression test only. No such
    # conversion or expected-answer lookup exists in the production prototype.
    projected=dict(status='ok',action=old['action'],download=old['download'],stations=old['stations'],dates=old['dates'],
                   explanation=old['answer']=='interpretation',previous_inputs=old['reference']=='previous',request_text=case['prompt'])
    check=PROBE['assess'](case,projected)
    assert check['core_status']=='PASS' and check['status']=='FAIL'
    assert 'wrong previous_inputs' in check['errors']
    if key=='ADVISOR-06':assert 'wrong explanation' in check['errors']


def test_a_new_target_does_not_acquire_a_previous_table_from_another_station():
    old=['raw:irt:2024-09-10']
    prompt='BOU 2024-09-10: нужна статистика H.'
    value=reply(stations=['BOU'],dates=['2024-09-10'])
    result=scope.validate(value,prompt,previous_handles=old)
    assert result['previous_bound']==[] and result['stations']==['bou']
    with pytest.raises(ValueError,match='previous input does not match'):
        scope.validate(dict(value,previous_inputs=True),prompt,previous_handles=old)


def test_no_verified_previous_input_does_not_invent_a_binding_or_download_permission():
    result=scope.validate(reply(previous_inputs=True,download='forbidden'),'Из тех же данных получи медиану Y.')
    assert result['unresolved_previous'] and result['previous_bound']==[]
    assert result['stations']==result['dates']==[] and result['reuse_only']


def test_matching_flags_cannot_hide_a_shortened_user_request():
    case=PROBE['cases'](ROOT)[0]
    decision=dict(status='ok',action='execute',download='allowed',stations=['irt'],dates=['2024-09-10'],
                  explanation=False,previous_inputs=False,request_text='Статистика H без графика.')
    check=PROBE['assess'](case,decision)
    assert check['core_status']=='PASS' and check['status']=='FAIL'
    assert 'original request not retained' in check['errors']
