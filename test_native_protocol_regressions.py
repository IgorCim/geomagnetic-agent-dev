"""Causal controls for the real native wire protocol; not Qwen acceptance."""
import copy
import json
from pathlib import Path
import pandas as pd
import pytest
import agent_core as ac
import native_request_flow as nf
import project_store as ps


def response(content='', calls=None, finish='stop'):
    return {'choices':[{'finish_reason':finish,'message':{'content':content,'tool_calls':calls}}]}


def tool(tool_name, **args):
    return {'function':{'name':tool_name,'arguments':args}}


class Backend:
    cache = None
    metadata = {}
    def __init__(self, replies): self.replies=iter(replies); self.requests=[]
    def reset(self): pass
    def create_chat_completion(self, **kw):
        self.requests.append(copy.deepcopy(kw))
        return next(self.replies)


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv('GEOMAG_REQUEST_FLOW','native')
    monkeypatch.setattr(ac.plotter,'DEFAULT_OUTPUT_DIR',tmp_path/'plots')
    monkeypatch.setattr(ac.loader,'_load_station_cache',lambda: {})
    result=ac.FrameStore(workspace=ps.Workspace(root=tmp_path/'projects'))
    frame=pd.DataFrame({'timestamp':pd.date_range('2024-09-10',periods=3,freq='min'),
                        'X':[10.,20.,30.],'Y':[1.,2.,3.],'Z':[4.,5.,6.]})
    result.put('raw:irt:2024-09-10',frame)
    return result


def test_real_backend_selects_before_first_execution_with_unchanged_catalogue(store):
    backend=Backend([response(calls=[tool('plan_request',tools=['get_statistics'],action='execute',first_tool='get_statistics')]),
        response(calls=[tool('get_statistics',df_descriptor='raw:irt:2024-09-10',components=['Y'])]),
        response('Invented prose is not scientific evidence.')])
    result=ac.run_agent('Нужна медиана Y из raw:irt:2024-09-10 без загрузки.',
                        brain=ac.LlamaBrain(backend),store=store,verbose=False)
    assert result['ok'],result
    first, executor=backend.requests[:2]
    assert 'response_format' not in first
    assert first['tools'][0]['function']['parameters']==nf.discovery_schema()['function']['parameters']
    assert first['tool_choice']=={'type':'function','function':{'name':'plan_request'}}
    assert first['messages'][0]['content']==nf.discovery_schema()['function']['description']
    assert first['temperature']==0 and first['max_tokens']==256
    offered={s['function']['name']:s for s in executor['tools']}
    assert offered['get_statistics']==next(s for s in ac.TOOL_SCHEMAS if s['function']['name']=='get_statistics')
    assert len(executor['tools'])<=nf.MAX_SCHEMAS
    assert result['tool_calls'][0]['ok'] and result['tool_calls'][0]['tool']=='get_statistics'
    assert 'медиана: 2.0' in result['text'] and 'Invented prose' not in result['text']
    assert result['request_plan']['discovery_calls'][0]['transport']=='forced_function'


@pytest.mark.parametrize('reply',[
    response('not a function call'),response(calls=[tool('plan_request',tools=['get_statistics'])]),
    response(calls=[tool('plan_request',tools=['invented_tool'],action='execute',first_tool='invented_tool')]),
    response(calls=[tool('plan_request',tools=['get_statistics'],action='execute',first_tool='get_statistics')],finish='length')])
def test_broken_routing_cannot_fall_back_to_unchecked_success(store,reply):
    backend=Backend([reply])
    result=ac.run_agent('Посчитай медиану.',brain=ac.LlamaBrain(backend),store=store,verbose=False)
    assert not result['ok'] and result['error']=='capability_selection_failed'
    assert not result['tool_calls'] and not result['plots'] and len(backend.requests)==1


@pytest.mark.parametrize('claim',['График готов: imaginary.png','Архив готов: phantom.zip'])
def test_unexecuted_file_claim_is_not_a_success_even_without_optional_discovery(store,claim):
    result=ac.run_agent('Построй график и сохрани результат.',brain=ac.ScriptedBrain([{'content':claim}]),store=store,verbose=False)
    assert not result['ok'] and result['error']=='request_incomplete'
    assert claim not in result['text'] and not result['tool_calls']


def test_direct_conceptual_reply_can_select_no_tools(store):
    backend=Backend([response(calls=[tool('plan_request',tools=[],action='explain',first_tool=None)]),response('H — горизонтальная компонента поля.')])
    result=ac.run_agent('Что означает H? Ничего не рассчитывай.',brain=ac.LlamaBrain(backend),store=store,verbose=False)
    assert result['ok'] and result['text'].startswith('H —') and not result['tool_calls']


@pytest.mark.parametrize('query',[
    'В проект нужны измерения Иркутска и Боулдера за 10 сентября 2024 года.',
    'Раздели Иркутск, Боулдер и Алибауг по магнитному местному времени на 10 сентября 2024 года.'
])
def test_partial_nickname_recognition_does_not_forbid_unrecognised_requested_stations(store,query):
    contract=nf.prepare_contract(query,store)
    assert not contract.allowed_stations and contract.station is None
    assert contract.check_call('fetch_many',{'stations':['IRT','BOU'],'start_date':'2024-09-10'},store) is None
    assert contract.check_call('calculate_mlt',{'station_code':'BOU','timestamp':'2024-09-10T12:00:00Z'},store) is None


def test_literal_station_boundary_remains_strict(store):
    contract=nf.prepare_contract('Сопоставь станции IRT и BOU за 2024-09-10.',store)
    assert contract.allowed_stations==('bou','irt')
    assert contract.check_call('fetch_many',{'stations':['IRT','NVS'],'start_date':'2024-09-10'},store)


def test_invalid_export_arguments_do_not_prevent_receiving_the_real_schema(store):
    calls=[]
    def export(args, current):
        calls.append(args)
        return {'ok':True},'Controlled export fixture'
    from unittest.mock import patch
    brain=ac.ScriptedBrain([
        {'tool_calls':[tool('plan_request',tools=['get_statistics'],action='execute',first_tool='get_statistics')]},
        {'tool_calls':[tool('export_project',name='p')]},
        {'tool_calls':[tool('export_project',name='p',folders={'1':['irt/2024-09-10/x.html']})]},
        {'content':'done'}])
    with patch.dict(ac.HANDLERS,export_project=export):
        result=ac.run_agent('Экспортируй проект p. В папку "1" положи график.',brain=brain,store=store,verbose=False)
    assert result['tool_calls'][0]['error']=='capability_schema_added'
    assert result['tool_calls'][0]['executed'] is False
    assert calls==[{'name':'p','folders':{'1':['irt/2024-09-10/x.html']}}]


def test_same_available_schemas_do_not_consume_the_revision_limit(store):
    flow=nf.Flow(nf.prepare_contract('Покажи числа.',store),store)
    for _ in range(nf.MAX_REVISIONS+3):
        flow.select({'tools':['get_statistics'],'answer':'facts'},ac.TOOL_SCHEMAS,ac.SYSTEM_PROMPT,ac.prompt_budget)
    assert flow.revisions==1
    for name in ('plot_components','calculate_baseline','calculate_local_time'):
        flow.add(name,ac.TOOL_SCHEMAS,ac.SYSTEM_PROMPT,ac.prompt_budget)
    assert flow.revisions==nf.MAX_REVISIONS
    with pytest.raises(ValueError,match='revision limit'):
        flow.add('calculate_mlt',ac.TOOL_SCHEMAS,ac.SYSTEM_PROMPT,ac.prompt_budget)


def test_implicit_schema_retries_also_count_only_changed_availability(store):
    flow=nf.Flow(nf.prepare_contract('Построй график.',store),store)
    for _ in range(nf.MAX_REVISIONS+3):
        flow.add('plot_components',ac.TOOL_SCHEMAS,ac.SYSTEM_PROMPT,ac.prompt_budget)
    assert flow.revisions==1 and flow.answer is None


@pytest.mark.parametrize('partial',[False,True])
def test_real_batch_results_reach_log_final_facts_and_session_memory(store,monkeypatch,partial):
    monkeypatch.setattr(ac,'OFFLINE',False)
    loaded=[]
    def fetch(**kw):
        loaded.append(kw['station_code'])
        if partial and kw['station_code']=='BOU':
            return {'ok':False,'error':'controlled_source_failure','message':'Explicit unit fixture'}
        frame=store.get('raw:irt:2024-09-10').copy()
        frame.attrs['source']='EXPLICIT LOCAL INPUT FIXTURE'
        frame.attrs['publication_state']='definitive'
        return frame
    monkeypatch.setattr(ac.loader,'fetch_observatory_data',fetch)
    ac._handle_create_project({'name':'batch_fixture'},store)
    args={'stations':['IRT','BOU'],'start_date':'2024-09-10','end_date':'2024-09-10','max_downloads':2}
    brain=ac.ScriptedBrain([
        {'tool_calls':[tool('plan_request',tools=['fetch_many'],answer='facts')]},
        {'tool_calls':[tool('fetch_many',**args)]},{'content':'Unverified batch prose'}])
    result=ac.run_agent('Загрузи станции IRT и BOU за 2024-09-10 одним пакетом. Перечисли таблицы и ошибки.',brain=brain,store=store,verbose=False)
    assert result['ok'],result
    expected=['raw:irt:2024-09-10']+([] if partial else ['raw:bou:2024-09-10'])
    assert loaded==['IRT','BOU']
    assert result['tool_calls'][0]['frame_handles']==expected
    assert all(handle in result['text'] for handle in expected)
    assert 'Unverified batch prose' not in result['text']
    if partial:
        assert 'BOU 2024-09-10: controlled_source_failure' in result['text']
        assert 'raw:bou:2024-09-10' not in result['text']
    store.conversation.record(result['tool_calls'],store)
    assert store.conversation.ground==expected
    assert store.conversation.first_data==expected[0]
    assert store.conversation.last_inputs==expected


def test_memory_and_facts_do_not_claim_unmentioned_or_absent_batch_outputs(store):
    from chat_session import Request
    frame=store.get('raw:irt:2024-09-10')
    store.put('raw:nvs:2024-09-10',frame.copy())
    log=[{'tool':'fetch_many','ok':True,'frame_handles':['raw:irt:2024-09-10','raw:absent:2024-09-10']}]
    store.conversation.record(log,store)
    text=Request('Перечисли загруженное.').facts(log,store)
    assert 'raw:irt:2024-09-10' in text
    assert 'absent' not in text and 'nvs' not in text
    assert store.conversation.ground==['raw:irt:2024-09-10']
    assert store.conversation.last_inputs==['raw:irt:2024-09-10']
